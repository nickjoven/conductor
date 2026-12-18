"""Saved runs: where they live, what each is waiting for, how to answer one.

Every front end reads runs through this module (the command line, the MCP
server, the board page), so they agree on what a run is waiting for and an
owner's answer takes the same path whoever relays it.

A run is a thread. Its files sit under the state directory:

    threads/<id>.json        what the run is: a scenario, or a live pipeline
    threads/<id>.world.json  the simulated world, or the live world's journal
    checkpoints.sqlite       the graph's checkpoints, for every thread
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import guards
from .evals import seed_from_reviews
from .graph import build_graph
from .ledger import load_reviews, parse_ledger
from .llm import make_decider
from .models import TERMINAL, Policy, latest_review, new_pr
from .run import CONTINUE, config_for, drive, recording
from .scenarios import BY_NAME
from .world import SimWorld

THREAD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# Which answers fit which question, by the names every front end uses.
ANSWERS = {"merge": ("approve", "deny"), "release": ("approve", "deny"), "escalation": ("hold", "continue")}
On = Callable[[str, dict[str, Any]], None]


def state_dir(arg: str | os.PathLike | None = None) -> Path:
    base = arg or os.environ.get("CONDUCTOR_STATE") or os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "conductor")
    path = Path(base)
    (path / "threads").mkdir(parents=True, exist_ok=True)
    return path


def saver_for(sd: Path) -> SqliteSaver:
    return SqliteSaver(sqlite3.connect(sd / "checkpoints.sqlite", check_same_thread=False))


def thread_ids(sd: Path) -> list[str]:
    """Every thread, most recently touched first."""
    metas = [p for p in (sd / "threads").glob("*.json") if not p.name.endswith(".world.json")]
    return [p.stem for p in sorted(metas, key=lambda p: p.stat().st_mtime, reverse=True)]


def load_meta(sd: Path, thread: str) -> dict[str, Any] | None:
    path = sd / "threads" / f"{thread}.json"
    if not THREAD_RE.fullmatch(thread) or not path.is_file():
        return None
    meta = json.loads(path.read_text())
    meta.setdefault("kind", "sim")
    return meta


def save_meta(sd: Path, thread: str, meta: dict[str, Any]) -> None:
    if not THREAD_RE.fullmatch(thread):
        raise ValueError(f"a thread name is letters, digits, dot, dash or underscore, not {thread!r}")
    (sd / "threads" / f"{thread}.json").write_text(json.dumps(meta))


def policy_of(meta: dict[str, Any]) -> Policy:
    """The policy a run works under. A live run reads its ledger again each
    time it is opened, so a policy the owner has since written down counts."""
    if meta["kind"] == "sim":
        return BY_NAME[meta["scenario"]].policy
    ledger = Path(meta["pipeline_dir"]) / "LEDGER.md"
    policy = parse_ledger(ledger.read_text())[0] if ledger.is_file() else Policy(unread=["the ledger is missing"])
    policy.owner_approves_merges = not meta.get("unattended")
    if meta.get("max_steps"):
        policy.max_steps = int(meta["max_steps"])
    return policy


@dataclass
class Run:
    thread: str
    meta: dict[str, Any]
    world: Any
    graph: Any
    policy: Policy

    @property
    def scenario(self) -> Any:
        return BY_NAME[self.meta["scenario"]] if self.meta["kind"] == "sim" else None

    @property
    def config(self) -> dict[str, Any]:
        return config_for(self.thread)


def open_run(sd: Path, thread: str, meta: dict[str, Any] | None = None) -> Run:
    """Rebuild a run's world and graph from its files."""
    meta = meta or load_meta(sd, thread)
    if meta is None:
        raise KeyError(thread)
    policy = policy_of(meta)
    wpath = sd / "threads" / f"{thread}.world.json"
    unavailable = None
    if meta["kind"] == "sim":
        scn = BY_NAME[meta["scenario"]]
        world: Any = (SimWorld.from_dict(json.loads(wpath.read_text()), wpath) if wpath.exists()
                      else SimWorld(scn.prs(), scn.policy, wpath))
    else:
        from .live import LiveWorld
        world = LiveWorld(meta["owner"], meta["repos"], pipeline_dir=Path(meta["pipeline_dir"]), journal=wpath,
                          reviewer_cmd=meta.get("reviewer_cmd") or "", fixer_cmd=meta.get("fixer_cmd") or "",
                          wait_seconds=meta.get("wait_seconds", 60),
                          worker_timeout=meta.get("worker_timeout", 3600), only=meta.get("prs") or [])
        unavailable = world.unavailable
    graph = build_graph(world, make_decider(meta["model"]), policy, guards_enabled=meta.get("guards", True),
                        checkpointer=saver_for(sd), unavailable=unavailable)
    return Run(thread, meta, world, graph, policy)


_reader: dict[str, Any] = {}


def _snapshot(sd: Path, thread: str) -> Any:
    """A thread's latest checkpoint, read without rebuilding its world."""
    key = str(sd)
    if key not in _reader:
        _reader.clear()
        _reader[key] = build_graph(SimWorld([], Policy()), make_decider("reference"), Policy(),
                                   checkpointer=saver_for(sd))
    return _reader[key].get_state(config_for(thread))


def standing(key: str, prs: dict[str, dict], policy: Policy) -> dict[str, Any]:
    """Where one pull request stands, in the guards' own words: what stops a
    merge of it now, or why a merge would pause for the owner, or that it
    would go through. The method tried is the one the rules would propose."""
    pr = prs[key]
    if pr["state"] in TERMINAL:
        return {"state": pr["state"], "blocked": [], "owner": "", "method": pr.get("merged_method") or ""}
    review = latest_review(pr) or {}
    method = review.get("required_method") or policy.convention(pr["repo"]) or "merge"
    args = {"pr": key, "method": method, "conditions_addressed": "(shown to the owner)"}
    blocked = guards.check("merge_pr", args, prs, policy)
    owner = "" if blocked else guards.ask_owner("merge_pr", args, prs, policy)
    if not blocked and not owner and policy.owner_approves_merges:
        owner = "the owner approves every merge"
    return {"state": "blocked" if blocked else "needs owner" if owner else "ready", "blocked": blocked,
            "owner": owner, "method": method}


def evidence(question: dict[str, Any], prs: dict[str, dict], policy: Policy) -> dict[str, Any]:
    """What the owner needs in front of them to answer: the pull request as
    the conductor sees it, and the opening of the review the answer rests on."""
    pr = prs.get(question.get("pr", ""))
    if not pr:
        return {}
    review = latest_review(pr)
    out: dict[str, Any] = {"pr": pr["key"], "state": pr["state"], "head": pr["head"], "checks": pr["ci"],
                           "branch": pr["branch"], "convention": policy.convention(pr["repo"]) or "",
                           "after": policy.predecessors(pr["key"]), "rounds": len(pr["reviews"]),
                           "fixes": len(pr["fixes"]), "notes": list(pr["notes"])}
    if review:
        opening = [ln for ln in review.get("text", "").splitlines() if ln.strip()][:6]
        out["review"] = {"round": review["round"], "verdict": review["verdict"], "head": review["head"],
                         "reviewer": review["reviewer"], "trailer": review["trailer"],
                         "requires": review["required_method"] or "", "conditions": review["conditions"],
                         "owner_decisions": review["owner_decisions"], "opening": [ln[:300] for ln in opening]}
    return out


def peek(sd: Path, thread: str) -> dict[str, Any] | None:
    """What a thread is and what it is waiting for.

    `state` is one of: unstarted, waiting (an owner question is open),
    stopped (it died between checkpoints and can be continued), or the way
    the run ended (done, budget, stalled).
    """
    meta = load_meta(sd, thread)
    if meta is None:
        return None
    snap = _snapshot(sd, thread)
    values = dict(snap.values)
    prs = values.get("prs") or {}
    question = next((i.value for t in snap.tasks for i in t.interrupts), None)
    if not snap.next and not values:
        state = "unstarted"
    elif question is not None:
        state = "waiting"
    elif snap.next:
        state = "stopped"
    else:
        state = values.get("status") or "done"
    try:
        policy = policy_of(meta)
    except OSError:
        policy = Policy(unread=["the ledger could not be read"])
    out = {"thread": thread, "kind": meta["kind"], "model": meta["model"],
           "about": meta.get("scenario") or ", ".join(meta.get("repos") or []), "state": state,
           "updated": snap.created_at or "", "steps": values.get("steps", 0), "blocks": values.get("blocks", 0),
           "summary": values.get("summary", ""), "prs": prs, "policy": policy, "values": values,
           "question": None, "answers": (), "evidence": {}}
    if question is not None:
        out.update(question=question, answers=ANSWERS[question["kind"]], evidence=evidence(question, prs, policy))
    return out


def inbox(sd: Path) -> list[dict[str, Any]]:
    """Every run that is waiting for the owner, longest wait first."""
    waiting = [p for p in (peek(sd, t) for t in thread_ids(sd)) if p and p["state"] == "waiting"]
    return sorted(waiting, key=lambda p: p["updated"])


def decision_log(values: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per decision: what the conductor proposed and why, what the
    guards said, what the owner said, and what came of it."""
    results = {m.tool_call_id: str(m.content) for m in values.get("messages") or []
               if getattr(m, "type", "") == "tool"}
    by_step: dict[int, list[dict[str, Any]]] = {}
    for e in values.get("log") or []:
        by_step.setdefault(e.get("step", 0), []).append(e)
    out, step = [], 0
    for m in values.get("messages") or []:
        if getattr(m, "type", "") != "ai":
            continue
        step += 1  # the graph counts every model turn, with or without a tool call
        calls = getattr(m, "tool_calls", None)
        if not calls:
            out.append({"step": step, "tool": "", "args": {}, "why": " ".join(_text(m).split()), "guard": "",
                        "rules": [], "blocked_because": [], "owner": "", "owner_reason": "", "owner_note": "",
                        "result": "The model called no tool and was asked again."})
            continue
        call = calls[0]
        entries = by_step.get(step, [])
        blocked = next((e for e in entries if e["kind"] == "blocked"), None)
        asked = next((e for e in entries if e["kind"] in ("owner-yes", "declined", "escalation")), None)
        result = results.get(call["id"], "")
        entry: dict[str, Any] = {
            "step": step, "tool": call["name"], "args": call["args"],
            "why": " ".join(_text(m).split()),
            "guard": ("blocked" + (" at merge time" if blocked.get("at") == "merge" else "")) if blocked else "allowed",
            "rules": [w.split(":")[0] for w in blocked["why"]] if blocked else [],
            "blocked_because": blocked["why"] if blocked else [],
            "owner": "", "owner_reason": "", "owner_note": "",
            # The result message carries the whole board after a blank line. The first paragraph is the outcome.
            "result": result.split("\n\nPIPELINE BOARD", 1)[0].strip(),
        }
        if asked and not asked.get("repeat"):
            entry["owner"] = {"owner-yes": "approved", "declined": "declined"}.get(asked["kind"], asked.get("decision", ""))
            entry["owner_reason"] = asked.get("reason") or asked.get("question") or ""
            entry["owner_note"] = asked.get("note", "")
        out.append(entry)
    return out


def _text(message: Any) -> str:
    c = getattr(message, "content", "")
    if isinstance(c, str):
        return c
    return " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


def answer_for(kind: str, choice: str, note: str = "") -> dict[str, Any]:
    """The value the graph is resumed with for one of the named answers."""
    if choice not in ANSWERS[kind]:
        raise ValueError(f"a {kind} question is answered with {' or '.join(ANSWERS[kind])}, not {choice}")
    if kind == "escalation":
        return {"decision": choice, "note": note}
    return {"approve": choice == "approve", "note": note}


def advance(sd: Path, thread: str, choice: str | None = None, note: str = "", *, auto: bool = False,
            via: str = "cli", on_update: On | None = None) -> dict[str, Any]:
    """Move a saved run on: answer its open question, or pick it up where it
    stopped. Returns `{"did": ..., "run": Run, "state": final state, ...}`.

    `did` is one of: missing, finished (nothing to do), wrong-answer (the
    choice does not fit the open question, nothing was changed), started,
    continued, answered.
    """
    meta = load_meta(sd, thread)
    if meta is None:
        return {"did": "missing"}
    run = open_run(sd, thread, meta)
    owner = None
    if auto and run.scenario is not None:
        owner = recording(run.world, run.scenario.answer)
    snap = run.graph.get_state(run.config)
    if not snap.next and not snap.values:
        state = drive(run.graph, run.config, first_input(run), owner=owner, on_update=on_update)
        return {"did": "started", "run": run, "state": state, "ignored": choice}
    if not snap.next:
        return {"did": "finished", "run": run, "state": dict(snap.values)}
    question = next((i.value for t in snap.tasks for i in t.interrupts), None)
    if question is None:
        state = drive(run.graph, run.config, CONTINUE, owner=owner, on_update=on_update)
        return {"did": "continued", "run": run, "state": state, "ignored": choice}
    if choice not in ANSWERS[question["kind"]]:
        return {"did": "wrong-answer", "run": run, "question": question, "answers": ANSWERS[question["kind"]]}
    answer = answer_for(question["kind"], choice, note)
    run.world.record_owner({**question, "via": via}, answer)
    state = drive(run.graph, run.config, Command(resume=answer), owner=owner, on_update=on_update)
    return {"did": "answered", "run": run, "state": state, "question": question, "answer": answer}


def first_input(run: Run) -> dict[str, Any]:
    """What a run starts from. A simulated run starts empty. A live run starts
    from the reviews already on file for the pull requests that are open."""
    if run.meta["kind"] == "sim":
        return {}
    pdir = Path(run.meta["pipeline_dir"])
    ledger = pdir / "LEDGER.md"
    rows = parse_ledger(ledger.read_text())[1] if ledger.is_file() else []
    seed = seed_from_records(run.world.snapshot(), run.policy, rows, pdir)
    return {"prs": seed} if seed else {}


def describe(node: str, update: dict[str, Any]) -> str:
    """One line for one thing that happened in a run, or "" for nothing worth a line."""
    if node == "conductor":
        ai = update["messages"][-1]
        why = " ".join(_text(ai).split())
        for c in ai.tool_calls[:1]:
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items() if k in ("pr", "method", "repo"))
            return f"  conductor -> {c['name']}({args})" + (f"\n      {why[:300]}" if why else "")
    elif node == "guard" and update.get("route") == "observe":
        return f"  guard     BLOCKED {update['result'].split('carried out. ', 1)[-1][:240]}"
    elif node in ("fix", "review", "merge", "escalate", "release", "wait", "note"):
        first = " ".join(update.get("result", "").split("\n", 2)[:2])
        return f"  {node:9} {first[:200]}"
    elif node in ("merge_gate", "release_gate") and update.get("route") == "observe":
        return f"  {node:9} {update['result'][:200]}"
    return ""


def gh_login() -> str:
    """The GitHub user `gh` is signed in as, or ""."""
    import subprocess
    try:
        return subprocess.run([os.environ.get("CONDUCTOR_GH") or "gh", "api", "user", "-q", ".login"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def plan(pipeline_dir: Path | None, owner: str, repos: list[str], model: str = "reference",
         only: list[str] | None = None) -> dict[str, Any]:
    """Read the open pull requests of a real pipeline and say what the
    conductor would do next. Nothing is changed: the world it is given can
    only observe, and the graph stops before any node that acts."""
    from .evals import propose
    from .world import GhWorld
    ledger = pipeline_dir / "LEDGER.md" if pipeline_dir else None
    policy, rows = parse_ledger(ledger.read_text()) if ledger and ledger.is_file() else (Policy(), [])
    world = GhWorld(owner, repos)
    snap = world.snapshot()
    if only:
        snap = {k: v for k, v in snap.items() if k in only}
    world.snapshot = lambda: snap  # type: ignore[method-assign]  # one reading of GitHub for the whole plan
    out: dict[str, Any] = {"open": len(snap), "unread": policy.unread, "proposed": None, "owner_pause": "",
                           "owner_pause_reason": "", "blocked": [], "why": "", "standing": {}, "prs": {},
                           "policy": policy}
    if not snap:
        return out
    got = propose(world, policy, make_decider(model), seed_from_records(snap, policy, rows, pipeline_dir))
    out.update(proposed={"tool": got["tool"], "args": got["args"]}, owner_pause=got["gate"],
               owner_pause_reason=got["gate_reason"], blocked=got["blocked"], why=got["reasoning"], prs=got["prs"],
               standing={k: standing(k, got["prs"], policy) for k in sorted(got["prs"])})
    return out


def seed_from_records(snap: dict[str, dict], policy: Policy, rows: list[dict], pipeline_dir: Path | None) -> dict:
    """PR records for a run on a real pipeline, from what is already on file:
    each open PR with its recorded reviews, and each predecessor the ledger
    records as merged or closed. A predecessor that appears nowhere stays
    unknown, and the order guard blocks on it."""
    seed: dict[str, dict] = {}
    recorded: dict[str, list[dict]] = {}
    reviews_dir = pipeline_dir / "reviews" if pipeline_dir else None
    for rv in (load_reviews(reviews_dir) if reviews_dir and reviews_dir.is_dir() else []):
        if rv["key"] in snap:
            recorded.setdefault(rv["key"], []).append(rv)
    for key, reviews in recorded.items():
        seed.update(seed_from_reviews(snap[key], reviews))
    by_key = {r["key"]: r for r in rows}
    for key in snap:
        for pred in policy.predecessors(key):
            row = by_key.get(pred)
            if pred not in snap and row and row["state"] in ("merged", "closed"):
                seed[pred] = new_pr(pred, {"repo": row["repo"], "number": row["number"], "state": row["state"]})
    return seed
