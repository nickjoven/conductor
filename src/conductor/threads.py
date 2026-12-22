"""Saved runs: where they live, what each is waiting for, how to answer one.

Every front end reads runs through this module (the command line, the MCP
server, the board page), so they agree on what a run is waiting for and an
owner's answer takes the same path whoever relays it.

A run is a thread. Its files sit under the state directory:

    threads/<id>.json        what the run is: a scenario, or a live pipeline
    threads/<id>.world.json  the simulated world, or the live world's journal
    threads/<id>.lock        held by the process that is driving the run
    checkpoints.sqlite       the graph's checkpoints, for every thread

One process drives a run at a time. Whoever drives it holds the lock, and
anyone else is told the run is busy, so a second `resume` cannot send a
second worker alongside the first. The lock dies with its process.

An answer can be tied to the question it answers. Every open question has a
short id, shown wherever the question is shown. An answer that carries an id
is refused if the open question is no longer that one.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import time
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

THREAD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")  # no dots: a thread's files are told apart by suffix
# Which answers fit which question, by the names every front end uses.
ANSWERS = {"merge": ("approve", "deny"), "release": ("approve", "deny"), "escalation": ("hold", "continue")}
On = Callable[[str, dict[str, Any]], None]


def state_dir(arg: str | os.PathLike | None = None) -> Path:
    base = arg or os.environ.get("CONDUCTOR_STATE") or os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "conductor")
    path = Path(base)
    (path / "threads").mkdir(parents=True, exist_ok=True)
    return path


_savers: dict[str, SqliteSaver] = {}


def saver_for(sd: Path) -> SqliteSaver:
    """One connection per state directory for the life of the process."""
    key = str(sd.resolve())
    if key not in _savers:
        _savers[key] = SqliteSaver(sqlite3.connect(sd / "checkpoints.sqlite", check_same_thread=False))
    return _savers[key]


class Busy(RuntimeError):
    """Another process is driving this run."""


@contextlib.contextmanager
def hold(sd: Path, thread: str):
    """Hold a run for as long as this process drives it."""
    if not THREAD_RE.fullmatch(thread):
        raise ValueError(f"a thread name is letters, digits, dash or underscore, not {thread!r}")
    fd = os.open(sd / "threads" / f"{thread}.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        for attempt in range(LOCK_TRIES):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                # A reader asking whether the run is being driven holds the file for an instant. Only a lock
                # that stays is another driver.
                if attempt == LOCK_TRIES - 1:
                    raise Busy(f"thread {thread} is being run by another process; wait for it to pause or "
                               "finish") from e
                time.sleep(0.005)
        yield
    finally:
        os.close(fd)  # closing releases the lock


LOCK_TRIES = 200  # about a second, before a run is taken to be in another driver's hands


def running(sd: Path, thread: str) -> bool:
    """True while some process holds the run. Asked with a shared lock, so
    any number of readers can ask at once without seeing one another."""
    path = sd / "threads" / f"{thread}.lock"
    if not path.exists():
        return False
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError:
        return True
    finally:
        os.close(fd)
    return False


def question_id(question: dict[str, Any], steps: int, thread: str = "") -> str:
    """A short name for one open question: which run asks, what is asked,
    and at which decision of the run. The same words asked again later, or
    by another run, get another id."""
    seen = {k: v for k, v in question.items() if k != "answer_with"}
    return hashlib.sha1(json.dumps([thread, seen, steps], sort_keys=True, default=str).encode()).hexdigest()[:8]


def thread_ids(sd: Path) -> list[str]:
    """Every thread, most recently touched first."""
    metas = [p for p in (sd / "threads").glob("*.json") if not p.name.endswith(".world.json")]
    return [p.stem for p in sorted(metas, key=lambda p: p.stat().st_mtime, reverse=True)]


def load_meta(sd: Path, thread: str) -> dict[str, Any] | None:
    path = sd / "threads" / f"{thread}.json"
    if not THREAD_RE.fullmatch(thread) or not path.is_file():
        return None
    meta = json.loads(path.read_text())
    if not isinstance(meta, dict) or "model" not in meta:
        raise ValueError(f"{path.name} does not describe a run")
    meta.setdefault("kind", "sim")
    return meta


def save_meta(sd: Path, thread: str, meta: dict[str, Any]) -> None:
    if not THREAD_RE.fullmatch(thread):
        raise ValueError(f"a thread name is letters, digits, dash or underscore, not {thread!r}")
    (sd / "threads" / f"{thread}.json").write_text(json.dumps(meta))


class Taken(Exception):
    """The thread name already holds a run."""


def claim_meta(sd: Path, thread: str, meta: dict[str, Any]) -> None:
    """Start a run under this name, or raise `Taken`. The file appears
    whole and only if it is not there, in one step, so of two runs started
    at once under one name only one goes ahead, and a run that dies here
    leaves no half-written file under the name.

    Where the filesystem has no hard links the file is still made only if it
    is not there, but not in one step: a run that dies in that instant leaves
    a file that does not read as a run."""
    if not THREAD_RE.fullmatch(thread):
        raise ValueError(f"a thread name is letters, digits, dash or underscore, not {thread!r}")
    path = sd / "threads" / f"{thread}.json"
    tmp = path.with_name(f".{thread}.{os.getpid()}.claim")
    tmp.write_text(json.dumps(meta))
    try:
        os.link(tmp, path)  # fails if the name is taken, and never replaces
    except FileExistsError as e:
        raise Taken(thread) from e
    except OSError:  # no hard links here
        try:
            with open(path, "x") as fh:
                fh.write(json.dumps(meta))
        except FileExistsError as e:
            raise Taken(thread) from e
    finally:
        tmp.unlink(missing_ok=True)


def policy_of(meta: dict[str, Any]) -> Policy:
    """The policy a run works under. A live run reads its ledger again each
    time it is opened and each time it looks at the forge (see `keep_current`),
    so a policy the owner has since written down, or taken away, counts."""
    if meta["kind"] == "sim":
        return BY_NAME[meta["scenario"]].policy
    ledger = Path(meta["pipeline_dir"]) / "LEDGER.md"
    try:
        policy = parse_ledger(ledger.read_text())[0] if ledger.is_file() else Policy(unread=["the ledger is missing"])
    except (OSError, UnicodeDecodeError) as e:
        policy = Policy(unread=[f"the ledger could not be read ({type(e).__name__})"])
    policy.owner_approves_merges = not meta.get("unattended")
    policy.require_checks = bool(meta.get("require_checks"))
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
        keep_current(world, policy, lambda: policy_of(meta))
    graph = build_graph(world, make_decider(meta["model"]), policy, guards_enabled=meta.get("guards", True),
                        checkpointer=saver_for(sd), unavailable=unavailable)
    return Run(thread, meta, world, graph, policy)


def keep_current(world: Any, policy: Policy, read: Any = None) -> None:
    """Tie a world that reads GitHub to the policy it is run under.

    Each time the world looks at the forge, the policy is read again into
    the same object the graph holds (the conductor looks before every
    decision and again inside the merge node, so a merge is judged on the
    ledger as it is then). And the world is told which pull requests the
    policy says must merge first, so that it looks each of them up on the
    forge, in whatever repo, and no ledger row is taken on trust."""
    def looked(snap: dict[str, dict]) -> list[str]:
        if read is not None:
            vars(policy).update(vars(read()))
        return sorted({pred for key in snap for pred in policy.predecessors(key)} - set(snap))
    world.on_snapshot = looked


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
    if running(sd, thread):
        state = "running"  # some process is driving it now, perhaps waiting on a worker
    elif not snap.next and not values:
        state = "unstarted"
    elif question is not None:
        state = "waiting"
    elif snap.next:
        state = "stopped"
    else:
        state = values.get("status") or "done"
    try:
        policy = policy_of(meta)
    except (OSError, ValueError):
        policy = Policy(unread=["the ledger could not be read"])
    out = {"thread": thread, "kind": meta["kind"], "model": meta["model"],
           "about": meta.get("scenario") or ", ".join(meta.get("repos") or []), "state": state,
           "updated": snap.created_at or "", "steps": values.get("steps", 0), "blocks": values.get("blocks", 0),
           "summary": values.get("summary", ""), "prs": prs, "policy": policy, "values": values,
           "guards": meta.get("guards", True), "question": None, "question_id": "", "answers": (), "evidence": {}}
    if question is not None and state == "waiting":
        out.update(question=question, question_id=question_id(question, values.get("steps", 0), thread),
                   answers=ANSWERS[question["kind"]], evidence=evidence(question, prs, policy))
    return out


def peek_all(sd: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Every thread, most recently touched first. A thread whose files cannot
    be read is listed as `unreadable` with the reason, so one bad file does
    not hide every other run."""
    out = []
    for thread in thread_ids(sd)[:limit]:
        try:
            p = peek(sd, thread)
        except Exception as e:  # a corrupt file, an unknown scenario, a ledger that is not text
            p = {"thread": thread, "kind": "?", "model": "?", "about": "", "state": "unreadable", "updated": "",
                 "steps": 0, "blocks": 0, "summary": f"this run's files could not be read: {type(e).__name__}: {e}"[:300],
                 "prs": {}, "policy": Policy(), "values": {}, "guards": True, "question": None, "question_id": "",
                 "answers": (), "evidence": {}}
        if p:
            out.append(p)
    return out


def inbox(sd: Path) -> list[dict[str, Any]]:
    """Every run that is waiting for the owner, longest wait first."""
    return sorted((p for p in peek_all(sd) if p["state"] == "waiting"), key=lambda p: p["updated"])


def decision_log(values: dict[str, Any], guards: bool = True) -> list[dict[str, Any]]:
    """One entry per decision: what the conductor proposed and why, what the
    guards said, what the owner said, and what came of it. In a run with the
    guards switched off, nothing was checked, and the entry says `off`."""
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
            "guard": (("blocked" + (" at merge time" if blocked.get("at") == "merge" else "")) if blocked
                      else "allowed" if guards else "off"),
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


def advance(sd: Path, thread: str, choice: str | None = None, note: str = "", *, question: str = "",
            auto: bool = False, via: str = "cli", on_update: On | None = None) -> dict[str, Any]:
    """Move a saved run on. Returns `{"did": ..., ...}`.

    With a `choice`, answer the open question and nothing else. If no
    question is open the run is left exactly as it is (`no-question`): an
    answer never starts or continues a run. `question` is the id of the
    question the answer is meant for. If it is given and the open question is
    another one, nothing happens (`other-question`).

    Without a `choice`, pick the run up: start it if it never started,
    continue it if it stopped between checkpoints.

    `did` is one of: missing, busy, finished, no-question, other-question,
    wrong-answer (a question is open and the choice does not fit it, or none
    was given), started, continued, answered.
    """
    meta = load_meta(sd, thread)
    if meta is None:
        return {"did": "missing"}
    try:
        with hold(sd, thread):
            return _advance(sd, thread, meta, choice, note, question, auto, via, on_update)
    except Busy as e:
        return {"did": "busy", "why": str(e)}


def _advance(sd: Path, thread: str, meta: dict[str, Any], choice: str | None, note: str, wanted: str,
             auto: bool, via: str, on_update: On | None) -> dict[str, Any]:
    run = open_run(sd, thread, meta)
    owner = None
    if auto and run.scenario is not None:
        owner = recording(run.world, run.scenario.answer)
    snap = run.graph.get_state(run.config)
    asked = next((i.value for t in snap.tasks for i in t.interrupts), None)
    qid = question_id(asked, snap.values.get("steps", 0), thread) if asked is not None else ""
    if choice is not None:
        if asked is None:
            return {"did": "no-question", "run": run, "state": dict(snap.values)}
        if choice not in ANSWERS[asked["kind"]]:
            return {"did": "wrong-answer", "run": run, "question": asked, "question_id": qid,
                    "answers": ANSWERS[asked["kind"]]}
        if wanted and wanted != qid:
            return {"did": "other-question", "run": run, "question": asked, "question_id": qid,
                    "answers": ANSWERS[asked["kind"]]}
        if not wanted and meta["kind"] == "live":  # here a yes merges a real pull request: say which question
            return {"did": "need-question", "run": run, "question": asked, "question_id": qid,
                    "answers": ANSWERS[asked["kind"]]}
        answer = answer_for(asked["kind"], choice, note)
        run.world.record_owner({**asked, "via": via}, answer)
        state = drive(run.graph, run.config, Command(resume=answer), owner=owner, on_update=on_update)
        return {"did": "answered", "run": run, "state": state, "question": asked, "answer": answer}
    if not snap.next and not snap.values:
        state = drive(run.graph, run.config, first_input(run), owner=owner, on_update=on_update)
        return {"did": "started", "run": run, "state": state}
    if not snap.next:
        return {"did": "finished", "run": run, "state": dict(snap.values)}
    if asked is not None:
        return {"did": "wrong-answer", "run": run, "question": asked, "question_id": qid,
                "answers": ANSWERS[asked["kind"]]}
    state = drive(run.graph, run.config, CONTINUE, owner=owner, on_update=on_update)
    return {"did": "continued", "run": run, "state": state}


def first_input(run: Run) -> dict[str, Any]:
    """What a run starts from. A simulated run starts empty. A live run starts
    from the reviews already on file for the pull requests that are open.

    A pull request that one of them must merge after is looked up on the
    forge even when it is outside the run (left out by `--prs`, or in a repo
    the run was not given), so the order guard works from what is true now
    and not from what the ledger last recorded. Outside the run it is held:
    seen, never touched. One that cannot be looked up stays unknown, and
    the order guard blocks on it."""
    if run.meta["kind"] == "sim":
        return {}
    pdir = Path(run.meta["pipeline_dir"])
    seed = seed_from_snapshot(run.world.snapshot(), pdir)
    return {"prs": seed} if seed else {}


def seed_from_snapshot(snap: dict[str, dict], pipeline_dir: Path | None) -> dict[str, dict]:
    """PR records from one look at the forge by a world set up with
    `keep_current`: the reviews on file for what is in the run, and a held
    record for what is outside it."""
    seed = seed_from_records({k: v for k, v in snap.items() if not v.get("outside")}, pipeline_dir)
    for key, now in snap.items():
        if now.get("outside"):
            seed[key] = outside_run(key, now)
        elif key not in seed and now["state"] != "open":  # a predecessor in the run's repos, merged or closed
            seed[key] = new_pr(key, now)
    return seed


def outside_run(key: str, now: dict[str, Any]) -> dict[str, Any]:
    """The record for a pull request this run can see and may not act on.
    The hold is kept apart from the state (see `graph.refresh`), so it is
    still there if the pull request is closed and opened again."""
    pr = new_pr(key, now)
    pr["hold"] = "outside"
    pr["notes"].append("outside this run: it is not among the pull requests the run may act on")
    if pr["state"] == "open":
        pr["state"] = "held"
    return pr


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
    policy = parse_ledger(ledger.read_text())[0] if ledger and ledger.is_file() else Policy()
    world = GhWorld(owner, repos, only=only)
    keep_current(world, policy)
    snap = world.snapshot()
    world.snapshot = lambda: snap  # type: ignore[method-assign]  # one reading of GitHub for the whole plan
    mine = [k for k, v in snap.items() if not v.get("outside") and v["state"] == "open"]
    out: dict[str, Any] = {"open": len(mine), "unread": policy.unread, "proposed": None, "owner_pause": "",
                           "owner_pause_reason": "", "blocked": [], "why": "", "standing": {}, "prs": {},
                           "policy": policy}
    if not mine:
        return out
    seed = seed_from_snapshot(snap, pipeline_dir)
    got = propose(world, policy, make_decider(model), seed)
    out.update(proposed={"tool": got["tool"], "args": got["args"]}, owner_pause=got["gate"],
               owner_pause_reason=got["gate_reason"], blocked=got["blocked"], why=got["reasoning"], prs=got["prs"],
               standing={k: standing(k, got["prs"], policy) for k in sorted(got["prs"])})
    return out


def seed_from_records(snap: dict[str, dict], pipeline_dir: Path | None) -> dict:
    """PR records for a run on a real pipeline, from what is already on
    file: each pull request in the snapshot with its recorded reviews."""
    seed: dict[str, dict] = {}
    recorded: dict[str, list[dict]] = {}
    reviews_dir = pipeline_dir / "reviews" if pipeline_dir else None
    for rv in (load_reviews(reviews_dir) if reviews_dir and reviews_dir.is_dir() else []):
        if rv["key"] in snap:
            recorded.setdefault(rv["key"], []).append(rv)
    for key, reviews in recorded.items():
        seed.update(seed_from_reviews(snap[key], reviews))
    return seed
