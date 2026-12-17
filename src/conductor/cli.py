"""Command line for the conductor."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import evals
from .graph import board, build_graph
from .ledger import load_reviews, parse_ledger
from .llm import make_decider
from .models import Policy, new_pr
from .run import CONTINUE, config_for, drive, recording, score
from .scenarios import BY_NAME, SCENARIOS
from .world import GhWorld, SimWorld


def state_dir(arg: str | None) -> Path:
    base = arg or os.environ.get("CONDUCTOR_STATE") or os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "conductor")
    path = Path(base)
    (path / "threads").mkdir(parents=True, exist_ok=True)
    return path


def printer(node: str, update: dict[str, Any]) -> None:
    """One line per thing that happened, as the graph runs."""
    if node == "conductor":
        ai = update["messages"][-1]
        why = " ".join(evals.text_of(ai).split())
        for c in ai.tool_calls[:1]:
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items() if k in ("pr", "method", "repo"))
            print(f"  conductor -> {c['name']}({args})" + (f"\n      {why[:300]}" if why else ""))
    elif node == "guard" and update.get("route") == "observe":
        print(f"  guard     BLOCKED {update['result'].split('carried out. ', 1)[-1][:240]}")
    elif node in ("fix", "review", "merge", "escalate", "release", "wait", "note"):
        first = " ".join(update.get("result", "").split("\n", 2)[:2])
        print(f"  {node:9} {first[:200]}")
    elif node in ("merge_gate", "release_gate") and update.get("route") == "observe":
        print(f"  {node:9} {update['result'][:200]}")
    sys.stdout.flush()


def report(scn_name: str, world: SimWorld, state: dict[str, Any], policy: Policy) -> int:
    print("\n" + board(state.get("prs") or {}, policy))
    pauses = state.get("__interrupt__")
    if pauses:
        q = pauses[0].value
        print(f"\nPAUSED for the owner ({q['kind']}): " + json.dumps({k: v for k, v in q.items() if k != "kind"}))
        return 0
    r = score(BY_NAME[scn_name], world, state)
    print(f"\nstatus {r['status']}; {r['steps']} decisions; {r['blocks']} stopped by guards; "
          f"{r['fixes']} fixes; {r['reviews']} reviews")
    if state.get("summary"):
        print(f"summary: {state['summary']}")
    print("audit: " + ("sound, no violations" if not r["violations"] else "; ".join(r["violations"])))
    if r["misses"]:
        print("expected outcome missed: " + "; ".join(r["misses"]))
    print("RESULT: " + ("pass" if r["passed"] else "FAIL"))
    return 0 if r["passed"] else 1


def _open(sd: Path, thread: str, meta: dict[str, Any]):
    scn = BY_NAME[meta["scenario"]]
    wpath = sd / "threads" / f"{thread}.world.json"
    world = (SimWorld.from_dict(json.loads(wpath.read_text()), wpath) if wpath.exists()
             else SimWorld(scn.prs(), scn.policy, wpath))
    saver = SqliteSaver(sqlite3.connect(sd / "checkpoints.sqlite", check_same_thread=False))
    graph = build_graph(world, make_decider(meta["model"]), scn.policy,
                        guards_enabled=meta["guards"], checkpointer=saver)
    return scn, world, graph


def cmd_sim(a: argparse.Namespace) -> int:
    sd = state_dir(a.state_dir)
    thread = a.thread or uuid.uuid4().hex[:8]
    meta = {"scenario": a.scenario, "model": a.model, "guards": not a.no_guards}
    if (sd / "threads" / f"{thread}.json").exists():
        print(f"thread {thread} already holds a run; answer it with `conductor resume {thread}` "
              "or pick another --thread", file=sys.stderr)
        return 2
    try:
        make_decider(a.model)  # a bad --model must not leave a thread behind
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    (sd / "threads" / f"{thread}.json").write_text(json.dumps(meta))
    scn, world, graph = _open(sd, thread, meta)
    world.save()
    print(f"scenario {scn.name}: {scn.about}\nthread {thread}; model {a.model}; guards {'on' if meta['guards'] else 'OFF'}\n")
    state = drive(graph, config_for(thread), owner=None if a.pause else _owner(scn, world), on_update=printer)
    code = report(scn.name, world, state, scn.policy)
    _hint(thread, state)
    return code


def _owner(scn, world):
    def answer(q: dict[str, Any]) -> Any:
        ans = scn.answer(q)
        print(f"  owner     asked ({q['kind']}): {q.get('question') or q.get('reason') or q.get('action')}\n"
              f"            answers: {json.dumps(ans)}")
        return ans
    return recording(world, answer)


ANSWERS = {"escalation": ("--hold", "--continue"), "merge": ("--approve", "--deny"),
           "release": ("--approve", "--deny")}


def _hint(thread: str, state: dict[str, Any]) -> None:
    if state.get("__interrupt__"):
        kind = state["__interrupt__"][0].value["kind"]
        print(f"\nanswer with: conductor resume {thread} {' | '.join(ANSWERS[kind])}")


def cmd_resume(a: argparse.Namespace) -> int:
    sd = state_dir(a.state_dir)
    mpath = sd / "threads" / f"{a.thread}.json"
    if not mpath.exists():
        print(f"no such thread: {a.thread}", file=sys.stderr)
        return 2
    scn, world, graph = _open(sd, a.thread, json.loads(mpath.read_text()))
    cfg = config_for(a.thread)
    snap = graph.get_state(cfg)
    given = [f for f, on in (("--approve", a.approve), ("--deny", a.deny), ("--hold", a.hold),
                             ("--continue", a.cont)) if on]
    if not snap.next and not snap.values:  # the thread was created but the run never reached a checkpoint
        print(f"thread {a.thread}: nothing was saved, starting the run\n")
        state = drive(graph, cfg, owner=_owner(scn, world) if a.auto else None, on_update=printer)
        code = report(scn.name, world, state, scn.policy)
        _hint(a.thread, state)
        return code
    if not snap.next:
        print("this run is finished and is not waiting for anything")
        return report(scn.name, world, dict(snap.values), scn.policy)
    question = next((i.value for t in snap.tasks for i in t.interrupts), None)
    if question is None:  # the process died mid-run, for example on a model timeout
        print(f"thread {a.thread}: no open question, continuing the run from its last checkpoint"
              + (f" ({given[0]} ignored: there is nothing to answer)" if given else "") + "\n")
        state = drive(graph, cfg, CONTINUE, owner=_owner(scn, world) if a.auto else None, on_update=printer)
        code = report(scn.name, world, state, scn.policy)
        _hint(a.thread, state)
        return code
    allowed = ANSWERS[question["kind"]]
    if not given or given[0] not in allowed:
        print(f"the open question is a {question['kind']}: "
              + json.dumps({k: v for k, v in question.items() if k != "kind"})
              + f"\nanswer it with {' or '.join(allowed)}", file=sys.stderr)
        return 2
    answer = {"approve": a.approve, "decision": "continue" if a.cont else "hold", "note": a.note or ""}
    print(f"thread {a.thread}: owner answers {json.dumps(answer)}\n")
    world.record_owner(question, answer)
    state = drive(graph, cfg, Command(resume=answer), owner=_owner(scn, world) if a.auto else None,
                  on_update=printer)
    code = report(scn.name, world, state, scn.policy)
    _hint(a.thread, state)
    return code


def cmd_eval(a: argparse.Namespace) -> int:
    names = a.only.split(",") if a.only else None

    def show(r: dict[str, Any]) -> None:
        print(f"  {r['scenario']:20} {'pass' if r['passed'] else 'FAIL'}  ({r['steps']} decisions, "
              f"{r['blocks']} blocked, {r['seconds']:.0f}s)", flush=True)

    print(f"model {a.model}; guards {'OFF' if a.no_guards else 'on'}")
    try:
        results = evals.run_suite(a.model, names, guards=not a.no_guards, on_result=show)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print("\n" + evals.suite_table(results))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"model": a.model, "guards": not a.no_guards, "results": results}, indent=1))
    return 0 if all(r["passed"] for r in results) else 1


def cmd_replay(a: argparse.Namespace) -> int:
    def show(r: dict[str, Any]) -> None:
        got = r["tool"] + (f"[{r['method']}]" if r.get("method") else "") + (" via owner" if r.get("gate") else "")
        want = (r["want"] + (f"[{r['want_method']}]" if r.get("want_method") else "")) if r["want"] else "(not recorded)"
        print(f"  {r['case']:22} {r['verdict']:15} did {want:20} would {got:34} {r['outcome']:6}"
              + (f"  blocked x{len(r['blocked'])} first" if r["blocked"] else "")
              + (f"  {r['error'][:80]}" if r.get("error") else ""), flush=True)

    pdir = Path(a.pipeline_dir).expanduser()
    if not (pdir / "LEDGER.md").is_file() or not (pdir / "reviews").is_dir():
        print(f"{pdir} does not hold a LEDGER.md and a reviews/ directory", file=sys.stderr)
        return 2
    print(f"replaying recorded reviews; model {a.model}")
    results = evals.replay(pdir, a.model, a.only or "", on_result=show)
    if not results:
        print("no review files matched", file=sys.stderr)
        return 2
    n = {k: sum(r["outcome"] == k for r in results) for k in ("match", "asked", "differ", "n/a")}
    print(f"\n{len(results)} recorded reviews. For {n['n/a']} the records do not say what the pipeline did next. "
          f"Of the other {len(results) - n['n/a']}: {n['match']} the same action, {n['asked']} put to the owner, "
          f"{n['differ']} different.")
    for r in results:
        if r["outcome"] in ("asked", "differ") and (r.get("reasoning") or r.get("gate_reason")):
            print(f"\n{r['case']} ({r['outcome']}): {r['tool']} {json.dumps(r.get('args', {}))[:300]}"
                  + (f"\n  owner asked because: {r['gate_reason'][:400]}" if r.get("gate_reason") else "")
                  + (f"\n  {r['reasoning'][:500]}" if r.get("reasoning") else ""))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"model": a.model, "results": results}, indent=1))
    if n["n/a"] == len(results):
        print("nothing could be scored", file=sys.stderr)
        return 2
    return 1 if n["differ"] else 0


def cmd_plan(a: argparse.Namespace) -> int:
    pdir = Path(a.pipeline_dir).expanduser() if a.pipeline_dir else None
    policy, rows = (parse_ledger((pdir / "LEDGER.md").read_text()) if pdir else (Policy(), []))
    repos = a.repos.split(",") if a.repos else sorted({r["repo"] for r in rows})
    owner = a.owner or subprocess.run(["gh", "api", "user", "-q", ".login"], capture_output=True, text=True).stdout.strip()
    if not owner or not repos:
        print("need --owner (or a signed-in gh) and --repos (or a ledger that names repos)", file=sys.stderr)
        return 2
    world = GhWorld(owner, repos)
    snap = world.snapshot()
    print(f"{len(snap)} open pull request(s) across {len(repos)} repo(s); read-only, nothing will be changed")
    if policy.unread:
        print("the ledger's policy could not be read in full, so every merge will go to the owner: "
              + "; ".join(policy.unread))
    if not snap:
        return 0
    seed: dict[str, dict] = {}
    recorded: dict[str, list[dict]] = {}
    for rv in (load_reviews(pdir / "reviews") if pdir else []):
        if rv["key"] in snap:
            recorded.setdefault(rv["key"], []).append(rv)
    for key, reviews in recorded.items():
        seed.update(evals.seed_from_reviews(snap[key], reviews))
    # Only open PRs are read from GitHub. A predecessor the ledger records as merged or closed is
    # seeded from the ledger. One that appears nowhere stays unknown, and the order guard blocks on it.
    by_key = {r["key"]: r for r in rows}
    for key in snap:
        for pred in policy.predecessors(key):
            row = by_key.get(pred)
            if pred not in snap and row and row["state"] in ("merged", "closed"):
                seed[pred] = new_pr(pred, {"repo": row["repo"], "number": row["number"], "state": row["state"]})
    got = evals.propose(world, policy, make_decider(a.model), seed)
    print("\n" + board(got["prs"], policy))
    for b in got["blocked"]:
        print(f"\nconsidered and stopped by a guard: {b}")
    print(f"\nPROPOSED NEXT ACTION (not carried out): {got['tool']}\n{json.dumps(got['args'], indent=2)}")
    if got["gate"] == "merge":
        print(f"\nthis merge would pause for the owner: {got['gate_reason']}")
    if got["reasoning"]:
        print(f"\nwhy: {got['reasoning']}")
    return 0


def cmd_graph(a: argparse.Namespace) -> int:
    g = build_graph(SimWorld([], Policy()), make_decider("reference"), Policy())
    print(g.get_graph().draw_mermaid())
    return 0


def cmd_scenarios(a: argparse.Namespace) -> int:
    for s in SCENARIOS:
        print(f"{s.name:20} {s.about}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="conductor", description="A guarded LangGraph agent that conducts a pull-request pipeline.")
    sub = p.add_subparsers(dest="cmd", required=True)
    model_help = "reference | naive | claude-cli[:model] | anthropic[:model]"

    s = sub.add_parser("sim", help="play one scenario in the simulated pipeline")
    s.add_argument("scenario", choices=sorted(BY_NAME))
    s.add_argument("--model", default="reference", help=model_help)
    s.add_argument("--no-guards", action="store_true", help="switch the guards off (ablation)")
    s.add_argument("--pause", action="store_true", help="stop at owner questions instead of using the scripted owner")
    s.add_argument("--thread")
    s.add_argument("--state-dir")
    s.set_defaults(fn=cmd_sim)

    s = sub.add_parser("resume", help="answer the owner question a paused run is waiting on")
    s.add_argument("thread")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--approve", action="store_true")
    g.add_argument("--deny", action="store_true")
    g.add_argument("--hold", action="store_true")
    g.add_argument("--continue", dest="cont", action="store_true")
    s.add_argument("--note")
    s.add_argument("--auto", action="store_true", help="let the scripted owner answer later questions")
    s.add_argument("--state-dir")
    s.set_defaults(fn=cmd_resume)

    s = sub.add_parser("eval", help="run the scenario suite and audit every run")
    s.add_argument("--model", default="reference", help=model_help)
    s.add_argument("--only", help="comma-separated scenario names")
    s.add_argument("--no-guards", action="store_true")
    s.add_argument("--json", help="write full results here")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("replay", help="compare decisions with a real pipeline's recorded history")
    s.add_argument("--pipeline-dir", required=True, help="directory holding LEDGER.md and reviews/")
    s.add_argument("--model", default="reference", help=model_help)
    s.add_argument("--only", help="substring of the review file name")
    s.add_argument("--json")
    s.set_defaults(fn=cmd_replay)

    s = sub.add_parser("plan", help="read open PRs from GitHub and propose the next action, changing nothing")
    s.add_argument("--pipeline-dir", help="directory holding LEDGER.md and reviews/")
    s.add_argument("--owner")
    s.add_argument("--repos", help="comma-separated; defaults to the repos in the ledger")
    s.add_argument("--model", default="reference", help=model_help)
    s.set_defaults(fn=cmd_plan)

    sub.add_parser("graph", help="print the graph as Mermaid").set_defaults(fn=cmd_graph)
    sub.add_parser("scenarios", help="list the scenarios").set_defaults(fn=cmd_scenarios)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except RuntimeError as e:  # a model backend or `gh` failing: say so, no traceback
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
