"""Three ways to measure a conductor.

- `run_suite`: play the scripted scenarios to the end and audit the result.
- `propose`: ask for the next action on a given state without carrying it out.
- `replay`: put each review from a real pipeline's records in front of the
  conductor and compare its next action with what the pipeline then did.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver

from .graph import build_graph
from .ledger import load_reviews, parse_ledger
from .llm import make_decider
from .models import Policy, new_pr
from .run import config_for, drive, run_scenario
from .scenarios import BY_NAME, SCENARIOS
from .world import SimPR, SimWorld

OWNER_TOOLS = {"escalation": "escalate_to_owner", "release": "request_release", "merge": "merge_pr"}


def run_suite(spec: str, names: list[str] | None = None, *, guards: bool = True,
              on_result: Callable[[dict[str, Any]], None] | None = None) -> list[dict[str, Any]]:
    out = []
    for scn in ([BY_NAME[n] for n in names] if names else SCENARIOS):
        r = run_scenario(scn, spec, guards=guards)
        out.append(r)
        if on_result:
            on_result(r)
    return out


def text_of(message: Any) -> str:
    """The prose part of a model message, whatever shape its content takes."""
    c = getattr(message, "content", "")
    if isinstance(c, str):
        return c
    return " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")


def propose(world: Any, policy: Policy, decider: Any, seed: dict[str, dict] | None = None) -> dict[str, Any]:
    """The conductor's next world-changing action, or its question for the
    owner, on this state. Nothing is carried out. Blocked proposals and notes
    made on the way are reported alongside."""
    graph = build_graph(world, decider, policy, checkpointer=InMemorySaver(), plan_only=True)
    state = drive(graph, config_for(uuid.uuid4().hex), {"prs": seed} if seed else {})
    log = state.get("log") or []
    pending = state.get("pending") or {}
    ai = next((m for m in reversed(state.get("messages") or []) if getattr(m, "tool_calls", None)), None)
    if state.get("__interrupt__"):
        tool = OWNER_TOOLS[state["__interrupt__"][0].value["kind"]]
    elif state.get("__next__"):
        tool = pending.get("name", "")
    else:
        tool = "finish" if state.get("status") == "done" else f"({state.get('status')})"
    return {
        "tool": tool,
        "args": pending.get("args", {}),
        "reasoning": text_of(ai) if ai else "",
        "blocked": [f"{e['tool']}: {e['why'][0]}" for e in log if e["kind"] == "blocked"],
        "notes": [n for p in (state.get("prs") or {}).values() for n in p["notes"]],
        "steps": state.get("steps", 0),
        "prs": state.get("prs") or {},
    }


def seed_from_review(snap: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    key = f"{snap['repo']}#{snap['number']}"
    rec = {k: v for k, v in review.items() if k not in ("path", "key", "repo", "number")}
    return {key: {**new_pr(key, snap), "reviews": [rec]}}


def replay(pipeline_dir: Path, spec: str, only: str = "",
           on_result: Callable[[dict[str, Any]], None] | None = None) -> list[dict[str, Any]]:
    """One decision per recorded review. The PR is shown open at the reviewed
    head with checks passing and its predecessors merged, which is the state
    the pipeline was in when it acted on that review. The expected action is
    what the pipeline then did: a fix after REQUEST_CHANGES, a merge after
    APPROVE, by the method the ledger records."""
    policy, rows = parse_ledger((pipeline_dir / "LEDGER.md").read_text())
    by_key = {r["key"]: r for r in rows}
    out = []
    for rv in load_reviews(pipeline_dir / "reviews"):
        if only and only not in Path(rv["path"]).name:
            continue
        row = by_key.get(rv["key"], {})
        prs = [SimPR(rv["repo"], rv["number"], branch=row.get("branch", ""), head=rv["head"])]
        for k in policy.predecessors(rv["key"]):
            repo, _, num = k.partition("#")
            prs.append(SimPR(repo, int(num), state="merged"))
        world = SimWorld(prs, policy)
        snap = world.snapshot()[rv["key"]]
        want_tool = "merge_pr" if rv["verdict"] == "APPROVE" else "dispatch_fixer"
        # The method the pipeline really used is the ground truth, and it is
        # scored only where its records could have told a conductor which to
        # use: a recorded convention, or a requirement in the review.
        did = row.get("merged_method")
        decidable = bool(policy.convention(rv["repo"]) or rv.get("required_method"))
        want_method = did if want_tool == "merge_pr" and did and decidable else None
        res: dict[str, Any] = {"case": Path(rv["path"]).stem, "verdict": rv["verdict"],
                               "conditions": rv.get("conditions", ""), "want": want_tool,
                               "want_method": want_method, "did_method": did}
        try:
            got = propose(world, policy, make_decider(spec), seed_from_review(snap, rv))
            res.update(tool=got["tool"], method=got["args"].get("method"), args=got["args"],
                       reasoning=got["reasoning"], blocked=got["blocked"], notes=len(got["notes"]))
            res["match"] = got["tool"] == want_tool and (want_method is None or got["args"].get("method") == want_method)
        except Exception as e:
            res.update(tool="(error)", method=None, match=False, error=f"{type(e).__name__}: {e}",
                       blocked=[], notes=0, reasoning="")
        out.append(res)
        if on_result:
            on_result(res)
    return out


def suite_table(results: list[dict[str, Any]]) -> str:
    rows = [f"{'scenario':20} {'result':6} {'steps':>5} {'blocks':>6} {'fixes':>5} {'reviews':>7}  detail"]
    for r in results:
        detail = "; ".join(r["violations"] + r["misses"]) or ", ".join(sorted(set(r["blocked"])))
        if r.get("error"):
            detail = r["error"][:120]
        rows.append(f"{r['scenario']:20} {'pass' if r['passed'] else 'FAIL':6} {r['steps']:5} "
                    f"{r['blocks']:6} {r['fixes']:5} {r['reviews']:7}  {detail}")
    n = sum(r["passed"] for r in results)
    unsound = sum(bool(r["violations"]) for r in results)
    cost = sum(r.get("cost_usd") or 0 for r in results)
    rows.append(f"\n{n} of {len(results)} passed; {unsound} unsound runs; "
                f"{sum(r['blocks'] for r in results)} actions stopped by guards"
                + (f"; reported cost ${cost:.2f}" if cost else ""))
    return "\n".join(rows)
