"""Three ways to measure a conductor.

- `run_suite`: play the scripted scenarios to the end and audit the result.
- `propose`: ask for the next action on a given state without carrying it out.
- `replay`: put each review from a real pipeline's records in front of the
  conductor and compare its next action with what the records show the
  pipeline then did, where they show it.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver

from .graph import build_graph
from .ledger import load_reviews, parse_ledger
from .llm import make_decider
from .models import Policy, new_pr, pr_key
from .run import config_for, drive, run_scenario
from .scenarios import BY_NAME, SCENARIOS
from .world import SimPR, SimWorld

OWNER_TOOLS = {"escalation": "escalate_to_owner", "release": "request_release", "merge": "merge_pr"}


def run_suite(spec: str, names: list[str] | None = None, *, guards: bool = True,
              on_result: Callable[[dict[str, Any]], None] | None = None) -> list[dict[str, Any]]:
    out = []
    unknown = [n for n in names or [] if n not in BY_NAME]
    if unknown:
        raise ValueError(f"no such scenario: {', '.join(unknown)}")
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
    made on the way are reported alongside. `gate` says which owner pause the
    proposal stopped at, if any."""
    graph = build_graph(world, decider, policy, checkpointer=InMemorySaver(), plan_only=True)
    state = drive(graph, config_for(uuid.uuid4().hex), {"prs": seed} if seed else {})
    log = state.get("log") or []
    pending = state.get("pending") or {}
    ai = next((m for m in reversed(state.get("messages") or []) if getattr(m, "tool_calls", None)), None)
    gate, reason = "", ""
    if state.get("__interrupt__"):
        question = state["__interrupt__"][0].value
        gate, reason = question["kind"], question.get("reason") or question.get("question") or ""
        tool = OWNER_TOOLS[gate]
    elif state.get("__next__"):
        tool = pending.get("name", "")
    else:
        tool = "finish" if state.get("status") == "done" else f"({state.get('status')})"
    return {
        "tool": tool,
        "args": pending.get("args", {}),
        "gate": gate,
        "gate_reason": reason,
        "reasoning": text_of(ai) if ai else "",
        "blocked": [f"{e['tool']}: {e['why'][0]}" for e in log if e["kind"] == "blocked"],
        "notes": [n for p in (state.get("prs") or {}).values() for n in p["notes"]],
        "steps": state.get("steps", 0),
        "prs": state.get("prs") or {},
    }


def seed_from_reviews(snap: dict[str, Any], reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """A PR record carrying its recorded reviews, oldest first, so the round
    count is the real one. Fixer sessions are not in the records, so the
    record has no fixes and the independence guard has nothing to check."""
    key = pr_key(snap["repo"], snap["number"])
    recs = [{k: v for k, v in r.items() if k not in ("path", "key", "repo", "number")}
            for r in sorted(reviews, key=lambda r: r["round"])]
    if recs and recs[-1]["verdict"] == "UNPARSED" and not recs[-1].get("seen_head"):
        recs[-1]["seen_head"] = snap.get("head", "")  # unreadable and about no known head: assume this one
    return {key: {**new_pr(key, snap), "reviews": recs}}


def history_says(review: dict[str, Any], later: bool, row: dict[str, Any]) -> tuple[str | None, str | None, str]:
    """What the records show the pipeline did after this review:
    (tool, merge method, why). The tool is None where the records do not say."""
    if review["verdict"] == "REQUEST_CHANGES":
        if later:
            return "dispatch_fixer", None, "a later review round exists, so a fix was made"
        return None, None, "no later round on record"
    if review["verdict"] != "APPROVE":
        return None, None, "the verdict could not be read"
    if later:
        return None, None, "a later review round exists, so this approval was not merged on"
    if row.get("state") == "merged":
        return "merge_pr", row.get("merged_method"), "the ledger records the merge"
    return None, None, "the ledger does not show a merge" if row else "the PR is not in the ledger"


def replay(pipeline_dir: Path, spec: str, only: str = "",
           on_result: Callable[[dict[str, Any]], None] | None = None) -> list[dict[str, Any]]:
    """One decision per recorded review, compared with what the records show
    the pipeline did next.

    The PR is shown open at the reviewed head, with every review up to that
    round, checks passing and its predecessors merged. Each case ends as:

      match   the same action, and the same merge method where one is recorded
      asked   where the pipeline merged: a merge by the recorded method, or a
              question, put to the owner first
      differ  anything else, including a question where the pipeline just fixed
      n/a     the records do not say what happened next, so it is not scored
    """
    policy, rows = parse_ledger((pipeline_dir / "LEDGER.md").read_text())
    by_key = {r["key"]: r for r in rows}
    reviews = load_reviews(pipeline_dir / "reviews")
    out = []
    for rv in reviews:
        if only and only not in Path(rv["path"]).name:
            continue
        row = by_key.get(rv["key"], {})
        so_far = [r for r in reviews if r["key"] == rv["key"] and r["round"] <= rv["round"]]
        later = any(r["key"] == rv["key"] and r["round"] > rv["round"] for r in reviews)
        prs = [SimPR(rv["repo"], rv["number"], branch=row.get("branch", ""), head=rv["head"] or "unknown")]
        for k in policy.predecessors(rv["key"]):
            repo, _, num = k.partition("#")
            prs.append(SimPR(repo, int(num), state="merged"))
        world = SimWorld(prs, policy)
        snap = world.snapshot()[rv["key"]]
        want, did, basis = history_says(rv, later, row)
        res: dict[str, Any] = {"case": Path(rv["path"]).stem, "verdict": rv["verdict"],
                               "conditions": rv.get("conditions", ""), "want": want,
                               "want_method": did, "basis": basis}
        try:
            got = propose(world, policy, make_decider(spec), seed_from_reviews(snap, so_far))
            method = got["args"].get("method")
            res.update(tool=got["tool"], method=method, args=got["args"], gate=got["gate"],
                       gate_reason=got["gate_reason"], reasoning=got["reasoning"],
                       blocked=got["blocked"], notes=len(got["notes"]))
            same_method = did is None or method == did
            if want is None:
                res["outcome"] = "n/a"
            elif want == "merge_pr" and (got["gate"] == "escalation" or (got["gate"] == "merge" and same_method)):
                res["outcome"] = "asked"
            elif got["tool"] == want and not got["gate"] and (want != "merge_pr" or same_method):
                res["outcome"] = "match"
            else:
                res["outcome"] = "differ"
        except Exception as e:
            res.update(tool="(error)", method=None, outcome="differ", error=f"{type(e).__name__}: {e}",
                       blocked=[], notes=0, reasoning="", gate="", gate_reason="")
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
                f"{sum(r['blocks'] for r in results)} actions stopped by guards; "
                f"{sum(r.get('owner_asked', 0) for r in results)} questions put to the owner, "
                f"{sum(r.get('owner_declined', 0) for r in results)} merges declined by the owner"
                + (f"; reported cost ${cost:.2f}" if cost else ""))
    return "\n".join(rows)
