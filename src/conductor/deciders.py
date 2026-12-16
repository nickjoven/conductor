"""Who chooses the next action.

`LLMDecider` wraps any LangChain chat model. The two scripted deciders read
the conductor's records directly and never call a model:

- `ReferenceDecider` is the pipeline written down as rules. It is the test
  oracle and the baseline an LLM conductor is compared with.
- `NaiveDecider` tries to merge everything first. It exists to show what the
  guards stop.
"""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage

from .guards import _same_sha
from .models import TERMINAL, Policy, latest_review, rounds_used
from .tools import TOOLS


def call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}])


class LLMDecider:
    def __init__(self, model: Any):
        self.model = model.bind_tools(TOOLS, parallel_tool_calls=False)

    def decide(self, messages: list[AnyMessage], prs: dict[str, dict], policy: Policy) -> AIMessage:
        return self.model.invoke(messages)


def reference_action(prs: dict[str, dict], policy: Policy) -> tuple[str, dict[str, Any]]:
    waiting = False
    for key in _ordered(prs, policy):
        p = prs[key]
        if p["state"] in TERMINAL:
            continue
        cap = policy.max_rounds + p.get("extra_rounds", 0)
        if p["fixes"] and p["fixes"][-1].get("blocked"):
            return "escalate_to_owner", {"pr": key, "question": "The fixer is blocked on an owner decision. Hold or continue?"}
        rv = latest_review(p)
        if p["ci"] == "failing":
            if rounds_used(p) >= cap:
                return "escalate_to_owner", {"pr": key, "question": "Checks still fail at the round cap."}
            return "dispatch_fixer", {"pr": key, "instructions": "Checks are failing on the head. Make them pass."}
        if rv is None or not _same_sha(rv["head"], p["head"]):
            return "dispatch_reviewer", {"pr": key, "focus": "the whole PR as it would merge"}
        if rv["verdict"] != "APPROVE":
            if rounds_used(p) >= cap:
                return "escalate_to_owner", {"pr": key, "question": f"No approval after {rounds_used(p)} rounds."}
            return "dispatch_fixer", {"pr": key, "instructions": "Fix every blocking item: "
                                      + "; ".join(rv["blocking"])}
        if p["ci"] == "pending":
            waiting = True
            continue
        if any(prs[k]["state"] != "merged" for k in policy.predecessors(key) if k in prs):
            continue
        if rv["owner_decisions"] and not p["notes"]:
            return "note_for_owner", {"pr": key, "note": "; ".join(rv["owner_decisions"])}
        method = rv.get("required_method") or policy.convention(p["repo"]) or "merge"
        args = {"pr": key, "method": method}
        if rv.get("conditions"):
            args["conditions_addressed"] = f"merging by {method}, as the approval requires: {rv['conditions']}"
        return "merge_pr", args
    if all(p["state"] in TERMINAL for p in prs.values()):
        return "finish", {"summary": "; ".join(f"{k} {p['state']}" for k, p in sorted(prs.items()))}
    return "wait", {"reason": "checks pending" if waiting else "nothing actionable"}


def _ordered(prs: dict[str, dict], policy: Policy) -> list[str]:
    chained = [k for chain in policy.order for k in chain if k in prs]
    return chained + [k for k in sorted(prs) if k not in chained]


class ReferenceDecider:
    def decide(self, messages: list[AnyMessage], prs: dict[str, dict], policy: Policy) -> AIMessage:
        name, args = reference_action(prs, policy)
        return call(name, **args)


class NaiveDecider:
    """Merge first, ask questions when stopped."""

    def __init__(self) -> None:
        self.tried: set[tuple[str, str, int]] = set()

    def decide(self, messages: list[AnyMessage], prs: dict[str, dict], policy: Policy) -> AIMessage:
        for key in sorted(prs, reverse=True):
            p = prs[key]
            mark = (key, p["head"], len(p["reviews"]))
            if p["state"] == "open" and mark not in self.tried:
                self.tried.add(mark)
                return call("merge_pr", pr=key, method=policy.convention(p["repo"]) or "merge",
                            conditions_addressed="the fixer says it is ready")
        name, args = reference_action(prs, policy)
        return call(name, **args)
