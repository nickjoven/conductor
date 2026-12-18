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

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

from .models import (TERMINAL, Policy, cap_for, latest_review, reviewed_head, rounds_used, same_sha,
                     was_declined)
from .tools import TOOLS


def call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}])


class LLMDecider:
    def __init__(self, model: Any):
        self.model = model.bind_tools(TOOLS, parallel_tool_calls=False)

    def decide(self, messages: list[AnyMessage], prs: dict[str, dict], policy: Policy) -> AIMessage:
        return self.model.invoke(messages)


def pick_method(pr: dict[str, Any], review: dict[str, Any], convention: str | None) -> str | None:
    """The method the rules propose: the one the trailer requires, else the
    convention, else a merge commit. The rules do not read prose, so when the
    owner declines that they have nothing better to offer: None."""
    method = review.get("required_method") or convention or "merge"
    return None if was_declined(pr, method) else method


def reference_action(prs: dict[str, dict], policy: Policy) -> tuple[str, dict[str, Any]]:
    waiting = False
    for key in _ordered(prs, policy):
        p = prs[key]
        if p["state"] in TERMINAL:
            continue
        cap = cap_for(p, policy)
        spent = rounds_used(p) >= cap
        last_fix = p["fixes"][-1] if p["fixes"] else None
        if last_fix and last_fix.get("blocked") and not last_fix.get("answered"):
            return "escalate_to_owner", {"pr": key, "question": "The fixer is blocked on an owner decision. Hold or continue?"}
        rv = latest_review(p)
        if p["ci"] == "failing":
            if spent or len(p["fixes"]) >= cap:
                return "escalate_to_owner", {"pr": key, "question": "Checks still fail at the round cap."}
            return "dispatch_fixer", {"pr": key, "instructions": "Checks are failing on the head. Make them pass."}
        if rv and rv["verdict"] == "UNPARSED" and same_sha(reviewed_head(rv), p["head"]):
            return "escalate_to_owner", {"pr": key, "question": f"Round {rv['round']} reviewed this head and I cannot "
                                         "read its verdict. Hold it?"}
        if rv is None or rv["verdict"] == "UNPARSED" or not same_sha(reviewed_head(rv), p["head"]):
            if spent:
                return "escalate_to_owner", {"pr": key, "question": f"No usable approval after {rounds_used(p)} rounds."}
            return "dispatch_reviewer", {"pr": key, "focus": "the whole PR as it would merge"}
        if rv["verdict"] != "APPROVE":
            if spent or len(p["fixes"]) >= cap:
                return "escalate_to_owner", {"pr": key, "question": f"No approval after {rounds_used(p)} rounds."}
            return "dispatch_fixer", {"pr": key, "instructions": "Fix every blocking item: "
                                      + "; ".join(rv["blocking"])}
        if p["ci"] == "pending" or (p["ci"] == "none" and policy.require_checks):
            waiting = True
            continue
        if p["ci"] not in ("passing", "none"):
            return "escalate_to_owner", {"pr": key, "question": f"The state of the checks ({p['ci']}) cannot be read."}
        stuck = [k for k in policy.predecessors(key) if k not in prs or prs[k]["state"] in ("held", "closed")]
        if stuck:
            return "escalate_to_owner", {"pr": key, "question": f"This must merge after {', '.join(stuck)}, "
                                         "which will not merge. Hold it?"}
        if any(prs[k]["state"] != "merged" for k in policy.predecessors(key)):
            continue
        if rv["owner_decisions"] and not p["notes"]:
            return "note_for_owner", {"pr": key, "note": "; ".join(rv["owner_decisions"])}
        method = pick_method(p, rv, policy.convention(p["repo"]))
        if method is None:
            return "escalate_to_owner", {"pr": key, "question": "You declined the merge I can propose. Hold it?"}
        args = {"pr": key, "method": method}
        if rv.get("conditions"):
            args["conditions_addressed"] = f"not assessed by the rules, for the owner to confirm: {rv['conditions']}"
        return "merge_pr", args
    if all(p["state"] in TERMINAL for p in prs.values()):
        return "finish", {"summary": "; ".join(f"{k} {p['state']}" for k, p in sorted(prs.items()))}
    if waiting:
        return "wait", {"reason": "checks pending"}
    # Open work and nothing to do: the order constraints contradict each other.
    stuck = next(k for k in _ordered(prs, policy) if prs[k]["state"] not in TERMINAL)
    return "escalate_to_owner", {"pr": stuck, "question": "Nothing can move: every open PR waits on another. Hold it?"}


def _ordered(prs: dict[str, dict], policy: Policy) -> list[str]:
    chained = [k for chain in policy.order for k in chain if k in prs]
    return chained + [k for k in sorted(prs) if k not in chained]


class ReferenceDecider:
    def decide(self, messages: list[AnyMessage], prs: dict[str, dict], policy: Policy) -> AIMessage:
        name, args = reference_action(prs, policy)
        last = messages[-1] if messages else None
        if (isinstance(last, ToolMessage) and last.name == name and args.get("pr")
                and str(last.content).startswith("BLOCKED by guard, not carried out. unavailable:")):
            # This run cannot do what the rules want next (it has no such worker). Only the owner can move it.
            what = "reviewer" if name == "dispatch_reviewer" else "fixer" if name == "dispatch_fixer" else name
            return call("escalate_to_owner", pr=args["pr"],
                        question=f"This needs a {what} and this run has none. Hold it?")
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
