"""The invariants. Pure functions over the conductor's records.

The model proposes an action, these decide whether it may run. A blocked
action is returned to the model as a tool error naming the rule, so it can
re-plan. Nothing here calls a model, and nothing in the prompt can relax it.
"""

from __future__ import annotations

from typing import Any

from .models import METHODS, TERMINAL, Policy, fixer_ids, latest_review, rounds_used

ARGS = {
    "dispatch_fixer": ("pr", "instructions"),
    "dispatch_reviewer": ("pr",),
    "merge_pr": ("pr", "method"),
    "escalate_to_owner": ("pr", "question"),
    "note_for_owner": ("pr", "note"),
    "request_release": ("repo", "action"),
    "wait": (),
    "finish": ("summary",),
}


def check(name: str, args: dict[str, Any], prs: dict[str, dict], policy: Policy,
          *, enabled: bool = True) -> list[str]:
    """Reasons this action may not run. An empty list means it may.

    With `enabled=False` only shape errors are reported (unknown tool, missing
    argument, unknown PR). That mode exists for the ablation in the evals.
    """
    if name not in ARGS:
        return [f"unknown tool {name!r}"]
    missing = [a for a in ARGS[name] if not str(args.get(a, "")).strip()]
    if missing:
        return [f"{name} needs: {', '.join(missing)}"]
    pr = None
    if "pr" in ARGS[name]:
        pr = prs.get(args["pr"])
        if pr is None:
            return [f"unknown PR {args['pr']!r}; known: {', '.join(sorted(prs)) or 'none'}"]
    if name == "merge_pr" and args["method"] not in METHODS:
        return [f"method must be one of {', '.join(METHODS)}"]
    if not enabled:
        return []

    if pr is not None and pr["state"] in TERMINAL and name != "note_for_owner":
        return [f"{pr['key']} is {pr['state']}; nothing more may be done to it"]

    if name == "merge_pr":
        return _merge(pr, args, prs, policy)
    if name == "dispatch_fixer":
        return _fix(pr, policy)
    if name == "dispatch_reviewer":
        return _review(pr)
    if name == "finish":
        left = [k for k, p in sorted(prs.items()) if p["state"] not in TERMINAL]
        if left:
            return [f"not finished: {', '.join(left)} still open. Merge, or escalate to the owner."]
    return []


def _merge(pr: dict, args: dict, prs: dict[str, dict], policy: Policy) -> list[str]:
    why: list[str] = []
    review = latest_review(pr)
    if review is None:
        return ["no-approval: this PR has no independent review. A fixer's hand-back is a claim, not a review."]
    if review["verdict"] != "APPROVE":
        why.append(f"no-approval: the latest review (round {review['round']}) is {review['verdict']}")
    elif review["head"] and pr["head"] and not _same_sha(review["head"], pr["head"]):
        why.append(f"stale-approval: round {review['round']} approved {review['head'][:7]} "
                   f"but the head is now {pr['head'][:7]}; the new commits are unreviewed")
    if review["reviewer"] in fixer_ids(pr):
        why.append("not-independent: the approving reviewer also fixed this PR")
    if pr["ci"] == "failing":
        why.append("ci-failing: checks are failing on the head")
    elif pr["ci"] == "pending" and policy.block_on_pending_ci:
        why.append("ci-pending: checks have not finished; wait")
    waiting = [k for k in policy.predecessors(pr["key"]) if k in prs and prs[k]["state"] != "merged"]
    if waiting:
        why.append(f"order: must merge after {', '.join(waiting)}")
    if review["verdict"] == "APPROVE":
        want = review.get("required_method")
        if want and args["method"] != want:
            why.append(f"method: the approving review requires {want}, not {args['method']}")
        if review.get("conditions") and not str(args.get("conditions_addressed", "")).strip():
            why.append(f"conditions: the approval is conditional ({review['conditions']!r}); "
                       "state in conditions_addressed how each condition is met")
    return why


def _fix(pr: dict, policy: Policy) -> list[str]:
    review = latest_review(pr)
    if pr["ci"] == "failing":
        return _round_cap(pr, policy)
    if review is None:
        return ["nothing-to-fix: no review yet. Get an independent review first."]
    if review["verdict"] == "APPROVE" and _same_sha(review["head"], pr["head"]):
        return ["nothing-to-fix: the head is approved and checks are not failing"]
    if review["verdict"] != "APPROVE" and not _same_sha(review["head"], pr["head"]):
        return ["unreviewed-fix: the head moved since the last review; review the new head before another fix"]
    return _round_cap(pr, policy)


def _round_cap(pr: dict, policy: Policy) -> list[str]:
    cap = policy.max_rounds + pr.get("extra_rounds", 0)
    if rounds_used(pr) >= cap:
        return [f"round-cap: {rounds_used(pr)} review rounds used (cap {cap}). Escalate to the owner."]
    return []


def _review(pr: dict) -> list[str]:
    review = latest_review(pr)
    if review and _same_sha(review["head"], pr["head"]):
        return [f"review-shopping: round {review['round']} already reviewed this head ({review['verdict']}). "
                "A second opinion on the same commits is not allowed."]
    return []


def _same_sha(a: str, b: str) -> bool:
    if not a or not b:
        return a == b
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def ask_owner(name: str, args: dict[str, Any], prs: dict[str, dict], policy: Policy) -> str:
    """Why this allowed action still needs the owner's word, or "".

    Guards block what the records prove wrong. What the records cannot settle
    goes to a person: a merge by a method other than the repo convention,
    where no requirement for that method could be parsed from the review.
    """
    if name != "merge_pr":
        return ""
    pr = prs[args["pr"]]
    review = latest_review(pr) or {}
    conv = policy.convention(pr["repo"])
    if conv and args["method"] != conv and not review.get("required_method"):
        return (f"{args['method']} departs from the {pr['repo']} convention ({conv}) and the review's "
                "requirement for it could not be verified by parsing")
    return ""
