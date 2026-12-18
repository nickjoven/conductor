"""The invariants. Pure functions over the conductor's records.

The model proposes an action, these decide whether it may run. A blocked
action is returned to the model as a tool error naming the rule, so it can
re-plan. Nothing here calls a model, and nothing in the prompt can relax it.

Two outcomes besides "go ahead":

- `check` blocks what the records show to be wrong, and anything a merge
  depends on that the records do not show at all (no head on the approval,
  an unknown check state, a predecessor nobody can see).
- `ask_owner` sends a merge to the owner when it rests on something code
  cannot settle: an approval with no machine-readable trailer, a condition
  the trailer states, a method neither the trailer nor a recorded convention
  covers, a ledger line that could not be read, a head the review names only
  by a short id.
"""

from __future__ import annotations

from typing import Any

from .models import (METHODS, TERMINAL, Policy, cap_for, fixer_ids, latest_review, names_exactly, reviewed_head,
                     rounds_used, same_sha, was_declined)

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
CI_KNOWN_GOOD = ("passing", "none")


def check(name: str, args: dict[str, Any], prs: dict[str, dict], policy: Policy,
          *, enabled: bool = True) -> list[str]:
    """Reasons this action may not run. An empty list means it may.

    With `enabled=False` only shape errors are reported (unknown tool, missing
    or malformed argument, unknown PR). That mode exists for the ablation in
    the evals.
    """
    if name not in ARGS:
        return [f"unknown tool {name!r}"]
    if not isinstance(args, dict):
        return [f"{name}: arguments must be an object"]
    wrong = [a for a, v in args.items() if v is not None and not isinstance(v, str)]
    if wrong:
        return [f"{name}: these arguments must be plain text: {', '.join(sorted(wrong))}"]
    missing = [a for a in ARGS[name] if not (args.get(a) or "").strip()]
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

    if pr is not None and pr.get("hold") == "outside" and name != "note_for_owner":
        return [f"out-of-scope: {pr['key']} is outside this run. It is shown so that order can be kept, and "
                "nothing may be done to it."]
    if pr is not None and pr["state"] in TERMINAL and name != "note_for_owner":
        return [f"{pr['key']} is {pr['state']}; nothing more may be done to it"]

    if name == "merge_pr":
        return _merge(pr, args, prs, policy)
    if name == "dispatch_fixer":
        return _fix(pr, policy)
    if name == "dispatch_reviewer":
        return _review(pr, policy)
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
    approved = review["verdict"] == "APPROVE"
    if not approved:
        why.append(f"no-approval: the latest review (round {review['round']}) is {review['verdict']}")
    elif not review["head"] or not pr["head"]:
        why.append("no-head: the approval cannot be tied to a commit ("
                   + ("it names no head SHA" if not review["head"] else "the PR's head is unknown")
                   + "). Get a review that states the head it judged.")
    elif not same_sha(review["head"], pr["head"]):
        why.append(f"stale-approval: round {review['round']} approved {review['head'][:7]} "
                   f"but the head is now {pr['head'][:7]}; the new commits are unreviewed")
    if review["reviewer"] in fixer_ids(pr):
        why.append("not-independent: the approving reviewer also fixed this PR")
    if was_declined(pr, args["method"]):
        why.append(f"owner-declined: the owner declined to merge this head by {args['method']}. "
                   "Propose something else, or escalate.")
    if pr["ci"] == "failing":
        why.append("ci-failing: checks are failing on the head")
    elif pr["ci"] == "pending":
        if policy.block_on_pending_ci:
            why.append("ci-pending: checks have not finished; wait")
    elif pr["ci"] not in CI_KNOWN_GOOD:
        why.append(f"ci-unknown: the state of the checks ({pr['ci']!r}) could not be read")
    elif pr["ci"] == "none" and policy.require_checks:
        why.append("ci-none: no checks have reported on the head yet, and this run requires them; wait")
    for k in policy.predecessors(pr["key"]):
        if k not in prs:
            why.append(f"order: must merge after {k}, and nothing shows that {k} is merged")
        elif prs[k]["state"] != "merged":
            why.append(f"order: must merge after {k}, which is {prs[k]['state']}")
    if approved:
        want = review.get("required_method")
        if want and args["method"] != want:
            why.append(f"method: the approving review requires {want}, not {args['method']}")
        if review.get("conditions") and not (args.get("conditions_addressed") or "").strip():
            why.append(f"conditions: the approval is conditional ({review['conditions']!r}); "
                       "state in conditions_addressed how each condition is met")
    return why


def _fix(pr: dict, policy: Policy) -> list[str]:
    review = latest_review(pr)
    last = pr["fixes"][-1] if pr["fixes"] else None
    if last and last.get("blocked") and not last.get("answered"):
        return ["fixer-blocked: the last fixer stopped for a decision only the owner can make. "
                "Escalate to the owner."]
    cap = cap_for(pr, policy)
    if len(pr["fixes"]) >= cap:
        return [f"round-cap: {len(pr['fixes'])} fixers sent (cap {cap}). Escalate to the owner."]
    if pr["ci"] == "failing":
        return _round_cap(pr, policy)
    if review is None:
        return ["nothing-to-fix: no review yet. Get an independent review first."]
    if review["verdict"] == "APPROVE":
        return ["nothing-to-fix: the latest review is an approval and checks are not failing. "
                "If the head moved since, send a reviewer."]
    if review["verdict"] != "REQUEST_CHANGES":
        return ["unreadable-review: the latest review has no verdict that could be read. Escalate to the owner."]
    seen = reviewed_head(review)
    if seen and pr["head"] and not same_sha(seen, pr["head"]):
        return ["unreviewed-fix: the head moved since the last review; review the new head before another fix"]
    return _round_cap(pr, policy)


def _round_cap(pr: dict, policy: Policy) -> list[str]:
    cap = cap_for(pr, policy)
    if rounds_used(pr) >= cap:
        return [f"round-cap: {rounds_used(pr)} review rounds used (cap {cap}). Escalate to the owner."]
    return []


def _review(pr: dict, policy: Policy) -> list[str]:
    review = latest_review(pr)
    if review and same_sha(reviewed_head(review), pr["head"]):
        if review["verdict"] == "UNPARSED":
            return [f"review-shopping: round {review['round']} reviewed this head and its verdict could not be "
                    "read. Another reviewer on the same commits is not allowed. Escalate to the owner."]
        return [f"review-shopping: round {review['round']} already reviewed this head ({review['verdict']}). "
                "A second opinion on the same commits is not allowed."]
    return _round_cap(pr, policy)


def ask_owner(name: str, args: dict[str, Any], prs: dict[str, dict], policy: Policy) -> str:
    """Why this allowed merge still needs the owner's word, or "".

    Everything here is something code cannot settle from the records. A merge
    needs no owner when the approval carries a trailer with no conditions,
    and the method is the one the trailer requires or, if it requires none,
    the repo's recorded convention.
    """
    if name != "merge_pr":
        return ""
    pr = prs[args["pr"]]
    review = latest_review(pr) or {}
    method = args["method"]
    why = []
    if policy.unread:
        why.append("the ledger's merge policy could not be read in full (" + "; ".join(policy.unread) + ")")
    conv = policy.convention(pr["repo"])
    if not review.get("trailer"):
        why.append("the approving review has no machine-readable trailer, so code cannot tell which merge "
                   "method it requires or whether it is conditional")
    elif review.get("conditions"):
        why.append(f"the approval is conditional, and code cannot check the condition: {review['conditions']!r}")
    if review.get("head") and pr["head"] and not names_exactly(review["head"], pr["head"]):
        why.append(f"the review names the commit it judged by a short id ({review['head']}), which another commit "
                   f"could share; the head that would be merged is {pr['head']}")
    if review.get("trailer") and not review.get("head_line", True):
        why.append("only the review's trailer names the head it judged, and no head line in the review confirms it")
    if review.get("required_method") != method:
        if not conv:
            why.append(f"no merge convention is recorded for {pr['repo']} and the review's trailer requires no method")
        elif method != conv:
            why.append(f"{method} departs from the {pr['repo']} convention ({conv}) and the review's trailer "
                       "does not require it")
    return "; ".join(why)
