"""Plain data shapes shared by the graph, the guards and the worlds.

Everything that lives in graph state is a plain dict or list so that any
checkpointer can serialize it without custom code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

METHODS = ("squash", "merge", "rebase")
TERMINAL = ("merged", "closed", "held")


@dataclass
class Policy:
    """The owner's standing rules. Guards read this, the model is shown it."""

    merge_conventions: dict[str, str] = field(default_factory=dict)  # repo -> method
    order: list[list[str]] = field(default_factory=list)  # chains of PR keys
    max_rounds: int = 4  # review rounds before the owner must be asked
    owner_approves_merges: bool = False
    block_on_pending_ci: bool = True
    require_checks: bool = False  # a head with no checks at all is not mergeable (a live forge just after a push)
    max_steps: int = 40
    # Why code cannot vouch for the policy it read from a ledger. While any
    # reason is present, no merge runs without the owner.
    unread: list[str] = field(default_factory=list)

    def predecessors(self, key: str) -> list[str]:
        out: list[str] = []
        for chain in self.order:
            names = [k.lower() for k in chain]  # repo names do not differ by case
            if key.lower() in names:
                out.extend(names[: names.index(key.lower())])
        return out

    def convention(self, repo: str) -> str | None:
        return self.merge_conventions.get(repo) or self.merge_conventions.get(repo.lower())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Policy":
        return cls(**d)


def pr_key(repo: str, number: int) -> str:
    """The one name a pull request goes by everywhere. Repo names do not
    differ by case, so the key is lowercase whoever wrote the name."""
    return f"{repo.lower()}#{number}"


def new_pr(key: str, snap: dict[str, Any]) -> dict[str, Any]:
    """The conductor's own record for one pull request."""
    return {
        "key": key,
        "repo": snap["repo"],
        "number": snap["number"],
        "branch": snap.get("branch", ""),
        "state": snap.get("state", "open"),
        "head": snap.get("head", ""),
        "ci": snap.get("ci", "none"),
        "reviews": [],  # see ledger.parse_review for the record shape
        "fixes": [],  # {worker, head_before, head_after, blocked, handback}
        "notes": [],  # non-blocking items left for the owner
        "extra_rounds": 0,  # granted by the owner on escalation
        "declined": [],  # {head, method} of each merge the owner declined
        "merged_method": None,
    }


def valid_reviews(pr: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in pr["reviews"] if not r.get("invalid")]


def latest_review(pr: dict[str, Any]) -> dict[str, Any] | None:
    reviews = valid_reviews(pr)
    return reviews[-1] if reviews else None


def same_sha(a: str, b: str) -> bool:
    """Two SHAs name the same commit. Short forms compare by prefix, and
    anything under seven characters, or missing, matches nothing."""
    a, b = (a or "").lower(), (b or "").lower()
    n = min(len(a), len(b))
    return n >= 7 and a[:n] == b[:n]


def names_exactly(reviewed: str, head: str) -> bool:
    """The review names the head in full, not by a prefix another commit
    could share. A short id is good enough to say a review is stale. It is
    not good enough to merge on without someone looking: a 7-digit prefix
    can be matched on purpose by whoever pushes to the branch."""
    return bool(reviewed) and reviewed.lower() == (head or "").lower()


def reviewed_head(review: dict[str, Any]) -> str:
    """The head a review is known to have judged.

    An approval counts only for the head it names. For anything else that
    names none (a request for changes, a review that could not be read), the
    head the conductor saw when it sent the reviewer is good enough: nothing
    is merged on the strength of it, and it stops a second reviewer being
    sent to the same commits in the hope of a different answer.
    """
    if review.get("head"):
        return review["head"]
    return review.get("seen_head", "") if review.get("verdict") != "APPROVE" else ""


def was_declined(pr: dict[str, Any], method: str) -> bool:
    """The owner already said no to merging the current head by this method."""
    return any(d["method"] == method and same_sha(d["head"], pr["head"]) for d in pr.get("declined") or [])


def cap_for(pr: dict[str, Any], policy: "Policy") -> int:
    return policy.max_rounds + pr.get("extra_rounds", 0)


def fixer_ids(pr: dict[str, Any]) -> set[str]:
    return {f["worker"] for f in pr["fixes"]}


def rounds_used(pr: dict[str, Any]) -> int:
    return len(valid_reviews(pr))
