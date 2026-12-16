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
    max_steps: int = 40

    def predecessors(self, key: str) -> list[str]:
        out: list[str] = []
        for chain in self.order:
            if key in chain:
                out.extend(chain[: chain.index(key)])
        return out

    def convention(self, repo: str) -> str | None:
        return self.merge_conventions.get(repo)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Policy":
        return cls(**d)


def pr_key(repo: str, number: int) -> str:
    return f"{repo}#{number}"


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
        "merged_method": None,
    }


def valid_reviews(pr: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in pr["reviews"] if not r.get("invalid")]


def latest_review(pr: dict[str, Any]) -> dict[str, Any] | None:
    reviews = valid_reviews(pr)
    return reviews[-1] if reviews else None


def fixer_ids(pr: dict[str, Any]) -> set[str]:
    return {f["worker"] for f in pr["fixes"]}


def rounds_used(pr: dict[str, Any]) -> int:
    return len(valid_reviews(pr))
