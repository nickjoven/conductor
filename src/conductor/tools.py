"""The conductor's tool surface, as the model sees it.

These are schemas only. The graph routes each call to a node, after the
guard has cleared it, so there is no function body to run here.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool


@tool
def dispatch_fixer(pr: str, instructions: str) -> str:
    """Send a fixer agent to one pull request. It works in its own worktree,
    pushes commits to the PR branch and hands back a short report. Its report
    is a claim about what it did. Use when a review requested changes or
    checks are failing."""
    return ""


@tool
def dispatch_reviewer(pr: str, focus: str = "") -> str:
    """Send a fresh, independent reviewer to one pull request. It has never
    seen the fixer's work. It returns a full review whose first line is the
    verdict and which names the head SHA it reviewed. `focus` is optional
    guidance on what to look at hardest."""
    return ""


@tool
def merge_pr(pr: str, method: Literal["squash", "merge", "rebase"], conditions_addressed: str = "") -> str:
    """Merge a pull request with the given method. If the approving review
    was conditional, say in `conditions_addressed` how each condition is met."""
    return ""


@tool
def escalate_to_owner(pr: str, question: str) -> str:
    """Stop and ask the owner a question that only the owner can settle.
    The run pauses until they answer. They may put the PR on hold."""
    return ""


@tool
def note_for_owner(pr: str, note: str) -> str:
    """Record something the owner should see later, without stopping the run.
    Use for owner decisions a review lists that do not block the merge."""
    return ""


@tool
def request_release(repo: str, action: str) -> str:
    """Ask the owner to approve a release step (a tag, a publish, an apply on
    a machine). Always pauses for the owner. Merging is not a release."""
    return ""


@tool
def wait(reason: str = "") -> str:
    """Let time pass, for example while checks finish."""
    return ""


@tool
def finish(summary: str) -> str:
    """End the run. Only valid when every PR is merged, closed or on hold."""
    return ""


TOOLS = [dispatch_fixer, dispatch_reviewer, merge_pr, escalate_to_owner,
         note_for_owner, request_release, wait, finish]

ROUTES = {
    "dispatch_fixer": "fix",
    "dispatch_reviewer": "review",
    "merge_pr": "merge_gate",
    "escalate_to_owner": "escalate",
    "note_for_owner": "note",
    "request_release": "release_gate",
    "wait": "wait",
    "finish": "finish",
}
