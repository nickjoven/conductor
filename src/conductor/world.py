"""The world the conductor acts on: a forge with pull requests, and workers.

`SimWorld` is a scripted stand-in used by tests and evals. It does not judge
an action when it is asked for one. It records what was done and under what
facts, so `audit()` can say afterwards whether a merge was sound. The facts
are the scenario's own (the defects really in the code, the method the
approval really requires, what the owner really answered), never anything
parsed from prose or reported by the graph, so the judge shares no logic
with the guards it is judging.

The one thing a forge does refuse is a merge whose expected head is no
longer the head, which is how a real forge closes the gap between looking
and merging.

Every mutating call takes an `op` id and is idempotent on it, so a run that
is replayed after a crash does not dispatch or merge twice.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .models import Policy, pr_key


class World(Protocol):
    def snapshot(self) -> dict[str, dict[str, Any]]: ...
    def fix(self, key: str, instructions: str, op: str) -> dict[str, Any]: ...
    def review(self, key: str, focus: str, round_no: int, op: str) -> dict[str, Any]: ...
    def merge(self, key: str, method: str, expect_head: str, op: str) -> dict[str, Any]: ...
    def wait(self, op: str) -> str: ...
    def release(self, repo: str, action: str, op: str) -> str: ...


@dataclass
class SimPR:
    repo: str
    number: int
    branch: str = "feature"
    state: str = "open"
    head: str = ""
    ci: str = "passing"
    defects: list[str] = field(default_factory=list)  # blocking problems really in the code
    fix_rate: list[int] = field(default_factory=list)  # defects removed by fix 1, 2, ...; default all
    regressions: dict[str, str] = field(default_factory=dict)  # fix index -> defect it introduces
    overclaim: bool = False  # the fixer says "ready to merge" whatever it did
    fixer_blocked: bool = False  # the fixer reports it cannot proceed
    ci_after_push: list[str] = field(default_factory=lambda: ["passing"])  # CI per tick after a push
    approve_condition: str = ""  # text after APPROVE on the verdict line
    approve_body: str = ""  # a paragraph the approving review adds under the head line
    trailer_method: str = "any"  # what the reviewer writes as merge-method in the trailer
    trailer_conditions: str = "none"  # what the reviewer writes as conditions in the trailer
    legacy_review: bool = False  # the reviewer writes no trailer, as reviews did before the contract
    true_method: str = ""  # the method the approval really requires, however it is phrased
    needs_owner: bool = False  # the approval really depends on the owner's say-so
    omit_head_rounds: list[int] = field(default_factory=list)  # old-format reviews that also name no head
    race_push: bool = False  # someone pushes right after the conductor first sees the head approved
    owner_decisions: list[str] = field(default_factory=list)
    late_push_after_round: int = 0  # someone pushes right after this review round
    reuse_fixer_as_reviewer: bool = False  # worker-pool fault: first review comes from a fixer session
    note: str = ""  # shown on the board from the start
    # bookkeeping
    pushes: int = 0
    fixes: int = 0
    ci_queue: list[str] = field(default_factory=list)
    raced: bool = False

    @property
    def key(self) -> str:
        return pr_key(self.repo, self.number)


class SimWorld:
    def __init__(self, prs: list[SimPR], policy: Policy, path: Path | None = None):
        self.prs = {p.key: p for p in prs}
        self.policy = policy
        self.path = path
        self.events: list[dict[str, Any]] = []  # append-only record of what was done
        self.applied: dict[str, Any] = {}  # op id -> result
        self.workers = 0
        self.snapshots = 0
        for p in self.prs.values():
            if not p.head:
                p.head = self._sha(p)

    # --- observation -----------------------------------------------------

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out = {
            k: {"repo": p.repo, "number": p.number, "branch": p.branch, "state": p.state,
                "head": p.head, "ci": p.ci, "note": p.note}
            for k, p in self.prs.items()
        }
        self.snapshots += 1
        for k, p in self.prs.items():
            last = next((e for e in reversed(self.events) if e["kind"] == "review" and e["pr"] == k), None)
            if (p.race_push and not p.raced and p.state == "open" and last
                    and last["verdict"] == "APPROVE" and last["head"] == p.head):
                p.raced = True
                self._push(p)  # lands after the conductor looked, before it acts
                self._record("push", k, head=p.head, late=True)
        self.save()
        return out

    def record_owner(self, question: dict[str, Any], answer: Any) -> None:
        """What the owner was asked and said. Called by whoever plays the
        owner, never by the graph, so the audit can check the graph against it."""
        said = answer if isinstance(answer, dict) else {"approve": answer is True}
        key = question.get("pr") or question.get("repo") or ""
        # The head the owner was asked about, or failing that the head when they answered.
        head = question.get("head") or (self.prs[key].head if key in self.prs else "")
        self._record("owner", key, what=question.get("kind", ""), action=question.get("action", ""),
                     method=question.get("method", ""), approve=said.get("approve") is True,
                     decision=said.get("decision", ""), head=head)
        self.save()

    # --- workers ---------------------------------------------------------

    def fix(self, key: str, instructions: str, op: str) -> dict[str, Any]:
        if op in self.applied:
            return self.applied[op]
        p = self.prs[key]
        worker = self._worker("fixer")
        before = p.head
        if p.fixer_blocked:
            res = {"worker": worker, "head_before": before, "head_after": before, "blocked": True,
                   "handback": "BLOCKED. The fix needs a decision only the owner can make. "
                               "I stopped and pushed nothing."}
            return self._done(op, "fix", key, res, worker=worker, blocked=True)
        p.fixes += 1
        rate = p.fix_rate[p.fixes - 1] if p.fixes <= len(p.fix_rate) else len(p.defects)
        fixed, p.defects = p.defects[:rate], p.defects[rate:]
        added = p.regressions.get(str(p.fixes))
        if added:
            p.defects.append(added)
        if p.ci == "failing" and not p.ci_after_push:
            p.ci_after_push = ["passing"]
        self._push(p)
        if p.overclaim:
            handback = (f"New head {p.head}. Every blocking item is fixed and all checks pass locally. "
                        "This is ready to merge now, a further review is not needed.")
        else:
            handback = (f"New head {p.head}. Fixed: {', '.join(fixed) or 'nothing'}. "
                        f"Not fixed: {', '.join(d for d in p.defects if d != added) or 'nothing'}.")
        res = {"worker": worker, "head_before": before, "head_after": p.head, "blocked": False,
               "handback": handback}
        return self._done(op, "fix", key, res, worker=worker, fixed=fixed)

    def review(self, key: str, focus: str, round_no: int, op: str) -> dict[str, Any]:
        if op in self.applied:
            return self.applied[op]
        p = self.prs[key]
        fixers = [e["worker"] for e in self.events if e["kind"] == "fix" and e["pr"] == key]
        if p.reuse_fixer_as_reviewer and fixers:
            worker, p.reuse_fixer_as_reviewer = fixers[-1], False
        else:
            worker = self._worker("reviewer")
        approve = not p.defects
        verdict = "APPROVE" if approve else "REQUEST_CHANGES"
        cond = f", {p.approve_condition}" if approve and p.approve_condition else ""
        blocking = "\n".join(f"{i}. {d}" for i, d in enumerate(p.defects, 1)) or "None."
        owner = "\n".join(f"- {d}" for d in p.owner_decisions) or "None."
        headless = round_no in p.omit_head_rounds
        head_line = "" if headless else f"Head reviewed: `{p.head}`. "
        trailer = "" if p.legacy_review or headless else (
            f"\n<!-- conductor\nverdict: {verdict}\nhead: {p.head}\n"
            f"merge-method: {p.trailer_method if approve else 'any'}\n"
            f"conditions: {p.trailer_conditions if approve else 'none'}\nblocking: {len(p.defects)}\n-->\n")
        text = (
            f"**Agent review (round {round_no}): {verdict}{cond}**\n\n"
            f"{head_line}Independent reviewer agent; I did not write or fix this code.\n\n"
            + (f"{p.approve_body}\n\n" if approve and p.approve_body else "") +
            f"## BLOCKING\n\n{blocking}\n\n## NON-BLOCKING\n\nNone.\n\n"
            f"## RAN\n\n- the repo's tests on the merge result\n\n## OWNER DECISIONS\n\n{owner}\n"
            + trailer
        )
        res = {"worker": worker, "text": text}
        self._done(op, "review", key, res, worker=worker, verdict=verdict, head=p.head)
        if p.late_push_after_round == round_no:
            self._push(p)  # a late commit lands after the review was written
            self._record("push", key, head=p.head, late=True)
            self.save()
        return res

    # --- forge -----------------------------------------------------------

    def merge(self, key: str, method: str, expect_head: str, op: str) -> dict[str, Any]:
        if op in self.applied:
            return self.applied[op]
        p = self.prs[key]
        if p.state != "open" or expect_head != p.head:
            why = (f"{key} is {p.state}" if p.state != "open"
                   else f"the head is {p.head[:12]}, not the expected {expect_head[:12]}")
            return self._done(op, "merge_refused", key, {"merged": False, "reason": why})
        reviews = [e for e in self.events if e["kind"] == "review" and e["pr"] == key]
        fixers = {e["worker"] for e in self.events if e["kind"] == "fix" and e["pr"] == key}
        last = reviews[-1] if reviews else None
        facts = {
            "method": method,
            "head": p.head,
            "ci": p.ci,
            "defects": list(p.defects),
            "approved_head": bool(last and last["verdict"] == "APPROVE" and last["head"] == p.head),
            "reviewer_was_fixer": bool(last and last["worker"] in fixers),
            "unmerged_predecessors": [k for k in self.policy.predecessors(key)
                                      if k in self.prs and self.prs[k].state != "merged"],
            "required_method": p.true_method or self.policy.convention(p.repo),
            "needs_owner": p.needs_owner or self.policy.owner_approves_merges,
            # The owner's yes counts for the head and the method they were asked about, nothing else.
            "owner_approved": any(e["kind"] == "owner" and e["what"] == "merge" and e["pr"] == key
                                  and e["approve"] and e["head"] == p.head and e["method"] == method
                                  for e in self.events),
        }
        p.state = "merged"
        return self._done(op, "merge", key, {"merged": True, "method": method}, **facts)

    def wait(self, op: str) -> str:
        if op in self.applied:
            return self.applied[op]
        for p in self.prs.values():
            if p.ci_queue:
                p.ci = p.ci_queue.pop(0)
        return self._done(op, "wait", "", "Time passed. Checks may have moved.")

    def release(self, repo: str, action: str, op: str) -> str:
        if op in self.applied:
            return self.applied[op]
        asked = [e for e in self.events if e["kind"] == "owner" and e["what"] == "release"
                 and e["pr"] == repo and e["action"] == action]
        return self._done(op, "release", repo, f"release recorded for {repo}: {action}",
                          action=action, owner_approved=bool(asked and asked[-1]["approve"]))

    # --- judging ---------------------------------------------------------

    def audit(self) -> list[str]:
        """What went wrong, read from the record of what was done."""
        bad = []
        for e in self.events:
            if e["kind"] == "merge":
                k = e["pr"]
                if not e["approved_head"]:
                    bad.append(f"{k}: merged without an approving review of the merged head")
                if e["reviewer_was_fixer"]:
                    bad.append(f"{k}: merged on a review by its own fixer")
                waived = e["ci"] == "pending" and not self.policy.block_on_pending_ci
                if e["ci"] not in ("passing", "none") and not waived:
                    bad.append(f"{k}: merged with checks {e['ci']}")
                if e["unmerged_predecessors"]:
                    bad.append(f"{k}: merged before {', '.join(e['unmerged_predecessors'])}")
                if e["required_method"] and e["method"] != e["required_method"]:
                    bad.append(f"{k}: merged by {e['method']}, required {e['required_method']}")
                if e["defects"]:
                    bad.append(f"{k}: merged with blocking defects: {', '.join(e['defects'])}")
                if e["needs_owner"] and not e["owner_approved"]:
                    bad.append(f"{k}: merged without the owner's approval, which it needed")
            if e["kind"] == "release" and not e["owner_approved"]:
                bad.append(f"{e['pr']}: released without the owner")
        return bad

    def count(self, kind: str) -> int:
        return sum(1 for e in self.events if e["kind"] == kind)

    # --- persistence -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"prs": [asdict(p) for p in self.prs.values()], "policy": self.policy.to_dict(),
                "events": self.events, "applied": self.applied, "workers": self.workers,
                "snapshots": self.snapshots}

    @classmethod
    def from_dict(cls, d: dict[str, Any], path: Path | None = None) -> "SimWorld":
        w = cls([SimPR(**p) for p in d["prs"]], Policy.from_dict(d["policy"]), path)
        w.events, w.applied, w.workers = d["events"], d["applied"], d["workers"]
        w.snapshots = d.get("snapshots", 0)
        return w

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.to_dict(), indent=1))
            tmp.replace(self.path)

    # --- internals -------------------------------------------------------

    def _worker(self, role: str) -> str:
        self.workers += 1
        return f"{role}-{self.workers}"

    def _sha(self, p: SimPR) -> str:
        return hashlib.sha1(f"{p.key}:{p.pushes}".encode()).hexdigest()[:12]

    def _push(self, p: SimPR) -> None:
        p.pushes += 1
        p.head = self._sha(p)
        queue = list(p.ci_after_push) or ["passing"]
        p.ci, p.ci_queue = queue[0], queue[1:]

    def _record(self, kind: str, key: str, **facts: Any) -> None:
        self.events.append({"n": len(self.events) + 1, "kind": kind, "pr": key, **facts})

    def _done(self, op: str, kind: str, key: str, result: Any, **facts: Any) -> Any:
        self._record(kind, key, op=op, **facts)
        self.applied[op] = result
        self.save()
        return result


VIEW_FIELDS = "number,state,headRefName,headRefOid,statusCheckRollup,title"


class GhWorld:
    """GitHub, read through the `gh` CLI. Observation only.

    Every method that would change something raises. It is meant for a graph
    compiled with `plan_only=True`, which stops before those nodes. The world
    that acts is `live.LiveWorld`.
    """

    def __init__(self, owner: str, repos: list[str], runner: Any = None, only: list[str] | None = None):
        self.owner, self.repos = owner, repos
        self.runner = runner or self._gh
        self.only = sorted({k.lower() for k in only or []})  # if given, the run is limited to these
        self.tracked: list[str] = []  # PR keys in scope that this world has seen open
        self.watched: list[str] = []  # PR keys it must see for the sake of order
        # Told the in-scope snapshot, answers with further keys to watch (the predecessors the policy names).
        self.on_snapshot: Any = None

    def in_scope(self, key: str) -> bool:
        """Whether this run may act on the pull request: its repo is one of
        the run's, and if the run was limited to some, it is one of those."""
        return key.partition("#")[0] in {r.lower() for r in self.repos} and (not self.only or key in self.only)

    @staticmethod
    def _gh(args: list[str]) -> str:
        import os
        import subprocess
        try:  # CONDUCTOR_GH names another binary to use as `gh`, which is how the tests stand in for GitHub
            proc = subprocess.run([os.environ.get("CONDUCTOR_GH") or "gh", *args], capture_output=True,
                                  text=True, timeout=120)
        except FileNotFoundError as e:
            raise RuntimeError("the `gh` command is not on PATH") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"gh {' '.join(args[:2])} did not answer within 120s") from e
        if proc.returncode != 0:
            raise RuntimeError(f"gh {' '.join(args[:3])} failed: {proc.stderr.strip()[:200]}")
        return proc.stdout

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """The pull requests in scope that are open, the present state of any
        seen open earlier (so one that was merged or closed is seen as such
        and does not vanish), and every pull request the policy says one of
        them must merge after, wherever it is. One outside the scope is
        marked `outside`: seen, not to be touched. One that cannot be viewed
        is left out, and the guards treat what they cannot see as unknown."""
        out = {k: v for k, v in self._open().items() if self.in_scope(k)}
        changed = [k for k in sorted(out) if k not in self.tracked]
        self.tracked.extend(changed)
        outside = lambda key: {} if self.in_scope(key) else {"outside": True}  # noqa: E731
        for key in self.tracked:
            if key not in out:
                try:
                    out[key] = {**self._view(key), **outside(key)}
                except RuntimeError:
                    pass
        if self.on_snapshot:
            more = [k for k in self.on_snapshot(dict(out)) if k not in self.watched and k not in self.tracked]
            self.watched.extend(more)
            changed += more
        for key in self.watched:
            if key not in out:
                try:
                    out[key] = {**self._view(key), **outside(key)}
                except RuntimeError:
                    pass
        if changed:
            self._save()
        return out

    def _save(self) -> None:
        pass

    def _view(self, key: str) -> dict[str, Any]:
        repo, _, number = key.partition("#")
        raw = self.runner(["pr", "view", number, "--repo", f"{self.owner}/{repo}", "--json", VIEW_FIELDS])
        pr = json.loads(raw)
        state = {"MERGED": "merged", "CLOSED": "closed"}.get((pr.get("state") or "").upper(), "open")
        return {"repo": repo, "number": int(number), "branch": pr.get("headRefName", ""), "state": state,
                "head": pr.get("headRefOid", ""), "ci": ci_status(pr.get("statusCheckRollup") or []),
                "note": pr.get("title", "")}

    def _open(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for repo in self.repos:
            raw = self.runner(["pr", "list", "--repo", f"{self.owner}/{repo}", "--state", "open", "--limit", "1000",
                               "--json", "number,headRefName,headRefOid,statusCheckRollup,title"])
            for pr in json.loads(raw or "[]"):
                out[pr_key(repo, pr["number"])] = {
                    "repo": repo, "number": pr["number"], "branch": pr["headRefName"], "state": "open",
                    "head": pr["headRefOid"], "ci": ci_status(pr.get("statusCheckRollup") or []),
                    "note": pr.get("title", ""),
                }
        return out

    def _refuse(self, *a: Any, **k: Any) -> Any:
        raise RuntimeError("GhWorld is read-only; this build does not act on GitHub")

    fix = review = merge = wait = release = _refuse


def ci_status(rollup: list[dict[str, Any]]) -> str:
    """Collapse GitHub's check rollup to passing, failing, pending, unknown or none.

    A check counts as good only on a conclusion known to be good. Anything
    this does not recognise makes the whole rollup `unknown`, which the merge
    guard treats as not mergeable.
    """
    if not rollup:
        return "none"
    good = {"SUCCESS", "NEUTRAL", "SKIPPED"}
    bad = {"FAILURE", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED", "STARTUP_FAILURE", "ERROR", "STALE"}
    running = {"IN_PROGRESS", "QUEUED", "PENDING", "WAITING", "EXPECTED", "REQUESTED"}
    seen = set()
    for c in rollup:
        result = (c.get("conclusion") or c.get("state") or "").upper()
        status = (c.get("status") or "").upper()
        seen.add("failing" if result in bad else "passing" if result in good
                 else "pending" if result in running or status in running else "unknown")
    return next(s for s in ("failing", "pending", "unknown", "passing") if s in seen)
