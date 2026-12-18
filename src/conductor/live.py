"""A world that acts: GitHub through the `gh` CLI, workers as commands.

`LiveWorld` is the only code in this project that changes anything outside
its own state directory. What it can do is deliberately narrow:

- merge a pull request, with the head the guards checked pinned through
  `gh pr merge --match-head-commit`, so GitHub refuses if the head moved;
- run a reviewer command and file its review under the pipeline's
  `reviews/` directory;
- run a fixer command and report the head before and after;
- wait.

It does not tag, publish or apply anything. A release the owner approves is
handed back to the owner in words.

Workers are whatever commands the owner configures. Each dispatch is one
process. The command line is the owner's own text, and everything that comes
from a pull request or from the model (the PR key, the instructions, the
focus) reaches it as an environment variable, never as part of the command
line, so nothing a PR says can become shell syntax.

    CONDUCTOR_ROLE          reviewer | fixer
    CONDUCTOR_PR            atlas#12
    CONDUCTOR_REPO          owner/atlas
    CONDUCTOR_NUMBER        12
    CONDUCTOR_BRANCH        the PR's head branch
    CONDUCTOR_HEAD          the full head SHA when the worker was sent
    CONDUCTOR_ROUND         review round (reviewer only)
    CONDUCTOR_FOCUS         what to look at hardest (reviewer only)
    CONDUCTOR_INSTRUCTIONS  what to fix (fixer only)
    CONDUCTOR_PIPELINE_DIR  the directory holding LEDGER.md and reviews/

A reviewer prints its review on standard output, in the format `conductor
lint` checks. A fixer pushes to the PR branch and prints its hand-back. A
fixer that needs an owner decision exits 3, or starts its hand-back with
`BLOCKED`. Any other non-zero exit is a failed dispatch: the run stops with
an error and can be resumed, and nothing is recorded as a review or a fix.

Every mutating call is journalled under its `op` id before it returns, so a
run resumed after a crash does not merge or dispatch twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .models import pr_key
from .world import GhWorld, ci_status

BLOCKED_EXIT = 3
VIEW_FIELDS = "number,state,headRefName,headRefOid,statusCheckRollup,title"


def run_worker(command: str, env: dict[str, str], timeout: float) -> tuple[int, str, str]:
    """Run one worker command through the shell. (exit code, stdout, stderr)."""
    try:
        proc = subprocess.run(command, shell=True, env={**os.environ, **env}, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"the {env.get('CONDUCTOR_ROLE', 'worker')} command did not finish within "
                           f"{timeout:.0f}s") from e
    return proc.returncode, proc.stdout, proc.stderr


class LiveWorld(GhWorld):
    def __init__(self, owner: str, repos: list[str], *, pipeline_dir: Path | None = None,
                 journal: Path | None = None, reviewer_cmd: str = "", fixer_cmd: str = "",
                 wait_seconds: float = 60, worker_timeout: float = 3600, only: list[str] | None = None,
                 runner: Any = None, worker: Callable[[str, dict[str, str], float], tuple[int, str, str]] = run_worker,
                 sleep: Callable[[float], None] = time.sleep):
        super().__init__(owner, repos, runner)
        self.pipeline_dir = Path(pipeline_dir) if pipeline_dir else None
        self.journal = journal
        self.reviewer_cmd, self.fixer_cmd = reviewer_cmd, fixer_cmd
        self.wait_seconds, self.worker_timeout = wait_seconds, worker_timeout
        self.only = sorted({k.lower() for k in only or []})
        self.worker, self.sleep = worker, sleep
        self.applied: dict[str, Any] = {}  # op id -> result
        self.events: list[dict[str, Any]] = []  # what this run did, in order
        self.tracked: list[str] = []  # PR keys this run has seen open
        if journal and journal.exists():
            saved = json.loads(journal.read_text())
            self.applied, self.events, self.tracked = saved["applied"], saved["events"], saved["tracked"]

    @property
    def unavailable(self) -> dict[str, str]:
        """The tools this run cannot carry out, for `build_graph`."""
        out = {}
        if not self.reviewer_cmd:
            out["dispatch_reviewer"] = "This run has no reviewer command, so it cannot send a reviewer."
        if not self.fixer_cmd:
            out["dispatch_fixer"] = "This run has no fixer command, so it cannot send a fixer."
        return out

    # --- observation -----------------------------------------------------

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Open pull requests, plus the present state of any this run saw open
        earlier, so a PR that was merged or closed is seen as such and does
        not simply vanish."""
        out = super().snapshot()
        if self.only:
            out = {k: v for k, v in out.items() if k in self.only}
        for key in self.tracked:
            if key not in out:
                out[key] = self._view(key)
        new = [k for k in out if k not in self.tracked]
        if new:
            self.tracked.extend(sorted(new))
            self._save()
        return out

    def _view(self, key: str) -> dict[str, Any]:
        repo, _, number = key.partition("#")
        raw = self.runner(["pr", "view", number, "--repo", f"{self.owner}/{repo}", "--json", VIEW_FIELDS])
        pr = json.loads(raw)
        state = {"MERGED": "merged", "CLOSED": "closed"}.get((pr.get("state") or "").upper(), "open")
        return {"repo": repo, "number": int(number), "branch": pr.get("headRefName", ""), "state": state,
                "head": pr.get("headRefOid", ""), "ci": ci_status(pr.get("statusCheckRollup") or []),
                "note": pr.get("title", "")}

    def record_owner(self, question: dict[str, Any], answer: Any) -> None:
        said = answer if isinstance(answer, dict) else {"approve": answer is True}
        self._record("owner", question.get("pr") or question.get("repo") or "", what=question.get("kind", ""),
                     method=question.get("method", ""), head=question.get("head", ""),
                     approve=said.get("approve") is True, decision=said.get("decision", ""),
                     note=said.get("note", ""), via=question.get("via", ""))
        self._save()

    # --- the forge -------------------------------------------------------

    def merge(self, key: str, method: str, expect_head: str, op: str) -> dict[str, Any]:
        if op in self.applied:
            return self.applied[op]
        if method not in ("squash", "merge", "rebase"):
            return self._done(op, "merge_refused", key, {"merged": False, "reason": f"unknown method {method!r}"})
        if len(expect_head) != 40:
            # A short id cannot pin the merge. GitHub would be asked to merge whatever is there.
            return self._done(op, "merge_refused", key,
                              {"merged": False, "reason": "the head to merge is not a full commit id"})
        now = self._view(key)
        if now["state"] == "merged":  # this call running again after a crash that followed the merge
            if now["head"] != expect_head:
                return self._done(op, "merge_refused", key, {
                    "merged": False, "reason": f"{key} was merged by someone else at {now['head'][:12]}"})
            return self._done(op, "merge", key, {"merged": True, "method": method}, head=expect_head,
                              method=method, note="already merged when checked")
        repo, _, number = key.partition("#")
        try:
            self.runner(["pr", "merge", number, "--repo", f"{self.owner}/{repo}", f"--{method}",
                         "--match-head-commit", expect_head])
        except RuntimeError as e:
            return self._done(op, "merge_refused", key, {"merged": False, "reason": str(e)[:300]})
        after = self._view(key)
        if after["state"] != "merged":
            return self._done(op, "merge_refused", key, {
                "merged": False,
                "reason": f"GitHub accepted the request but {key} is still {after['state']} "
                          "(a merge queue or a required check may be holding it)"})
        return self._done(op, "merge", key, {"merged": True, "method": method}, head=expect_head, method=method)

    def release(self, repo: str, action: str, op: str) -> str:
        if op in self.applied:
            return self.applied[op]
        return self._done(op, "release_handed_back", repo,
                          f"Not carried out. This conductor does not tag, publish or apply. The owner approved "
                          f"`{action}` for {repo}, and it is theirs to do.", action=action)

    def wait(self, op: str) -> str:
        if op in self.applied:
            return self.applied[op]
        self.sleep(self.wait_seconds)
        return self._done(op, "wait", "", f"Waited {self.wait_seconds:g} seconds. Checks may have moved.")

    # --- workers ---------------------------------------------------------

    def review(self, key: str, focus: str, round_no: int, op: str) -> dict[str, Any]:
        if op in self.applied:
            return self.applied[op]
        if not self.reviewer_cmd:
            raise RuntimeError("no reviewer command is configured for this run")
        now = self._view(key)
        worker = self._worker_id("reviewer", op)
        code, out, err = self.worker(self.reviewer_cmd, {
            **self._env("reviewer", key, now), "CONDUCTOR_ROUND": str(round_no), "CONDUCTOR_FOCUS": focus,
        }, self.worker_timeout)
        if code != 0 or not out.strip():
            raise RuntimeError(f"the reviewer command for {key} "
                               + (f"exited {code}" if code else "printed no review")
                               + (f": {err.strip()[:300]}" if err.strip() else ""))
        path = self._file_review(key, round_no, out)
        return self._done(op, "review", key, {"worker": worker, "text": out}, worker=worker, round=round_no,
                          head=now["head"], file=path)

    def fix(self, key: str, instructions: str, op: str) -> dict[str, Any]:
        if op in self.applied:
            return self.applied[op]
        if not self.fixer_cmd:
            raise RuntimeError("no fixer command is configured for this run")
        before = self._view(key)
        worker = self._worker_id("fixer", op)
        code, out, err = self.worker(self.fixer_cmd, {
            **self._env("fixer", key, before), "CONDUCTOR_INSTRUCTIONS": instructions,
        }, self.worker_timeout)
        blocked = code == BLOCKED_EXIT or out.lstrip().upper().startswith("BLOCKED")
        if code not in (0, BLOCKED_EXIT):
            raise RuntimeError(f"the fixer command for {key} exited {code}"
                               + (f": {err.strip()[:300]}" if err.strip() else ""))
        after = self._view(key)
        res = {"worker": worker, "head_before": before["head"], "head_after": after["head"], "blocked": blocked,
               "handback": out.strip() or "(the fixer printed nothing)"}
        return self._done(op, "fix", key, res, worker=worker, blocked=blocked, head_before=before["head"],
                          head_after=after["head"])

    def _env(self, role: str, key: str, now: dict[str, Any]) -> dict[str, str]:
        return {"CONDUCTOR_ROLE": role, "CONDUCTOR_PR": key, "CONDUCTOR_REPO": f"{self.owner}/{now['repo']}",
                "CONDUCTOR_NUMBER": str(now["number"]), "CONDUCTOR_BRANCH": now["branch"],
                "CONDUCTOR_HEAD": now["head"],
                "CONDUCTOR_PIPELINE_DIR": str(self.pipeline_dir) if self.pipeline_dir else ""}

    def _file_review(self, key: str, round_no: int, text: str) -> str:
        """Keep the review where the pipeline keeps its reviews. A different
        review already filed for the same round is someone else's work: stop
        and let a new run read it."""
        if not self.pipeline_dir:
            return ""
        repo, _, number = key.partition("#")
        path = self.pipeline_dir / "reviews" / f"{repo}-{number}-r{round_no}.md"
        if path.exists():
            if path.read_text() != text:
                raise RuntimeError(f"a different review is already filed as {path.name}; start a new run to read it")
            return path.name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(path)
        return path.name

    # --- journal ---------------------------------------------------------

    def _worker_id(self, role: str, op: str) -> str:
        seed = f"{self.journal}:{op}".encode()
        return f"{role}-{hashlib.sha1(seed).hexdigest()[:8]}"

    def _record(self, kind: str, key: str, **facts: Any) -> None:
        self.events.append({"n": len(self.events) + 1, "kind": kind, "pr": key, "at": round(time.time()), **facts})

    def _done(self, op: str, kind: str, key: str, result: Any, **facts: Any) -> Any:
        self._record(kind, key, op=op, **facts)
        self.applied[op] = result
        self._save()
        return result

    def _save(self) -> None:
        if self.journal:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.journal.with_suffix(".tmp")
            tmp.write_text(json.dumps({"applied": self.applied, "events": self.events, "tracked": self.tracked},
                                      indent=1))
            tmp.replace(self.journal)


def keys_in(repos: list[str], only: list[str]) -> list[str]:
    """The `--prs` values, as keys, checked against the repos of the run."""
    out = []
    for item in only:
        repo, sep, number = item.strip().partition("#")
        if not sep or not number.isdigit() or repo.lower() not in {r.lower() for r in repos}:
            raise ValueError(f"--prs takes repo#number for a repo of this run, not {item!r}")
        out.append(pr_key(repo, int(number)))
    return out
