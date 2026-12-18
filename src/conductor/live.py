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

Every mutating call is journalled under its `op` id before it returns, and a
merge first asks the forge whether the pull request is already merged, so a
run resumed after a crash never merges twice.

Workers are different, because the conductor cannot undo or inspect what a
worker did. A dispatch is journalled as started, with the worker's process
id, before the command runs. If the conductor dies while a worker is out:

- while that worker is still running, a resumed run refuses to go on;
- a reviewer whose outcome was lost is sent again (a review changes nothing);
- a fixer whose outcome was lost is NOT sent again. The conductor reports
  that its outcome is unknown, gives the head before and now, and carries on
  from what the forge shows.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .ledger import REPO
from .models import pr_key
from .world import GhWorld, ci_status

BLOCKED_EXIT = 3
VIEW_FIELDS = "number,state,headRefName,headRefOid,statusCheckRollup,title"


MAX_ENV = 100_000  # characters; one environment value larger than this cannot be passed to a process


def clean_env(value: str) -> str:
    """Text from a model or a PR, made safe to carry in an environment
    variable: no NUL (which no process can receive) and a bounded length."""
    return value.replace("\x00", "")[:MAX_ENV]


def run_worker(command: str, env: dict[str, str], timeout: float,
               started: Callable[[int], None] | None = None) -> tuple[int, str, str]:
    """Run one worker command through the shell. (exit code, stdout, stderr).
    `started` is told the process id as soon as there is one."""
    role = env.get("CONDUCTOR_ROLE", "worker")
    try:
        proc = subprocess.Popen(command, shell=True, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"the {role} command could not be started: {e}") from e
    if started:
        started(proc.pid)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as e:
        proc.kill()
        proc.communicate()
        raise RuntimeError(f"the {role} command did not finish within {timeout:.0f}s") from e
    return proc.returncode, out, err


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class LiveWorld(GhWorld):
    def __init__(self, owner: str, repos: list[str], *, pipeline_dir: Path | None = None,
                 journal: Path | None = None, reviewer_cmd: str = "", fixer_cmd: str = "",
                 wait_seconds: float = 60, worker_timeout: float = 3600, only: list[str] | None = None,
                 runner: Any = None, worker: Callable[..., tuple[int, str, str]] = run_worker,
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
        self.watched: list[str] = []  # PR keys outside the run's scope that it must see but may not touch
        self.inflight: dict[str, dict[str, Any]] = {}  # op id -> a worker that was started and has not reported
        if journal and journal.exists():
            saved = json.loads(journal.read_text())
            self.applied, self.events, self.tracked = saved["applied"], saved["events"], saved["tracked"]
            self.watched, self.inflight = saved.get("watched", []), saved.get("inflight", {})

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
        for key in [*self.tracked, *self.watched]:
            if key not in out:
                try:
                    out[key] = self._view(key)
                except RuntimeError:
                    pass  # no longer visible at all: left out, and the guards treat what they cannot see as unknown
        new = [k for k in out if k not in self.tracked and k not in self.watched]
        if new:
            self.tracked.extend(sorted(new))
            self._save()
        return out

    def watch(self, key: str) -> None:
        """See this pull request in every snapshot without making it part of the run."""
        if key not in self.watched and key not in self.tracked:
            self.watched.append(key)
            self._save()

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
            # Merged at the head that was to be merged: by this run just before a crash, or by someone else.
            return self._done(op, "merge_found", key, {"merged": True, "method": "", "already": True},
                              head=expect_head)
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
        self._lost(op)  # a reviewer whose outcome was lost changed nothing: it is simply sent again
        now = self._view(key)
        worker = self._worker_id("reviewer", op)
        code, out, err = self._dispatch(op, "reviewer", key, self.reviewer_cmd, {
            **self._env("reviewer", key, now), "CONDUCTOR_ROUND": str(round_no), "CONDUCTOR_FOCUS": clean_env(focus),
        })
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
        worker = self._worker_id("fixer", op)
        lost = self._lost(op)
        if lost:
            # The conductor died while this fixer was out. It may have pushed. Sending another on top of it
            # could push twice, so say what is known and let the run go on from what the forge shows.
            now = self._view(key)
            res = {"worker": worker, "head_before": lost.get("head", ""), "head_after": now["head"], "blocked": False,
                   "handback": "(no hand-back: the conductor stopped while this fixer was working, so what it did "
                               f"is unknown. The head was {lost.get('head', '?')[:12]} when it was sent and is "
                               f"{now['head'][:12]} now.)"}
            return self._done(op, "fix_unknown", key, res, worker=worker, head_before=lost.get("head", ""),
                              head_after=now["head"])
        before = self._view(key)
        code, out, err = self._dispatch(op, "fixer", key, self.fixer_cmd, {
            **self._env("fixer", key, before), "CONDUCTOR_INSTRUCTIONS": clean_env(instructions),
        }, head=before["head"])
        blocked = code == BLOCKED_EXIT or out.lstrip().upper().startswith("BLOCKED")
        if code not in (0, BLOCKED_EXIT):
            raise RuntimeError(f"the fixer command for {key} exited {code}"
                               + (f": {err.strip()[:300]}" if err.strip() else ""))
        after = self._view(key)
        res = {"worker": worker, "head_before": before["head"], "head_after": after["head"], "blocked": blocked,
               "handback": out.strip() or "(the fixer printed nothing)"}
        return self._done(op, "fix", key, res, worker=worker, blocked=blocked, head_before=before["head"],
                          head_after=after["head"])

    def _lost(self, op: str) -> dict[str, Any] | None:
        """The record of a worker that was started for this op and never
        reported, if the conductor died while it was out. Raises while that
        worker is still running."""
        mark = self.inflight.get(op)
        if mark is None:
            return None
        if alive(mark["pid"]):
            raise RuntimeError(f"the {mark['role']} sent to {mark['pr']} is still running (process {mark['pid']}); "
                               "wait for it to finish, then continue the run")
        del self.inflight[op]
        self._record("worker_lost", mark["pr"], op=op, role=mark["role"], pid=mark["pid"])
        self._save()
        return mark

    def _dispatch(self, op: str, role: str, key: str, command: str, env: dict[str, str],
                  **facts: Any) -> tuple[int, str, str]:
        """Run a worker, journalled as out for as long as it runs."""
        def started(pid: int) -> None:
            self.inflight[op] = {"role": role, "pr": key, "pid": pid, "at": round(time.time()), **facts}
            self._save()
        try:
            return self.worker(command, env, self.worker_timeout, started)
        finally:  # it reported, failed or timed out: either way it is no longer out
            if self.inflight.pop(op, None) is not None:
                self._save()

    def _env(self, role: str, key: str, now: dict[str, Any]) -> dict[str, str]:
        return {"CONDUCTOR_ROLE": role, "CONDUCTOR_PR": key, "CONDUCTOR_REPO": f"{self.owner}/{now['repo']}",
                "CONDUCTOR_NUMBER": str(now["number"]), "CONDUCTOR_BRANCH": clean_env(now["branch"]),
                "CONDUCTOR_HEAD": now["head"],
                "CONDUCTOR_PIPELINE_DIR": str(self.pipeline_dir) if self.pipeline_dir else ""}

    def _file_review(self, key: str, round_no: int, text: str) -> str:
        """Keep the review where the pipeline keeps its reviews. A different
        review already filed for the same round is someone else's work: stop
        and let a new run read it."""
        if not self.pipeline_dir:
            return ""
        repo, _, number = key.partition("#")
        if not re.fullmatch(REPO, repo) or not number.isdigit():
            raise RuntimeError(f"{key!r} is not a name a review can be filed under")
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
            tmp.write_text(json.dumps({"applied": self.applied, "events": self.events, "tracked": self.tracked,
                                       "watched": self.watched, "inflight": self.inflight}, indent=1))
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
