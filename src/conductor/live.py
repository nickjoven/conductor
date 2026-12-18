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
an error, nothing is recorded as a review or a fix, and continuing the run
sends that worker again.

Every mutating call is journalled under its `op` id before it returns, and a
merge first asks the forge whether the pull request is already merged, so a
run resumed after a crash never merges twice. A pull request outside the
run's scope (`in_scope`) is refused here whatever the guards decided.

Workers are different, because the conductor cannot undo or inspect what a
worker did. A dispatch is journalled as out before its command starts, with
the worker's process id and start time as soon as there are any, and that
record is removed only in the write that keeps the worker's result (or when
the worker ran to its end and plainly failed). A worker gets a process group
of its own, and a time limit or an interrupt kills the group. A dispatch
that was cut off, by the time limit, by an interrupt or by the conductor
dying, keeps its record, and when the run is continued:

- while that worker is still running, the run refuses to go on;
- a reviewer is sent again (a review changes nothing);
- a fixer is NOT sent again. The conductor reports that it was cut off,
  gives the head before and now, and carries on from what the forge shows.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .ledger import REPO, REVIEW_FILE_RE
from .models import pr_key
from .world import GhWorld

BLOCKED_EXIT = 3


MAX_ENV = 100_000  # characters; one environment value larger than this cannot be passed to a process


def clean_env(value: str) -> str:
    """Text from a model or a PR, made safe to carry in an environment
    variable: no NUL (which no process can receive) and a bounded length."""
    return value.replace("\x00", "")[:MAX_ENV]


class NotStarted(RuntimeError):
    """The worker command never ran, so there is nothing of its to account for."""


# The worker's shell waits for one line from the conductor before it runs the command, and gives up if the
# conductor goes away first. So a command never starts running before the journal names its process.
GATE = 'IFS= read -r _ || exit 125; exec </dev/null; exec /bin/sh -c "$1"'
NEVER_RAN = 125


def run_worker(command: str, env: dict[str, str], timeout: float,
               started: Callable[[int], None] | None = None) -> tuple[int, str, str]:
    """Run one worker command through the shell. (exit code, stdout, stderr).

    `started` is told the process id before the command is let run: the
    process exists and waits until `started` has returned. If the conductor
    dies in between, the command never runs. The worker gets a process group
    of its own, and if this call ends any other way than by the worker
    finishing (the time limit, Ctrl-C) the whole group is stopped first, so
    nothing is left working with nobody watching."""
    role = env.get("CONDUCTOR_ROLE", "worker")
    try:
        proc = subprocess.Popen(["/bin/sh", "-c", GATE, "conductor-worker", command], env={**os.environ, **env},
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace", start_new_session=True)
    except (OSError, ValueError) as e:
        raise NotStarted(f"the {role} command could not be started: {e}") from e
    try:
        if started:
            started(proc.pid)
        gate, proc.stdin = proc.stdin, None
        gate.write("go\n")
        gate.close()
        out, err = proc.communicate(timeout=timeout)
    except BaseException as e:
        _stop(proc)
        if isinstance(e, subprocess.TimeoutExpired):
            raise RuntimeError(f"the {role} command did not finish within {timeout:.0f}s and was stopped. What it "
                               "did before that is not known") from e
        raise
    return proc.returncode, out, err


def _stop(proc: "subprocess.Popen[str]") -> None:
    """Kill a worker and everything it started in its process group."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        if proc.stdin:
            proc.stdin.close()
            proc.stdin = None
    except OSError:
        pass
    try:
        proc.communicate(timeout=5)
    except (subprocess.TimeoutExpired, ValueError, OSError):  # something that left the group still holds a pipe
        for pipe in (proc.stdout, proc.stderr):
            if pipe:
                pipe.close()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def born(pid: int) -> str:
    """When the process with this id started, as the system tells it, or ""
    if that cannot be told (or the process is gone, or a zombie). A process
    id is used again once its process has ended. The start time is what
    tells one holder of the number from the next."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        return "" if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        pass
    if os.path.exists("/proc/self/stat"):
        return ""
    try:  # no /proc on this system
        return subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def alive(pid: int, was_born: str = "") -> bool:
    """Whether the worker recorded under this process id is still running.
    With the start time that was recorded for it, a different process that
    has since been given the same number does not count."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # it exists and is someone else's
    if os.path.exists(f"/proc/{pid}/stat") and not born(pid):
        return False  # a zombie: ended, not yet collected
    return not (was_born and born(pid) != was_born)


class LiveWorld(GhWorld):
    def __init__(self, owner: str, repos: list[str], *, pipeline_dir: Path | None = None,
                 journal: Path | None = None, reviewer_cmd: str = "", fixer_cmd: str = "",
                 wait_seconds: float = 60, worker_timeout: float = 3600, only: list[str] | None = None,
                 runner: Any = None, worker: Callable[..., tuple[int, str, str]] = run_worker,
                 sleep: Callable[[float], None] = time.sleep):
        super().__init__(owner, repos, runner, only)
        self.pipeline_dir = Path(pipeline_dir) if pipeline_dir else None
        self.journal = journal
        self.reviewer_cmd, self.fixer_cmd = reviewer_cmd, fixer_cmd
        self.wait_seconds, self.worker_timeout = wait_seconds, worker_timeout
        self.worker, self.sleep = worker, sleep
        self.applied: dict[str, Any] = {}  # op id -> result
        self.events: list[dict[str, Any]] = []  # what this run did, in order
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
        if not self.in_scope(key):
            return self._done(op, "merge_refused", key, {"merged": False, "reason": f"{key} is outside this run"})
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
        if not self.in_scope(key):
            raise RuntimeError(f"{key} is outside this run; no reviewer is sent to it")
        self._lost(op)  # a reviewer whose outcome was lost changed nothing: it is simply sent again
        now = self._view(key)
        worker = self._worker_id("reviewer", op)
        code, out, err = self._dispatch(op, "reviewer", key, self.reviewer_cmd, {
            **self._env("reviewer", key, now), "CONDUCTOR_ROUND": str(round_no), "CONDUCTOR_FOCUS": clean_env(focus),
        })
        if code != 0 or not out.strip():
            self._reported(op)
            raise RuntimeError(f"the reviewer command for {key} "
                               + (f"exited {code}" if code else "printed no review")
                               + (f": {err.strip()[:300]}" if err.strip() else ""))
        try:
            path = self._file_review(key, round_no, out)
        except RuntimeError:
            self._reported(op)
            raise
        return self._done(op, "review", key, {"worker": worker, "text": out}, worker=worker, round=round_no,
                          head=now["head"], file=path)

    def fix(self, key: str, instructions: str, op: str) -> dict[str, Any]:
        if op in self.applied:
            return self.applied[op]
        if not self.fixer_cmd:
            raise RuntimeError("no fixer command is configured for this run")
        if not self.in_scope(key):
            raise RuntimeError(f"{key} is outside this run; no fixer is sent to it")
        worker = self._worker_id("fixer", op)
        lost = self._lost(op)
        if lost:
            # This fixer was cut off: the conductor died or was interrupted while it was out, or it ran past its
            # time limit. It may have pushed. Sending another on top of it could push twice, so say what is
            # known and let the run go on from what the forge shows.
            now = self._view(key)
            res = {"worker": worker, "head_before": lost.get("head", ""), "head_after": now["head"], "blocked": False,
                   "handback": "(no hand-back: this fixer was cut off while it was working, so what it did "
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
            self._reported(op)  # it ran to its end and said it failed: continuing the run sends it again
            raise RuntimeError(f"the fixer command for {key} exited {code}"
                               + (f": {err.strip()[:300]}" if err.strip() else ""))
        after = self._view(key)
        res = {"worker": worker, "head_before": before["head"], "head_after": after["head"], "blocked": blocked,
               "handback": out.strip() or "(the fixer printed nothing)"}
        return self._done(op, "fix", key, res, worker=worker, blocked=blocked, head_before=before["head"],
                          head_after=after["head"])

    def _lost(self, op: str) -> dict[str, Any] | None:
        """The record of a worker that was sent for this op and never
        reported: the conductor died or was interrupted while it was out, it
        ran past its time limit, or it was killed. Raises while that worker
        is still running.

        The record stays in the journal. It goes only in the write that
        keeps this op's result (`_done`), or when a new worker for the op is
        recorded in its place, so a failure between here and there cannot
        make the op look as if no worker had ever been sent."""
        mark = self.inflight.get(op)
        if mark is None:
            return None
        pid = mark.get("pid", 0)
        # No process id on record means the command never ran: its shell waits for the conductor to journal
        # the id before it starts (see GATE), and gives up if the conductor is gone.
        if alive(pid, mark.get("born", "")):
            raise RuntimeError(
                f"the {mark['role']} sent to {mark['pr']} is still running (process {pid}); wait for it to "
                "finish, then continue the run"
                + ("" if mark.get("born") else f". If process {pid} is not that worker, set that entry's `pid` to 0 "
                                               f"under `inflight` in {self.journal}, and the run will take the "
                                               "worker as cut off"))
        if not mark.get("lost"):
            mark["lost"] = True
            self._record("worker_lost", mark["pr"], op=op, role=mark["role"], pid=pid)
            self._save()
        return mark

    def _dispatch(self, op: str, role: str, key: str, command: str, env: dict[str, str],
                  **facts: Any) -> tuple[int, str, str]:
        """Run a worker, journalled as out from before its command starts
        until its result is journalled (`_done`) or it has plainly reported a
        failure (`_reported`). Any other way out of here leaves the record in
        place, because what the worker did is then not known: a time limit,
        Ctrl-C, the conductor dying, or the worker being killed by a signal."""
        mark = {"role": role, "pr": key, "pid": 0, "born": "", "at": round(time.time()), **facts}
        self.inflight[op] = mark
        self._save()

        def started(pid: int) -> None:
            mark.update(pid=pid, born=born(pid))
            self._save()
        try:
            code, out, err = self.worker(command, env, self.worker_timeout, started)
        except NotStarted:
            self._reported(op)
            raise
        if code == NEVER_RAN and not out and not err:  # the gate gave up: the command did not run at all
            self._reported(op)
            raise RuntimeError(f"the {role} command for {key} was not started")
        if code < 0 or code > 128:  # killed by a signal, itself or (as the shell reports it) something it ran
            raise RuntimeError(f"the {role} command for {key} was killed (exit {code}). What it did before that "
                               "is not known")
        return code, out, err

    def _reported(self, op: str) -> None:
        """The worker for this op is accounted for and is no longer out."""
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
        if not REVIEW_FILE_RE.match(path.name):
            raise RuntimeError(f"round {round_no} is past what a review file name can carry, so the review of "
                               f"{key} cannot be filed where the pipeline would read it")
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
        """Keep the result of an op. One write holds the result and drops the
        record of a worker being out for it."""
        self._record(kind, key, op=op, **facts)
        self.applied[op] = result
        self.inflight.pop(op, None)  # in the same write as the result, so it is never out and done at once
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
