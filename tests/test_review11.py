"""Regressions for what the eleventh independent review found in the worker
handling.

A finished fixer's exit code and output were journalled only after waiting
for output still on its way, so a conductor that stopped in those seconds
lost a BLOCKED and sent a second fixer. A worker's child that left the
process group but kept the session outlived a stop, and without /proc was
not seen at all. And several rules about stray fixer records that no test
held in place."""

import os
import shutil
import signal
import subprocess
import time

import pytest

from conductor import live, threads
from conductor.live import alive, born, left_in_group, run_worker
from test_live import FAKES, Rig, sha  # noqa: F401
from test_review10 import journal, never, seed, wait_until

bash = pytest.mark.skipif(not shutil.which("bash"), reason="needs bash for job control")


def _ps_tells() -> bool:
    try:
        return subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True).returncode == 0
    except OSError:
        return False


# Each way of looking at processes is tried only where the host has it.
both_ways = pytest.mark.parametrize("proc", [
    pytest.param(True, id="with /proc", marks=pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="no /proc")),
    pytest.param(False, id="without /proc", marks=pytest.mark.skipif(not _ps_tells(), reason="ps lacks pgid, stat")),
])


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return lambda prs, **kw: Rig(tmp_path, monkeypatch, prs, **kw)


def kill_group(pid: int) -> None:
    for target in [pid, *left_in_group(pid)]:
        for send in (os.killpg, os.kill):
            try:
                send(target, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


# --- 1. the outcome is on record when the command ends, not when its pipes close ------

def test_the_exit_code_and_output_are_told_when_the_command_ends_not_after_the_wait_for_its_pipes():
    told, pids = [], []
    began = time.time()
    try:
        code, out, _ = run_worker('sleep 30 & echo "BLOCKED. Needs the owner."; echo why >&2; exit 3', {}, 20,
                                  pids.append, lambda *said: told.append((time.time() - began, *said)))
        took = time.time() - began
    finally:
        kill_group(pids[0])
    assert told and told[0][1:] == (3, "BLOCKED. Needs the owner.\n", "why\n")
    assert (code, out) == (3, "BLOCKED. Needs the owner.\n")
    assert took - told[0][0] > live.DRAIN * 0.8  # told first, and only then the wait for whoever holds the pipes
    assert took - told[0][0] < live.DRAIN * 1.5  # one wait for both pipes, not one each


def test_what_the_command_printed_before_it_ended_is_all_there_when_it_is_told(tmp_path):
    """Everything already in the pipe is read before the telling, however
    much, with the pipe still held open by something left running."""
    told, pids = [], []
    try:
        run_worker("sleep 30 & head -c 300000 /dev/zero | tr '\\0' x; exit 0", {}, 20, pids.append,
                   lambda code, out, err: told.append(len(out)))
    finally:
        kill_group(pids[0])
    assert told == [300000]


def test_what_is_told_does_not_depend_on_the_reader_having_got_to_the_pipe_yet(monkeypatch):
    """The output is read off to the side. At the moment the command ends
    that reader may not have got to what the command last printed, so the
    telling first waits until the pipe has nothing left in it."""
    class Slow:
        def __init__(self, inner):
            self.inner = inner

        def poll(self, *wait):
            got = self.inner.poll(*wait)
            if not wait:
                time.sleep(0.2)  # the reader, slow to get to what has arrived
            return got

    monkeypatch.setattr(live._Pipe, "_waiting", lambda self, real=live._Pipe._waiting: Slow(real(self)))
    told, pids = [], []
    try:
        run_worker('sleep 30 & echo "BLOCKED. Needs the owner."; exit 3', {}, 20, pids.append,
                   lambda code, out, err: told.append((code, out)))
    finally:
        kill_group(pids[0])
    assert told == [(3, "BLOCKED. Needs the owner.\n")]


def test_a_command_killed_by_a_signal_has_no_outcome_put_on_record(rig):
    r = rig({"atlas#3": {}})
    world = r.world(fixer_cmd="kill -9 $$", worker=run_worker)
    with pytest.raises(RuntimeError, match="killed by a signal"):
        world.fix("atlas#3", "x", op="2:b")
    assert "ended" not in journal(r)["inflight"]["2:b"]


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_a_conductor_stopped_while_waiting_for_the_pipes_keeps_the_fixers_blocked(rig, monkeypatch, stop):
    """The conductor was killed 0.7 s after the fixer ended, while something
    the fixer had started still held its output. The record had no outcome,
    the fixer was taken as cut off and not blocked, and another was sent.

    Here the fixer leaves a process holding both pipes, and the conductor is
    stopped as its wait for them begins."""
    r = rig({"atlas#3": {}})

    def stopped_in_the_wait(self, until):
        raise stop()
    monkeypatch.setattr(live._Pipe, "text", stopped_in_the_wait)
    world = r.world(fixer_cmd='sleep 30 & echo "BLOCKED. Needs the owner."; exit 3', worker=run_worker)
    mark = {"pid": 0}
    try:
        with pytest.raises(stop):
            world.fix("atlas#3", "x", op="2:b")
        mark = journal(r)["inflight"]["2:b"]
        assert mark["ended"] == {"code": 3, "out": "BLOCKED. Needs the owner.\n", "err": ""}
        got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:b")
    finally:
        if mark["pid"]:
            kill_group(mark["pid"])
    assert got["blocked"] is True and got["handback"] == "BLOCKED. Needs the owner."
    assert [e["kind"] for e in journal(r)["events"]] == ["fix"] and journal(r)["inflight"] == {}


# --- 4. what leaves the process group but keeps the session ---------------------------

def session_member(tmp_path) -> tuple[subprocess.Popen, int]:
    """A shell with job control, leading a session, and a child of it that
    the shell has put in a process group of its own."""
    proc = subprocess.Popen(["bash", "-c", "set -m; sleep 30 >/dev/null 2>&1 & echo $! > \"$0\"; wait",
                             str(tmp_path / "child")], start_new_session=True)
    assert wait_until(lambda: (tmp_path / "child").exists() and (tmp_path / "child").read_text().strip())
    child = int((tmp_path / "child").read_text())
    assert wait_until(lambda: os.getpgid(child) != proc.pid) and os.getsid(child) == proc.pid
    return proc, child


@bash
@both_ways
def test_a_process_that_left_the_group_and_kept_the_session_is_still_seen(tmp_path, monkeypatch, proc):
    """Without /proc only the group was looked at, so with the worker's
    shell gone this came out as nothing running and a resumed run would have
    gone on beside it."""
    monkeypatch.setattr(live, "_proc", lambda: proc)
    shell, child = session_member(tmp_path)
    try:
        was_born = born(shell.pid)
        assert child in left_in_group(shell.pid)
        os.kill(shell.pid, signal.SIGKILL)
        shell.wait()
        assert alive(shell.pid, was_born) and left_in_group(shell.pid) == [child]
    finally:
        os.kill(child, signal.SIGKILL)
    assert wait_until(lambda: not alive(shell.pid, was_born))


@bash
@both_ways
def test_a_stopped_worker_takes_what_left_its_group_with_it(tmp_path, monkeypatch, proc):
    """The time limit killed the group. A child the worker's shell had put
    in a group of its own went on and did its work three seconds later,
    under an error that said the worker "was stopped"."""
    monkeypatch.setattr(live, "_proc", lambda: proc)
    marker, pids = tmp_path / "late", []
    with pytest.raises(RuntimeError, match="was stopped"):
        run_worker(f"exec bash -c 'set -m; (sleep 1.5; touch \"{marker}\") >/dev/null 2>&1 & sleep 30'", {}, 0.5,
                   pids.append)
    assert not alive(pids[0]) and left_in_group(pids[0]) == []
    time.sleep(2.5)
    assert not marker.exists()


@both_ways
def test_a_process_that_has_ended_and_was_not_collected_does_not_count_as_left(monkeypatch, proc):
    monkeypatch.setattr(live, "_proc", lambda: proc)
    # the shell becomes `sleep`, which never collects the child the shell started
    holder = subprocess.Popen(["/bin/sh", "-c", "true & exec sleep 30"], start_new_session=True)
    try:
        def zombie() -> bool:
            rows = subprocess.run(["ps", "-A", "-o", "ppid=,stat="], capture_output=True, text=True).stdout
            return any(row.split()[:1] == [str(holder.pid)] and row.split()[1].startswith("Z")
                       for row in rows.splitlines())
        assert wait_until(zombie)
        assert left_in_group(holder.pid) == []
    finally:
        holder.kill()
        holder.wait()


# --- 6 and 11. stray fixer records ----------------------------------------------------

def stray(at: int, head: str, **more) -> dict:
    return {"role": "fixer", "pr": "atlas#3", "pid": 0, "born": "", "at": at, "head": head, **more}


def test_of_two_stray_fixers_the_later_is_the_one_reported_and_both_are_cleared(rig):
    r = rig({"atlas#3": {}})
    # in the journal in the other order, so that it is the time that decides
    seed(r, {"5:late": stray(20, "b" * 40, ended={"code": 0, "out": "Second fixer done.", "err": ""}),
             "2:early": stray(10, "a" * 40, ended={"code": 0, "out": "First fixer done.", "err": ""})})
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="7:new")
    assert "Second fixer done." in got["handback"] and "First fixer" not in got["handback"]
    assert got["head_before"] == "b" * 40
    assert journal(r)["inflight"] == {} and journal(r)["events"][-1]["stray"] == "5:late"


def test_a_stray_fixer_that_said_blocked_and_exited_zero_is_blocked(rig):
    r = rig({"atlas#3": {}})
    seed(r, {"2:old": stray(1, "a" * 40, ended={"code": 0, "out": "\n  blocked: needs the owner.\n", "err": ""})})
    assert r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:new")["blocked"] is True


def test_what_a_stray_fixer_that_failed_printed_is_not_passed_on_as_a_hand_back(rig):
    r = rig({"atlas#3": {}})
    seed(r, {"2:old": stray(1, "a" * 40, ended={"code": 1, "out": "BLOCKED. half a sentence", "err": "boom"})})
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:new")
    assert got["blocked"] is False and "half a sentence" not in got["handback"]
    assert "What it did is unknown" in got["handback"]


def test_a_stray_that_reported_does_not_hold_the_run_for_what_it_left_running(rig):
    """A worker that ended is finished: a record with its outcome on it is
    not asked whether its process number is in use."""
    r = rig({"atlas#3": {}})
    me = os.getpid()
    seed(r, {"2:old": stray(1, "a" * 40, pid=me, born=born(me),
                            ended={"code": 0, "out": "Done.", "err": ""})})
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:new")
    assert "Done." in got["handback"]
    seed(r, {"2:old": stray(1, "a" * 40, pid=me, born=born(me))})  # and without an outcome, it does
    with pytest.raises(RuntimeError, match="still running"):
        r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:new")


def test_a_stray_fixer_waits_for_a_fix_decision_and_a_review_in_between_leaves_it(rig):
    """Kept on purpose. A review cannot carry a fixer's hand-back or its
    BLOCKED to the decider, so the record stays until a fix decision reports
    it. That decision sends nothing, once, and the one after it sends."""
    r = rig({"atlas#3": {}})
    seed(r, {"2:old": stray(1, "a" * 40, ended={"code": 3, "out": "BLOCKED. Needs the owner.", "err": ""})})
    text = "**Agent review (round 1): APPROVE**\n"
    world = r.world(reviewer_cmd="true", fixer_cmd="true", worker=lambda *a, **k: (0, text, ""))
    assert world.review("atlas#3", "", 1, op="3:r")["text"] == text
    assert list(journal(r)["inflight"]) == ["2:old"]
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="4:f")
    assert got["blocked"] is True and "no fixer was sent for this decision" in got["handback"]
    sent = []
    world = r.world(fixer_cmd="true", worker=lambda *a, **k: sent.append(1) or (0, "New head.", ""))
    assert world.fix("atlas#3", "x", op="5:f")["handback"] == "New head." and sent == [1]


# --- 7. a run's name is taken whole or not at all -------------------------------------

def test_a_claimed_thread_is_a_whole_file_and_a_second_claim_changes_nothing(tmp_path):
    sd = threads.state_dir(tmp_path / "state")
    threads.claim_meta(sd, "t", {"kind": "sim", "model": "reference"})
    assert [p.name for p in (sd / "threads").iterdir() if "claim" in p.name or p.name == "t.json"] == ["t.json"]
    assert threads.load_meta(sd, "t")["model"] == "reference"
    with pytest.raises(threads.Taken):
        threads.claim_meta(sd, "t", {"kind": "sim", "model": "naive"})
    assert threads.load_meta(sd, "t")["model"] == "reference"
    assert not [p for p in (sd / "threads").iterdir() if "claim" in p.name]
    assert threads.thread_ids(sd) == ["t"]


def test_a_claim_that_dies_before_it_is_whole_leaves_the_name_free(tmp_path, monkeypatch):
    """The file used to be created empty and then written. A process that
    died between the two left an empty file under the name, which nothing
    could read and no run could take."""
    sd = threads.state_dir(tmp_path / "state")

    def dies(src, dst):
        raise KeyboardInterrupt
    monkeypatch.setattr(os, "link", dies)
    with pytest.raises(KeyboardInterrupt):
        threads.claim_meta(sd, "t", {"kind": "sim", "model": "reference"})
    monkeypatch.undo()
    assert threads.load_meta(sd, "t") is None
    threads.claim_meta(sd, "t", {"kind": "sim", "model": "reference"})
    assert threads.load_meta(sd, "t")["model"] == "reference"
