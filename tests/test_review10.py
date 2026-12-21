"""Regressions for what the tenth independent review found.

Two ways a second fixer could go out while the first was still at work (a
decision lost with its checkpoint, and a fixer whose shell was killed while
what it had started carried on), a finished worker whose outcome was dropped
when the conductor stopped before keeping it, and a handful of smaller
things around telling whether a worker is still running."""

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from conductor import live, threads
from conductor.cli import main
from conductor.live import LiveWorld, alive, born, left_in_group, run_worker
from langgraph.checkpoint.sqlite import SqliteSaver
from test_live import FAKES, Rig, sha  # noqa: F401


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return lambda prs, **kw: Rig(tmp_path, monkeypatch, prs, **kw)


def never(*a, **k):
    raise AssertionError("a worker was sent")


def seed(r: Rig, inflight: dict) -> None:
    (r.tmp / "journal.json").write_text(json.dumps(
        {"applied": {}, "events": [], "tracked": ["atlas#3"], "inflight": inflight}))


def journal(r: Rig) -> dict:
    return json.loads((r.tmp / "journal.json").read_text())


def wait_until(check, seconds: float = 10) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.02)
    return check()


# --- 1. a decision is on disk before it is acted on ---------------------------------

def test_the_decision_is_saved_before_the_worker_it_sends_is_started(rig, monkeypatch):
    """With checkpoints written in the background, a conductor killed just
    after sending a fixer came back without the decision, decided again
    under a new id and sent a second fixer."""
    r = rig({"atlas#3": {"defects": ["x"]}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", blocking=["x"])
    writes = {"begun": 0, "ended": 0}
    put = SqliteSaver.put

    def slow_put(self, *a, **k):
        writes["begun"] += 1
        time.sleep(0.2)
        try:
            return put(self, *a, **k)
        finally:
            writes["ended"] += 1
    seen = []
    fix = LiveWorld.fix

    def watched_fix(self, *a, **k):
        seen.append(dict(writes))
        return fix(self, *a, **k)
    monkeypatch.setattr(SqliteSaver, "put", slow_put)
    monkeypatch.setattr(LiveWorld, "fix", watched_fix)
    r.run("--fixer-cmd", str(FAKES / "fixer"), "--reviewer-cmd", str(FAKES / "reviewer"))
    assert seen and all(s["begun"] == s["ended"] > 0 for s in seen), seen


# --- 2. a fixer on record for the pull request under another decision ----------------

def test_no_fixer_is_sent_while_another_decisions_fixer_is_still_running(rig):
    r = rig({"atlas#3": {}})
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        seed(r, {"2:old": {"role": "fixer", "pr": "atlas#3", "pid": sleeper.pid, "born": born(sleeper.pid),
                           "at": 1, "head": "h"}})
        for call in (lambda w: w.fix("atlas#3", "x", op="2:new"), lambda w: w.review("atlas#3", "", 1, op="2:new")):
            with pytest.raises(RuntimeError, match="still running"):
                call(r.world(fixer_cmd="true", reviewer_cmd="true", worker=never))
    finally:
        sleeper.kill()
        sleeper.wait()
    assert list(journal(r)["inflight"]) == ["2:old"]


def test_a_fixer_left_on_record_by_a_lost_decision_is_answered_for_and_none_is_sent(rig):
    r = rig({"atlas#3": {}})
    seed(r, {"2:old": {"role": "fixer", "pr": "atlas#3", "pid": 0, "born": "", "at": 1, "head": "a" * 40},
             "9:other": {"role": "fixer", "pr": "birch#4", "pid": 0, "born": "", "at": 1, "head": "b" * 40}})
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:new")
    assert "no fixer was sent for this decision" in got["handback"] and "What it did is unknown" in got["handback"]
    assert got["head_before"] == "a" * 40 and got["blocked"] is False
    after = journal(r)
    assert list(after["inflight"]) == ["9:other"]  # answered for in the write that kept the result; birch untouched
    assert [(e["kind"], e.get("stray")) for e in after["events"]] == [("fix_unknown", "2:old")]
    # and with that settled, the next decision's fixer goes out as usual
    sent = []
    world = r.world(fixer_cmd="true", worker=lambda *a, **k: sent.append(1) or (0, "New head.", ""))
    assert world.fix("atlas#3", "x", op="3:next")["handback"] == "New head."
    assert sent == [1]


def test_what_a_finished_stray_fixer_said_is_passed_on_with_its_blocked(rig):
    r = rig({"atlas#3": {}})
    seed(r, {"2:old": {"role": "fixer", "pr": "atlas#3", "pid": 0, "born": "", "at": 1, "head": "a" * 40,
                       "ended": {"code": 3, "out": "BLOCKED. Needs the owner.\n", "err": ""}}})
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:new")
    assert got["blocked"] is True and "BLOCKED. Needs the owner." in got["handback"]


def test_a_stray_reviewer_is_dropped_and_does_not_stand_in_for_a_fixer(rig):
    r = rig({"atlas#3": {}})
    seed(r, {"2:old": {"role": "reviewer", "pr": "atlas#3", "pid": 0, "born": "", "at": 1}})
    sent = []
    world = r.world(fixer_cmd="true", worker=lambda *a, **k: sent.append(1) or (0, "New head.", ""))
    assert world.fix("atlas#3", "x", op="2:new")["handback"] == "New head." and sent == [1]
    assert journal(r)["inflight"] == {}
    assert [e["kind"] for e in journal(r)["events"]] == ["worker_lost", "fix"]


# --- 3. a fixer whose shell is killed takes what it started with it ------------------

def test_what_a_killed_fixer_had_started_is_stopped_with_it(tmp_path):
    marker = tmp_path / "late"
    code, _, _ = run_worker(f'(sleep 1; touch "{marker}") >/dev/null 2>&1 & kill -9 $$', {}, 20)
    assert code == -signal.SIGKILL
    time.sleep(1.6)
    assert not marker.exists()


def test_a_worker_whose_shell_is_gone_still_counts_as_running_while_its_group_works():
    proc = subprocess.Popen(["/bin/sh", "-c", "sleep 30 >/dev/null 2>&1 & exit 0"], start_new_session=True)
    was_born = born(proc.pid)
    try:
        proc.wait()  # the shell has ended and been collected; the sleep it started is still in its group
        assert not born(proc.pid) and left_in_group(proc.pid)
        assert alive(proc.pid, was_born) and alive(proc.pid)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
    assert wait_until(lambda: not alive(proc.pid, was_born))


def test_resume_refuses_while_a_dead_fixers_group_is_still_at_work(rig):
    r = rig({"atlas#3": {}})
    proc = subprocess.Popen(["/bin/sh", "-c", "sleep 30 >/dev/null 2>&1 & exit 0"], start_new_session=True)
    seed(r, {"2:b": {"role": "fixer", "pr": "atlas#3", "pid": proc.pid, "born": born(proc.pid), "at": 1,
                     "head": "h"}})
    try:
        proc.wait()
        with pytest.raises(RuntimeError, match="something it started in its process group"):
            r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:b")
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
    assert wait_until(lambda: not left_in_group(proc.pid))
    assert "cut off" in r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:b")["handback"]


# --- 4. a worker that ended is not run again, and what it said is not lost -----------

def flaky(world: LiveWorld, fail_on: int):
    """Make the world's Nth `gh pr view` fail."""
    inner, seen = world.runner, {"views": 0}

    def runner(args):
        if args[:2] == ["pr", "view"]:
            seen["views"] += 1
            if seen["views"] == fail_on:
                raise RuntimeError("gh pr view failed: connection reset")
        return inner(args)
    world.runner = runner
    return world


def test_a_blocked_fixer_stays_blocked_when_the_forge_fails_right_after_it(rig):
    """It printed BLOCKED and exited 3, the look at the forge afterwards
    failed, and the resumed run called it cut off, not blocked: nothing then
    held back the next fixer."""
    r = rig({"atlas#3": {}})
    world = flaky(r.world(fixer_cmd="true", worker=lambda *a, **k: (3, "BLOCKED. Needs the owner.\n", "")), 2)
    with pytest.raises(RuntimeError, match="connection reset"):
        world.fix("atlas#3", "x", op="2:b")
    assert journal(r)["inflight"]["2:b"]["ended"]["code"] == 3
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:b")
    assert got["blocked"] is True and got["handback"] == "BLOCKED. Needs the owner."
    assert [e["kind"] for e in journal(r)["events"]] == ["fix"] and journal(r)["inflight"] == {}


def test_a_fixers_head_before_is_the_one_it_was_sent_for_even_when_its_output_was_kept(rig):
    r = rig({"atlas#3": {}})
    before = r.pr("atlas#3")["head"]
    world = flaky(r.world(fixer_cmd="true", worker=lambda *a, **k: (0, "New head.", "")), 2)
    with pytest.raises(RuntimeError):
        world.fix("atlas#3", "x", op="2:b")
    r.set("atlas#3", head=sha("pushed"))
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="2:b")
    assert (got["head_before"], got["head_after"]) == (before, sha("pushed"))


def test_a_review_that_was_filed_before_the_conductor_stopped_is_taken_up_not_fought(rig, monkeypatch):
    """The reviewer finished, its review was filed, and the conductor died
    before journalling it. Every resume then sent another reviewer and
    stopped on "a different review is already filed"."""
    r = rig({"atlas#3": {}})
    text = "**Agent review (round 1): APPROVE**\n\nfirst words\n"
    world = r.world(reviewer_cmd="true", worker=lambda *a, **k: (0, text, ""))
    monkeypatch.setattr(world, "_done", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        world.review("atlas#3", "", 1, op="2:b")
    assert (r.pdir / "reviews" / "atlas-3-r1.md").read_text() == text
    reviewed = r.pr("atlas#3")["head"]
    r.set("atlas#3", head=sha("pushed since"))
    got = r.world(reviewer_cmd="true", worker=never).review("atlas#3", "", 1, op="2:b")
    assert got["text"] == text
    assert [(e["kind"], e["head"]) for e in journal(r)["events"]] == [("review", reviewed)]  # not the head now
    assert journal(r)["inflight"] == {}


def test_a_worker_that_ran_to_its_end_and_failed_is_still_sent_again(rig):
    r = rig({"atlas#3": {}})
    sent = []
    world = r.world(fixer_cmd="true", worker=lambda *a, **k: sent.append(1) or (125, "", "no credentials"))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="exited 125: no credentials"):
            world.fix("atlas#3", "x", op="2:b")
        assert journal(r)["inflight"] == {}
    assert sent == [1, 1]


# --- 5. the conductor waits for the command, not for what the command left behind ----

def test_a_command_that_leaves_something_holding_its_output_is_not_waited_for(tmp_path):
    pids = []
    began = time.time()
    try:
        code, out, _ = run_worker('sleep 30 & echo "New head abc."; exit 0', {}, 20, pids.append)
        assert code == 0 and out == "New head abc.\n"
        assert time.time() - began < 10  # not the time limit, and not the 30 seconds
    finally:
        os.killpg(pids[0], signal.SIGKILL)


def test_output_arrives_whole_and_with_plain_line_ends():
    code, out, err = run_worker("printf 'a\\r\\nb\\n'; head -c 300000 /dev/zero | tr '\\0' x; echo oops >&2", {}, 20)
    assert code == 0 and out.startswith("a\nb\n") and len(out) == 4 + 300000 and err == "oops\n"


# --- 6. telling whether a worker is running -----------------------------------------

def test_without_proc_a_start_time_reads_the_same_under_any_time_zone(monkeypatch):
    """`ps` prints a start time in local time. Read under one TZ when the
    worker was sent and under another on resume, a running worker looked
    like some other process and the run went on beside it."""
    monkeypatch.setattr(live, "_proc", lambda: False)
    me = os.getpid()
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    first = born(me)
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        assert first and born(me) == first and alive(me, first) and not alive(me, "Thu Jan 1 00:00:00 1970")
    finally:
        monkeypatch.undo()
        time.tzset()


def test_without_proc_a_group_left_working_is_still_found(monkeypatch):
    monkeypatch.setattr(live, "_proc", lambda: False)
    proc = subprocess.Popen(["/bin/sh", "-c", "sleep 30 >/dev/null 2>&1 & exit 0"], start_new_session=True)
    try:
        proc.wait()
        assert left_in_group(proc.pid) and alive(proc.pid, "whenever")
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
    assert wait_until(lambda: not alive(proc.pid, "whenever"))


def test_a_process_that_has_just_ended_is_never_seen_as_running():
    """`alive` used to ask twice, and a process that was collected between
    the two looks came out as running."""
    for _ in range(80):
        proc = subprocess.Popen(["/bin/sh", "-c", "exit 0"], start_new_session=True)
        said = []
        watcher = threading.Thread(target=lambda: [said.append(alive(proc.pid)) for _ in range(20)])
        watcher.start()
        proc.wait()
        watcher.join()
        gone = said.index(False) if False in said else len(said)
        assert True not in said[gone:], said


def test_a_worker_that_has_ended_and_not_been_collected_is_not_running():
    proc = subprocess.Popen(["/bin/sh", "-c", "exit 0"], start_new_session=True)
    try:
        assert wait_until(lambda: (live._stat(proc.pid) or ["?"])[0] == "Z")
        assert not alive(proc.pid) and not born(proc.pid)
    finally:
        proc.wait()


# --- 7. smaller things ----------------------------------------------------------------

def test_ctrl_c_ends_without_a_traceback_and_says_how_to_go_on(rig, monkeypatch, capsys):
    r = rig({"atlas#3": {"defects": ["x"]}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", blocking=["x"])
    monkeypatch.setattr(LiveWorld, "fix", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert r.run("--fixer-cmd", "true") == 130
    assert "the run is saved; continue it with: conductor resume t" in capsys.readouterr().err


def test_a_thread_name_is_claimed_in_one_step(tmp_path):
    sd = threads.state_dir(tmp_path / "state")
    threads.claim_meta(sd, "t", {"model": "reference"})
    with pytest.raises(threads.Taken):
        threads.claim_meta(sd, "t", {"model": "naive"})
    assert threads.load_meta(sd, "t")["model"] == "reference"


def test_a_second_run_under_the_same_name_is_refused_and_changes_nothing(rig, capsys):
    r = rig({"atlas#3": {}})
    assert r.run() == 0
    meta = (r.sd / "threads" / "t.json").read_text()
    assert r.run("--reviewer-cmd", "true") == 2 and "already holds a run" in capsys.readouterr().err
    assert (r.sd / "threads" / "t.json").read_text() == meta
    assert main(["sim", "clean_approve", "--thread", "t", "--state-dir", str(r.sd)]) == 2
    assert (r.sd / "threads" / "t.json").read_text() == meta


def test_an_exit_code_above_128_is_said_to_be_a_signal_and_keeps_the_record(rig):
    r = rig({"atlas#3": {}})
    world = r.world(fixer_cmd="true", worker=lambda *a, **k: (137, "", ""))
    with pytest.raises(RuntimeError, match="exit code 137, which is a command killed by a signal"):
        world.fix("atlas#3", "x", op="2:b")
    assert "ended" not in journal(r)["inflight"]["2:b"]
