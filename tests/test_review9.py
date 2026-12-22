"""Regressions for what the ninth independent review found: three ways a
fixer that was cut off could still be sent again for the same dispatch, and
the tests that did not notice."""

import json
import os
import subprocess
import sys
import time

import pytest

from conductor import threads
from conductor.live import alive, born, run_worker
from test_live import FAKES, Rig, sha  # noqa: F401

ORDERED = ("<!-- conductor-policy\nconvention: atlas squash\nconvention: birch merge\n"
           "order: atlas#3 birch#4\n-->\n")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return lambda prs, **kw: Rig(tmp_path, monkeypatch, prs, **kw)


def journal(r: Rig) -> dict:
    return json.loads((r.tmp / "journal.json").read_text())


def never(*a, **k):
    raise AssertionError("a worker was sent")


def cut_off_fixer(r: Rig, marks) -> None:
    """Leave the journal as it is after a fixer ran past its time limit."""
    world = r.world(fixer_cmd=f'echo start >> "{marks}"; sleep 30', worker_timeout=0.5)
    world.snapshot()
    with pytest.raises(RuntimeError, match="was stopped"):
        world.fix("atlas#3", "fix it", op="4:c")


def test_a_resume_that_fails_after_finding_the_fixer_gone_does_not_forget_it_was_sent(rig):
    r = rig({"atlas#3": {}})
    marks = r.tmp / "marks"
    cut_off_fixer(r, marks)
    world = r.world(fixer_cmd=f'echo start >> "{marks}"')
    real = world.runner

    def down(args):
        if args[:2] == ["pr", "view"]:
            raise RuntimeError("gh pr view failed: no network")
        return real(args)
    world.runner = down
    with pytest.raises(RuntimeError, match="no network"):
        world.fix("atlas#3", "fix it", op="4:c")
    kept = journal(r)
    assert list(kept["inflight"]) == ["4:c"] and kept["applied"] == {}  # still on record as sent
    again = r.world(fixer_cmd=f'echo start >> "{marks}"')
    got = again.fix("atlas#3", "fix it", op="4:c")
    assert "what it did is unknown" in got["handback"] and marks.read_text() == "start\n"
    after = journal(r)
    assert after["inflight"] == {} and [e["kind"] for e in after["events"]] == ["worker_lost", "fix_unknown"]


def test_a_dispatch_is_on_record_before_there_is_a_process(rig):
    r = rig({"atlas#3": {}})
    seen = {}

    def worker(command, env, timeout, started, ended=None):
        seen["before"] = journal(r)["inflight"]["4:c"]
        started(4242)
        seen["after"] = journal(r)["inflight"]["4:c"]
        return 0, "New head. Fixed: nothing.", ""
    world = r.world(fixer_cmd="true", worker=worker)
    world.fix("atlas#3", "fix it", op="4:c")
    assert seen["before"]["pid"] == 0 and seen["before"]["role"] == "fixer" and seen["before"]["head"] == sha("atlas#3")
    assert seen["after"]["pid"] == 4242 and journal(r)["inflight"] == {}


def test_a_command_does_not_start_until_its_process_is_on_record(tmp_path):
    marker = tmp_path / "ran"
    order = []

    def started(pid):
        time.sleep(0.4)  # the journal write, slowly
        order.append(("recorded", marker.exists(), bool(born(pid))))
    code, out, _ = run_worker(f'touch "{marker}"; echo done', {"CONDUCTOR_ROLE": "fixer"}, 10, started)
    assert (code, out) == (0, "done\n") and order == [("recorded", False, True)] and marker.exists()


def test_a_conductor_that_dies_before_recording_the_process_leaves_a_worker_that_never_ran(tmp_path):
    marker = tmp_path / "ran"
    script = ("import os, sys\nfrom conductor.live import run_worker\n"
              f"run_worker('touch \"{marker}\"', {{}}, 10, lambda pid: (print(pid, flush=True), os._exit(9)))\n")
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 9
    pid = int(proc.stdout.strip())
    for _ in range(150):
        if not alive(pid):
            break
        time.sleep(0.1)
    assert not alive(pid) and not marker.exists()  # its shell gave up when the conductor went away


def test_a_record_with_no_process_is_a_worker_that_never_ran_and_is_still_not_sent_twice(rig):
    r = rig({"atlas#3": {}})
    (r.tmp / "journal.json").write_text(json.dumps({"applied": {}, "events": [], "tracked": ["atlas#3"], "inflight": {
        "4:c": {"role": "fixer", "pr": "atlas#3", "pid": 0, "born": "", "at": 0, "head": sha("atlas#3")}}}))
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="4:c")
    assert "what it did is unknown" in got["handback"] and got["head_after"] == sha("atlas#3")


@pytest.mark.parametrize("death", ["kill -9 $$", "kill -TERM $$", "sh -c 'kill -9 $$' || exit $?"])
def test_a_fixer_killed_by_a_signal_is_cut_off_and_not_sent_again(rig, capsys, death):
    r = rig({"atlas#3": {"defects": ["x"]}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", blocking=["x"])
    marks = r.tmp / "marks"
    dying = f'echo start >> "{marks}"; {death}; echo survived >> "{marks}"'
    assert r.run("--fixer-cmd", dying, "--reviewer-cmd", str(FAKES / "reviewer"), "--unattended-merges") == 2
    assert "killed by a signal" in capsys.readouterr().err
    kept = json.loads((r.sd / "threads" / "t.world.json").read_text())
    assert [m["role"] for m in kept["inflight"].values()] == ["fixer"]
    r.set("atlas#3", head=sha("it had pushed"), defects=[])
    assert r.resume() == 0
    assert "what it did is unknown" in capsys.readouterr().out and marks.read_text() == "start\n"


def test_setting_the_process_to_none_by_hand_ends_in_unknown_and_not_in_a_second_fixer(rig):
    r = rig({"atlas#3": {}})
    me = os.getpid()
    mark = {"role": "fixer", "pr": "atlas#3", "pid": me, "at": 0, "head": "x"}  # a live process, no start time
    (r.tmp / "journal.json").write_text(json.dumps({"applied": {}, "events": [], "tracked": ["atlas#3"],
                                                    "inflight": {"4:c": mark}}))
    with pytest.raises(RuntimeError, match="set that entry's `pid` to 0"):
        r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="4:c")
    saved = journal(r)
    saved["inflight"]["4:c"]["pid"] = 0  # what the message says to do
    (r.tmp / "journal.json").write_text(json.dumps(saved))
    got = r.world(fixer_cmd="true", worker=never).fix("atlas#3", "x", op="4:c")
    assert "what it did is unknown" in got["handback"]


def test_reviews_on_file_for_a_pull_request_outside_the_run_are_not_brought_into_it(rig):
    r = rig({"atlas#3": {}, "birch#4": {}}, ledger=ORDERED)
    r.file_review("atlas#3", 1, "APPROVE")
    r.file_review("birch#4", 1, "APPROVE")
    sd = threads.state_dir(r.sd)
    threads.save_meta(sd, "t", {"kind": "live", "pipeline_dir": str(r.pdir), "owner": "octo",
                                "repos": ["atlas", "birch"], "model": "reference", "reviewer_cmd": "",
                                "fixer_cmd": "", "unattended": True, "wait_seconds": 0, "worker_timeout": 60,
                                "prs": ["birch#4"], "max_steps": 12, "guards": True})
    seed = threads.first_input(threads.open_run(sd, "t"))["prs"]
    assert seed["atlas#3"]["reviews"] == [] and seed["atlas#3"]["hold"] == "outside"
    assert [rv["verdict"] for rv in seed["birch#4"]["reviews"]] == ["APPROVE"]


def test_a_tracked_key_that_is_out_of_scope_is_still_marked_outside(rig):
    r = rig({"atlas#3": {"state": "CLOSED"}, "birch#4": {}})
    (r.tmp / "journal.json").write_text(json.dumps({"applied": {}, "events": [], "tracked": ["atlas#3"],
                                                    "inflight": {}}))  # a journal that tracks what `only` excludes
    snap = r.world(only=["birch#4"]).snapshot()
    assert snap["atlas#3"]["outside"] is True and "outside" not in snap["birch#4"]
