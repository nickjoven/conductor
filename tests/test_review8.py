"""Regressions for what the eighth independent review found in the fixes for
the seventh: scope that a close and reopen undid, workers cut off by Ctrl-C
or a time limit, a ledger read once per process, and tests that passed with
the thing they were named for removed."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conductor import cli as cli_mod
from conductor import guards, threads
from conductor.cli import main
from conductor.deciders import ReferenceDecider
from conductor.graph import build_graph, refresh
from conductor.live import alive, born, run_worker
from conductor.models import Policy, new_pr
from conductor.run import config_for, drive
from conductor.world import SimPR, SimWorld
from test_live import FAKES, POLICY, Rig, review_text, sha  # noqa: F401

ORDERED = ("<!-- conductor-policy\nconvention: atlas squash\nconvention: birch merge\n"
           "order: atlas#3 birch#4\n-->\n")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return lambda prs, **kw: Rig(tmp_path, monkeypatch, prs, **kw)


def acted_on(r: Rig, key: str) -> list:
    """Everything the run did to one pull request: merges asked of the forge and workers sent."""
    number = key.split("#")[1]
    repo = f"octo/{key.split('#')[0]}"
    merges = [c for c in r.merges() if c[2] == number and repo in c]
    journal = json.loads((r.sd / "threads" / "t.world.json").read_text())
    return merges + [e for e in journal["events"] if e["pr"] == key and e["kind"] in ("review", "fix", "merge")]


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# --- 1. scope survives whatever the forge does ---------------------------------------

def test_a_hold_outlives_a_close_and_reopen():
    outside = threads.outside_run("atlas#3", {"repo": "atlas", "number": 3, "state": "open", "head": "a" * 40})
    owner = {**new_pr("birch#4", {"repo": "birch", "number": 4, "head": "b" * 40}), "state": "held", "hold": "owner"}
    old = {**new_pr("cedar#5", {"repo": "cedar", "number": 5, "head": "c" * 40}), "state": "held"}  # no hold field
    prs = {"atlas#3": outside, "birch#4": owner, "cedar#5": old}
    view = lambda state: {k: {"repo": p["repo"], "number": p["number"], "state": state, "head": p["head"]}  # noqa: E731
                          for k, p in prs.items()}
    refresh(prs, view("closed"))
    assert {p["state"] for p in prs.values()} == {"closed"}
    refresh(prs, view("open"))
    assert {p["state"] for p in prs.values()} == {"held"}  # reopened: still not to be touched
    assert prs["atlas#3"]["hold"] == "outside" and prs["cedar#5"]["hold"] == "owner"


def test_the_guard_refuses_any_action_on_a_pull_request_outside_the_run_whatever_its_state():
    pr = threads.outside_run("atlas#3", {"repo": "atlas", "number": 3, "state": "open", "head": "a" * 40,
                                         "ci": "passing"})
    pr["state"] = "open"  # even if some path were to lose the held state
    policy = Policy(merge_conventions={"atlas": "squash"})
    for tool, args in (("merge_pr", {"pr": "atlas#3", "method": "squash"}),
                       ("dispatch_reviewer", {"pr": "atlas#3"}),
                       ("dispatch_fixer", {"pr": "atlas#3", "instructions": "x"}),
                       ("escalate_to_owner", {"pr": "atlas#3", "question": "q", "context": "c"})):
        why = guards.check(tool, args, {"atlas#3": pr}, policy)
        assert why and why[0].startswith("out-of-scope"), tool


def test_the_live_world_itself_refuses_to_act_outside_its_scope(rig):
    r = rig({"atlas#3": {}, "birch#4": {}})
    world = r.world(only=["birch#4"], reviewer_cmd=str(FAKES / "reviewer"), fixer_cmd=str(FAKES / "fixer"))
    got = world.merge("atlas#3", "squash", r.pr("atlas#3")["head"], op="1:a")
    assert got == {"merged": False, "reason": "atlas#3 is outside this run"} and r.merges() == []
    with pytest.raises(RuntimeError, match="outside this run"):
        world.review("atlas#3", "", 1, op="2:b")
    with pytest.raises(RuntimeError, match="outside this run"):
        world.fix("atlas#3", "x", op="3:c")
    assert r.pr("atlas#3")["head"] == sha("atlas#3")


def test_a_run_limited_by_prs_never_acts_on_a_predecessor_that_is_closed_and_reopened(rig, capsys):
    r = rig({"atlas#3": {}, "birch#4": {}}, ledger=ORDERED)
    r.file_review("birch#4", 1, "APPROVE")
    assert r.run("--prs", "birch#4", "--unattended-merges", "--reviewer-cmd", str(FAKES / "reviewer")) == 0
    assert "PAUSED for the owner (escalation)" in capsys.readouterr().out  # birch#4 waits on atlas#3
    r.set("atlas#3", state="CLOSED")
    r.resume("--continue")
    r.set("atlas#3", state="OPEN")
    r.resume("--continue")
    out = capsys.readouterr().out
    assert acted_on(r, "atlas#3") == [] and "pr='atlas#3'" not in out
    assert r.pr("atlas#3")["state"] == "OPEN" and r.pr("birch#4")["state"] == "OPEN"
    assert threads.peek(threads.state_dir(r.sd), "t")["values"]["prs"]["atlas#3"]["state"] == "held"


def test_a_predecessor_closed_and_reopened_between_two_waits_stays_outside(rig, capsys):
    r = rig({"atlas#3": {}, "birch#4": {"checks": "PENDING"}}, ledger=ORDERED)
    r.file_review("birch#4", 1, "APPROVE")
    sd = threads.state_dir(r.sd)
    meta = {"kind": "live", "pipeline_dir": str(r.pdir), "owner": "octo", "repos": ["atlas", "birch"],
            "model": "reference", "reviewer_cmd": str(FAKES / "reviewer"), "fixer_cmd": "", "unattended": True,
            "wait_seconds": 0, "worker_timeout": 60, "prs": ["birch#4"], "max_steps": 12, "guards": True}
    threads.save_meta(sd, "t", meta)
    run = threads.open_run(sd, "t")
    looks, real = [0], run.world.snapshot

    def snapshot():
        looks[0] += 1
        if looks[0] == 3:
            r.set("atlas#3", state="CLOSED")
        if looks[0] == 4:
            r.set("atlas#3", state="OPEN")
            r.set("birch#4", checks="SUCCESS")
        return real()
    run.world.snapshot = snapshot
    state = drive(run.graph, run.config, threads.first_input(run))
    assert looks[0] >= 4 and acted_on(r, "atlas#3") == [] and r.merges() == []
    assert [e["kind"] for e in state["log"] if e["kind"] == "wait"]  # it did wait while the checks ran
    assert state["prs"]["atlas#3"]["state"] == "held" and state["prs"]["atlas#3"]["hold"] == "outside"
    assert state["__interrupt__"][0].value["kind"] == "escalation"  # birch#4 cannot go first: the owner is asked


def test_a_pull_request_the_owner_held_is_not_picked_up_again_after_a_reopen(tmp_path, capsys):
    main(["sim", "round_cap", "--thread", "b", "--state-dir", str(tmp_path)])
    prs = threads.peek(threads.state_dir(tmp_path), "b")["values"]["prs"]
    assert prs["birch#11"]["state"] == "held" and prs["birch#11"]["hold"] == "owner"
    snap = {"birch#11": {"repo": "birch", "number": 11, "state": "closed", "head": prs["birch#11"]["head"]}}
    refresh(prs, snap)
    refresh(prs, {"birch#11": {**snap["birch#11"], "state": "open"}})
    assert guards.check("dispatch_reviewer", {"pr": "birch#11"}, prs, Policy()) == [
        "birch#11 is held; nothing more may be done to it"]


# --- 4. no ledger row is taken on trust -----------------------------------------------

STALE_ROW = ORDERED + "\n| PR | Branch | State |\n|---|---|---|\n| atlas #3 | feature | merged |\n"


def run_on(r: Rig, repos: str, *extra: str) -> int:
    return main(["run", "--pipeline-dir", str(r.pdir), "--repos", repos, "--execute", "--wait-seconds", "0",
                 "--thread", "t", "--state-dir", str(r.sd), *extra])


def test_a_predecessor_in_a_repo_the_run_was_not_given_is_still_read_from_the_forge(rig, capsys):
    r = rig({"atlas#3": {}, "birch#4": {}}, ledger=STALE_ROW)  # the row says merged, the forge says open
    r.file_review("birch#4", 1, "APPROVE")
    assert run_on(r, "birch", "--unattended-merges") == 0
    out = capsys.readouterr().out
    assert r.merges() == [] and "atlas#3 [held]" in out


def test_a_predecessor_the_forge_cannot_show_stays_unknown_whatever_its_ledger_row_says(rig, capsys):
    ledger = STALE_ROW.replace("atlas#3", "atlas#33").replace("atlas #3", "atlas #33")
    r = rig({"birch#4": {}}, ledger=ledger)
    r.file_review("birch#4", 1, "APPROVE")
    assert run_on(r, "birch", "--unattended-merges") == 0
    assert r.merges() == [] and "PAUSED for the owner" in capsys.readouterr().out
    assert main(["plan", "--pipeline-dir", str(r.pdir), "--repos", "birch", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["proposed"]["tool"] != "merge_pr"


def test_a_predecessor_the_forge_shows_as_merged_lets_the_next_one_through(rig, capsys):
    r = rig({"atlas#3": {"state": "MERGED"}, "birch#4": {}}, ledger=ORDERED)  # and no ledger row at all
    r.file_review("birch#4", 1, "APPROVE")
    assert run_on(r, "birch", "--unattended-merges") == 0
    assert [c[2] for c in r.merges()] == ["4"]


# --- 3. the ledger as it is when the merge is made ---------------------------------------

def test_a_policy_block_removed_while_the_process_runs_is_seen_at_merge_time(rig):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    sd = threads.state_dir(r.sd)
    meta = {"kind": "live", "pipeline_dir": str(r.pdir), "owner": "octo", "repos": ["atlas"],
            "model": "reference", "reviewer_cmd": "", "fixer_cmd": "", "unattended": True, "wait_seconds": 0,
            "worker_timeout": 60, "prs": [], "max_steps": 12, "guards": True}
    threads.save_meta(sd, "t", meta)
    run = threads.open_run(sd, "t")
    first = threads.first_input(run)
    looks, real = [0], run.world.snapshot

    def snapshot():
        looks[0] += 1
        if looks[0] == 2:  # the first look is the conductor's, before it proposes; the second is the merge node's
            (r.pdir / "LEDGER.md").write_text("# Ledger\n\nNo policy block any more.\n")
        return real()
    run.world.snapshot = snapshot
    state = drive(run.graph, run.config, first)
    blocked = [e for e in state["log"] if e["kind"] == "blocked"]
    assert blocked and blocked[0]["at"] == "merge" and blocked[0]["why"][0].startswith("owner-needed")
    assert r.merges() == []
    question = state["__interrupt__"][0].value  # proposed again, and now the owner is asked
    assert question["kind"] == "merge" and "policy" in question["reason"]


def test_a_policy_block_removed_while_a_reviewer_works_pauses_the_merge(rig, capsys):
    r = rig({"atlas#3": {}})
    drop = f'printf "# Ledger\\n" > "{r.pdir / "LEDGER.md"}"; {FAKES / "reviewer"}'
    assert r.run("--reviewer-cmd", drop, "--unattended-merges") == 0
    assert r.merges() == [] and "PAUSED for the owner (merge)" in capsys.readouterr().out


def test_the_merge_time_check_also_holds_a_run_to_the_owner_approving_every_merge():
    policy = Policy(merge_conventions={"atlas": "squash"})

    class Shifting(SimWorld):
        def snapshot(self):
            snap = super().snapshot()
            self.looks = getattr(self, "looks", 0) + any(e["kind"] == "review" for e in self.events)
            if self.looks == 2:  # the look the merge node takes
                policy.owner_approves_merges = True
            return snap

    world = Shifting([SimPR("atlas", 1)], policy)
    state = drive(build_graph(world, ReferenceDecider(), policy, checkpointer=InMemorySaver()), config_for("t"))
    blocked = [e for e in state["log"] if e["kind"] == "blocked"]
    assert [e["why"][0] for e in blocked] == ["owner-needed: the owner approves every merge"]
    assert world.count("merge") == 0 and state["__interrupt__"][0].value["kind"] == "merge"


def test_the_owners_yes_does_not_carry_over_to_a_head_pushed_after_it(rig, capsys):
    r = rig({"atlas#3": {}})
    asked, pushed = "d2ff6a7" + "9" * 33, "d2ff6a7" + "5" * 33
    r.set("atlas#3", head=asked)
    r.file_review("atlas#3", 1, "APPROVE", head="d2ff6a7")  # a prefix both heads share, so the review is not stale
    assert r.run() == 0  # the owner approves every merge: paused, asking about `asked`
    assert asked in capsys.readouterr().out
    qid = threads.peek(threads.state_dir(r.sd), "t")["question_id"]
    r.set("atlas#3", head=pushed)
    r.resume("--question", qid, "--approve")
    out = capsys.readouterr().out
    assert r.merges() == [] and "owner-needed" in out
    assert pushed in out and "PAUSED for the owner (merge)" in out  # asked again, about the new head


# --- 2. a worker that was cut off ----------------------------------------------------------

def test_the_real_worker_runner_journals_the_worker_as_out_with_its_process(rig):
    r = rig({"atlas#3": {}})
    seen = r.tmp / "seen.json"
    world = r.world(reviewer_cmd=f'cp "{r.tmp / "journal.json"}" "{seen}"; echo $$ > "{r.tmp / "pid"}"; '
                                 f'exec {FAKES / "reviewer"}')
    world.snapshot()
    world.review("atlas#3", "", 1, op="1:a")
    [mark] = json.loads(seen.read_text())["inflight"].values()  # what the journal said while it ran
    assert mark["role"] == "reviewer" and mark["pr"] == "atlas#3"
    assert mark["pid"] == int((r.tmp / "pid").read_text()) and mark["born"]
    assert json.loads((r.tmp / "journal.json").read_text())["inflight"] == {}  # and once its result was kept


def test_a_fixer_that_runs_past_its_time_is_stopped_and_never_sent_again(rig, capsys):
    r = rig({"atlas#3": {"defects": ["x"]}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", blocking=["x"])
    marks = r.tmp / "marks"
    slow = f'echo start >> "{marks}"; sleep 4; echo pushed >> "{marks}"'
    began = time.time()
    assert r.run("--fixer-cmd", slow, "--reviewer-cmd", str(FAKES / "reviewer"), "--unattended-merges",
                 "--worker-timeout", "1") == 2
    assert time.time() - began < 3.5  # it did not wait for the fixer to end by itself
    assert "did not finish within 1s and was stopped" in capsys.readouterr().err
    [mark] = json.loads((r.sd / "threads" / "t.world.json").read_text())["inflight"].values()
    assert mark["role"] == "fixer" and mark["pid"] > 0 and not alive(mark["pid"], mark["born"])
    # Say it had pushed before it was stopped. (With the head unchanged the conductor would, reasonably,
    # decide on a new fix, which is a new dispatch and not this one sent again.)
    r.set("atlas#3", head=sha("pushed before the stop"), defects=[])
    assert r.resume() == 0
    out = capsys.readouterr().out
    time.sleep(3.2)  # past when the first fixer would have written its second line
    assert marks.read_text() == "start\n"  # one fixer started, it was stopped, and no other was sent
    assert "what it did is unknown" in out
    journal = json.loads((r.sd / "threads" / "t.world.json").read_text())
    assert [e["kind"] for e in journal["events"] if e["kind"] not in ("owner",)][:3] == [
        "worker_lost", "fix_unknown", "review"] and journal["inflight"] == {}


def test_a_worker_and_what_it_started_are_stopped_at_the_time_limit(tmp_path):
    marker = tmp_path / "late"
    began = time.time()
    with pytest.raises(RuntimeError, match="was stopped"):
        run_worker(f'(sleep 2; touch "{marker}") & sleep 30; true', {"CONDUCTOR_ROLE": "fixer"}, 0.5)
    assert time.time() - began < 5
    time.sleep(2.3)
    assert not marker.exists()  # the background child was in the worker's group and went with it


def test_an_interrupt_stops_the_worker_and_leaves_it_recorded_as_out(rig):
    r = rig({"atlas#3": {}})
    marks = r.tmp / "marks"
    world = r.world(fixer_cmd=f'echo start >> "{marks}"; sleep 3; echo pushed >> "{marks}"')
    world.snapshot()
    timer = threading.Timer(0.6, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            world.fix("atlas#3", "fix it", op="4:c")
    finally:
        timer.cancel()
    [mark] = json.loads((r.tmp / "journal.json").read_text())["inflight"].values()
    assert mark["pid"] > 0 and not alive(mark["pid"], mark["born"])  # recorded, and no longer running
    again = r.world(fixer_cmd=f'echo start >> "{marks}"')
    got = again.fix("atlas#3", "fix it", op="4:c")
    time.sleep(2.6)
    assert "what it did is unknown" in got["handback"] and marks.read_text() == "start\n"


def test_a_result_that_was_not_journalled_is_not_a_reason_to_send_the_fixer_again(rig):
    """The fixer finished and pushed, and the conductor failed before it could
    write that down (here: the forge did not answer the look that follows)."""
    r = rig({"atlas#3": {"defects": ["x"]}})
    world = r.world(fixer_cmd=str(FAKES / "fixer"))
    world.snapshot()
    real, views = world.runner, [0]

    def flaky(args):
        if args[:2] == ["pr", "view"]:
            views[0] += 1
            if views[0] == 2:
                raise RuntimeError("gh pr view failed: timeout")
        return real(args)
    world.runner = flaky
    with pytest.raises(RuntimeError, match="timeout"):
        world.fix("atlas#3", "fix it", op="4:c")
    pushed = r.pr("atlas#3")["head"]
    assert pushed != sha("atlas#3") and len(r.forge()["instructions"]) == 1
    again = r.world(fixer_cmd=str(FAKES / "fixer"))
    got = again.fix("atlas#3", "fix it", op="4:c")
    assert len(r.forge()["instructions"]) == 1 and r.pr("atlas#3")["head"] == pushed  # not sent again
    assert got["head_before"] == sha("atlas#3") and got["head_after"] == pushed


def test_a_fixer_that_fails_outright_is_reported_and_is_sent_again_only_by_continuing(rig, capsys):
    r = rig({"atlas#3": {"defects": ["x"]}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", blocking=["x"])
    marks = r.tmp / "marks"
    failing = f'echo start >> "{marks}"; echo "no credentials" >&2; exit 1'
    assert r.run("--fixer-cmd", failing, "--reviewer-cmd", str(FAKES / "reviewer")) == 2
    assert "the fixer command for atlas#3 exited 1: no credentials" in capsys.readouterr().err
    assert json.loads((r.sd / "threads" / "t.world.json").read_text())["inflight"] == {}  # it reported
    assert r.resume() == 2 and marks.read_text() == "start\nstart\n"  # the owner continued, knowing it failed


def test_a_lost_reviewer_is_looked_for_before_another_is_sent(rig):
    r = rig({"atlas#3": {}})
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    journal = r.tmp / "journal.json"
    try:
        journal.write_text(json.dumps({"applied": {}, "events": [], "tracked": ["atlas#3"], "inflight": {
            "2:b": {"role": "reviewer", "pr": "atlas#3", "pid": sleeper.pid, "born": born(sleeper.pid), "at": 0}}}))
        with pytest.raises(RuntimeError, match="still running"):
            r.world(reviewer_cmd=str(FAKES / "reviewer")).review("atlas#3", "", 1, op="2:b")
        assert list((r.pdir / "reviews").iterdir()) == []
    finally:
        sleeper.kill()
        sleeper.wait()
    world = r.world(reviewer_cmd=str(FAKES / "reviewer"))
    world.review("atlas#3", "", 1, op="2:b")
    assert [e["kind"] for e in world.events] == ["worker_lost", "review"]


def test_a_process_id_that_has_passed_to_another_process_does_not_wedge_the_run(rig):
    r = rig({"atlas#3": {}})
    me = os.getpid()  # alive, and not the fixer
    assert born(me) and alive(me, born(me)) and not alive(me, "1") and not alive(0) and not alive(dead_pid())
    (r.tmp / "journal.json").write_text(json.dumps({"applied": {}, "events": [], "tracked": ["atlas#3"], "inflight": {
        "4:c": {"role": "fixer", "pr": "atlas#3", "pid": me, "born": "1", "at": 0, "head": "x"}}}))
    got = r.world(fixer_cmd="true", worker=lambda *a, **k: pytest.fail("sent")).fix("atlas#3", "x", op="4:c")
    assert "what it did is unknown" in got["handback"]
    (r.tmp / "journal.json").write_text(json.dumps({"applied": {}, "events": [], "tracked": ["atlas#3"], "inflight": {
        "4:c": {"role": "fixer", "pr": "atlas#3", "pid": me, "at": 0, "head": "x"}}}))  # no start time on record
    with pytest.raises(RuntimeError, match="remove this entry from `inflight`"):
        r.world(fixer_cmd="true").fix("atlas#3", "x", op="4:c")


def test_a_command_that_cannot_start_leaves_nothing_recorded_as_out(rig):
    r = rig({"atlas#3": {}})
    world = r.world(fixer_cmd="true", worker=run_worker)
    world.snapshot()
    with pytest.raises(RuntimeError, match="could not be started"):
        world._dispatch("4:c", "fixer", "atlas#3", "true", {"BAD\x00KEY": "x"})
    assert world.inflight == {}


# --- the lock, and which question an answer is for ---------------------------------------------

def test_sim_and_run_hold_the_run_while_they_drive_it(rig, tmp_path, monkeypatch, capsys):
    real, seen = cli_mod.drive, []

    def watching(graph, config, *a, **k):
        thread = config["configurable"]["thread_id"]
        sd = next(p for p in (tmp_path / "simstate", tmp_path / "state") if (p / "threads" / f"{thread}.json").exists())
        seen.append((thread, threads.running(sd, thread)))
        return real(graph, config, *a, **k)
    monkeypatch.setattr(cli_mod, "drive", watching)
    assert main(["sim", "round_cap", "--pause", "--thread", "s", "--state-dir", str(tmp_path / "simstate")]) == 0
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    assert r.run() == 0
    assert seen == [("s", True), ("t", True)]
    assert not threads.running(tmp_path / "simstate", "s") and not threads.running(threads.state_dir(r.sd), "t")


def test_asking_whether_a_run_is_being_driven_never_looks_like_driving_it(tmp_path):
    main(["sim", "round_cap", "--pause", "--thread", "b", "--state-dir", str(tmp_path)])
    sd = threads.state_dir(tmp_path)
    seen, stop = [], threading.Event()

    def probe():
        while not stop.is_set():
            seen.append(threads.running(sd, "b"))
    readers = [threading.Thread(target=probe) for _ in range(4)]
    for t in readers:
        t.start()
    try:
        for _ in range(40):
            with threads.hold(sd, "b"):  # a driver gets in although readers keep asking
                pass
        time.sleep(0.05)
        seen.clear()
        time.sleep(0.2)
        quiet = list(seen)
    finally:
        stop.set()
        for t in readers:
            t.join()
    assert quiet and not any(quiet)  # with nobody driving, no reader ever saw `running`


def test_a_question_id_names_the_run_and_the_step_as_well_as_the_question():
    q = {"kind": "merge", "pr": "atlas#3", "method": "squash", "head": "a" * 40}
    ids = {threads.question_id(q, 3, "a"), threads.question_id(q, 4, "a"), threads.question_id(q, 3, "b"),
           threads.question_id({**q, "head": "b" * 40}, 3, "a")}
    assert len(ids) == 4
    assert threads.question_id({**q, "answer_with": "x"}, 3, "a") == threads.question_id(q, 3, "a")


def test_two_runs_asking_the_same_thing_do_not_share_a_question_id(tmp_path, capsys):
    for name in ("a", "b"):
        main(["sim", "round_cap", "--pause", "--thread", name, "--state-dir", str(tmp_path)])
    sd = threads.state_dir(tmp_path)
    ida, idb = threads.peek(sd, "a")["question_id"], threads.peek(sd, "b")["question_id"]
    assert ida != idb
    assert main(["resume", "b", "--question", ida, "--hold", "--state-dir", str(tmp_path)]) == 2
    assert threads.peek(sd, "b")["state"] == "waiting"


def test_on_a_live_run_an_answer_must_name_its_question(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    r.run()
    capsys.readouterr()
    assert main(["resume", "t", "--approve", "--state-dir", str(r.sd)]) == 2
    err = capsys.readouterr().err
    qid = threads.peek(threads.state_dir(r.sd), "t")["question_id"]
    assert "must name the question" in err and f"--question {qid}" in err and r.merges() == []
    assert main(["resume", "t", "--question", qid, "--approve", "--state-dir", str(r.sd)]) == 0
    assert len(r.merges()) == 1


def mcp(sd, tool, args, allow=True):
    pytest.importorskip("mcp")
    from mcp.client.client import Client

    from conductor.mcp_server import build

    async def go():
        async with Client(build(sd, allow_answers=allow)) as client:
            return await client.call_tool(tool, args)
    return asyncio.run(go())


def test_the_mcp_answer_tool_takes_no_answer_without_a_question_id(tmp_path):
    main(["sim", "owner_condition", "--pause", "--thread", "a", "--state-dir", str(tmp_path)])
    sd = threads.state_dir(tmp_path)
    for args in ({"thread": "a", "answer": "approve"}, {"thread": "a", "question_id": "", "answer": "approve"}):
        got = mcp(sd, "answer_owner_question", args)
        assert got.is_error and threads.peek(sd, "a")["state"] == "waiting", args
    assert "question_id is required" in got.content[0].text


def test_the_mcp_plan_tool_checks_names_before_they_reach_gh(rig):
    r = rig({"atlas#3": {}})
    for owner, repos in (("../../x", "atlas"), ("octo", "--flag"), ("octo", "atlas,../y")):
        got = mcp(threads.state_dir(r.sd), "plan", {"pipeline_dir": str(r.pdir), "owner": owner, "repos": repos})
        assert got.is_error and "not a GitHub owner or repo name" in got.content[0].text
    assert r.forge().get("calls", []) == []


# --- a round past what a file name carries ---------------------------------------------------

def test_a_round_number_no_review_file_can_carry_stops_the_run_and_files_nothing(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 999, "REQUEST_CHANGES", head=sha("old"), blocking=["x"])
    assert r.run("--reviewer-cmd", str(FAKES / "reviewer"), "--unattended-merges") == 2
    assert "round 1000 is past what a review file name can carry" in capsys.readouterr().err
    assert [p.name for p in (r.pdir / "reviews").iterdir()] == ["atlas-3-r999.md"] and r.merges() == []
