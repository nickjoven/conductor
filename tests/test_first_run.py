"""scripts/first-run, driven end to end against a stand-in forge.

The script is what an owner runs for a first live run, so these tests check
what it would do to GitHub: what it creates, that it only ever acts on the
repository it made, and that the merge happens once and only on an answer.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from conductor.live import alive, born

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "first-run"
MARK = "conductor first-run sandbox (safe to delete)"
NOREPLY = "1+octo@users.noreply.github.com"


class Sandbox:
    def __init__(self, tmp: Path, email: str = NOREPLY):
        self.dir = tmp / "records"
        self.gh = tmp / "gh.json"
        self.gh.write_text(json.dumps({"login": "octo", "prs": {}}))
        self.env = {**os.environ, "CONDUCTOR_GH": str(ROOT / "tests" / "fakes" / "gh_sandbox"),
                    "FAKE_GH_STATE": str(self.gh), "CONDUCTOR_FIRST_RUN_DIR": str(self.dir),
                    "GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "user.name", "GIT_CONFIG_VALUE_0": "Octo",
                    "GIT_CONFIG_KEY_1": "user.email", "GIT_CONFIG_VALUE_1": email}
        for name in ("MODEL", "REVIEWER_CMD", "FIXER_CMD", "CONDUCTOR_STATE"):
            self.env.pop(name, None)

    def run(self, *args: str, typed: str = "", **env: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(SCRIPT), *args], input=typed, text=True, capture_output=True,
                              env={**self.env, **env}, timeout=120)

    def forge(self) -> dict:
        return json.loads(self.gh.read_text())

    def calls(self, *head: str) -> list[list[str]]:
        return [c for c in self.forge().get("calls", []) if c[:len(head)] == list(head)]

    def edit(self, change) -> None:
        state = self.forge()
        change(state)
        self.gh.write_text(json.dumps(state))

    def question(self, answer: str = "approve") -> str:
        """The id of the open question, as the script's own status names it."""
        out = self.run().stdout
        return out.split(f"scripts/first-run {answer} ")[1].split()[0]


@pytest.fixture
def box(tmp_path):
    return Sandbox(tmp_path)


def made(box) -> Sandbox:
    done = box.run("setup", typed="conductor-sandbox\n")
    assert done.returncode == 0, done.stderr
    return box


def test_setup_makes_one_private_marked_repository_with_one_pull_request(box):
    made(box)
    forge = box.forge()
    assert list(forge["repos"]) == ["octo/conductor-sandbox"]
    repo = forge["repos"]["octo/conductor-sandbox"]
    assert repo["private"] and repo["description"] == MARK
    assert list(forge["prs"]) == ["octo/conductor-sandbox#1"]
    pr = forge["prs"]["octo/conductor-sandbox#1"]
    assert pr["branch"] == "first-run" and pr["head"] == repo["branches"]["first-run"] != repo["branches"]["main"]
    assert (box.dir / "sandbox").read_text() == "octo\nconductor-sandbox\n1\n"
    assert "convention: conductor-sandbox squash" in (box.dir / "pipeline" / "LEDGER.md").read_text()


def test_the_commit_setup_writes_carries_only_the_noreply_address(box):
    made(box)
    assert box.forge()["repos"]["octo/conductor-sandbox"]["emails"] == [NOREPLY, NOREPLY]


def test_setup_will_not_write_another_address_into_a_commit(tmp_path):
    box = Sandbox(tmp_path, email="someone@example.com")
    done = box.run("setup", typed="conductor-sandbox\n")
    assert done.returncode == 1 and "noreply" in done.stderr
    assert box.forge().get("calls", []) == [] and not box.dir.exists()


@pytest.mark.parametrize("typed", ["", "yes\n", "conductor-sandbo\n"])
def test_setup_creates_nothing_until_the_name_is_typed(box, typed):
    done = box.run("setup", typed=typed)
    assert done.returncode == 1 and "not confirmed" in done.stderr
    assert box.calls("repo", "create") == [] and not box.forge().get("repos") and not box.dir.exists()
    assert all(call[:2] == ["repo", "view"] or call[:2] == ["api", "user"] for call in box.forge().get("calls", []))


def test_a_second_setup_is_refused_while_a_sandbox_is_on_record(box):
    made(box)
    again = box.run("setup", "other", typed="other\n")
    assert again.returncode == 1 and "already a sandbox" in again.stderr
    assert list(box.forge()["repos"]) == ["octo/conductor-sandbox"]


def test_plan_reads_and_changes_nothing(box):
    made(box)
    before = box.forge()
    done = box.run("plan")
    assert done.returncode == 0, done.stderr
    after = box.forge()
    assert after["prs"] == before["prs"] and after["repos"] == before["repos"]
    assert box.calls("pr", "merge") == [] and not list((box.dir / "pipeline" / "reviews").iterdir())


def test_go_reviews_and_stops_at_the_merge_question_without_merging(box):
    made(box)
    done = box.run("go")
    assert done.returncode == 0, done.stderr
    assert "PAUSED for the owner (merge)" in done.stdout
    assert box.calls("pr", "merge") == []
    review = (box.dir / "pipeline" / "reviews" / "conductor-sandbox-1-r1.md").read_text()
    head = box.forge()["prs"]["octo/conductor-sandbox#1"]["head"]
    assert f"head: {head}" in review and "It read nothing" in review
    lint = subprocess.run(["uv", "run", "--quiet", "--project", str(ROOT), "conductor", "lint",
                           str(box.dir / "pipeline")], text=True, capture_output=True, env=box.env)
    assert lint.returncode == 0, lint.stdout + lint.stderr


def test_approve_merges_once_pinned_to_the_reviewed_head(box):
    made(box)
    box.run("go")
    head = box.forge()["prs"]["octo/conductor-sandbox#1"]["head"]
    done = box.run("approve", box.question())
    assert done.returncode == 0, done.stdout + done.stderr
    assert box.calls("pr", "merge") == [["pr", "merge", "1", "--repo", "octo/conductor-sandbox", "--squash",
                                         "--match-head-commit", head]]
    assert box.forge()["prs"]["octo/conductor-sandbox#1"]["state"] == "MERGED"
    box.run("go")
    assert len(box.calls("pr", "merge")) == 1


def test_deny_merges_nothing(box):
    made(box)
    box.run("go")
    done = box.run("deny", box.question(), "not today")
    assert done.returncode == 0, done.stdout + done.stderr
    assert box.calls("pr", "merge") == []
    assert box.forge()["prs"]["octo/conductor-sandbox#1"]["state"] == "OPEN"


def test_an_answer_must_name_the_open_question(box):
    made(box)
    box.run("go")
    assert box.run("approve").returncode == 1
    box.run("approve", "deadbeef")
    assert box.calls("pr", "merge") == []


@pytest.mark.parametrize("change", [
    lambda repo: repo.update(description="A real project"),
    lambda repo: repo.update(private=False),
])
def test_nothing_acts_on_a_repository_the_script_did_not_make(box, change):
    made(box)
    box.run("go")
    question = box.question()
    box.edit(lambda state: change(state["repos"]["octo/conductor-sandbox"]))
    for step in (("go",), ("approve", question), ("teardown",)):
        done = box.run(*step, typed="conductor-sandbox\n")
        assert done.returncode == 1 and "not a private repository made by this script" in done.stderr, step
    assert box.calls("pr", "merge") == [] and box.calls("repo", "delete") == []
    assert "octo/conductor-sandbox" in box.forge()["repos"]


def test_a_record_pointed_at_another_repository_is_refused(box):
    made(box)
    box.edit(lambda state: state["repos"].update({"octo/real": {"private": True, "description": "Real work",
                                                               "branches": {}, "emails": []}}))
    box.edit(lambda state: state["prs"].update({"octo/real#7": {"state": "OPEN", "head": "a" * 40, "checks": "NONE"}}))
    (box.dir / "sandbox").write_text("octo\nreal\n7\n")
    assert box.run("go").returncode == 1
    assert box.run("teardown", typed="real\n").returncode == 1
    assert box.calls("pr", "merge") == [] and box.calls("repo", "delete") == []
    assert not list((box.dir / "pipeline" / "reviews").iterdir())


def test_the_stand_in_reviewer_answers_only_for_the_sandbox_pull_request(box):
    made(box)
    env = {"CONDUCTOR_ROUND": "1", "CONDUCTOR_HEAD": "b" * 40}
    other = box.run("_review", CONDUCTOR_REPO="octo/real", CONDUCTOR_NUMBER="1", **env)
    assert other.returncode == 1 and other.stdout == ""
    number = box.run("_review", CONDUCTOR_REPO="octo/conductor-sandbox", CONDUCTOR_NUMBER="2", **env)
    assert number.returncode == 1 and number.stdout == ""
    own = box.run("_review", CONDUCTOR_REPO="octo/conductor-sandbox", CONDUCTOR_NUMBER="1", **env)
    assert own.returncode == 0 and "verdict: APPROVE" in own.stdout


def test_teardown_deletes_the_repository_and_the_records_only_when_the_name_is_typed(box):
    made(box)
    box.run("go")
    refused = box.run("teardown", typed="yes\n")
    assert refused.returncode == 1 and box.calls("repo", "delete") == [] and (box.dir / "sandbox").exists()
    done = box.run("teardown", typed="conductor-sandbox\n")
    assert done.returncode == 0, done.stderr
    assert box.calls("repo", "delete") == [["repo", "delete", "octo/conductor-sandbox", "--yes"]]
    assert box.forge()["repos"] == {} and not box.dir.exists()


def test_teardown_keeps_the_records_when_github_will_not_delete(box):
    made(box)
    box.edit(lambda state: state.update(no_delete=True))
    done = box.run("teardown", typed="conductor-sandbox\n")
    assert done.returncode == 1 and "delete_repo" in done.stderr
    assert (box.dir / "sandbox").exists() and "octo/conductor-sandbox" in box.forge()["repos"]
    local = box.run("teardown", "--local", typed="conductor-sandbox\n")
    assert local.returncode == 0 and not box.dir.exists()
    assert "octo/conductor-sandbox" in box.forge()["repos"]


def test_every_step_but_setup_needs_a_sandbox_on_record(box):
    for step in ("plan", "go", "inbox", "log", "teardown", "_review"):
        done = box.run(step)
        assert done.returncode == 1 and "no sandbox on record" in done.stderr, step
    assert box.forge().get("calls", []) == []


def test_help_and_an_unknown_step(box):
    assert "scripts/first-run setup" in box.run("help").stdout
    assert box.run("merge-everything").returncode == 2


# --- where things stand, and the next command, at every stage --------------------------

UNBROKEN = "conductor resume", "conductor inbox", "--question"   # hints that would not find this run


def test_status_names_the_next_step_at_each_stage_and_changes_nothing(box):
    first = box.run()
    assert first.returncode == 0 and "Nothing is set up yet" in first.stdout
    assert "scripts/first-run setup" in first.stdout and box.forge().get("calls", []) == []

    setup = box.run("setup", typed="conductor-sandbox\n")
    assert "the conductor has not run yet" in setup.stdout and "scripts/first-run go" in setup.stdout
    assert "pull request #1 is open" in box.run("status").stdout

    box.run("go")
    before = {k: box.forge()[k] for k in ("prs", "repos")}
    waiting = box.run().stdout
    assert "waiting for your answer: merge conductor-sandbox#1 by squash" in waiting
    qid = box.question()
    assert f"scripts/first-run approve {qid}" in waiting and f"scripts/first-run deny {qid}" in waiting
    assert {k: box.forge()[k] for k in ("prs", "repos")} == before and box.calls("pr", "merge") == []

    done = box.run("approve", qid)
    assert "pull request #1 is merged" in done.stdout and "Run:      ended" in done.stdout
    assert "scripts/first-run teardown" in done.stdout


def test_status_says_so_when_setup_did_not_finish(box):
    made(box)
    (box.dir / "sandbox").write_text("octo\nconductor-sandbox\n0\n")
    out = box.run().stdout
    assert "Setup did not finish" in out and "scripts/first-run teardown" in out


def test_status_still_answers_when_github_does_not(box):
    made(box)
    out = box.run(CONDUCTOR_GH="/nonexistent/gh")
    assert out.returncode == 0 and "unknown, GitHub did not answer" in out.stdout
    assert "the conductor has not run yet" in out.stdout


def test_every_hint_shown_is_one_of_this_scripts_commands(box):
    """The conductor's own hints say `conductor resume first-run ...`, which
    looks for the run in the default state directory and does not find it."""
    made(box)
    shown = [box.run("plan"), box.run("go"), box.run("inbox"), box.run("log"), box.run("go"),
             box.run("approve", "deadbeef"), box.run("approve")]
    qid = box.question()
    shown += [box.run("approve", qid), box.run("go"), box.run("log"), box.run()]
    for out in shown:
        for broken in UNBROKEN:
            assert broken not in out.stdout + out.stderr, (broken, out.args, out.stdout + out.stderr)
    assert f"scripts/first-run approve {qid}   (or: scripts/first-run deny {qid})" in shown[1].stdout  # go
    assert f"scripts/first-run approve {qid}" in shown[2].stdout  # inbox
    assert len(box.calls("pr", "merge")) == 1


def test_go_on_a_waiting_run_answers_nothing_and_says_what_is_open(box):
    made(box)
    box.run("go")
    again = box.run("go")
    assert again.returncode == 0 and "go does not answer questions" in again.stdout
    assert f"scripts/first-run approve {box.question()}" in again.stdout
    assert box.calls("pr", "merge") == []
    assert len(list((box.dir / "pipeline" / "reviews").iterdir())) == 1  # and no second reviewer was sent


def test_a_hold_or_continue_question_gets_its_own_two_commands(box, tmp_path):
    made(box)
    vague = tmp_path / "vague-reviewer"
    vague.write_text("#!/bin/sh\necho 'Looks fine to me, I think.'\n")
    vague.chmod(0o755)
    out = box.run("go", REVIEWER_CMD=str(vague))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "waiting for your answer: conductor-sandbox#1:" in out.stdout
    qid = box.question("hold")
    assert f"scripts/first-run hold {qid}   (or: scripts/first-run continue {qid})" in out.stdout
    assert f"scripts/first-run continue {qid}" in box.run().stdout
    held = box.run("hold", qid)
    assert held.returncode == 0, held.stdout + held.stderr
    assert box.calls("pr", "merge") == [] and box.forge()["prs"]["octo/conductor-sandbox#1"]["state"] == "OPEN"


@pytest.mark.parametrize("answer", ["continue", "hold", "approve", "deny"])
def test_every_answer_is_checked_against_the_marker(box, tmp_path, answer):
    made(box)
    vague = tmp_path / "vague-reviewer"
    vague.write_text("#!/bin/sh\necho 'Looks fine to me, I think.'\n")
    vague.chmod(0o755)
    box.run("go", REVIEWER_CMD=str(vague))
    qid = box.question("hold")
    box.edit(lambda state: state["repos"]["octo/conductor-sandbox"].update(description="A real project"))
    refused = box.run(answer, qid)
    assert refused.returncode == 1 and "not a private repository made by this script" in refused.stderr
    assert f"scripts/first-run hold {qid}" in box.run().stdout  # the question is still open


# --- what an eleventh review found ---------------------------------------------------

def run_meta(box) -> Path:
    return box.dir / "state" / "threads" / "first-run.json"


@pytest.mark.parametrize("name", ["2026-sandbox", "_sandbox", "Conductor-Sandbox", ".hidden", "a b", "a" * 101])
def test_setup_refuses_a_name_the_conductor_could_not_use_before_anything_exists(box, name):
    """These were accepted, the repository was made, and then every `go`
    failed: the conductor wants a leading letter and writes names in lower
    case."""
    done = box.run("setup", name, typed=f"{name}\n")
    assert done.returncode == 1 and "lower-case letter first" in done.stderr
    assert box.forge().get("calls", []) == [] and not box.dir.exists()


def test_setup_leaves_a_repository_that_is_already_there_alone(box):
    box.edit(lambda state: state.update(repos={"octo/conductor-sandbox": {
        "private": True, "description": "Real work", "branches": {}, "emails": []}}))
    done = box.run("setup", typed="conductor-sandbox\n")
    assert done.returncode == 1 and "already exists" in done.stderr
    assert box.calls("repo", "create") == [] and not (box.dir / "sandbox").exists()


def test_setup_creates_nothing_when_it_cannot_keep_a_record(box, tmp_path):
    """The repository used to be made first. With nowhere to write the
    record it was left on GitHub with nothing here knowing of it."""
    (tmp_path / "file").write_text("")
    done = box.run("setup", typed="conductor-sandbox\n", CONDUCTOR_FIRST_RUN_DIR=str(tmp_path / "file" / "records"))
    assert done.returncode == 1
    assert box.calls("repo", "create") == [] and not box.forge().get("repos")


def test_a_create_that_fails_leaves_no_record_of_a_repository_that_is_not_there(box):
    box.edit(lambda state: state.update(fail=[["repo", "create"]]))
    done = box.run("setup", typed="conductor-sandbox\n")
    assert done.returncode == 1 and "nothing was made" in done.stderr
    assert not (box.dir / "sandbox").exists() and "Nothing is set up yet" in box.run().stdout


def test_a_create_that_fails_after_making_the_repository_keeps_the_record_for_teardown(box):
    box.edit(lambda state: state.update(create_fails_late=True))
    done = box.run("setup", typed="conductor-sandbox\n")
    assert done.returncode == 1 and "scripts/first-run teardown" in done.stderr
    assert (box.dir / "sandbox").read_text() == "octo\nconductor-sandbox\n0\n"
    assert "Setup did not finish" in box.run().stdout
    assert box.run("teardown", typed="conductor-sandbox\n").returncode == 0
    assert box.forge()["repos"] == {} and not box.dir.exists()


@pytest.mark.parametrize("call", [["api", "repos/octo/conductor-sandbox/git/refs"], ["pr", "create"]])
def test_a_setup_that_stops_part_way_is_on_record_and_teardown_cleans_it_up(box, call):
    box.edit(lambda state: state.update(fail=[call]))
    assert box.run("setup", typed="conductor-sandbox\n").returncode != 0
    assert (box.dir / "sandbox").read_text() == "octo\nconductor-sandbox\n0\n"  # written by setup, before the failure
    out = box.run().stdout
    assert "Setup did not finish" in out and "scripts/first-run teardown" in out
    assert box.run("go").returncode != 0 and not list((box.dir / "pipeline" / "reviews").iterdir())
    assert box.run("teardown", typed="conductor-sandbox\n").returncode == 0
    assert box.forge()["repos"] == {}


@pytest.mark.parametrize("record", ["-x\nconductor-sandbox\n1\n", "octo\n../real\n1\n", "octo\nconductor-sandbox\n1x\n",
                                    "octo\nConductor-Sandbox\n1\n", "octo\n"])
def test_a_record_that_does_not_read_as_owner_repo_number_stops_every_step(box, record):
    made(box)
    (box.dir / "sandbox").write_text(record)
    for step in (("plan",), ("go",), ("inbox",), ("approve", "deadbeef"), ("teardown",), ("teardown", "--local"), ()):
        done = box.run(*step, typed="conductor-sandbox\n")
        assert done.returncode == 1 and "does not read as owner, repo, number" in done.stderr, step
    assert box.calls("pr", "merge") == [] and box.calls("repo", "delete") == []


@pytest.mark.parametrize("step", [("go", "--help"), ("go", "now"), ("plan", "-h"), ("inbox", "x"), ("log", "x"),
                                  ("status", "x"), ("restart", "x"), ("teardown", "--loca"),
                                  ("teardown", "--local", "x"), ("setup", "a", "b"), ("approve", "id", "note", "x")])
def test_a_step_given_more_than_it_takes_does_nothing(box, step):
    """`go --help` used to run the live step."""
    made(box)
    before = box.forge()["calls"]
    done = box.run(*step, typed="conductor-sandbox\n")
    assert done.returncode == 2 and "scripts/first-run setup [name]" in done.stderr
    assert box.forge()["calls"] == before and not list((box.dir / "pipeline" / "reviews").iterdir())


def test_the_run_is_scoped_to_the_one_pull_request(box):
    made(box)
    box.edit(lambda state: state["prs"].update({"octo/conductor-sandbox#2": {
        "state": "OPEN", "head": "c" * 40, "branch": "other", "checks": "NONE", "title": "not the script's"}}))
    assert box.run("go").returncode == 0
    meta = json.loads(run_meta(box).read_text())
    assert meta["prs"] == ["conductor-sandbox#1"] and meta["repos"] == ["conductor-sandbox"]
    assert meta["unattended"] is False
    assert [p.name for p in (box.dir / "pipeline" / "reviews").iterdir()] == ["conductor-sandbox-1-r1.md"]


@pytest.mark.parametrize("change", [
    lambda meta: meta.update(owner="victim"),
    lambda meta: meta.update(repos=["conductor-sandbox", "real"]),
    lambda meta: meta.update(prs=[]),
    lambda meta: meta.update(prs=["conductor-sandbox#1", "conductor-sandbox#2"]),
    lambda meta: meta.update(unattended=True),
    lambda meta: meta.update(pipeline_dir="/nowhere"),
    lambda meta: meta.update(kind="sim"),
])
def test_a_saved_run_that_is_not_a_run_on_the_sandbox_is_not_acted_on(box, change):
    """The marker check read the sandbox record and the conductor acted on
    what the saved run named. With the saved run's owner changed, `approve`
    passed the check and sent the merge to the other owner's repository."""
    made(box)
    box.run("go")
    qid = box.question()
    head = box.forge()["prs"]["octo/conductor-sandbox#1"]["head"]
    box.edit(lambda state: state["repos"].update({"victim/conductor-sandbox": {
        "private": True, "description": MARK, "branches": {}, "emails": []}}))
    box.edit(lambda state: state["prs"].update({"victim/conductor-sandbox#1": {
        "state": "OPEN", "head": head, "branch": "first-run", "checks": "NONE", "title": "theirs"}}))
    meta = json.loads(run_meta(box).read_text())
    change(meta)
    run_meta(box).write_text(json.dumps(meta))
    for step in (("approve", qid), ("continue", qid), ("deny", qid), ("hold", qid), ("go",)):
        done = box.run(*step)
        assert done.returncode == 1 and "is not a run on octo/conductor-sandbox#1 alone" in done.stderr, step
    assert box.calls("pr", "merge") == []
    assert box.forge()["prs"]["victim/conductor-sandbox#1"]["state"] == "OPEN"


def test_a_worker_command_is_read_when_a_run_starts_and_restart_starts_another(box, tmp_path):
    """A typo in REVIEWER_CMD on the first `go` could not be put right:
    every later `go` carried the same run on with the same command, and said
    only "Next: go"."""
    made(box)
    first = box.run("go", REVIEWER_CMD="no-such-reviewer-command")
    assert first.returncode != 0 and "scripts/first-run restart" in first.stdout
    again = box.run("go")
    assert again.returncode != 0 and "Note:" not in again.stdout  # nothing asked for that the run does not have
    stand_in = f"'{SCRIPT}' _review"
    told = box.run("go", REVIEWER_CMD=stand_in, MODEL="naive")
    assert told.returncode != 0
    assert "Note: REVIEWER_CMD is read when a run starts. This run was started with no-such-reviewer-command" \
        in told.stdout
    assert "Note: MODEL is read when a run starts. This run was started with reference" in told.stdout
    assert "scripts/first-run restart, then go" in told.stdout

    assert box.run("restart", typed="no\n").returncode == 1 and run_meta(box).exists()
    gone = box.run("restart", typed="restart\n")
    assert gone.returncode == 0 and not run_meta(box).exists(), gone.stderr
    assert "the conductor has not run yet" in gone.stdout
    assert (box.dir / "sandbox").exists() and "octo/conductor-sandbox" in box.forge()["repos"]
    assert box.calls("repo", "delete") == []
    fresh = box.run("go", REVIEWER_CMD=stand_in)
    assert fresh.returncode == 0 and f"scripts/first-run approve {box.question()}" in fresh.stdout


def test_restart_needs_a_saved_run_and_leaves_one_with_a_worker_still_out(box):
    made(box)
    none = box.run("restart", typed="restart\n")
    assert none.returncode == 1 and "no saved run to forget" in none.stderr
    box.run("go")
    world = box.dir / "state" / "threads" / "first-run.world.json"
    journal = json.loads(world.read_text())
    worker = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        journal["inflight"] = {"3:x": {"role": "fixer", "pr": "conductor-sandbox#1", "pid": worker.pid,
                                       "born": born(worker.pid), "at": 1}}
        world.write_text(json.dumps(journal))
        held = box.run("restart", typed="restart\n")
        assert held.returncode == 1 and f"still working: fixer (process {worker.pid})" in held.stderr
        assert run_meta(box).exists()
        journal["inflight"]["3:x"]["ended"] = {"code": 0, "out": "done", "err": ""}  # it reported: nothing is out
        world.write_text(json.dumps(journal))
        assert box.run("restart", typed="restart\n").returncode == 0 and not run_meta(box).exists()
    finally:
        worker.kill()
        worker.wait()


def test_a_saved_run_that_cannot_be_read_gets_a_next_step_and_no_traceback(box):
    """Status died here, after a raw `conductor resume` hint and a Python
    traceback, with no "Next:" at all."""
    made(box)
    run_meta(box).parent.mkdir(parents=True, exist_ok=True)
    run_meta(box).write_text("")
    out = box.run()
    assert out.returncode == 0 and "the saved run cannot be read" in out.stdout
    assert "scripts/first-run restart" in out.stdout and "scripts/first-run teardown" in out.stdout
    went = box.run("go")
    assert went.returncode == 1 and not list((box.dir / "pipeline" / "reviews").iterdir())
    for shown in (out, went):
        assert "Traceback" not in shown.stdout + shown.stderr and "conductor resume" not in shown.stdout + shown.stderr
    assert box.run("restart", typed="restart\n").returncode == 0
    assert "the conductor has not run yet" in box.run().stdout


@pytest.mark.parametrize("state", ["MERGED", "CLOSED"])
def test_status_does_not_send_the_conductor_to_a_pull_request_that_is_already_done(box, state):
    made(box)
    box.edit(lambda forge: forge["prs"]["octo/conductor-sandbox#1"].update(state=state))
    out = box.run().stdout
    assert f"already {state.lower()}" in out and "scripts/first-run teardown" in out
    assert "scripts/first-run go" not in out


def test_the_stand_in_reviewer_knows_its_repository_whatever_the_case(box):
    made(box)
    env = {"CONDUCTOR_ROUND": "1", "CONDUCTOR_HEAD": "b" * 40, "CONDUCTOR_NUMBER": "1"}
    assert box.run("_review", CONDUCTOR_REPO="Octo/Conductor-Sandbox", **env).returncode == 0
    assert box.run("_review", CONDUCTOR_REPO="octo/conductor-sandbox2", **env).returncode == 1


def test_a_record_without_its_last_line_end_still_reads(box):
    made(box)
    (box.dir / "sandbox").write_text("octo\nconductor-sandbox\n1")
    out = box.run()
    assert out.returncode == 0 and "pull request #1 is open" in out.stdout, out.stderr


def test_go_does_nothing_on_a_run_whose_checkpoints_cannot_be_read(box):
    """The saved run names the sandbox, so it passes that check, and what
    cannot be read is how far the run has got."""
    made(box)
    box.run("go")
    (box.dir / "state" / "checkpoints.sqlite").write_text("garbage\n")
    out = box.run()
    assert out.returncode == 0 and "the saved run cannot be read" in out.stdout
    went = box.run("go")
    assert went.returncode == 1 and "the saved run cannot be read, so go did nothing" in went.stderr
    assert "Traceback" not in went.stdout + went.stderr and box.calls("pr", "merge") == []
    assert box.run("restart", typed="restart\n").returncode == 0
    assert "the conductor has not run yet" in box.run().stdout


def test_restart_leaves_a_run_that_a_conductor_is_driving(box):
    import fcntl
    made(box)
    box.run("go")
    with open(box.dir / "state" / "threads" / "first-run.lock", "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # as the conductor holds it for as long as it drives the run
        assert "a conductor process is driving it right now" in box.run().stdout
        held = box.run("restart", typed="restart\n")
        assert held.returncode == 1 and "driving the run right now" in held.stderr
    assert run_meta(box).exists()
    assert box.run("restart", typed="restart\n").returncode == 0 and not run_meta(box).exists()


# --- what a twelfth review found -----------------------------------------------------

def other_owners_copy(box) -> None:
    head = box.forge()["prs"]["octo/conductor-sandbox#1"]["head"]
    box.edit(lambda state: state["repos"].update({"victim/conductor-sandbox": {
        "private": False, "description": "Their work", "branches": {}, "emails": []}}))
    box.edit(lambda state: state["prs"].update({"victim/conductor-sandbox#1": {
        "state": "OPEN", "head": head, "branch": "first-run", "checks": "NONE", "title": "theirs"}}))


@pytest.mark.parametrize("answer", ["deny", "hold"])
def test_an_answer_that_merges_nothing_still_sends_no_worker_to_another_repository(box, tmp_path, answer):
    """Only `approve` and `continue` were checked. `deny` set the conductor
    going again on a saved run whose owner had been changed, and it sent the
    reviewer and then the fixer to the other owner's repository."""
    made(box)
    sent = tmp_path / "sent"
    worker = tmp_path / "worker"
    worker.write_text(f"#!/bin/sh\necho \"$CONDUCTOR_ROLE $CONDUCTOR_REPO\" >> '{sent}'\necho 'Looks fine, I think.'\n")
    worker.chmod(0o755)
    box.run("go", REVIEWER_CMD=str(worker), FIXER_CMD=str(worker))
    qid = box.question("hold")
    assert sent.read_text() == "reviewer octo/conductor-sandbox\n"
    other_owners_copy(box)
    meta = json.loads(run_meta(box).read_text())
    meta["owner"] = "victim"
    run_meta(box).write_text(json.dumps(meta))
    done = box.run(answer, qid)
    assert done.returncode == 1 and "is not a run on octo/conductor-sandbox#1 alone" in done.stderr
    assert sent.read_text() == "reviewer octo/conductor-sandbox\n"
    assert not [call for call in box.forge()["calls"] if any("victim/" in word for word in call)]


def inflight_pid(box) -> int:
    try:
        marks = json.loads((box.dir / "state" / "threads" / "first-run.world.json").read_text())["inflight"].values()
    except (OSError, ValueError, KeyError):
        return 0
    return next((m["pid"] for m in marks if m.get("pid") and "ended" not in m), 0)


def wait_until(check, seconds: float = 60) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.05)
    return bool(check())


def test_a_reviewer_command_that_hangs_can_be_put_right_with_restart(box):
    """`restart` refused for any worker on record with no outcome, without
    asking whether it was still there. After Ctrl-C on a reviewer command
    that hangs, the worker was stopped and its record stayed: `restart`
    refused, `go` sent the same command again, and only teardown got out."""
    made(box)
    going = subprocess.Popen([str(SCRIPT), "go"], env={**box.env, "REVIEWER_CMD": "sleep 600"}, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        assert wait_until(lambda: inflight_pid(box))
        pid = inflight_pid(box)
        time.sleep(1.0)
        os.killpg(going.pid, signal.SIGINT)  # Ctrl-C at the terminal: the whole foreground group
        going.communicate(timeout=60)
    finally:
        if going.poll() is None:
            os.killpg(going.pid, signal.SIGKILL)
    assert wait_until(lambda: not alive(pid), 10)
    assert inflight_pid(box) == pid  # stopped, and still on record with no outcome
    gone = box.run("restart", typed="restart\n")
    assert gone.returncode == 0 and not run_meta(box).exists(), gone.stderr
    fresh = box.run("go")
    assert fresh.returncode == 0 and f"scripts/first-run approve {box.question()}" in fresh.stdout


def test_restart_forgets_a_worker_record_that_never_had_a_process(box):
    made(box)
    box.run("go")
    world = box.dir / "state" / "threads" / "first-run.world.json"
    journal = json.loads(world.read_text())
    journal["inflight"] = {"3:x": {"role": "fixer", "pr": "conductor-sandbox#1", "pid": 0, "born": "", "at": 1}}
    world.write_text(json.dumps(journal))
    assert box.run("restart", typed="restart\n").returncode == 0 and not run_meta(box).exists()


def test_restart_does_not_keep_a_review_for_the_next_run_to_read(box, tmp_path):
    """A wrong REVIEWER_CMD that printed something and exited 0 had its
    words filed as the review. After `restart` the new run read that file,
    sent no reviewer, and stopped at the same "cannot read its verdict"."""
    made(box)
    wrong = tmp_path / "wrong"
    wrong.write_text("#!/bin/sh\necho 'usage: reviewer [--pr N]'\n")
    wrong.chmod(0o755)
    first = box.run("go", REVIEWER_CMD=str(wrong))
    assert first.returncode == 0 and "scripts/first-run hold " in first.stdout
    reviews = box.dir / "pipeline" / "reviews"
    assert "usage: reviewer" in (reviews / "conductor-sandbox-1-r1.md").read_text()
    assert box.run("restart", typed="no\n").returncode == 1 and len(list(reviews.iterdir())) == 1
    gone = box.run("restart", typed="restart\n")
    assert gone.returncode == 0 and "and the reviews it filed" in gone.stdout and list(reviews.iterdir()) == []
    fresh = box.run("go")
    assert fresh.returncode == 0 and f"scripts/first-run approve {box.question()}" in fresh.stdout
    assert [p.name for p in reviews.iterdir()] == ["conductor-sandbox-1-r1.md"]
    assert "APPROVE" in (reviews / "conductor-sandbox-1-r1.md").read_text()


def record_only(box) -> None:
    """What `setup` leaves if it is killed after writing its record and
    before GitHub has made the repository."""
    (box.dir / "pipeline" / "reviews").mkdir(parents=True)
    (box.dir / "state").mkdir()
    (box.dir / "sandbox").write_text("octo\nconductor-sandbox\n0\n")


def test_a_setup_killed_before_the_repository_exists_is_cleared_by_teardown(box):
    """Status said the repository "was created" and to run teardown;
    teardown died with "GitHub would not show" it; setup said to finish with
    teardown. Nothing named a way out."""
    record_only(box)
    out = box.run().stdout
    assert "GitHub has no such repository" in out and "was created" not in out
    assert "Next:  scripts/first-run teardown " in out
    again = box.run("setup", typed="conductor-sandbox\n")
    assert again.returncode == 1 and "scripts/first-run teardown" in again.stderr
    assert box.run("teardown", typed="nope\n").returncode == 1 and (box.dir / "sandbox").exists()
    cleared = box.run("teardown", typed="conductor-sandbox\n")
    assert cleared.returncode == 0 and "nothing to delete there" in cleared.stdout, cleared.stderr
    assert box.calls("repo", "delete") == [] and not box.dir.exists()
    assert made(box).forge()["prs"]["octo/conductor-sandbox#1"]["state"] == "OPEN"


def test_teardown_clears_the_record_of_a_sandbox_deleted_by_hand(box):
    made(box)
    box.edit(lambda state: state["repos"].clear())
    cleared = box.run("teardown", typed="conductor-sandbox\n")
    assert cleared.returncode == 0 and "nothing to delete there" in cleared.stdout, cleared.stderr
    assert box.calls("repo", "delete") == [] and not box.dir.exists()


def test_when_github_does_not_answer_nothing_is_cleared_and_the_way_out_is_named(box):
    """No answer is not "no such repository": the record may be the only
    thing that knows of a repository that is there."""
    record_only(box)
    box.edit(lambda state: state.update(fail=[["repo", "view"]]))
    out = box.run().stdout
    assert "not saying whether octo/conductor-sandbox is there" in out and "scripts/first-run teardown --local" in out
    stuck = box.run("teardown", typed="conductor-sandbox\n")
    assert stuck.returncode == 1 and "scripts/first-run teardown --local" in stuck.stderr
    assert (box.dir / "sandbox").exists()
    assert box.run("teardown", "--local", typed="conductor-sandbox\n").returncode == 0 and not box.dir.exists()


def test_a_repository_made_while_github_answers_nothing_else_keeps_its_record(box):
    """`repo create` made the repository and reported a failure, and the
    look that followed failed too. That was read as "not there": the record
    was removed and the repository was left with nothing knowing of it."""
    box.edit(lambda state: state.update(create_fails_late=True, fail=[["repo", "view"]]))
    done = box.run("setup", typed="conductor-sandbox\n")
    assert done.returncode == 1 and "did not say whether it is there. The record is kept" in done.stderr
    assert "nothing was made" not in done.stderr
    assert (box.dir / "sandbox").read_text() == "octo\nconductor-sandbox\n0\n"
    assert "octo/conductor-sandbox" in box.forge()["repos"]
    box.edit(lambda state: state.update(fail=[]))
    out = box.run().stdout
    assert "is on GitHub, with no pull request on record" in out
    assert box.run("teardown", typed="conductor-sandbox\n").returncode == 0
    assert box.forge()["repos"] == {} and not box.dir.exists()


@pytest.mark.parametrize("login", ["0cto", "9lives-2"])
def test_an_owner_whose_login_begins_with_a_digit_gets_a_run(box, login):
    """`setup` took the login and made the repository, and then `plan` and
    `go` refused it as "not a GitHub owner or repo name"."""
    box.edit(lambda state: state.update(login=login))
    made(box)
    assert box.run("plan").returncode == 0
    out = box.run("go")
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"scripts/first-run approve {box.question()}" in out.stdout
    assert box.run("approve", box.question()).returncode == 0
    assert box.forge()["prs"][f"{login}/conductor-sandbox#1"]["state"] == "MERGED"


@pytest.mark.parametrize("login", ["-x", "a b", "", "a/b", "o" * 40])
def test_setup_stops_at_a_login_it_cannot_pass_on_as_one_word(box, login):
    box.edit(lambda state: state.update(login=login))
    done = box.run("setup", typed="conductor-sandbox\n")
    assert done.returncode == 1 and "did not name the signed-in user" in done.stderr
    assert box.calls("repo", "create") == [] and not box.dir.exists()


def test_a_name_of_a_hundred_characters_is_taken(box):
    name = "a" * 100
    done = box.run("setup", name, typed=name + "\n")
    assert done.returncode == 0, done.stderr
    assert list(box.forge()["repos"]) == [f"octo/{name}"]


def test_help_names_every_step_and_nothing_else_of_the_file(box):
    out = box.run("help").stdout
    lines = out.splitlines()
    assert lines[0].startswith("A first live run of the conductor")
    steps = [line.split()[1:3] for line in lines if line.startswith("  scripts/first-run")]
    assert [" ".join(step[:1]) if step[0] != "teardown" else " ".join(w for w in step if w in ("teardown", "--local"))
            for step in steps[1:]] == ["setup", "plan", "go", "inbox", "approve", "deny", "hold", "continue", "log",
                                       "restart", "teardown", "teardown --local"]
    assert lines[-1].startswith("  scripts/first-run teardown --local") and "set -euo" not in out
    assert box.run("--help").stdout == out and box.forge().get("calls", []) == []


# --- what a thirteenth review found --------------------------------------------------

@pytest.mark.parametrize("journal", ["", '{"inflight": {"3:x": {"role": "fix', "[]", '{"inflight": []}',
                                     '{"inflight": {"3:x": 7}}'])
def test_restart_does_not_take_a_journal_it_cannot_read_for_no_workers(box, journal):
    """With a worker still out and its journal cut short or empty, `restart`
    forgot the run and left the worker working."""
    made(box)
    box.run("go")
    world = box.dir / "state" / "threads" / "first-run.world.json"
    world.write_text(journal)
    held = box.run("restart", typed="restart\n")
    assert held.returncode == 1 and "could not tell whether a worker" in held.stderr, held.stderr
    assert str(world) in held.stderr and "Traceback" not in held.stderr
    assert run_meta(box).exists() and list((box.dir / "pipeline" / "reviews").iterdir())
    world.unlink()  # the way out that the message names
    assert box.run("restart", typed="restart\n").returncode == 0 and not run_meta(box).exists()


@pytest.mark.parametrize("what", ["conductor", "worker"])
def test_restart_looks_again_after_it_has_been_confirmed(box, what):
    """A `go` in a second terminal while `restart` waited for its word: the
    run was forgotten under a live conductor and its worker."""
    import fcntl
    made(box)
    box.run("go")
    threads = box.dir / "state" / "threads"
    worker = subprocess.Popen(["sleep", "300"], start_new_session=True)
    asking = subprocess.Popen([str(SCRIPT), "restart"], env=box.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)
    lock = open(threads / "first-run.lock", "r+")
    try:
        said = b""
        while b"to go on: " not in said:
            more = os.read(asking.stdout.fileno(), 4096)
            assert more, asking.stderr.read()
            said += more
        if what == "conductor":
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            journal = json.loads((threads / "first-run.world.json").read_text())
            journal["inflight"] = {"3:x": {"role": "reviewer", "pr": "conductor-sandbox#1", "pid": worker.pid,
                                           "born": born(worker.pid), "at": 1}}
            (threads / "first-run.world.json").write_text(json.dumps(journal))
        _, err = asking.communicate(b"restart\n", timeout=60)
        assert asking.returncode == 1
        assert (b"driving the run right now" if what == "conductor" else b"still working: reviewer") in err
        assert run_meta(box).exists() and list((box.dir / "pipeline" / "reviews").iterdir())
    finally:
        lock.close()
        if asking.poll() is None:
            asking.kill()
            asking.wait()
        worker.kill()
        worker.wait()
