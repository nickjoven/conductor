"""scripts/first-run, driven end to end against a stand-in forge.

The script is what an owner runs for a first live run, so these tests check
what it would do to GitHub: what it creates, that it only ever acts on the
repository it made, and that the merge happens once and only on an answer.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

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
    assert box.calls("repo") == [] and "repos" not in box.forge() and not box.dir.exists()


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


def test_continue_is_checked_against_the_marker_like_approve(box, tmp_path):
    made(box)
    vague = tmp_path / "vague-reviewer"
    vague.write_text("#!/bin/sh\necho 'Looks fine to me, I think.'\n")
    vague.chmod(0o755)
    box.run("go", REVIEWER_CMD=str(vague))
    qid = box.question("hold")
    box.edit(lambda state: state["repos"]["octo/conductor-sandbox"].update(description="A real project"))
    refused = box.run("continue", qid)
    assert refused.returncode == 1 and "not a private repository made by this script" in refused.stderr
