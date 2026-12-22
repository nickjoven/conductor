"""Regressions for what the seventh independent review found in the interface
and live-run code. Each test names the finding it pins."""

import asyncio
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conductor import guards, lint, page, threads
from conductor.cli import main
from conductor.deciders import ReferenceDecider
from conductor.graph import build_graph
from conductor.ledger import load_reviews, parse_review
from conductor.live import LiveWorld, clean_env
from conductor.models import Policy, new_pr
from conductor.run import config_for, drive
from conductor.world import SimPR, SimWorld
from test_live import FAKES, POLICY, Rig, review_text, sha  # noqa: F401


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return lambda prs, **kw: Rig(tmp_path, monkeypatch, prs, **kw)


def cli(sd, *argv):
    return main([*argv, "--state-dir", str(sd)])


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# --- 1. an answer never starts or continues a run ------------------------------

def test_an_answer_to_a_run_with_no_open_question_changes_nothing(tmp_path, capsys):
    sd = threads.state_dir(tmp_path)
    threads.save_meta(sd, "t", {"kind": "sim", "scenario": "clean_approve", "model": "reference", "guards": True})
    assert cli(tmp_path, "resume", "t", "--approve") == 2
    assert "no open question" in capsys.readouterr().err
    assert threads.peek(sd, "t")["state"] == "unstarted"  # the answer did not start it
    assert threads.advance(sd, "t", "deny")["did"] == "no-question"
    assert threads.peek(sd, "t")["state"] == "unstarted"
    assert cli(tmp_path, "resume", "t") == 0  # with no answer, the run is picked up
    assert threads.peek(sd, "t")["state"] == "done"


def test_the_mcp_answer_tool_cannot_continue_a_stopped_live_run(rig, monkeypatch, capsys):
    pytest.importorskip("mcp")
    from mcp.client.client import Client

    from conductor.mcp_server import build
    r = rig({"atlas#3": {}})
    flag = r.tmp / "fail"
    flag.write_text("")
    monkeypatch.setenv("FAKE_REVIEWER_FAIL", str(flag))
    assert r.run("--reviewer-cmd", str(FAKES / "reviewer"), "--unattended-merges") == 2  # stops at the reviewer
    flag.unlink()  # the reviewer would work now, and the run would merge if anything continued it
    sd = threads.state_dir(r.sd)
    assert threads.peek(sd, "t")["state"] == "stopped"

    async def go():
        async with Client(build(sd, allow_answers=True)) as client:
            return await client.call_tool("answer_owner_question",
                                          {"thread": "t", "question_id": "00000000", "answer": "deny"})
    got = asyncio.run(go())
    assert got.is_error and "no open question" in got.content[0].text
    assert threads.peek(sd, "t")["state"] == "stopped"
    assert r.merges() == [] and list((r.pdir / "reviews").iterdir()) == []


# --- 2. a short commit id is not enough to merge unasked ------------------------

def test_a_review_naming_its_head_by_a_prefix_needs_the_owner():
    head = "d2ff6a799b83" + "0" * 28
    rec = parse_review(review_text(1, "APPROVE", "d2ff6a7"))
    pr = {**new_pr("atlas#3", {"repo": "atlas", "number": 3, "head": head, "ci": "passing"}), "reviews": [rec]}
    policy = Policy(merge_conventions={"atlas": "squash"})
    args = {"pr": "atlas#3", "method": "squash"}
    assert guards.check("merge_pr", args, {"atlas#3": pr}, policy) == []  # the prefix matches, so it is not stale
    why = guards.ask_owner("merge_pr", args, {"atlas#3": pr}, policy)
    assert "short id (d2ff6a7)" in why and head in why
    pr["reviews"] = [parse_review(review_text(1, "APPROVE", head))]
    assert guards.ask_owner("merge_pr", args, {"atlas#3": pr}, policy) == ""  # the full id: nothing to ask


def test_an_unattended_live_run_does_not_merge_another_commit_that_shares_a_short_id(rig, capsys):
    r = rig({"atlas#3": {}})
    reviewed = "d2ff6a7" + "9" * 33
    other = "d2ff6a7" + "5" * 33  # a different commit with the same first seven digits
    r.set("atlas#3", head=reviewed)
    r.file_review("atlas#3", 1, "APPROVE", head="d2ff6a7")
    r.set("atlas#3", head=other)
    assert r.run("--unattended-merges") == 0
    out = capsys.readouterr().out
    assert r.merges() == [] and r.pr("atlas#3")["state"] == "OPEN"
    assert "PAUSED for the owner (merge)" in out and "short id (d2ff6a7)" in out and other in out


def test_lint_says_a_short_head_pauses(capsys):
    found = lint.lint_review(review_text(1, "APPROVE", "d2ff6a799b83"))
    assert found["level"] == "pause" and "12 of 40 digits" in found["effect"]
    assert lint.lint_review(review_text(1, "APPROVE", "d2ff6a799b83" + "0" * 28))["level"] == "ok"


# --- 3. a worker whose outcome was lost ------------------------------------------

def never(*a, **k):
    raise AssertionError("a worker was sent")


def test_a_fixer_lost_in_a_crash_is_not_sent_again(rig):
    r = rig({"atlas#3": {}})
    before = sha("atlas#3")
    (r.tmp / "journal.json").write_text(json.dumps({
        "applied": {}, "events": [], "tracked": ["atlas#3"],
        "inflight": {"4:c": {"role": "fixer", "pr": "atlas#3", "pid": dead_pid(), "at": 0, "head": before}}}))
    r.set("atlas#3", head=sha("the lost fixer pushed"))
    world = r.world(fixer_cmd="true", worker=never)
    got = world.fix("atlas#3", "fix it", op="4:c")
    assert got["blocked"] is False and "what it did is unknown" in got["handback"]
    assert got["head_before"] == before and got["head_after"] == sha("the lost fixer pushed")
    assert world.inflight == {} and world.fix("atlas#3", "fix it", op="4:c") == got  # journalled once


def test_a_worker_that_is_still_running_stops_the_resumed_run(rig):
    r = rig({"atlas#3": {}})
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (r.tmp / "journal.json").write_text(json.dumps({
            "applied": {}, "events": [], "tracked": ["atlas#3"],
            "inflight": {"4:c": {"role": "fixer", "pr": "atlas#3", "pid": sleeper.pid, "at": 0, "head": "x"}}}))
        world = r.world(fixer_cmd="true", worker=never)
        with pytest.raises(RuntimeError, match="still running"):
            world.fix("atlas#3", "fix it", op="4:c")
    finally:
        sleeper.kill()
        sleeper.wait()


def test_a_reviewer_lost_in_a_crash_is_sent_again_and_inflight_is_cleared(rig):
    r = rig({"atlas#3": {}})
    (r.tmp / "journal.json").write_text(json.dumps({
        "applied": {}, "events": [], "tracked": ["atlas#3"],
        "inflight": {"2:b": {"role": "reviewer", "pr": "atlas#3", "pid": dead_pid(), "at": 0}}}))
    world = r.world(reviewer_cmd=str(FAKES / "reviewer"))
    got = world.review("atlas#3", "", 1, op="2:b")
    assert got["text"].startswith("**Agent review (round 1): APPROVE**")
    assert json.loads((r.tmp / "journal.json").read_text())["inflight"] == {}


def test_a_dispatch_is_journalled_as_out_while_the_worker_runs(rig):
    r = rig({"atlas#3": {}})
    seen = {}

    def worker(command, env, timeout, started, ended=None):
        started(4242)
        seen.update(json.loads((r.tmp / "journal.json").read_text())["inflight"])
        return 0, "New head. Fixed: nothing.", ""
    world = r.world(fixer_cmd="true", worker=worker)
    world.fix("atlas#3", "fix it", op="4:c")
    assert seen["4:c"]["pid"] == 4242 and seen["4:c"]["role"] == "fixer" and seen["4:c"]["head"] == sha("atlas#3")


# --- 4. lint reads a review as a review -------------------------------------------

def test_lint_does_not_take_a_review_for_a_ledger(tmp_path):
    named = tmp_path / "ledger-3-r1.md"  # a repo called "ledger"
    named.write_text("no verdict line here\n")
    assert lint.lint_path(named)[0]["level"] == "unreadable"
    mentions = tmp_path / "atlas-9-r1.md"
    mentions.write_text("**Agent review (round 1): APPROVE**\n\nThe ledger needs a `<!-- conductor-policy` block.\n")
    assert lint.lint_path(mentions)[0]["level"] == "blocked"  # an approval naming no head
    (tmp_path / "LEDGER.md").write_text(POLICY)
    assert lint.lint_path(tmp_path / "LEDGER.md")[0]["kind"] == "ledger"


def test_a_single_file_lints_exactly_as_the_pipeline_reads_it(tmp_path):
    """The pipeline's reading is `load_reviews`. Lint of the same file, alone
    or in its directory, must never come out milder."""
    head = "a" * 40
    texts = {
        "atlas-1-r1.md": review_text(1, "APPROVE", head),
        "atlas-2-r1.md": review_text(2, "APPROVE", head),  # the text says round 2, the file says round 1
        "ledger-3-r1.md": "<!-- conductor-policy\nconvention: atlas squash\n-->\n",
        "atlas-4-r1.md": review_text(1, "APPROVE", head).replace("-->", "-->\nP.S."),
        "atlas-5-r1.md": review_text(1, "REQUEST_CHANGES", head, blocking=["x"]),
        "atlas-6-r1.md": "**Agent review (round 1): APPROVE**\n\n<!-- conductor-policy\n-->\n",
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    pipeline = {Path(r["path"]).name: r for r in load_reviews(tmp_path)}
    in_dir = {f["name"]: f for f in lint.lint_path(tmp_path)}
    for name in texts:
        alone = lint.lint_path(tmp_path / name)[0]
        unread = pipeline[name]["verdict"] == "UNPARSED"
        assert (alone["level"] == "unreadable") == unread, name
        assert alone["level"] == in_dir[name]["level"], name
        if alone["level"] == "ok" and pipeline[name]["verdict"] == "APPROVE":
            assert pipeline[name]["trailer"] and not pipeline[name]["conditions"]


# --- 5. one driver per run ---------------------------------------------------------

def test_a_run_someone_is_driving_reads_as_running_and_cannot_be_driven_twice(tmp_path, capsys):
    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")
    sd = threads.state_dir(tmp_path)
    with threads.hold(sd, "b"):
        assert threads.peek(sd, "b")["state"] == "running"
        assert threads.inbox(sd) == []  # not offered for an answer while it is moving
        assert threads.advance(sd, "b", "hold")["did"] == "busy"
        assert cli(tmp_path, "resume", "b", "--hold") == 2
        assert "being run by another process" in capsys.readouterr().err
        capsys.readouterr()
        cli(tmp_path, "inbox", "--all")
        out = capsys.readouterr().out
        assert "running" in out and "continue it with" not in out
    assert threads.peek(sd, "b")["state"] == "waiting"


# --- 6. an answer is for one question ------------------------------------------------

def test_an_answer_carrying_a_question_id_is_refused_once_the_question_has_moved_on(tmp_path, capsys):
    cli(tmp_path, "sim", "owner_condition", "--pause", "--thread", "a")
    sd = threads.state_dir(tmp_path)
    first = threads.peek(sd, "a")["question_id"]
    assert cli(tmp_path, "resume", "a", "--question", first, "--deny") == 0  # leads to the next question
    second = threads.peek(sd, "a")
    assert second["question"]["kind"] == "escalation" and second["question_id"] != first
    capsys.readouterr()
    assert cli(tmp_path, "resume", "a", "--question", first, "--hold") == 2  # hold fits, but it was meant for the first
    assert f"the open question is not {first}" in capsys.readouterr().err
    assert threads.peek(sd, "a")["question_id"] == second["question_id"]
    assert cli(tmp_path, "resume", "a", "--question", second["question_id"], "--hold", "--json") in (0, 1)
    assert threads.peek(sd, "a")["state"] == "done"


def test_refusals_under_json_are_json(tmp_path, capsys):
    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")
    capsys.readouterr()
    assert cli(tmp_path, "resume", "b", "--approve", "--json") == 2
    got = json.loads(capsys.readouterr().out)
    assert got["did"] == "wrong-answer" and got["answers"] == ["hold", "continue"] and got["question_id"]
    assert cli(tmp_path, "resume", "nope", "--json") == 2
    assert json.loads(capsys.readouterr().out)["did"] == "missing"


# --- 7 and 8. review rounds in a live run -----------------------------------------------

def test_a_live_review_that_names_another_round_is_not_merged_on(rig, capsys):
    r = rig({"atlas#3": {}})
    assert r.run("--reviewer-cmd", f"CONDUCTOR_ROUND=9 {FAKES / 'reviewer'}", "--unattended-merges") == 0
    out = capsys.readouterr().out
    assert r.merges() == [] and "PAUSED for the owner (escalation)" in out
    [filed] = lint.lint_path(r.pdir / "reviews" / "atlas-3-r1.md")
    assert filed["level"] == "unreadable"  # and lint agrees with what the run made of it


def test_a_gap_in_the_rounds_on_file_is_not_written_into(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", head=sha("older"), blocking=["x"])
    r.file_review("atlas#3", 3, "REQUEST_CHANGES", head=sha("old"), blocking=["x"])
    was = (r.pdir / "reviews" / "atlas-3-r3.md").read_text()
    assert r.run("--reviewer-cmd", str(FAKES / "reviewer"), "--unattended-merges") == 0
    assert (r.pdir / "reviews" / "atlas-3-r3.md").read_text() == was
    assert (r.pdir / "reviews" / "atlas-3-r4.md").read_text().startswith("**Agent review (round 4): APPROVE**")
    assert len(r.merges()) == 1


# --- 9 and 10. thread files ----------------------------------------------------------------

def test_a_thread_name_cannot_look_like_another_threads_file(tmp_path, capsys):
    assert cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "nightly.world") == 2
    assert "letters, digits, dash or underscore" in capsys.readouterr().err
    assert cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "nightly") == 0


def test_one_unreadable_thread_does_not_hide_the_others(tmp_path, capsys):
    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")
    sd = threads.state_dir(tmp_path)
    (sd / "threads" / "broken.json").write_text("{not json")
    (sd / "threads" / "gone.json").write_text(json.dumps({"scenario": "no_such", "model": "reference"}))
    capsys.readouterr()
    assert cli(tmp_path, "inbox") == 0
    assert "QUESTION about birch#11" in capsys.readouterr().out
    assert cli(tmp_path, "inbox", "--all") == 0
    out = capsys.readouterr().out
    assert out.count("unreadable") == 2 and "could not be read" in out
    html = page.render(sd)
    assert "birch#11" in html and "unreadable" in html
    assert cli(tmp_path, "log", "broken") == 2  # said plainly, no traceback


# --- 13. the owner's part is settled again at merge time --------------------------------------

def test_a_merge_that_comes_to_need_the_owner_after_the_guard_looked_is_not_carried_out():
    policy = Policy(merge_conventions={"atlas": "squash"})

    class Shifting(SimWorld):
        """The ledger's policy becomes unreadable between the guard's look and the merge."""
        def snapshot(self):
            snap = super().snapshot()
            reviewed = any(e["kind"] == "review" for e in self.events)
            self.looks = getattr(self, "looks", 0) + reviewed
            if self.looks == 2 and not policy.unread:  # the look the merge node takes
                policy.unread.append("the ledger changed under the run")
            return snap

    world = Shifting([SimPR("atlas", 1)], policy)
    graph = build_graph(world, ReferenceDecider(), policy, checkpointer=InMemorySaver())
    state = drive(graph, config_for("t"))
    blocked = [e for e in state["log"] if e["kind"] == "blocked"]
    assert [e["why"][0].split(":")[0] for e in blocked] == ["owner-needed"] and blocked[0]["at"] == "merge"
    assert world.count("merge") == 0
    question = state["__interrupt__"][0].value  # proposed again, and this time the owner is asked
    assert question["kind"] == "merge" and "the ledger changed under the run" in question["reason"]


def test_the_owners_yes_covers_the_head_and_method_asked_about():
    policy = Policy(merge_conventions={"atlas": "squash"}, owner_approves_merges=True)
    world = SimWorld([SimPR("atlas", 1)], policy)
    graph = build_graph(world, ReferenceDecider(), policy, checkpointer=InMemorySaver())
    cfg = config_for("t")
    drive(graph, cfg)
    from langgraph.types import Command
    from conductor.run import recording
    state = drive(graph, cfg, Command(resume=recording(world, lambda q: {"approve": True})(
        graph.get_state(cfg).tasks[0].interrupts[0].value)))
    assert state["status"] == "done" and world.count("merge") == 1 and world.audit() == []


# --- smaller findings -----------------------------------------------------------------------

def test_a_pr_someone_else_merged_is_not_reported_as_merged_by_this_run(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    r.run()
    r.set("atlas#3", state="MERGED")  # by hand, at the same head, while the owner was being asked
    capsys.readouterr()
    r.resume("--approve")
    out = capsys.readouterr().out
    assert r.merges() == []
    assert "already merged" in out and "Merged atlas#3 by squash" not in out


def test_repo_and_owner_names_are_checked_before_they_reach_gh_or_a_file_name(rig, capsys):
    r = rig({"atlas#3": {}})
    code = main(["run", "--pipeline-dir", str(r.pdir), "--repos", "../../escaped", "--execute",
                 "--state-dir", str(r.sd)])
    assert code == 2 and "not a GitHub owner or repo name" in capsys.readouterr().err
    world = r.world(reviewer_cmd=str(FAKES / "reviewer"))
    with pytest.raises(RuntimeError, match="not a name a review can be filed under"):
        world._file_review("../x#1", 1, "text")


def test_odd_text_from_the_model_reaches_a_worker_without_crashing_the_run(rig):
    assert clean_env("a\x00b") == "ab" and len(clean_env("x" * 500_000)) == 100_000
    r = rig({"atlas#3": {"defects": ["x"]}})
    world = r.world(fixer_cmd=str(FAKES / "fixer"))
    world.snapshot()
    got = world.fix("atlas#3", "fix \x00 this " + "y" * 300_000, op="1:a")
    assert got["blocked"] is False and got["head_after"] != got["head_before"]


def test_a_branch_name_cannot_become_shell_syntax(rig):
    r = rig({"atlas#3": {"branch": "x$(touch pwned-branch)`touch pwned-tick`;touch pwned-semi"}})
    out = r.tmp / "seen"
    world = r.world(reviewer_cmd=f'printf "%s" "$CONDUCTOR_BRANCH" > {out}; {FAKES / "reviewer"}')
    world.snapshot()
    world.review("atlas#3", "", 1, op="1:a")
    assert out.read_text() == "x$(touch pwned-branch)`touch pwned-tick`;touch pwned-semi"
    assert not list(Path.cwd().glob("pwned*")) and not list(r.tmp.glob("pwned*"))


ORDERED = ("<!-- conductor-policy\nconvention: atlas squash\nconvention: birch merge\n"
           "order: atlas#3 birch#4\n-->\n\n| PR | Branch | State |\n|---|---|---|\n| atlas #3 | feature | merged |\n")


def test_a_predecessor_left_out_by_prs_is_read_from_the_forge_not_the_ledger(rig, capsys):
    r = rig({"atlas#3": {}, "birch#4": {}}, ledger=ORDERED)  # the ledger says atlas#3 is merged. It is open.
    r.file_review("atlas#3", 1, "APPROVE")
    r.file_review("birch#4", 1, "APPROVE")
    assert r.run("--prs", "birch#4", "--unattended-merges") == 0
    out = capsys.readouterr().out
    assert r.merges() == []  # birch#4 must wait for atlas#3, and atlas#3 is outside the run
    assert "atlas#3 [held]" in out and "PAUSED for the owner (escalation)" in out
    assert r.pr("atlas#3")["state"] == "OPEN" and r.pr("birch#4")["state"] == "OPEN"


def test_plan_also_sees_a_predecessor_left_out_by_prs(rig, capsys):
    r = rig({"atlas#3": {}, "birch#4": {}}, ledger=ORDERED)
    r.file_review("birch#4", 1, "APPROVE")
    assert main(["plan", "--pipeline-dir", str(r.pdir), "--repos", "atlas,birch", "--prs", "birch#4", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["proposed"]["tool"] == "escalate_to_owner" and got["standing"]["atlas#3"]["state"] == "held"


def test_a_pr_that_can_no_longer_be_seen_does_not_wedge_the_run(rig):
    r = rig({"atlas#3": {}, "birch#4": {}})
    world = r.world()
    assert set(world.snapshot()) == {"atlas#3", "birch#4"}
    state = r.forge()
    state["prs"]["octo/atlas#3"]["state"] = "CLOSED"
    del state["prs"]["octo/birch#4"]
    r.gh.write_text(json.dumps(state))
    snap = world.snapshot()
    assert snap["atlas#3"]["state"] == "closed" and "birch#4" not in snap


def test_require_checks_holds_a_head_no_check_has_reported_on(rig, capsys):
    r = rig({"atlas#3": {"checks": "NONE"}})
    r.file_review("atlas#3", 1, "APPROVE")
    assert r.run("--unattended-merges", "--require-checks", "--max-steps", "4") == 0
    out = capsys.readouterr().out
    assert r.merges() == [] and "status budget" in out
    with pytest.MonkeyPatch.context() as mp:  # the same pull request without the flag: merged, as before
        r2 = Rig(r.tmp / "second", mp, {"atlas#3": {"checks": "NONE"}})
        r2.file_review("atlas#3", 1, "APPROVE")
        assert r2.run("--unattended-merges") == 0 and len(r2.merges()) == 1


def test_the_board_refuses_a_request_made_under_another_name(tmp_path):
    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")
    server = page.make_server(threads.state_dir(tmp_path), 0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/", headers={"Host": f"evil.example:{port}"})
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req)
        assert err.value.code == 403
        req = urllib.request.Request(f"http://127.0.0.1:{port}/", headers={"Host": f"localhost:{port}"})
        assert urllib.request.urlopen(req).status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_trailer_append_respects_the_file_name_line_ends_and_plain_none(tmp_path, capsys):
    head = "b" * 40
    wrong = tmp_path / "atlas-3-r5.md"  # the text says round 2
    wrong.write_text(review_text(2, "APPROVE", head, trailer=False))
    before = wrong.read_bytes()
    assert main(["trailer", "--verdict", "APPROVE", "--head", head, "--append", str(wrong)]) == 2
    assert "file name says round 5" in capsys.readouterr().err and wrong.read_bytes() == before
    crlf = tmp_path / "atlas-3-r2.md"
    crlf.write_bytes(review_text(2, "APPROVE", head, trailer=False).replace("\n", "\r\n").encode())
    assert main(["trailer", "--verdict", "APPROVE", "--head", head, "--append", str(crlf)]) == 0
    data = crlf.read_bytes()
    assert b"\r\nverdict: APPROVE\r\n" in data and b"\n" not in data.replace(b"\r\n", b"")
    assert lint.lint_review(data.decode(), name=crlf.name)["level"] == "ok"
    for word in ("none.", "N/A", "None"):
        assert "conditions: none\n" in lint.make_trailer("APPROVE", head, conditions=word)
    binary = tmp_path / "atlas-4-r1.md"
    binary.write_bytes(b"\xff\xfe\x00junk")
    capsys.readouterr()
    assert main(["lint", str(binary)]) == 2 and "not UTF-8" in capsys.readouterr().err


def test_log_says_when_nothing_was_checked(tmp_path, capsys):
    cli(tmp_path, "sim", "overclaim", "--model", "naive", "--no-guards", "--thread", "n")
    capsys.readouterr()
    assert cli(tmp_path, "log", "n") == 0
    out = capsys.readouterr().out
    assert "GUARDS OFF" in out and "guard: off" in out and "guard: allowed" not in out
