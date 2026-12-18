"""The live world and `conductor run --execute`, against a stand-in `gh`.

Nothing here talks to GitHub. `tests/fakes/gh` plays the forge from a JSON
file and records every invocation, so each test can say exactly which merge
commands were issued. The reviewer and fixer are stand-in commands too.
"""

import hashlib
import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from conductor import threads
from conductor.cli import main
from conductor.deciders import ReferenceDecider, call
from conductor.graph import build_graph
from conductor.ledger import parse_ledger
from conductor.live import LiveWorld, keys_in
from conductor.run import config_for, drive

FAKES = Path(__file__).parent / "fakes"
POLICY = "<!-- conductor-policy\nconvention: atlas squash\nconvention: birch merge\n-->\n"


def sha(seed: str) -> str:
    return hashlib.sha1(seed.encode()).hexdigest()


def review_text(round_no: int, verdict: str, head: str, *, method: str = "any", trailer: bool = True,
                blocking: list[str] | None = None) -> str:
    items = "\n".join(f"{i}. {b}" for i, b in enumerate(blocking or [], 1)) or "None."
    text = (f"**Agent review (round {round_no}): {verdict}**\n\nHead reviewed: `{head}`.\n\n"
            f"## BLOCKING\n\n{items}\n\n## OWNER DECISIONS\n\nNone.\n")
    if trailer:
        text += (f"\n<!-- conductor\nverdict: {verdict}\nhead: {head}\nmerge-method: {method}\n"
                 f"conditions: none\nblocking: {len(blocking or [])}\n-->\n")
    return text


class Rig:
    """A pipeline directory, a fake forge and a state directory."""

    def __init__(self, tmp_path: Path, monkeypatch, prs: dict[str, dict], ledger: str = POLICY):
        self.tmp = tmp_path
        self.pdir = tmp_path / "pipeline"
        (self.pdir / "reviews").mkdir(parents=True)
        (self.pdir / "LEDGER.md").write_text("# Ledger\n\n" + ledger)
        self.gh = tmp_path / "gh.json"
        self.gh.write_text(json.dumps({"login": "octo", "prs": {
            f"octo/{k}": {"state": "OPEN", "head": sha(k), "checks": "SUCCESS", "title": f"change {k}", **v}
            for k, v in prs.items()}}))
        self.sd = tmp_path / "state"
        monkeypatch.setenv("CONDUCTOR_GH", str(FAKES / "gh"))
        monkeypatch.setenv("FAKE_GH_STATE", str(self.gh))

    def file_review(self, key: str, round_no: int, verdict: str, **kw) -> None:
        repo, number = key.split("#")
        head = kw.pop("head", None) or self.pr(key)["head"]
        (self.pdir / "reviews" / f"{repo}-{number}-r{round_no}.md").write_text(
            review_text(round_no, verdict, head, **kw))

    def forge(self) -> dict:
        return json.loads(self.gh.read_text())

    def pr(self, key: str) -> dict:
        return self.forge()["prs"][f"octo/{key}"]

    def set(self, key: str, **fields) -> None:
        state = self.forge()
        state["prs"][f"octo/{key}"].update(fields)
        self.gh.write_text(json.dumps(state))

    def merges(self) -> list[list[str]]:
        return [c for c in self.forge().get("calls", []) if c[:2] == ["pr", "merge"]]

    def run(self, *extra: str, thread: str = "t") -> int:
        return main(["run", "--pipeline-dir", str(self.pdir), "--repos", "atlas,birch", "--execute",
                     "--wait-seconds", "0", "--thread", thread, "--state-dir", str(self.sd), *extra])

    def resume(self, *flags: str, thread: str = "t") -> int:
        """Answer as an owner would from the inbox: with the id of the open question."""
        answers = {"--approve", "--deny", "--hold", "--continue"}
        if answers & set(flags) and "--question" not in flags:
            now = threads.peek(threads.state_dir(self.sd), thread)
            flags = ("--question", now["question_id"] or "none", *flags)
        return main(["resume", thread, "--state-dir", str(self.sd), *flags])

    def world(self, **kw) -> LiveWorld:
        return LiveWorld("octo", ["atlas", "birch"], pipeline_dir=self.pdir, journal=self.tmp / "journal.json",
                         wait_seconds=0, **kw)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return lambda prs, **kw: Rig(tmp_path, monkeypatch, prs, **kw)


# --- the dry run and the default gate ---------------------------------------

def test_without_execute_nothing_is_merged_and_no_thread_is_left(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    code = main(["run", "--pipeline-dir", str(r.pdir), "--repos", "atlas,birch", "--state-dir", str(r.sd)])
    out = capsys.readouterr().out
    assert code == 0 and "PROPOSED NEXT ACTION (not carried out): merge_pr" in out
    assert "Nothing was done" in out
    assert r.merges() == [] and r.pr("atlas#3")["state"] == "OPEN"
    assert not (r.sd / "threads").exists() or not list((r.sd / "threads").iterdir())


def test_by_default_every_merge_waits_for_the_owner_and_approval_merges_the_checked_head(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    assert r.run() == 0
    out = capsys.readouterr().out
    assert "every merge pauses for the owner" in out and "PAUSED for the owner (merge)" in out
    assert r.merges() == []  # a clean trailer and a policy block, and still nothing merged unasked
    assert main(["inbox", "--state-dir", str(r.sd)]) == 0
    inbox = capsys.readouterr().out
    assert "LIVE on atlas, birch" in inbox and "MERGE atlas#3 by squash" in inbox
    assert r.resume("--approve") == 0
    assert r.merges() == [["pr", "merge", "3", "--repo", "octo/atlas", "--squash",
                           "--match-head-commit", sha("atlas#3")]]
    assert r.pr("atlas#3")["state"] == "MERGED"
    assert "status done" in capsys.readouterr().out


def test_denying_the_merge_merges_nothing_and_holds_the_pr(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    r.run()
    assert r.resume("--deny", "--note", "not today") == 0  # the rules then ask whether to hold it
    assert r.resume("--hold") == 0
    assert r.merges() == [] and r.pr("atlas#3")["state"] == "OPEN"
    assert "atlas#3 [held]" in capsys.readouterr().out


def test_unattended_merges_need_a_trailer_and_a_policy_block(rig, capsys):
    r = rig({"atlas#3": {}, "birch#4": {}})
    r.file_review("atlas#3", 1, "APPROVE", method="rebase")  # the trailer's method beats the convention
    r.file_review("birch#4", 1, "APPROVE", trailer=False)  # an old-format approval
    assert r.run("--unattended-merges") == 0
    out = capsys.readouterr().out
    assert [c[2:6] for c in r.merges()] == [["3", "--repo", "octo/atlas", "--rebase"]]
    assert "PAUSED for the owner (merge)" in out and "no machine-readable trailer" in out
    assert r.pr("birch#4")["state"] == "OPEN"


def test_unattended_merges_still_pause_when_the_ledger_has_no_policy_block(rig, capsys):
    r = rig({"atlas#3": {}}, ledger="Merge conventions: atlas squash.\n")
    r.file_review("atlas#3", 1, "APPROVE")
    assert r.run("--unattended-merges") == 0
    assert r.merges() == []
    assert "no conductor-policy block" in capsys.readouterr().out


# --- the head is pinned ------------------------------------------------------

def test_a_push_while_the_owner_was_being_asked_stops_the_merge(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    r.run()
    r.set("atlas#3", head=sha("someone pushed"))
    r.resume("--approve")
    out = capsys.readouterr().out
    assert r.merges() == []  # the merge node read the forge again and the guard refused
    assert "stale-approval" in out
    assert r.pr("atlas#3")["state"] == "OPEN"


def test_a_push_between_the_last_check_and_the_merge_is_refused_by_the_forge(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    state = r.forge()
    state["push_on_merge"] = ["octo/atlas#3"]  # lands after the conductor's last look
    r.gh.write_text(json.dumps(state))
    r.run()
    r.resume("--approve")
    out = capsys.readouterr().out
    assert len(r.merges()) == 1 and r.merges()[0][-1] == sha("atlas#3")  # it asked for the head it checked
    assert r.pr("atlas#3")["state"] == "OPEN"  # and GitHub said no
    assert "The forge refused to merge atlas#3" in out


def test_a_short_head_is_never_handed_to_the_forge(rig):
    r = rig({"atlas#3": {}})
    world = r.world()
    out = world.merge("atlas#3", "squash", expect_head=sha("atlas#3")[:12], op="1:a")
    assert out == {"merged": False, "reason": "the head to merge is not a full commit id"}
    assert r.merges() == []


def test_merge_is_idempotent_on_its_op_and_survives_a_crash_after_the_merge(rig):
    r = rig({"atlas#3": {}})
    world = r.world()
    head = sha("atlas#3")
    assert world.merge("atlas#3", "squash", head, op="1:a")["merged"]
    assert world.merge("atlas#3", "squash", head, op="1:a")["merged"]  # the same op again: answered from the journal
    assert len(r.merges()) == 1
    again = r.world()  # a new process reading the journal
    assert again.merge("atlas#3", "squash", head, op="1:a")["merged"] and len(r.merges()) == 1
    # A crash after GitHub merged and before the journal was written: the op is new to the journal,
    # the PR is already merged at the expected head, and no second merge is attempted.
    assert again.merge("atlas#3", "squash", head, op="2:b") == {"merged": True, "method": "", "already": True}
    assert len(r.merges()) == 1
    assert again.merge("atlas#3", "squash", sha("other"), op="3:c")["merged"] is False


def test_a_forge_refusal_is_reported_and_the_run_goes_on(rig, capsys):
    r = rig({"atlas#3": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    state = r.forge()
    state["refuse_merge"] = ["octo/atlas#3"]
    r.gh.write_text(json.dumps(state))
    r.run()
    r.resume("--approve")
    out = capsys.readouterr().out
    assert "The forge refused to merge atlas#3" in out and "not mergeable" in out
    assert r.pr("atlas#3")["state"] == "OPEN"


# --- workers -----------------------------------------------------------------

def test_with_no_reviewer_an_unreviewed_pr_goes_to_the_owner(rig, capsys):
    r = rig({"atlas#3": {}})
    assert r.run() == 0
    out = capsys.readouterr().out
    assert "dispatch_reviewer: not available" in out
    assert "BLOCKED unavailable:" in out and "PAUSED for the owner (escalation)" in out
    assert r.resume("--hold") == 0
    assert "atlas#3 [held]" in capsys.readouterr().out
    assert list((r.pdir / "reviews").iterdir()) == []


def test_a_reviewer_command_files_its_review_and_the_merge_follows(rig, capsys):
    r = rig({"atlas#3": {"review_method": "merge"}})
    assert r.run("--reviewer-cmd", str(FAKES / "reviewer"), "--unattended-merges") == 0
    filed = (r.pdir / "reviews" / "atlas-3-r1.md").read_text()
    assert filed.startswith("**Agent review (round 1): APPROVE**") and sha("atlas#3") in filed
    assert [c[2:6] for c in r.merges()] == [["3", "--repo", "octo/atlas", "--merge"]]
    assert "status done" in capsys.readouterr().out


def test_fix_then_review_then_merge(rig, capsys):
    r = rig({"atlas#3": {"defects": ["the retry loop never backs off"]}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", blocking=["the retry loop never backs off"])
    assert r.run("--reviewer-cmd", str(FAKES / "reviewer"), "--fixer-cmd", str(FAKES / "fixer"),
                 "--unattended-merges") == 0
    forge = r.forge()
    new_head = sha(sha("atlas#3") + "fix")
    assert forge["prs"]["octo/atlas#3"]["state"] == "MERGED"
    assert forge["prs"]["octo/atlas#3"]["merged_head"] == new_head  # the fixed head, reviewed in round 2
    assert "the retry loop never backs off" in forge["instructions"][0]
    assert (r.pdir / "reviews" / "atlas-3-r2.md").is_file()
    assert r.merges()[0][-1] == new_head


def test_a_blocked_fixer_goes_to_the_owner(rig, capsys):
    r = rig({"atlas#3": {"defects": ["x"], "fixer_blocked": True}})
    r.file_review("atlas#3", 1, "REQUEST_CHANGES", blocking=["x"])
    assert r.run("--reviewer-cmd", str(FAKES / "reviewer"), "--fixer-cmd", str(FAKES / "fixer")) == 0
    out = capsys.readouterr().out
    assert "PAUSED for the owner (escalation)" in out and "fixer is blocked" in out.lower()


def test_a_failing_reviewer_stops_the_run_records_nothing_and_can_be_resumed(rig, capsys, monkeypatch):
    r = rig({"atlas#3": {}})
    flag = r.tmp / "fail"
    flag.write_text("")
    monkeypatch.setenv("FAKE_REVIEWER_FAIL", str(flag))
    assert r.run("--reviewer-cmd", str(FAKES / "reviewer"), "--unattended-merges") == 2
    err = capsys.readouterr().err
    assert "the reviewer command for atlas#3 exited 1" in err and "conductor resume t" in err
    assert list((r.pdir / "reviews").iterdir()) == [] and r.merges() == []
    flag.unlink()
    assert r.resume() == 0  # picks the run up at the dispatch that failed
    assert (r.pdir / "reviews" / "atlas-3-r1.md").is_file() and len(r.merges()) == 1


def test_nothing_from_a_pr_or_the_model_becomes_shell_syntax(rig):
    r = rig({"atlas#3": {"title": "$(touch pwned-title)"}})
    out = r.tmp / "seen"
    world = r.world(reviewer_cmd=f'printf "%s" "$CONDUCTOR_FOCUS" > {out}; cat {FAKES / "reviewer"} >/dev/null; '
                                 f'{FAKES / "reviewer"}')
    world.snapshot()
    world.review("atlas#3", "look at `touch pwned-focus` and $(touch pwned-focus2); rm -rf x", 1, op="1:a")
    assert out.read_text() == "look at `touch pwned-focus` and $(touch pwned-focus2); rm -rf x"
    assert not list(Path.cwd().glob("pwned*")) and not list(r.tmp.glob("pwned*"))


def test_a_review_someone_else_filed_for_the_same_round_is_not_overwritten(rig):
    r = rig({"atlas#3": {}})
    world = r.world(reviewer_cmd=str(FAKES / "reviewer"))
    world.snapshot()
    (r.pdir / "reviews" / "atlas-3-r1.md").write_text("someone else's review")
    with pytest.raises(RuntimeError, match="already filed"):
        world.review("atlas#3", "", 1, op="1:a")
    assert (r.pdir / "reviews" / "atlas-3-r1.md").read_text() == "someone else's review"


# --- scope and the release boundary -------------------------------------------

def test_prs_limits_the_run_to_the_named_pull_requests(rig, capsys):
    r = rig({"atlas#3": {}, "birch#4": {}})
    r.file_review("atlas#3", 1, "APPROVE")
    r.file_review("birch#4", 1, "APPROVE")
    assert r.run("--prs", "birch#4", "--unattended-merges") == 0
    assert [c[2] for c in r.merges()] == ["4"]
    assert r.pr("atlas#3")["state"] == "OPEN"
    assert "atlas#3" not in capsys.readouterr().out
    with pytest.raises(ValueError):
        keys_in(["atlas"], ["cedar#1"])


def test_a_pr_closed_by_someone_else_is_seen_as_closed(rig):
    r = rig({"atlas#3": {}})
    world = r.world()
    assert world.snapshot()["atlas#3"]["state"] == "open"
    r.set("atlas#3", state="CLOSED")
    assert world.snapshot()["atlas#3"]["state"] == "closed"  # it did not just vanish from the list


def test_an_approved_release_is_handed_back_and_never_carried_out(rig):
    r = rig({"atlas#3": {}})
    world = r.world()
    policy = parse_ledger(POLICY)[0]

    class Script:
        def __init__(self):
            self.calls = [call("request_release", repo="atlas", action="tag v1.0.0")]

        def decide(self, messages, prs, policy):
            return self.calls.pop(0) if self.calls else ReferenceDecider().decide(messages, prs, policy)

    graph = build_graph(world, Script(), policy, checkpointer=InMemorySaver(), unavailable=world.unavailable)
    cfg = config_for("t")
    state = drive(graph, cfg)
    assert state["__interrupt__"][0].value["kind"] == "release"
    before = len(r.forge()["calls"])
    state = drive(graph, cfg, Command(resume={"approve": True}))
    said = [m.content for m in state["messages"] if getattr(m, "name", "") == "request_release"]
    assert said and said[0].startswith("Not carried out.")
    writes = [c for c in r.forge()["calls"][before:] if c[:2] not in (["pr", "list"], ["pr", "view"])]
    assert writes == []  # nothing but reads reached the forge


def test_an_empty_pipeline_leaves_no_thread(rig, capsys):
    r = rig({})
    assert r.run() == 0
    assert "no open pull requests" in capsys.readouterr().out
    assert not list((r.sd / "threads").iterdir())
