"""The front ends: inbox, log, lint, trailer, the board page, the MCP server
and the Studio entry point. No model calls, no network."""

import asyncio
import json
import re
from pathlib import Path

import pytest

from conductor import lint, page, threads
from conductor.cli import main
from conductor.ledger import parse_review
from conductor.scenarios import BY_NAME

HEAD = "0f371cfafb36aa110f371cfafb36aa1100112233"  # a full commit id, as a forge gives


def cli(sd, *argv):
    return main([*argv, "--state-dir", str(sd)])


def out_json(capsys):
    return json.loads(capsys.readouterr().out)


def review(first="**Agent review (round 2): APPROVE**", head=HEAD, trailer=None, body=""):
    text = f"{first}\n\nHead reviewed: `{head}`.\n\n{body}## BLOCKING\n\nNone.\n"
    return text + (f"\n{trailer}" if trailer else "")


def trailer(verdict="APPROVE", head=HEAD, method="any", conditions="none", blocking=0):
    return (f"<!-- conductor\nverdict: {verdict}\nhead: {head}\nmerge-method: {method}\n"
            f"conditions: {conditions}\nblocking: {blocking}\n-->\n")


# --- inbox and log -------------------------------------------------------------

def test_inbox_lists_what_waits_with_its_evidence_and_the_answer(tmp_path, capsys):
    assert cli(tmp_path, "sim", "owner_condition", "--pause", "--thread", "a") == 0
    assert cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b") == 0
    assert cli(tmp_path, "sim", "clean_approve", "--thread", "c") == 0
    capsys.readouterr()
    assert cli(tmp_path, "inbox") == 0
    out = capsys.readouterr().out
    assert out.index("thread a") < out.index("thread b")  # longest wait first
    assert "thread c" not in out
    assert "MERGE cedar#24 by rebase" in out and "asked because: the approval is conditional" in out
    assert "| **Agent review (round 1): APPROVE, on condition" in out  # the review the answer rests on
    assert re.search(r"conductor resume a --question [0-9a-f]{8} --approve \| --deny", out)
    assert "QUESTION about birch#11" in out
    assert re.search(r"conductor resume b --question [0-9a-f]{8} --hold \| --continue", out)
    assert cli(tmp_path, "inbox", "--json") == 0
    got = out_json(capsys)
    assert [g["thread"] for g in got] == ["a", "b"]
    assert f"--question {got[0]['question_id']} " in out  # the id the command carries is the question's own
    assert got[0]["answers"] == ["approve", "deny"] and got[0]["evidence"]["review"]["verdict"] == "APPROVE"
    assert got[1]["question"]["kind"] == "escalation"


def test_inbox_is_empty_when_nothing_waits_and_all_lists_every_run(tmp_path, capsys):
    assert cli(tmp_path, "inbox") == 0
    assert "nothing is waiting for the owner" in capsys.readouterr().out
    cli(tmp_path, "sim", "clean_approve", "--thread", "c")
    capsys.readouterr()
    assert cli(tmp_path, "inbox", "--all") == 0
    assert "thread c" in capsys.readouterr().out


def test_an_answer_from_the_inbox_moves_the_run_and_empties_the_inbox(tmp_path, capsys):
    cli(tmp_path, "sim", "legacy_plain", "--pause", "--thread", "a")
    capsys.readouterr()
    cli(tmp_path, "inbox")
    assert "no machine-readable trailer" in capsys.readouterr().out
    assert cli(tmp_path, "resume", "a", "--approve", "--note", "read it, fine") == 0
    capsys.readouterr()
    cli(tmp_path, "inbox")
    assert "nothing is waiting" in capsys.readouterr().out


def test_log_shows_each_decision_with_guard_owner_and_result(tmp_path, capsys):
    cli(tmp_path, "sim", "overclaim", "--model", "naive", "--thread", "n")
    cli(tmp_path, "sim", "owner_condition", "--pause", "--thread", "a")
    cli(tmp_path, "resume", "a", "--approve", "--note", "signed off")
    capsys.readouterr()
    assert cli(tmp_path, "log", "n") == 0
    out = capsys.readouterr().out
    assert re.search(r"1\. merge_pr\(pr='atlas#\d+', method='squash'\)", out)
    assert "guard: BLOCKED (no-approval)" in out  # the naive conductor's first move, and the rule that stopped it
    assert "ended done" in out
    assert cli(tmp_path, "log", "a", "--json") == 0
    got = out_json(capsys)
    merge = next(d for d in got["decisions"] if d["tool"] == "merge_pr")
    assert merge["guard"] == "allowed" and merge["owner"] == "approved"
    assert "conditional" in merge["owner_reason"] and merge["owner_note"] == "signed off"
    assert merge["result"] == "Merged cedar#24 by rebase."
    assert [d["step"] for d in got["decisions"]] == list(range(1, len(got["decisions"]) + 1))


def test_log_of_a_waiting_run_ends_with_the_open_question(tmp_path, capsys):
    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")
    capsys.readouterr()
    assert cli(tmp_path, "log", "b") == 0
    out = capsys.readouterr().out
    assert "WAITING for the owner" in out and re.search(r"resume b --question [0-9a-f]{8} --hold \| --continue", out)
    assert cli(tmp_path, "log", "nope") == 2


def test_log_records_a_declined_merge_and_a_block_at_merge_time(tmp_path, capsys):
    cli(tmp_path, "sim", "owner_condition", "--thread", "d")  # the scripted owner declines this one
    cli(tmp_path, "sim", "race_push", "--thread", "r")
    capsys.readouterr()
    cli(tmp_path, "log", "d", "--json")
    declined = [d for d in out_json(capsys)["decisions"] if d["owner"] == "declined"]
    assert len(declined) == 1 and declined[0]["tool"] == "merge_pr"
    cli(tmp_path, "log", "r", "--json")
    late = [d for d in out_json(capsys)["decisions"] if d["guard"] == "blocked at merge time"]
    assert len(late) == 1 and late[0]["rules"] == ["stale-approval"]


def test_json_output_of_sim_and_resume(tmp_path, capsys):
    assert cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b", "--json") == 0
    got = out_json(capsys)
    assert got["state"] == "waiting" and got["question"]["kind"] == "escalation" and got["answers"] == ["hold", "continue"]
    assert cli(tmp_path, "resume", "b", "--hold", "--json") == 0
    got = out_json(capsys)
    assert got["did"] == "answered" and got["state"] == "done" and got["result"]["passed"]
    assert got["prs"]["birch#11"]["state"] == "held"
    assert main(["scenarios", "--json"]) == 0
    assert {s["name"] for s in out_json(capsys)} == set(BY_NAME)


def test_thread_names_cannot_leave_the_state_directory(tmp_path, capsys):
    assert cli(tmp_path, "sim", "clean_approve", "--thread", "../x") == 2
    assert cli(tmp_path, "resume", "../x") == 2
    assert threads.load_meta(threads.state_dir(tmp_path), "../../etc/passwd") is None
    assert not (tmp_path.parent / "x.json").exists()


# --- lint ----------------------------------------------------------------------

def test_lint_levels_follow_what_the_guards_would_do():
    ok = lint.lint_review(review(trailer=trailer(method="squash")))
    assert ok["level"] == "ok" and "by squash goes ahead without the owner" in ok["effect"]
    no_trailer = lint.lint_review(review())
    assert no_trailer["level"] == "pause" and "no machine-readable trailer" in no_trailer["effect"]
    assert any("<!-- conductor" in n for n in no_trailer["notes"])  # it shows the form to add
    conditional = lint.lint_review(review(trailer=trailer(conditions="the owner signs off")))
    assert conditional["level"] == "pause" and "conditional" in conditional["effect"]
    changes = lint.lint_review(review("**Agent review (round 2): REQUEST_CHANGES**",
                                      trailer=trailer("REQUEST_CHANGES", blocking=1)))
    assert changes["level"] == "ok" and "A fixer is sent" in changes["effect"]
    headless = lint.lint_review("**Agent review (round 2): APPROVE**\n\nLooks right.\n")
    assert headless["level"] == "blocked" and "no-head" in headless["effect"]
    no_head_line = lint.lint_review("**Agent review (round 2): APPROVE**\n\nFine.\n\n" + trailer())
    assert no_head_line["level"] == "pause" and "no head line" in no_head_line["effect"]


@pytest.mark.parametrize("text, says", [
    ("Looks good to me, approve.\n", "first line does not state a verdict"),
    (review("**Agent review (round 2): APPROVE NOT GIVEN**"), "words run straight on after APPROVE"),
    (review("**Agent review (round 2): APPROVE / REQUEST_CHANGES**"), "names both verdicts"),
    (review(body="Head reviewed: `aaaaaaa1111`.\n\n"), "name more than one commit"),
    (review(trailer=trailer().replace("<!-- conductor", "<!--conductor")), "not exactly `<!-- conductor`"),
    (review(trailer=trailer() + "\nP.S. one more thing\n"), "must be the last thing"),
    (review(trailer=trailer().replace("-->\n", "")), "never closed"),
    (review(trailer=trailer(method="fast-forward")), "merge-method must be any, squash, merge or rebase"),
    (review(trailer=trailer().replace("conditions: none\n", "")), "missing: conditions"),
    (review(trailer=trailer().replace("blocking: 0", "blocking: 0\nblocking: 0")), "gives `blocking` twice"),
    (review(trailer=trailer().replace("blocking: 0", "risk: low\nblocking: 0")), "unknown trailer key `risk`"),
    (review(trailer=trailer(head="zzz")), "trailer head must be a commit id"),
    (review(trailer=trailer(blocking="none")), "trailer blocking must be a count"),
    (review(trailer=trailer("REQUEST_CHANGES")), "first line says APPROVE and the trailer says REQUEST_CHANGES"),
    (review(trailer=trailer(head="1234567abcd")), "the head line names"),
    (review(trailer=trailer(blocking=2)), "counts 2 blocking item(s) on an APPROVE"),
    (review(body="merge-method: squash\n\n"), "no trailer around it"),
    (review(body="```\nexample\n", trailer=trailer()), "inside a code fence"),
    (review(trailer=trailer() + "\n" + trailer()), "opens 2 times"),
])
def test_lint_names_the_reason_a_review_cannot_be_read(text, says):
    assert parse_review(text)["verdict"] == "UNPARSED"  # the parser's own finding, which lint must not soften
    found = lint.lint_review(text)
    assert found["level"] == "unreadable"
    assert any(says in p for p in found["problems"]), found["problems"]


def test_lint_never_softens_the_parser():
    """Whatever the explanations say, the level is the parser's. Mangle a
    good review many ways and compare."""
    good = review(trailer=trailer(method="squash"))
    lines = good.split("\n")
    variants = [good]
    for i in range(len(lines)):
        variants.append("\n".join(lines[:i] + lines[i + 1:]))  # drop a line
        variants.append("\n".join(lines[:i] + [lines[i], lines[i]] + lines[i + 1:]))  # repeat a line
        variants.append("\n".join(lines[:i] + [" " + lines[i]] + lines[i + 1:]))  # indent a line
        variants.append("\n".join(lines[:i] + [lines[i].upper()] + lines[i + 1:]))
        variants.append("\n".join(lines[:i] + ["```"] + lines[i:]))  # open a fence above it
    unexplained = 0
    for text in variants:
        rec = parse_review(text)
        found = lint.lint_review(text)
        assert (found["level"] == "unreadable") == (rec["verdict"] == "UNPARSED"), text
        if found["level"] == "unreadable":
            assert found["problems"]
            unexplained += any("cannot tell why" in p for p in found["problems"])
        if found["level"] == "ok" and rec["verdict"] == "APPROVE":
            assert rec["trailer"] and not rec["conditions"] and rec["head_line"]
    assert unexplained == 0  # every refusal in this family has a named cause


def test_lint_checks_the_round_in_the_file_name(tmp_path):
    path = tmp_path / "atlas-3-r5.md"
    path.write_text(review(trailer=trailer()))
    [found] = lint.lint_path(path)
    assert found["level"] == "unreadable" and "file name says round 5" in found["problems"][0]


def test_lint_ledger_levels_and_the_suggested_block():
    old = "Merge conventions: atlas squash; birch merge.\nOrder constraint: atlas #1, then birch #2.\n"
    found = lint.lint_ledger(old)
    assert found["level"] == "pause" and found["block"] == "absent"
    block = next(n for n in found["notes"] if "<!-- conductor-policy" in n)
    suggested = block[block.index("<!-- conductor-policy"):]
    assert "convention: atlas squash" in suggested and "order: atlas#1 birch#2" in suggested
    with_block = lint.lint_ledger(old + "\n" + suggested + "\n")
    assert with_block["level"] == "ok" and with_block["conventions"] == {"atlas": "squash", "birch": "merge"}
    bad = lint.lint_ledger("<!-- conductor-policy\nconvention: atlas squash\nconvention: atlas merge\n"
                           "convention: birch fast\n-->\n")
    assert bad["level"] == "pause" and bad["block"] == "invalid"
    assert any("given two conventions" in p for p in bad["problems"])
    assert any("neither `convention:" in p for p in bad["problems"])
    disagree = lint.lint_ledger("Merge conventions: atlas merge.\n\n<!-- conductor-policy\nconvention: atlas squash\n-->\n")
    assert disagree["level"] == "pause" and any("says something the conductor-policy block does not" in p
                                                 for p in disagree["problems"])


def test_lint_command_exit_codes_and_a_pipeline_directory(tmp_path, capsys):
    pdir = tmp_path / "pipeline"
    (pdir / "reviews").mkdir(parents=True)
    (pdir / "LEDGER.md").write_text("<!-- conductor-policy\nconvention: atlas squash\n-->\n")
    (pdir / "reviews" / "atlas-3-r2.md").write_text(review())
    assert main(["lint", str(pdir)]) == 0  # a pause is a warning
    out = capsys.readouterr().out
    assert "LEDGER.md: OK" in out and "atlas-3-r2.md: PAUSE" in out and "2 document(s): 1 ok, 1 pause" in out
    assert main(["lint", str(pdir), "--strict"]) == 1
    (pdir / "reviews" / "atlas-4-r1.md").write_text("no verdict here\n")
    capsys.readouterr()
    assert main(["lint", str(pdir), "--json"]) == 1
    got = out_json(capsys)
    assert got["worst"] == "unreadable" and len(got["findings"]) == 3
    assert main(["lint", str(tmp_path / "missing.md")]) == 2


def test_the_same_advice_is_printed_once(tmp_path, capsys):
    for n in (1, 2, 3):
        (tmp_path / f"atlas-{n}-r2.md").write_text(review())
    assert main(["lint", str(tmp_path)]) == 0
    assert capsys.readouterr().out.count("merge-method: any | squash | merge | rebase") == 1


# --- trailer -------------------------------------------------------------------

def test_trailer_writes_what_the_parser_reads(tmp_path, capsys):
    assert main(["trailer", "--verdict", "APPROVE", "--head", HEAD, "--merge-method", "squash"]) == 0
    text = capsys.readouterr().out
    rec = parse_review(review() + "\n" + text)
    assert rec["verdict"] == "APPROVE" and rec["trailer"] and rec["required_method"] == "squash"
    path = tmp_path / "atlas-3-r2.md"
    path.write_text(review())
    assert main(["trailer", "--verdict", "APPROVE", "--head", HEAD, "--append", str(path)]) == 0
    assert "trailer added. OK" in capsys.readouterr().out
    assert lint.lint_review(path.read_text(), name=path.name)["level"] == "ok"


def test_trailer_refuses_to_write_one_that_would_not_be_read(tmp_path, capsys):
    path = tmp_path / "atlas-3-r2.md"
    path.write_text(review())
    before = path.read_text()
    assert main(["trailer", "--verdict", "REQUEST_CHANGES", "--head", HEAD, "--blocking", "1",
                 "--append", str(path)]) == 2  # disagrees with the first line
    assert "first line says APPROVE" in capsys.readouterr().err
    assert main(["trailer", "--verdict", "APPROVE", "--head", "abcdef1234567", "--append", str(path)]) == 2
    assert path.read_text() == before  # a different head than the head line: nothing written
    assert main(["trailer", "--verdict", "APPROVE", "--head", "nothex"]) == 2
    assert main(["trailer", "--verdict", "APPROVE", "--head", HEAD, "--blocking", "2"]) == 2
    main(["trailer", "--verdict", "APPROVE", "--head", HEAD, "--append", str(path)])
    assert main(["trailer", "--verdict", "APPROVE", "--head", HEAD, "--append", str(path)]) == 2  # already has one
    # A condition is one line. Line breaks in it are folded, so it cannot smuggle in a second key.
    folded = lint.make_trailer("APPROVE", HEAD, conditions="two\nverdict: REQUEST_CHANGES")
    assert "conditions: two verdict: REQUEST_CHANGES\n" in folded and folded.count("\nverdict:") == 1


# --- the board page --------------------------------------------------------------

def test_board_shows_questions_and_standing_and_escapes_what_it_shows(tmp_path):
    cli(tmp_path, "sim", "owner_condition", "--pause", "--thread", "a")
    sd = threads.state_dir(tmp_path)
    html = page.render(sd)
    assert re.search(r"conductor resume a --question [0-9a-f]{8} --approve \| --deny", html)
    assert "Merge <em>cedar#24</em> by rebase?" in html
    assert "needs owner" in html
    assert "<script" not in html.lower() and "default-src 'none'" in html
    # A PR title is data. Plant markup in one and see that it arrives escaped.
    world = sd / "threads" / "a.world.json"
    saved = json.loads(world.read_text())
    saved["prs"][0]["note"] = '<img src=x onerror=alert(1)>"><script>alert(2)</script>'
    world.write_text(json.dumps(saved))
    cli(tmp_path, "sim", "clean_approve", "--pause", "--thread", "z")
    run = threads.open_run(sd, "a")
    values = run.graph.get_state(run.config).values
    values["prs"]["cedar#24"]["brief"] = saved["prs"][0]["note"]
    run.graph.update_state(run.config, {"prs": values["prs"]})
    html = page.render(sd)
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "<img" not in html and "<script" not in html.lower()


def test_board_with_no_runs_and_the_command(tmp_path, capsys):
    sd = threads.state_dir(tmp_path)
    assert "Nothing is waiting for you." in page.render(sd) and "No saved runs." in page.render(sd)
    out = tmp_path / "board.html"
    assert cli(tmp_path, "board", "--out", str(out)) == 0 and out.read_text().startswith("<!doctype html>")
    capsys.readouterr()
    assert cli(tmp_path, "board", "--serve") == 2  # no port given, and none is guessed
    assert "no default port" in capsys.readouterr().err


def test_board_server_answers_get_slash_and_nothing_else(tmp_path):
    import threading
    import urllib.error
    import urllib.request
    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")
    server = page.make_server(threads.state_dir(tmp_path), 0)  # port 0: the system picks a free one
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            body = r.read().decode()
            assert r.status == 200 and "conductor resume b --question " in body
            assert 'http-equiv="refresh"' in body and r.headers["Cache-Control"] == "no-store"
        for path, method in (("/threads/b.json", "GET"), ("/", "POST")):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=b"x" if method == "POST" else None)
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(req)
            assert err.value.code in (404, 501)
    finally:
        server.shutdown()
        server.server_close()


def test_standing_says_ready_needs_owner_or_blocked(tmp_path):
    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")
    cli(tmp_path, "sim", "owner_condition", "--pause", "--thread", "a")
    sd = threads.state_dir(tmp_path)
    b, a = threads.peek(sd, "b"), threads.peek(sd, "a")
    assert threads.standing("birch#11", b["prs"], b["policy"])["state"] == "blocked"
    assert threads.standing("birch#11", b["prs"], b["policy"])["blocked"][0].startswith("no-approval")
    owner = threads.standing("cedar#24", a["prs"], a["policy"])
    assert owner["state"] == "needs owner" and "conditional" in owner["owner"]


# --- the MCP server --------------------------------------------------------------

def mcp_call(sd, name, args=None, *, allow=False):
    pytest.importorskip("mcp")
    from mcp.client.client import Client

    from conductor.mcp_server import build

    async def go():
        async with Client(build(Path(sd), allow_answers=allow)) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            result = await client.call_tool(name, args or {}) if name else None
            return names, result
    return asyncio.run(go())


def payload(result):
    data = result.structured_content
    return data["result"] if isinstance(data, dict) and set(data) == {"result"} else data


def test_mcp_offers_reading_tools_and_withholds_the_answer_tool_by_default(tmp_path):
    cli(tmp_path, "sim", "owner_condition", "--pause", "--thread", "a")
    sd = threads.state_dir(tmp_path)
    names, got = mcp_call(sd, "inbox")
    assert set(names) == {"inbox", "list_runs", "decision_log", "standing", "lint", "plan"}
    waiting = payload(got)
    assert waiting[0]["thread"] == "a" and waiting[0]["answers"] == ["approve", "deny"]
    assert waiting[0]["evidence"]["review"]["conditions"]
    _, got = mcp_call(sd, "standing", {"thread": "a"})
    assert payload(got)["cedar#24"]["state"] == "needs owner"
    _, got = mcp_call(sd, "lint", {"text": review()})
    assert payload(got)["level"] == "pause"
    _, got = mcp_call(sd, "decision_log", {"thread": "a"})
    assert payload(got)["state"] == "waiting" and payload(got)["decisions"][0]["tool"] == "dispatch_reviewer"
    _, got = mcp_call(sd, "answer_owner_question", {"thread": "a", "answer": "approve"})
    assert got.is_error  # not offered, so it cannot be called
    assert threads.peek(sd, "a")["state"] == "waiting"


def test_mcp_answer_tool_when_allowed_relays_and_records_the_answer(tmp_path):
    cli(tmp_path, "sim", "owner_condition", "--pause", "--thread", "a")
    sd = threads.state_dir(tmp_path)
    qid = threads.peek(sd, "a")["question_id"]
    names, got = mcp_call(sd, "answer_owner_question", {"thread": "a", "question_id": qid, "answer": "hold"},
                          allow=True)
    assert "answer_owner_question" in names
    assert got.is_error and threads.peek(sd, "a")["state"] == "waiting"  # hold does not fit a merge question
    assert "approve or deny" in got.content[0].text  # and the agent is told which answers do
    _, got = mcp_call(sd, "answer_owner_question", {"thread": "a", "question_id": "00000000", "answer": "approve"},
                      allow=True)
    assert got.is_error and "no longer 00000000" in got.content[0].text
    assert threads.peek(sd, "a")["state"] == "waiting"  # an answer meant for another question changes nothing
    _, got = mcp_call(sd, "answer_owner_question",
                      {"thread": "a", "question_id": qid, "answer": "approve", "note": "owner: yes"}, allow=True)
    done = payload(got)
    assert done["with"] == {"approve": True, "note": "owner: yes"}
    assert any("Merged cedar#24 by rebase" in ln for ln in done["happened"])
    assert done["now"]["state"] == "done"
    world = json.loads((sd / "threads" / "a.world.json").read_text())
    asked = [e for e in world["events"] if e["kind"] == "owner"]
    assert asked and asked[-1]["approve"] is True  # on the world's own record, so the audit holds the graph to it
    _, got = mcp_call(sd, "answer_owner_question", {"thread": "a", "question_id": qid, "answer": "approve"},
                      allow=True)
    assert got.is_error and "no open question" in got.content[0].text


def test_mcp_over_stdio_starts_and_answers(tmp_path):
    pytest.importorskip("mcp")
    import sys

    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters

    cli(tmp_path, "sim", "round_cap", "--pause", "--thread", "b")

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "conductor.cli", "mcp",
                                                                     "--state-dir", str(tmp_path)])
        async with Client(params) as client:
            return await client.call_tool("inbox", {})
    assert payload(asyncio.run(go()))[0]["thread"] == "b"


# --- Studio ----------------------------------------------------------------------

def test_studio_factory_builds_a_run_per_thread_that_keeps_its_settings(tmp_path, monkeypatch):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from conductor import studio
    monkeypatch.setenv("CONDUCTOR_STATE", str(tmp_path))
    saver = InMemorySaver()
    cfg = {"configurable": {"thread_id": "t-1", "scenario": "round_cap"}}

    def graph(config):  # a server compiles the factory's graph with its own checkpointer
        g = studio.make_graph(config)
        g.checkpointer = saver
        return g

    graph(cfg).invoke({}, cfg)
    snap = graph(cfg).get_state(cfg)
    question = snap.tasks[0].interrupts[0].value
    assert question["kind"] == "escalation" and "decision" in question["answer_with"]
    # The answering request names no scenario. The thread still continues its own run.
    bare = {"configurable": {"thread_id": "t-1"}}
    graph(bare).invoke(Command(resume={"decision": "hold"}), bare)
    done = graph(bare).get_state(bare).values
    assert done["status"] == "done" and done["prs"]["birch#11"]["state"] == "held"
    assert json.loads((tmp_path / "studio" / "t-1.settings.json").read_text()) == {"scenario": "round_cap",
                                                                                "model": "reference"}
    with pytest.raises(ValueError, match="no such scenario"):
        studio.make_graph({"configurable": {"scenario": "bogus"}})
    assert studio.make_graph().get_context_jsonschema()["properties"].keys() == {"scenario", "model"}


def test_langgraph_json_points_at_the_factory():
    spec = json.loads((Path(__file__).parent.parent / "langgraph.json").read_text())
    module, _, name = spec["graphs"]["conductor"].partition(":")
    import importlib
    assert callable(getattr(importlib.import_module(module), name))
