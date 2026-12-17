import pytest

from conductor import guards
from conductor.ledger import BAD_BLOCK, NO_BLOCK, load_reviews, parse_ledger, parse_review, read_trailer
from conductor.models import Policy, new_pr

LEDGER = """# PR pipeline ledger

Merge conventions: atlas, birch squash; cedar merge commit; dune rebase; elm merge commit.
Order constraint: cedar #39, then elm #2, then atlas #1.

## State

| PR | Branch | State | Head | Notes |
|---|---|---|---|---|
| atlas #2 | workflows | merged 2026-01-15 | | r1 APPROVE |
| cedar #37 | catchup | merged 2026-01-16 (squash ec86a5f) | e507c7f | r2 APPROVE on condition of squash |
| cedar #39 | feat/x | merged 2026-01-16 (merge commit f4cbc4b) | d84f9c6 | r3 APPROVE |
| elm #2 | feat/y | merged 2026-01-16 (rebase, main 51634b3) | 68daaad | r3 APPROVE |
| fir #2 | fit | closed, superseded by main | | r1 REQUEST_CHANGES |
| birch #7 | wip | open | abc1234 | r1 REQUEST_CHANGES |
"""


def test_ledger_policy_and_rows():
    policy, rows = parse_ledger(LEDGER)
    assert policy.merge_conventions == {"atlas": "squash", "birch": "squash", "cedar": "merge",
                                        "dune": "rebase", "elm": "merge"}
    assert policy.order == [["cedar#39", "elm#2", "atlas#1"]]
    assert policy.predecessors("atlas#1") == ["cedar#39", "elm#2"]
    assert policy.unread == [NO_BLOCK]
    by = {r["key"]: r for r in rows}
    assert by["cedar#37"]["merged_method"] == "squash"
    assert by["cedar#39"]["merged_method"] == "merge"
    assert by["elm#2"]["merged_method"] == "rebase"
    assert by["atlas#2"]["state"] == "merged" and by["atlas#2"]["merged_method"] is None
    assert by["fir#2"]["state"] == "closed"
    assert by["birch#7"]["state"] == "open"


REVIEW = """**Agent review (round 3): REQUEST_CHANGES**

Head reviewed: `c2d6759ad531c0be8b73b969412ae06d0b24dd9e` (confirmed against GitHub). Not merged.

## BLOCKING

1. **The retry loop never backs off.** Details follow.
   An indented continuation line that is not an item.
2. The changelog entry is false.

## NON-BLOCKING

- Rename a variable.

## OWNER DECISIONS

- Whether to keep the legacy endpoint.
"""


def test_review_request_changes():
    r = parse_review(REVIEW, reviewer="reviewer-9")
    assert (r["round"], r["verdict"], r["reviewer"]) == (3, "REQUEST_CHANGES", "reviewer-9")
    assert r["head"].startswith("c2d6759")
    assert len(r["blocking"]) == 2 and r["blocking"][0].startswith("The retry loop")
    assert r["owner_decisions"] == ["Whether to keep the legacy endpoint."]
    assert r["conditions"] == "" and r["required_method"] is None and r["trailer"] is False


BODY = "## BLOCKING\n\nNone.\n\n## RAN\n\n- the tests\n\n## OWNER DECISIONS\n\nNone.\n"


def trailer(verdict="APPROVE", head="e507c7f", method="any", conditions="none", blocking="0"):
    return (f"<!-- conductor\nverdict: {verdict}\nhead: {head}\nmerge-method: {method}\n"
            f"conditions: {conditions}\nblocking: {blocking}\n-->\n")


def approve(tail="", body="", end=None):
    end = trailer() if end is None else end
    return parse_review(f"**Agent review (round 2): APPROVE{tail}**\n\nHead reviewed: `e507c7f`\n\n{body}\n\n{BODY}\n{end}")


def pause(review, method="squash"):
    """Why a merge on this review would go to the owner. The atlas convention is squash."""
    pr = new_pr("atlas#1", {"repo": "atlas", "number": 1, "head": "e507c7f", "ci": "passing"})
    pr["reviews"] = [review]
    return guards.ask_owner("merge_pr", {"pr": "atlas#1", "method": method}, {"atlas#1": pr},
                            Policy(merge_conventions={"atlas": "squash"}))


def test_an_approval_with_a_clean_trailer_merges_by_convention_without_the_owner():
    r = approve()
    assert (r["verdict"], r["head"], r["trailer"], r["required_method"], r["conditions"]) == (
        "APPROVE", "e507c7f", True, None, "")
    assert pause(r, "squash") == ""
    assert "departs from the atlas convention" in pause(r, "merge")


def test_a_trailer_can_require_a_method_and_that_needs_no_owner():
    r = approve(end=trailer(method="merge"))
    assert r["required_method"] == "merge"
    assert pause(r, "merge") == ""
    pr = new_pr("atlas#1", {"repo": "atlas", "number": 1, "head": "e507c7f", "ci": "passing"})
    pr["reviews"] = [r]
    blocked = guards.check("merge_pr", {"pr": "atlas#1", "method": "squash"}, {"atlas#1": pr}, Policy())
    assert blocked == ["method: the approving review requires merge, not squash"]


def test_a_condition_in_the_trailer_always_goes_to_the_owner():
    r = approve(end=trailer(conditions="the owner signs off on the licence"))
    assert r["conditions"] == "the owner signs off on the licence"
    for method in ("squash", "merge", "rebase"):
        assert "code cannot check the condition" in pause(r, method)


@pytest.mark.parametrize("body", [
    "",
    "The branch will merge with main cleanly after the rebase the fixer did.",
    '**Merge with "Create a merge commit", not squash and not rebase-merge.** The approval is for that method.',
    "Condition on the approval: the owner must sign off on the licence change before this merges.",
    "Please land this as a merge\ncommit so that the cited commit ids stay reachable.",
    "Do **not** merge this until the owner has signed the CLA waiver.",
    "## Merge method: merge commit only, do not squash\n\nSee above.",
])
def test_an_approval_without_a_trailer_goes_to_the_owner_whatever_its_prose_says(body):
    r = approve(body=body, end="")
    assert r["verdict"] == "APPROVE" and r["trailer"] is False and r["required_method"] is None
    for method in ("squash", "merge", "rebase"):
        assert "no machine-readable trailer" in pause(r, method)


def test_the_first_line_of_an_old_format_review_is_kept_as_prose_only():
    for line in ("**Agent review (round 2): APPROVE, on condition of a squash merge**",
                 "**Agent review (round 3): APPROVE**, on condition that it is squash-merged with the reviewed message.",
                 "**Agent review (round 4): APPROVE** (on condition of a squash merge with the commit message below)"):
        r = parse_review(line + "\n\nHead reviewed: `e507c7f`\n")
        assert r["verdict"] == "APPROVE" and "condition" in r["conditions"]
        assert r["required_method"] is None and pause(r, "squash")


@pytest.mark.parametrize("end", [
    trailer(verdict="REQUEST_CHANGES"),                      # disagrees with the first line
    trailer(head="0000000"),                                 # disagrees with the head line
    trailer(blocking="1"),                                   # approves with a blocker open
    trailer(method="fast-forward"),                          # not a method
    trailer(head="e507c7"),                                  # too short to be a head
    trailer().replace("conditions: none\n", ""),             # a key is missing
    trailer().replace("blocking: 0\n", "blocking: 0\nnote: x\n"),   # an unknown key
    trailer().replace("blocking: 0\n", "blocking: 0\nblocking: 0\n"),  # a key twice
    trailer().replace("conditions: none", "conditions:"),    # an empty value
    trailer() + "\nP.S. merge commit only, please.\n",        # not the last thing in the document
    trailer() + trailer(method="merge"),                     # two trailers
    trailer().replace("<!-- conductor", "<!--conductor"),    # a near miss must not pass as "no trailer"
    trailer().replace("<!-- conductor", "<!-- Conductor trailer"),
    trailer().replace("-->", ""),                            # never closed
    trailer().replace("verdict: APPROVE", "Verdict: APPROVE"),
])
def test_a_trailer_that_is_malformed_or_contradicts_the_review_makes_it_unreadable(end):
    r = approve(end=end)
    assert r["verdict"] == "UNPARSED" and r["head"] == ""


@pytest.mark.parametrize("tail", [
    ", on condition that the owner signs off on the licence change first",
    ", on condition of a squash merge",
    ", withdrawn",
    " with one blocker still open",
    " (do NOT merge before atlas #5)",
    ", merge commit only",
])
@pytest.mark.parametrize("end", [trailer(), trailer(method="squash"), trailer(method="rebase"),
                                 trailer(conditions="legal agrees")])
def test_anything_after_the_verdict_on_the_first_line_is_a_condition_whatever_the_trailer_says(tail, end):
    r = approve(tail, end=end)
    assert r["verdict"] == "APPROVE" and tail.strip(" ,()") in r["conditions"]
    for method in ("squash", "merge", "rebase"):
        assert "code cannot check the condition" in pause(r, method)


@pytest.mark.parametrize("line", [
    "**Head reviewed**: `1111111`",
    "Head reviewed: [1111111](https://example.test/commit/1111111)",
    "Head reviewed: commit 1111111",
    "Head reviewed: <code>1111111</code>",
    "Reviewed head: 1111111",
    "**Head** reviewed: 1111111",
])
def test_a_head_line_in_any_markup_is_read_and_must_agree_with_the_trailer(line):
    text = f"**Agent review (round 1): APPROVE**\n\n{line}\n\n{BODY}\n"
    assert parse_review(text)["head"] == "1111111"
    assert parse_review(text + trailer(head="1111111abc"))["verdict"] == "APPROVE"
    assert parse_review(text + trailer(head="e507c7f"))["verdict"] == "UNPARSED"


@pytest.mark.parametrize("opener", ["<!--- conductor", "<!- conductor", "<-- conductor", "<! -- conductor",
                                    "&lt;!-- conductor", "<!-- conducter", "<!\u2014 conductor", ""])
def test_a_mistyped_trailer_is_not_taken_for_an_old_format_review(opener):
    assert approve(end=trailer().replace("<!-- conductor", opener))["verdict"] == "UNPARSED"


@pytest.mark.parametrize("wrap", [
    lambda t: "\n".join("    " + ln for ln in t.splitlines()) + "\n",       # an indented code block
    lambda t: "```\nan example trailer:\n" + t,                             # a fence that never closes
    lambda t: "<!-- DRAFT, superseded\n" + t,                               # inside an open comment
    lambda t: t.replace("blocking: 0", "blocking: " + "9" * 5000),          # a number no one meant
    lambda t: t.replace("blocking: 0", "blocking: \uff10"),                 # a digit that is not 0 to 9
])
def test_a_trailer_that_is_not_plainly_the_documents_own_is_rejected(wrap):
    assert approve(end=wrap(trailer()))["verdict"] == "UNPARSED"


def test_only_newlines_end_the_first_line():
    text = "**Agent review (round 1): APPROVE\u2028NOT GIVEN**\n\nHead reviewed: `e507c7f`\n"
    assert parse_review(text)["verdict"] == "UNPARSED"
    crlf = ("**Agent review (round 2): APPROVE**\n\nHead reviewed: `e507c7f`\n\n" + trailer()).replace("\n", "\r\n")
    assert parse_review(crlf)["trailer"] is True


@pytest.mark.parametrize("tail", [".", ":", " \u2705", "!", "**."])
def test_punctuation_after_the_verdict_is_still_a_plain_approval(tail):
    r = approve(tail)
    assert r["verdict"] == "APPROVE" and r["conditions"] == "" and pause(r, "squash") == ""


@pytest.mark.parametrize("tail", [" - all blockers resolved", " \u2014 clean", ": see notes", " (NOT GIVEN)",
                                  " with one caveat", " pending legal", " if CI stays green",
                                  # round six: nothing a person could read as doubt is a plain approval
                                  " \u2014", "?", " ???", " (?)", " \u274c", " \U0001f6ab", " \u2260", " [ ]", ": ___",
                                  " / ...", " |", "~~", ", \u043e\u0442\u043e\u0437\u0432\u0430\u043d\u043e",
                                  ", \u4e0d\u6279\u51c6", " \u2014 \u043e\u0442\u043a\u043b\u043e\u043d\u0435\u043d\u043e",
                                  " (\u64a4\u56de)"])
def test_words_set_off_from_the_verdict_are_a_condition(tail):
    r = approve(tail)
    assert r["verdict"] == "APPROVE" and r["conditions"] and "code cannot check the condition" in pause(r, "squash")


@pytest.mark.parametrize("tail", [" NOT GIVEN", " denied", " / REQUEST_CHANGES", "... no: request changes", " 2",
                                  " \u043e\u0442\u043e\u0437\u0432\u0430\u043d\u043e", " \u4e0d\u6279\u51c6",
                                  " " * 2000 + "NOT GIVEN", "." * 2000 + " withdrawn"])
def test_words_run_on_from_the_verdict_make_it_unreadable(tail):
    assert approve(tail)["verdict"] == "UNPARSED"


def test_ordinary_review_text_is_not_mistaken_for_structure():
    for body in ("This replaces the previously reviewed head 1111111, which lacked tests.",
                 "The fixer says head 2222222 reviewed fine locally.",
                 "<conductor-config> is the element the loader reads.",
                 "See `<!-- TODO -->` in the template."):
        r = approve(body=body)
        assert (r["verdict"], r["head"], r["trailer"]) == ("APPROVE", "e507c7f", True), body
    two = parse_review("**Agent review (round 1): APPROVE**\n\nHead reviewed: `abc1234def12`\n\n"
                       "Reviewed head: abc1234\n\n" + trailer(head="abc1234"))
    assert two["verdict"] == "APPROVE" and two["head"] == "abc1234def12"


def test_absurd_numbers_do_not_crash_the_parsers():
    big = "9" * 5000
    assert parse_review(f"**Agent review (round {big}): APPROVE**\n")["verdict"] == "UNPARSED"
    policy, rows = parse_ledger(f"| atlas #{big} | a | open |\nOrder constraint: atlas #{big}, then birch #2\n")
    assert rows == [] and policy.order == []


def test_a_review_that_cannot_be_read_still_says_which_head_it_was_about():
    r = parse_review("Agent review (round 1): REQUEST CHANGES\n\nHead reviewed: `abc1234`\n\n"
                     + trailer(verdict="REQUEST CHANGES", head="abc1234", blocking="1"))
    assert r["verdict"] == "UNPARSED" and r["head"] == "" and r["seen_head"] == "abc1234"
    pr = new_pr("atlas#1", {"repo": "atlas", "number": 1, "head": "abc1234", "ci": "passing"})
    pr["reviews"] = [r]
    assert guards.check("dispatch_reviewer", {"pr": "atlas#1", "focus": "x"}, {"atlas#1": pr},
                        Policy())[0].startswith("review-shopping")


def test_trailer_fields():
    assert read_trailer("no trailer here") == ("absent", {})
    state, got = read_trailer(trailer(head="ABC1234DEF", method="rebase", conditions="None"))
    assert state == "ok" and got == {"verdict": "APPROVE", "head": "abc1234def", "required_method": "rebase",
                                     "conditions": "", "blocking": 0}
    rc = parse_review("**Agent review (round 1): REQUEST_CHANGES**\n\nHead reviewed: `abc1234`\n\n## BLOCKING\n\n1. A bug.\n\n"
                      + trailer(verdict="REQUEST_CHANGES", head="abc1234", blocking="1"))
    assert (rc["verdict"], rc["head"], rc["trailer"], rc["blocking"]) == ("REQUEST_CHANGES", "abc1234", True, ["A bug."])


def test_the_head_can_come_from_the_trailer_alone_and_the_longer_form_is_kept():
    only = parse_review("**Agent review (round 1): APPROVE**\n\nLooks right.\n\n" + trailer(head="abc1234def5"))
    assert only["verdict"] == "APPROVE" and only["head"] == "abc1234def5"
    both = parse_review("**Agent review (round 1): APPROVE**\n\nHead reviewed: `abc1234def5678`\n\n" + trailer(head="abc1234"))
    assert both["head"] == "abc1234def5678"


def test_the_verdict_is_read_from_the_first_line_or_not_at_all():
    quoted = ("**Agent review (round 3): REQUEST CHANGES**\n\nHead reviewed: `abc1234`\n\n"
              "Last time I wrote: Agent review (round 2): APPROVE, on condition of a squash merge\n")
    r = parse_review(quoted)
    assert (r["verdict"], r["round"], r["required_method"]) == ("REQUEST_CHANGES", 3, None)
    titled = "# Review of the PR\n\nVerdict: REQUEST_CHANGES\n\n> Agent review (round 2): APPROVE\n"
    assert parse_review(titled)["verdict"] == "UNPARSED"
    template = "**Agent review (round 1): APPROVE / REQUEST_CHANGES**\n\nHead reviewed: `abc1234`\n"
    assert parse_review(template)["verdict"] == "UNPARSED"
    assert parse_review("Agent review (round 1): APPROVED-ISH")["verdict"] == "UNPARSED"
    assert parse_review("**Agent review (round 1): APPROVE NOT GIVEN**\n\nHead reviewed: `abc1234`")["verdict"] == "UNPARSED"
    assert parse_review("**Agent review (round 1): APPROVE... no: request changes**")["verdict"] == "UNPARSED"
    assert parse_review("LGTM, ship it")["verdict"] == "UNPARSED"


def test_the_head_is_one_unambiguous_sha_or_nothing():
    old = lambda body: parse_review("**Agent review (round 1): APPROVE**\n\n" + body)
    assert old("Head reviewed: `ABC1234DEF`\n")["head"] == "abc1234def"
    assert old("**Head reviewed:** `abc1234def`\n")["head"] == "abc1234def"
    assert old("Head reviewed: `abc123`\n")["head"] == ""
    assert old("Looks good.\n")["head"] == ""
    two = old("Head reviewed: `abc1234`\n\nHead reviewed: `def5678`\n")
    assert two["verdict"] == "UNPARSED"


def block(*inner):
    return "\n".join(["<!-- conductor-policy", *inner, "-->"]) + "\n"


def test_policy_comes_from_the_policy_block():
    table = "| cedar #39 | a | open |\n| elm #2 | b | open |\n"
    policy, _ = parse_ledger("# Ledger\n\n" + block("convention: Atlas squash", "convention: birch merge",
                                                    "order: cedar#39 Elm#2 atlas#1", "order: birch#04 birch#5") + table)
    assert policy.merge_conventions == {"atlas": "squash", "birch": "merge"}
    assert policy.order == [["cedar#39", "elm#2", "atlas#1"], ["birch#4", "birch#5"]]
    assert policy.unread == [] and policy.convention("Atlas") == "squash"
    assert policy.predecessors("Atlas#1") == ["cedar#39", "elm#2"]
    empty, _ = parse_ledger(block())  # a ledger may declare that it has no policy
    assert empty.unread == [] and empty.order == [] and empty.merge_conventions == {}


def test_a_ledger_without_a_policy_block_is_read_and_not_vouched_for():
    policy, _ = parse_ledger(LEDGER)
    assert policy.merge_conventions["atlas"] == "squash" and policy.order == [["cedar#39", "elm#2", "atlas#1"]]
    assert policy.unread == [NO_BLOCK]
    pr = new_pr("atlas#1", {"repo": "atlas", "number": 1, "head": "e507c7f", "ci": "passing"})
    pr["reviews"] = [approve()]  # even a clean trailer and the convention's own method pause
    why = guards.ask_owner("merge_pr", {"pr": "atlas#1", "method": "squash"}, {"atlas#1": pr}, policy)
    assert "could not be read in full" in why and "no conductor-policy block" in why


@pytest.mark.parametrize("inner", [
    ["convention: atlas fast-forward"],                  # not a method
    ["convention: atlas, birch squash"],                 # one repo to a line
    ["convention: atlas squash", "convention: atlas rebase"],
    ["order: atlas#1"],                                   # a chain needs two
    ["order: atlas#1 birch#2 atlas#1"],                   # a pull request twice
    ["order: atlas#5 birch#6 atlas#05"],                  # ... however the number is written
    ["convention: atl\u0430s squash"],                    # a Cyrillic letter: not the same repo
    ["order: atlas #1 birch #2"],                         # the key is repo#n
    ["order: atlas#1, then birch#2"],
    ["note: squash everything"],                          # an unknown key
    ["convention: atlas squash", ""],                     # a blank line
    ["Convention: atlas squash"],
    ["order: atlas#" + "9" * 5000 + " birch#2"],
])
def test_a_malformed_policy_block_is_not_trusted(inner):
    policy, _ = parse_ledger(block(*inner))
    assert policy.unread == [BAD_BLOCK] and policy.order == [] and policy.merge_conventions == {}


@pytest.mark.parametrize("text", [
    block("convention: atlas squash") + block("convention: atlas rebase"),           # two blocks
    "    " + block("convention: atlas squash").replace("\n", "\n    "),               # indented, so a code sample
    "```\n" + block("convention: atlas squash"),                                    # inside an open fence
    "<!-- draft\n" + block("convention: atlas squash"),                             # inside an open comment
    block("convention: atlas squash").replace("<!-- conductor-policy", "<!-- conductor-polcy"),
    block("convention: atlas squash").replace("<!-- conductor-policy", "<!--conductor-policy"),
    block("convention: atlas squash").replace("-->", ""),                           # never closed
    "<!-- conductor\nverdict: APPROVE\n-->\n",                                      # a review trailer, in a ledger
])
def test_a_policy_block_that_is_not_plainly_the_ledgers_own_is_not_trusted(text):
    policy, _ = parse_ledger(text)
    assert policy.unread == [BAD_BLOCK] and policy.merge_conventions == {}


@pytest.mark.parametrize("line, order", [
    ("Order constraint: atlas #1 only after cedar #39.", [["cedar#39", "atlas#1"]]),
    ("Order constraints: cedar #39 -> elm #2", [["cedar#39", "elm#2"]]),
    ("**Order constraint:** cedar #39, then elm #2.", [["cedar#39", "elm#2"]]),
    ("1. Order constraint: Cedar #39, then elm #2.", [["cedar#39", "elm#2"]]),
    ("- `Order constraint`: my__repo #39, then elm #2.", [["my__repo#39", "elm#2"]]),
])
def test_the_older_order_lines_are_still_read_in_the_right_direction(line, order):
    policy, _ = parse_ledger(line + "\n")
    assert policy.order == order and policy.unread == [NO_BLOCK]


@pytest.mark.parametrize("line", [
    "Order constraint: PR #39 in cedar, then elm PR #2",
    "Order constraint: cedar #39 unless elm #2 is urgent",
    "Order constraint: see the planning doc",
    "Order constraint: birch #6, then atlas #5, then birch #6",
    "Order constraint: atlas #" + "9" * 5000 + ", then birch #2",
    "Merge conventions:",
    "Merge conventions: atlas squash; cedar whatever works.",
    "Merge conventions: atlas, never squash",
    "Merge conventions: atlas, cannot squash",
    "Merge conventions: atlas squash; atlas rebase",
    "Merge conventions: atlas, birch squash",   # nothing else in this ledger says birch is a repo
])
def test_an_older_line_that_cannot_be_read_is_named_with_or_without_a_block(line):
    policy, _ = parse_ledger(line + "\n")
    assert policy.order == [] and policy.merge_conventions == {}
    assert policy.unread[0] == NO_BLOCK and len(policy.unread) == 2
    beside, _ = parse_ledger(block("convention: cedar rebase") + line + "\n")
    assert beside.merge_conventions == {"cedar": "rebase"} and len(beside.unread) == 1


def test_an_older_line_must_agree_with_the_block():
    same = "| cedar #39 | a | open |\n| elm #2 | b | open |\n" + block("convention: atlas squash", "order: cedar#39 elm#2")
    agree, _ = parse_ledger(same + "Merge conventions: atlas squash.\nOrder constraint: cedar #39, then elm #2.\n")
    assert agree.unread == []
    for line in ("Merge conventions: atlas rebase.", "Merge conventions: birch squash.",
                 "Order constraint: elm #2, then cedar #39.", "Order constraint: cedar #39, then elm #2, then atlas #1."):
        policy, _ = parse_ledger(same + line + "\n")
        assert len(policy.unread) == 1 and "says something the conductor-policy block does not" in policy.unread[0]
        assert policy.merge_conventions == {"atlas": "squash"} and policy.order == [["cedar#39", "elm#2"]]


def test_no_other_line_of_a_ledger_is_interpreted():
    prose = ("3. verdict posted on the PR; APPROVE and CI not failing: merge with the repo's convention; else back to 1\n"
             "## Conventions\n\nMerge order: birch before atlas\n_Constraint_: birch must land before atlas\n"
             "2026-01-16: atlas #15 merged (squash) after r3 APPROVE, then birch #37.\n"
             "| atlas #1 | feat/order-service | merged 2026-01-15 | | Order history page |\n")
    with_block, rows = parse_ledger(block("convention: atlas squash") + prose)
    assert with_block.unread == [] and with_block.order == [] and len(rows) == 1
    without, _ = parse_ledger(prose)
    assert without.unread == [NO_BLOCK]


def test_conventions_in_the_older_form_are_all_or_nothing():
    table = "| atlas #1 | a | open |\n| birch #2 | b | open |\n"
    line = "**Merge conventions:** automerge squash; Atlas and birch rebase; search-and-replace squash.\n"
    policy, _ = parse_ledger(line + table)
    assert policy.merge_conventions == {"automerge": "squash", "atlas": "rebase", "birch": "rebase",
                                        "search-and-replace": "squash"}
    assert policy.unread == [NO_BLOCK] and policy.convention("Atlas") == "rebase"


def test_a_very_long_line_does_not_stall_the_parsers():
    import time

    started = time.monotonic()
    parse_ledger("x" * 200_000 + "\n" + "a" * 100_000 + " #1\n")
    parse_review("**Agent review (round 1): APPROVE**\n\n" + "y" * 200_000 + "\n")
    assert time.monotonic() - started < 2


def test_ledger_state_cells_are_merged_only_when_they_plainly_say_so():
    cells = [
        ("merged 2026-01-16 (Rebase, main 51634b3)", "merged", "rebase"),
        ("**merged** 2026-01-16", "merged", None),
        ("merged (squash)", "merged", "squash"),
        ("Merged 2026-01-15 after a rebase onto main", "open", None),
        ("merged (rebase conflict fixed by hand; squash)", "merged", None),
        ("merged (rebase conflict fixed by hand)", "merged", None),
        ("merged (squash was refused by the forge; done by hand)", "merged", None),
        ("merged, then reverted", "open", None),
        ("merged (squash) then backed out", "open", None),
        ("merged locally, not pushed", "open", None),
        ("merged into staging only", "open", None),
    ]
    text = "".join(f"  | [atlas #{i}](https://example.test/{i}) | b | {c} |\n" for i, (c, _, _) in enumerate(cells, 1))
    _, rows = parse_ledger(text)
    assert [(r["state_text"].replace("**", ""), r["state"], r["merged_method"]) for r in rows] == [
        (c.replace("**", ""), s, m) for c, s, m in cells]


def test_load_reviews(tmp_path):
    (tmp_path / "birch-7-r1.md").write_text(REVIEW)
    (tmp_path / "birch-7-squash-msg.txt").write_text("not a review")
    (tmp_path / "notes.md").write_text("not a review either")
    got = load_reviews(tmp_path)
    # The file says round 1 and its text says round 3: the record contradicts itself and is not trusted.
    assert [(r["key"], r["round"], r["verdict"]) for r in got] == [("birch#7", 1, "UNPARSED")]
    (tmp_path / "birch-7-r3.md").write_text(REVIEW)
    assert [(r["round"], r["verdict"]) for r in load_reviews(tmp_path)] == [(1, "UNPARSED"), (3, "REQUEST_CHANGES")]


def test_zero_padded_numbers_in_an_order_line_still_bind():
    policy, _ = parse_ledger(block("convention: atlas squash", "convention: birch merge", "order: birch#06 atlas#005"))
    assert policy.order == [["birch#6", "atlas#5"]] and policy.predecessors("atlas#5") == ["birch#6"]
    assert policy.unread == []


def test_an_order_line_naming_a_repo_the_ledger_does_not_know_is_not_trusted():
    policy, _ = parse_ledger(block("convention: atlas squash", "convention: birch merge", "order: birch#6 atlsa#5"))
    assert len(policy.unread) == 1 and "atlsa" in policy.unread[0]


@pytest.mark.parametrize("wrap", [
    lambda b: "The flow is fix --> review.\n<!-- draft, not in force yet:\n" + b,
    lambda b: "Close it with </pre> when done.\n<pre>\n" + b + "</pre>\n",
    lambda b: "<script>\n" + b + "</script>\n",
    lambda b: "<textarea>\n" + b + "</textarea>\n",
])
def test_a_block_inside_markup_that_hides_it_is_not_trusted_whatever_came_before(wrap):
    policy, _ = parse_ledger(wrap(block("convention: atlas squash")))
    assert policy.unread == [BAD_BLOCK]


@pytest.mark.parametrize("line", [
    "| Head reviewed | 1111111 |", "1. Head reviewed: 1111111", "+ Head reviewed: 1111111", "\u2022 Head reviewed: 1111111",
    "(Head reviewed: 1111111)", "[Head reviewed]: 1111111", "~~Head reviewed: 1111111~~", "<b>Head reviewed</b>: 1111111",
])
def test_a_head_line_inside_a_table_or_list_is_read_and_must_agree_with_the_trailer(line):
    text = f"**Agent review (round 1): APPROVE**\n\n{line}\n\n{BODY}\n"
    assert parse_review(text + trailer(head="e507c7f"))["verdict"] == "UNPARSED"
    assert parse_review(text + trailer(head="1111111"))["head_line"] is True


@pytest.mark.parametrize("line", ["Head: 1111111", "Head SHA: 1111111", "Head commit reviewed: 1111111",
                                  "- [x] Head reviewed: 1111111", "Head reviewed:\n1111111", "Looks right."])
def test_a_trailer_head_that_no_head_line_confirms_goes_to_the_owner(line):
    r = parse_review(f"**Agent review (round 1): APPROVE**\n\n{line}\n\n{BODY}\n" + trailer())
    assert r["verdict"] == "APPROVE" and r["head"] == "e507c7f" and r["head_line"] is False
    for method in ("squash", "merge", "rebase"):
        assert "no head line in the review confirms it" in pause(r, method)


def test_markup_around_the_verdict_word_and_a_byte_order_mark_are_tolerated():
    for first in ("Agent review (round 2): **APPROVE**", "**Agent review (round 2):** APPROVE",
                  "Agent review (round 2): `APPROVE`", "\ufeff**Agent review (round 2): APPROVE**"):
        r = parse_review(f"{first}\n\nHead reviewed: `e507c7f`\n\n{BODY}\n" + trailer())
        assert r["verdict"] == "APPROVE" and pause(r, "squash") == "", first
