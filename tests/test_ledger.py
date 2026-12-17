import pytest

from conductor import guards
from conductor.ledger import load_reviews, parse_ledger, parse_review, read_conditions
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
    assert r["conditions"] == "" and r["required_method"] is None


CLEAN = "## BLOCKING\n\nNone.\n\n## NON-BLOCKING\n\nNone.\n\n## RAN\n\n- the tests\n\n## OWNER DECISIONS\n\nNone.\n"


def approve(tail="", body="", rest=CLEAN):
    return parse_review(f"**Agent review (round 2): APPROVE{tail}**\n\nHead reviewed: `e507c7f`\n\n{body}\n\n{rest}")


def pause(review, method="squash"):
    """Why a merge on this review, by the atlas convention unless told otherwise, would go to the owner."""
    pr = new_pr("atlas#1", {"repo": "atlas", "number": 1, "head": "e507c7f", "ci": "passing"})
    pr["reviews"] = [review]
    return guards.ask_owner("merge_pr", {"pr": "atlas#1", "method": method}, {"atlas#1": pr},
                            Policy(merge_conventions={"atlas": "squash"}))


def test_a_plain_approval_needs_no_owner():
    r = approve()
    assert r["verdict"] == "APPROVE" and r["required_method"] is None and pause(r) == ""


def test_the_three_places_real_reviews_put_conditions():
    inside = parse_review("**Agent review (round 2): APPROVE, on condition of a squash merge**\n\nHead reviewed: `e507c7f`")
    after = parse_review("**Agent review (round 3): APPROVE**, on condition that it is squash-merged with the reviewed message.\n\nHead reviewed: `7a35528`")
    parens = parse_review("**Agent review (round 4): APPROVE** (on condition of a squash merge with the commit message below)\n\nHead reviewed: `b85852d`")
    for r in (inside, after, parens):
        assert r["verdict"] == "APPROVE" and r["required_method"] == "squash" and "condition" in r["conditions"]
    assert inside["conditions_extra"] == "" and pause(inside) == ""
    assert after["conditions_extra"] == "with the reviewed message"  # more than a method: the owner sees it
    assert parens["conditions_extra"] == "with the commit message below"
    plain = parse_review("**Agent review (round 3): APPROVE**\n\nHead reviewed: `d84f9c6`")
    assert plain["conditions"] == "" and plain["required_method"] is None and plain["conditions_extra"] == ""


def test_the_plain_form_is_the_only_thing_that_requires_a_method():
    assert read_conditions("on condition of a squash merge") == ("squash", "")
    assert read_conditions("on condition of a merge commit") == ("merge", "")
    assert read_conditions("on condition that it is rebase-merged") == ("rebase", "")
    for loose in ("requires rebase", "conditional on a rebase", "with rebase",  # the act, or the method?
                  "on condition of a squash or rebase merge", "on condition that the owner signs off",
                  "on condition of a squash merge being avoided", "merge by squash unless told otherwise"):
        assert read_conditions(loose) == (None, loose)


@pytest.mark.parametrize("tail", [
    ", but don't squash this", ", do not squash or rebase", ", this must not be squashed", ", without squashing",
    ", cannot be squash-merged, the commit ids must stay reachable", ", on condition that it is never rebased",
    " (now that the branch is rebased onto main)", ", requires rebase", " with rebase",
    ", on condition that the owner signs off on the licence change first",
])
def test_a_verdict_line_that_is_not_the_plain_form_requires_nothing_and_asks_the_owner(tail):
    r = approve(tail)
    assert r["required_method"] is None and r["conditions_extra"] and "condition code cannot check" in pause(r)


@pytest.mark.parametrize("line", [
    "The branch will merge with main cleanly after the rebase the fixer did.",
    "- Clean merge with main, without a rebase.",
    "- Consider allowing merge by squash only in the repo settings later.",
    "The approval is for this head only, as rebased by the fixer.",
    "Do not merge with squash.",
    "There is no other way to keep the cited ids reachable: a merge commit is required.",
    "A squash merge must not be used here.",
    "The approval is for anything but a squash merge.",
    "Every method except squash is fine.",
    "Squash is ruled out; the history has to stay.",
    "I squashed locally to test it; nothing here is about how it merges.",
    "The merge method matters here, see below.",
    "This has to land as a fast-forward.",
])
def test_any_talk_of_a_merge_method_in_the_body_asks_the_owner_whatever_is_proposed(line):
    r = approve(body=line)
    assert r["required_method"] is None
    for method in ("squash", "merge", "rebase"):
        assert "code does not interpret" in pause(r, method)


def test_method_talk_under_ran_is_what_the_reviewer_did_not_a_requirement():
    r = approve(rest=CLEAN.replace("- the tests", "- squashed locally, rebased on main, and ran the tests"))
    assert pause(r) == ""


def test_a_body_that_agrees_with_the_verdict_adds_no_doubt_and_one_that_hedges_does():
    agree = approve(", on condition of a squash merge", "Squash merge is how this lands.")
    assert agree["required_method"] == "squash" and pause(agree) == ""
    for hedge in ("The approval does not cover a squash.",
                  "No other method is acceptable: the approval is for a squash merge.",
                  "A rebase merge would also be fine."):
        r = approve(", on condition of a squash merge", hedge)
        assert pause(r), hedge


def test_method_requirement_in_the_body_is_never_required_and_always_asks():
    body = ('**Agent review (round 3): APPROVE**\n\nHead reviewed: `2884241`\n\n'
            '**Merge with "Create a merge commit", not squash and not rebase-merge.** The approval is for that method.\n\n'
            '## OWNER DECISIONS\n\n- **Merge method: "Create a merge commit" is required.** Only a merge commit keeps the ids reachable. A squash would not.\n')
    r = parse_review(body)
    assert r["required_method"] is None and "merge, rebase, squash" in r["method_doubt"]
    assert pause(r, "merge") and pause(r, "squash")


@pytest.mark.parametrize("text", [
    "**Agent review (round 2): APPROVE, on condition of a squash merge\nand only once the owner has signed off on the licence change**\n\nHead reviewed: `e507c7f`\n",
    "**Agent review (round 2): APPROVE**\n\nHead reviewed: `e507c7f`\n\nCondition on the approval: the owner must sign off on the licence change before this merges.\n",
    "**Agent review (round 2): APPROVE**\n\nHead reviewed: `e507c7f`\n\nDo not merge until the security team has looked.\n",
    "**Agent review (round 2): APPROVE**\n\nHead reviewed: `e507c7f`\n\nThis approval assumes the migration has been run.\n",
    "**Agent review (round 2): APPROVE**\n\nHead reviewed: `e507c7f`\n\nCollapsing the commits would orphan the records, and I do not approve that.\n",
])
def test_a_condition_off_the_verdict_line_still_asks_the_owner(text):
    assert pause(parse_review(text))


def test_a_head_line_in_the_verdict_paragraph_is_not_a_condition():
    r = parse_review("**Agent review (round 2): APPROVE**\nHead reviewed: `e507c7f`\n\n" + CLEAN)
    assert (r["verdict"], r["head"], r["conditions"]) == ("APPROVE", "e507c7f", "") and pause(r) == ""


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


def test_the_head_is_one_unambiguous_sha_or_nothing():
    assert approve()["head"] == "e507c7f"
    upper = parse_review("**Agent review (round 1): APPROVE**\n\nHead reviewed: `ABC1234DEF`\n")
    assert upper["head"] == "abc1234def"
    short = parse_review("**Agent review (round 1): APPROVE**\n\nHead reviewed: `abc123`\n")
    assert short["head"] == ""
    two = parse_review("**Agent review (round 1): APPROVE**\n\nHead reviewed: `abc1234`\n\nHead reviewed: `def5678`\n")
    assert two["head"] == ""
    assert parse_review("**Agent review (round 1): APPROVE**\n\nLooks good.\n")["head"] == ""


def test_blocking_items_under_none_are_notes_on_what_was_retested():
    done = approve(rest="## BLOCKING\n\nNone. The round 1 items are resolved:\n\n1. The retry loop.\n2. The changelog.\n")
    assert done["blocking"] == [] and pause(done) == ""
    assert approve(rest="## BLOCKING\n\n**None.**\n")["blocking"] == []
    live = approve(rest="## BLOCKING\n\n1. Still broken.\n")
    assert live["blocking"] == ["Still broken."] and "not plainly empty" in pause(live)


@pytest.mark.parametrize("section", [
    "## BLOCKING\n\nNone of the round-1 items were fixed:\n\n1. The retry loop.\n",
    "## BLOCKING\n\nNone new. Still open from round 1:\n\n- The retry loop.\n",
    "## Blocking issues\n\n1. The retry loop.\n",
    "## BLOCKING:\n\n1. The retry loop.\n",
    "## BLOCKING (1)\n\n1. The retry loop.\n",
    "### BLOCKING\n\n1. The retry loop.\n",
    "**BLOCKING**\n\n1. The retry loop.\n",
    "## BLOCKING\n\n1) The retry loop.\n",
    "## BLOCKING\n\n+ The retry loop.\n",
    "## BLOCKING\n\n   - The retry loop.\n",
    "## BLOCKING\n\nThe retry loop never backs off, and that has to change.\n",
    "## BLOCKING\n\n### 1. The retry loop\n\nIt never backs off.\n",
    "## BLOCKING\n\nNone.\n\n## NON-BLOCKING\n\nNone.\n\n## BLOCKING\n\n1. Found late: the retry loop.\n",
])
def test_a_blocking_section_that_is_not_plainly_empty_asks_the_owner(section):
    r = approve(rest=section)
    assert r["blocking"] and "not plainly empty" in pause(r)


@pytest.mark.parametrize("line, order, unread", [
    ("Order constraint: atlas #1 only after cedar #39.", [["cedar#39", "atlas#1"]], 0),
    ("Order constraints: cedar #39 -> elm #2", [["cedar#39", "elm#2"]], 0),
    ("**Order constraint:** cedar #39, then elm #2.", [["cedar#39", "elm#2"]], 0),
    ("Order constraint: PR #39 in cedar, then elm PR #2", [], 1),
    ("Order constraint: cedar #39 unless elm #2 is urgent", [], 1),
    ("Order constraint: see the planning doc", [], 1),
])
def test_order_lines_are_read_in_the_right_direction_or_kept_as_unread(line, order, unread):
    policy, _ = parse_ledger(line + "\n")
    assert policy.order == order and len(policy.unread) == unread


def test_convention_lines_that_cannot_be_read_are_kept_as_unread():
    policy, _ = parse_ledger("**Merge conventions:** automerge squash; atlas and birch rebase; cedar whatever works; search-and-replace squash.\n")
    assert policy.merge_conventions == {"automerge": "squash", "atlas": "rebase", "birch": "rebase",
                                        "search-and-replace": "squash"}
    assert policy.unread == ["merge convention: cedar whatever works"]
    listed, _ = parse_ledger("Merge conventions:\n- atlas squash\n")
    assert listed.merge_conventions == {} and len(listed.unread) == 1
    for negated in ("atlas, never squash", "atlas and never rebase", "atlas not squash"):
        policy, _ = parse_ledger(f"Merge conventions: {negated}\n")
        assert policy.merge_conventions == {} and len(policy.unread) == 1, negated


@pytest.mark.parametrize("line", [
    "Merge order: cedar #39, then elm #2.", "Order: cedar #39, then elm #2.", "Ordering: cedar #39 first.",
    "Order constraint (hard): cedar #39, then elm #2.", "Merge conventions (per repo): atlas squash.",
    "**Merge method**: squash everywhere.",
])
def test_a_policy_looking_line_in_a_form_that_is_not_read_is_kept_as_unread(line):
    policy, _ = parse_ledger(line + "\n")
    assert policy.order == [] and policy.merge_conventions == {} and len(policy.unread) == 1


def test_an_explicit_none_is_not_an_unread_line():
    policy, _ = parse_ledger("Order constraints: none\n")
    assert policy.order == [] and policy.unread == []


def test_ledger_state_cells():
    _, rows = parse_ledger("| atlas #1 | a | Merged 2026-01-15 after a rebase onto main |\n"
                           "| atlas #2 | b | merged 2026-01-16 (Rebase, main 51634b3) |\n"
                           "| atlas #3 | c | merged (rebase conflict fixed by hand; squash) |\n"
                           "  | atlas #4 | d | **merged** 2026-01-16 |\n"
                           "| atlas #5 | e | merged, then reverted |\n")
    assert [(r["state"], r["merged_method"]) for r in rows] == [
        ("merged", None), ("merged", "rebase"), ("merged", None), ("merged", None), ("open", None)]


def test_unparseable_review_is_not_an_approval():
    r = parse_review("LGTM, ship it")
    assert r["verdict"] == "UNPARSED"


def test_load_reviews(tmp_path):
    (tmp_path / "birch-7-r1.md").write_text(REVIEW)
    (tmp_path / "birch-7-squash-msg.txt").write_text("not a review")
    (tmp_path / "notes.md").write_text("not a review either")
    got = load_reviews(tmp_path)
    assert [(r["key"], r["round"]) for r in got] == [("birch#7", 3)]
