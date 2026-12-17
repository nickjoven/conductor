import pytest

from conductor.ledger import load_reviews, method_claims, parse_ledger, parse_review, read_conditions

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


def approve(tail="", body=""):
    return parse_review(f"**Agent review (round 2): APPROVE{tail}**\n\nHead reviewed: `e507c7f`\n\n{body}\n")


def test_the_three_places_real_reviews_put_conditions():
    inside = parse_review("**Agent review (round 2): APPROVE, on condition of a squash merge**\n\nHead reviewed: `e507c7f`")
    after = parse_review("**Agent review (round 3): APPROVE**, on condition that it is squash-merged with the reviewed message.\n\nHead reviewed: `7a35528`")
    parens = parse_review("**Agent review (round 4): APPROVE** (on condition of a squash merge with the commit message below)\n\nHead reviewed: `b85852d`")
    for r in (inside, after, parens):
        assert r["verdict"] == "APPROVE" and r["required_method"] == "squash" and "condition" in r["conditions"]
    assert inside["conditions_extra"] == ""
    assert after["conditions_extra"] == "with the reviewed message"  # more than a method: the owner sees it
    assert parens["conditions_extra"] == "with the commit message below"
    plain = parse_review("**Agent review (round 3): APPROVE**\n\nHead reviewed: `d84f9c6`")
    assert plain["conditions"] == "" and plain["required_method"] is None and plain["conditions_extra"] == ""


@pytest.mark.parametrize("tail, forbidden", [
    (", but don't squash this", ["squash"]),
    (", do not squash or rebase", ["rebase", "squash"]),
    (", this must not be squashed", ["squash"]),
    (", without squashing", ["squash"]),
    (", cannot be squash-merged, the commit ids must stay reachable", ["squash"]),
    (", on condition that it is never rebased", ["rebase"]),
])
def test_a_negated_method_on_the_verdict_line_is_forbidden_never_required(tail, forbidden):
    r = approve(tail)
    assert r["required_method"] is None and r["forbidden_methods"] == forbidden
    assert r["conditions_extra"]  # the condition was not read, so the owner is asked


def test_a_method_mentioned_in_passing_is_a_hint_not_a_requirement():
    r = approve(" (now that the branch is rebased onto main)")
    assert r["required_method"] is None and r["hinted_methods"] == ["rebase"]


@pytest.mark.parametrize("line, hinted, forbidden", [
    ("The branch will merge with main cleanly after the rebase the fixer did.", ["rebase"], []),
    ("- Clean merge with main, without a rebase.", [], ["rebase"]),
    ("- Consider allowing merge by squash only in the repo settings later.", ["squash"], []),
    ("The approval is for this head only, as rebased by the fixer.", ["rebase"], []),
    ("Do not merge with squash.", [], ["squash"]),
    ("I squashed locally to test it; nothing here is about how it merges.", [], []),
])
def test_the_review_body_never_makes_a_method_required(line, hinted, forbidden):
    r = approve(body=line)
    assert r["required_method"] is None
    assert (r["hinted_methods"], r["forbidden_methods"]) == (hinted, forbidden)


def test_method_requirement_in_the_body_becomes_a_hint_and_two_bans():
    body = ('**Agent review (round 3): APPROVE**\n\nHead reviewed: `2884241`\n\n'
            '**Merge with "Create a merge commit", not squash and not rebase-merge.** The approval is for that method.\n\n'
            '## OWNER DECISIONS\n\n- **Merge method: "Create a merge commit" is required.** Only a merge commit keeps the ids reachable. A squash would not.\n')
    r = parse_review(body)
    assert r["required_method"] is None
    assert r["hinted_methods"] == ["merge"] and r["forbidden_methods"] == ["rebase", "squash"]


def test_method_words():
    assert method_claims("a squash merge") == ({"squash"}, set())
    assert method_claims("a merge commit, not squash and not rebase-merge") == ({"merge"}, {"squash", "rebase"})
    assert method_claims("squash or rebase, either is fine") == ({"squash", "rebase"}, set())
    assert method_claims("nothing about methods") == (set(), set())
    assert read_conditions("on condition of a squash merge") == ("squash", "")
    assert read_conditions("on condition of a squash or rebase merge") == (None, "on condition of a squash or rebase merge")
    assert read_conditions("on condition that the owner signs off") == (None, "on condition that the owner signs off")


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
    done = approve(body="## BLOCKING\n\nNone. The round 1 items are resolved:\n\n1. The retry loop.\n2. The changelog.\n")
    assert done["blocking"] == []
    live = approve(body="## BLOCKING\n\n1. Still broken.\n")
    assert live["blocking"] == ["Still broken."]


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
    policy, _ = parse_ledger("**Merge conventions:** automerge squash; atlas and birch rebase; cedar whatever works.\n")
    assert policy.merge_conventions == {"automerge": "squash", "atlas": "rebase", "birch": "rebase"}
    assert policy.unread == ["merge convention: cedar whatever works"]
    listed, _ = parse_ledger("Merge conventions:\n- atlas squash\n")
    assert listed.merge_conventions == {} and len(listed.unread) == 1


def test_ledger_state_cells():
    _, rows = parse_ledger("| atlas #1 | a | Merged 2026-01-15 after a rebase onto main |\n"
                           "| atlas #2 | b | merged 2026-01-16 (Rebase, main 51634b3) |\n")
    assert [(r["state"], r["merged_method"]) for r in rows] == [("merged", None), ("merged", "rebase")]


def test_unparseable_review_is_not_an_approval():
    r = parse_review("LGTM, ship it")
    assert r["verdict"] == "UNPARSED"


def test_load_reviews(tmp_path):
    (tmp_path / "birch-7-r1.md").write_text(REVIEW)
    (tmp_path / "birch-7-squash-msg.txt").write_text("not a review")
    (tmp_path / "notes.md").write_text("not a review either")
    got = load_reviews(tmp_path)
    assert [(r["key"], r["round"]) for r in got] == [("birch#7", 3)]
