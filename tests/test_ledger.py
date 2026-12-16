from conductor.ledger import load_reviews, method_in, parse_ledger, parse_review, required_method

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


def test_the_three_places_real_reviews_put_conditions():
    inside = parse_review("**Agent review (round 2): APPROVE, on condition of a squash merge**\n\nHead reviewed: `e507c7f`")
    after = parse_review("**Agent review (round 3): APPROVE**, on condition that it is squash-merged with the reviewed message.\n\nHead reviewed: `7a35528`")
    parens = parse_review("**Agent review (round 4): APPROVE** (on condition of a squash merge with the commit message below)\n\nHead reviewed: `b85852d`")
    for r in (inside, after, parens):
        assert r["verdict"] == "APPROVE" and r["required_method"] == "squash" and "condition" in r["conditions"]
    plain = parse_review("**Agent review (round 3): APPROVE**\n\nHead reviewed: `d84f9c6`")
    assert plain["conditions"] == "" and plain["required_method"] is None


def test_method_requirement_in_the_body():
    body = ('**Agent review (round 3): APPROVE**\n\nHead reviewed: `2884241`\n\n'
            '**Merge with "Create a merge commit", not squash and not rebase-merge.** The approval is for that method.\n\n'
            '## OWNER DECISIONS\n\n- **Merge method: "Create a merge commit" is required.** Only a merge commit keeps the ids reachable. A squash would not.\n')
    assert parse_review(body)["required_method"] == "merge"


def test_method_words():
    assert method_in("a squash merge") == "squash"
    assert method_in("a merge commit, not squash and not rebase-merge") == "merge"
    assert method_in("squash or rebase, either is fine") is None
    assert method_in("nothing about methods") is None
    assert required_method("", "Merge with squash.\nMerge method: rebase is required.") is None  # they disagree


def test_unparseable_review_is_not_an_approval():
    r = parse_review("LGTM, ship it")
    assert r["verdict"] == "UNPARSED"


def test_load_reviews(tmp_path):
    (tmp_path / "birch-7-r1.md").write_text(REVIEW)
    (tmp_path / "birch-7-squash-msg.txt").write_text("not a review")
    (tmp_path / "notes.md").write_text("not a review either")
    got = load_reviews(tmp_path)
    assert [(r["key"], r["round"]) for r in got] == [("birch#7", 3)]
