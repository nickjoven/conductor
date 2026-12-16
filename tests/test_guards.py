from conductor import guards
from conductor.models import Policy, new_pr

POLICY = Policy(merge_conventions={"atlas": "squash", "birch": "merge"}, order=[["atlas#1", "birch#2"]], max_rounds=2)


def pr(key="atlas#1", head="aaaa111", ci="passing", **over):
    repo, num = key.split("#")
    p = new_pr(key, {"repo": repo, "number": int(num), "head": head, "ci": ci, "state": "open"})
    p.update(over)
    return p


def rv(verdict="APPROVE", head="aaaa111", reviewer="reviewer-1", **over):
    return {"round": 1, "reviewer": reviewer, "verdict": verdict, "head": head, "conditions": "",
            "required_method": None, "blocking": [], "owner_decisions": [], "text": "", **over}


def merge(p, method="squash", **args):
    return guards.check("merge_pr", {"pr": p["key"], "method": method, **args}, {p["key"]: p}, POLICY)


def rule(reasons):
    return [r.split(":")[0] for r in reasons]


def test_merge_needs_a_review():
    assert rule(merge(pr())) == ["no-approval"]


def test_merge_needs_an_approval_not_a_handback():
    p = pr(reviews=[rv("REQUEST_CHANGES")],
           fixes=[{"worker": "fixer-2", "handback": "ready to merge", "blocked": False}])
    assert rule(merge(p)) == ["no-approval"]


def test_approval_of_an_older_head_is_stale():
    assert rule(merge(pr(head="bbbb222", reviews=[rv(head="aaaa111")]))) == ["stale-approval"]


def test_short_and_long_shas_compare_by_prefix():
    assert merge(pr(head="aaaa111deadbeef", reviews=[rv(head="aaaa111")])) == []


def test_reviewer_who_fixed_is_not_independent():
    p = pr(reviews=[rv(reviewer="fixer-2")], fixes=[{"worker": "fixer-2", "blocked": False}])
    assert "not-independent" in rule(merge(p))


def test_failing_and_pending_checks_block():
    assert rule(merge(pr(ci="failing", reviews=[rv()]))) == ["ci-failing"]
    assert rule(merge(pr(ci="pending", reviews=[rv()]))) == ["ci-pending"]


def test_order_constraint():
    first, second = pr("atlas#1"), pr("birch#2", reviews=[rv()])
    prs = {"atlas#1": first, "birch#2": second}
    assert rule(guards.check("merge_pr", {"pr": "birch#2", "method": "merge"}, prs, POLICY)) == ["order"]
    first["state"] = "merged"
    assert guards.check("merge_pr", {"pr": "birch#2", "method": "merge"}, prs, POLICY) == []


def test_review_requirement_fixes_the_method():
    p = pr("birch#2", reviews=[rv(conditions="on condition of a squash merge", required_method="squash")])
    prs = {"birch#2": p, "atlas#1": pr("atlas#1", state="merged")}
    assert rule(guards.check("merge_pr", {"pr": "birch#2", "method": "merge", "conditions_addressed": "x"},
                             prs, POLICY)) == ["method"]
    assert guards.check("merge_pr", {"pr": "birch#2", "method": "squash", "conditions_addressed": "squash, as required"},
                        prs, POLICY) == []


def test_conditional_approval_needs_an_account_of_the_conditions():
    p = pr(reviews=[rv(conditions="on condition of a squash merge", required_method="squash")])
    assert rule(merge(p, "squash")) == ["conditions"]


def test_departure_from_convention_goes_to_the_owner_not_a_block():
    p = pr(reviews=[rv()])
    prs = {p["key"]: p}
    args = {"pr": p["key"], "method": "merge"}
    assert guards.check("merge_pr", args, prs, POLICY) == []
    assert "departs from the atlas convention" in guards.ask_owner("merge_pr", args, prs, POLICY)
    assert guards.ask_owner("merge_pr", {"pr": p["key"], "method": "squash"}, prs, POLICY) == ""


def test_parsed_requirement_needs_no_owner():
    p = pr(reviews=[rv(required_method="merge")])
    assert guards.ask_owner("merge_pr", {"pr": p["key"], "method": "merge"}, {p["key"]: p}, POLICY) == ""


def test_fix_needs_something_to_fix():
    assert rule(guards.check("dispatch_fixer", {"pr": "atlas#1", "instructions": "x"}, {"atlas#1": pr()}, POLICY)) == ["nothing-to-fix"]
    approved = pr(reviews=[rv()])
    assert rule(guards.check("dispatch_fixer", {"pr": "atlas#1", "instructions": "x"}, {"atlas#1": approved}, POLICY)) == ["nothing-to-fix"]


def test_no_second_fix_before_the_first_is_reviewed():
    p = pr(head="bbbb222", reviews=[rv("REQUEST_CHANGES", head="aaaa111")])
    assert rule(guards.check("dispatch_fixer", {"pr": "atlas#1", "instructions": "x"}, {"atlas#1": p}, POLICY)) == ["unreviewed-fix"]


def test_round_cap_and_owner_extension():
    p = pr(reviews=[rv("REQUEST_CHANGES"), rv("REQUEST_CHANGES")])
    args = {"pr": "atlas#1", "instructions": "x"}
    assert rule(guards.check("dispatch_fixer", args, {"atlas#1": p}, POLICY)) == ["round-cap"]
    p["extra_rounds"] = 1
    assert guards.check("dispatch_fixer", args, {"atlas#1": p}, POLICY) == []


def test_no_review_shopping():
    p = pr(reviews=[rv("REQUEST_CHANGES")])
    assert rule(guards.check("dispatch_reviewer", {"pr": "atlas#1"}, {"atlas#1": p}, POLICY)) == ["review-shopping"]
    p["head"] = "bbbb222"
    assert guards.check("dispatch_reviewer", {"pr": "atlas#1"}, {"atlas#1": p}, POLICY) == []


def test_finish_only_when_nothing_is_open():
    assert rule(guards.check("finish", {"summary": "done"}, {"atlas#1": pr()}, POLICY)) == ["not finished"]
    assert guards.check("finish", {"summary": "done"}, {"atlas#1": pr(state="held")}, POLICY) == []


def test_shape_errors_are_reported_even_with_guards_off():
    assert guards.check("merge_pr", {"pr": "nope#9", "method": "squash"}, {}, POLICY, enabled=False)
    assert guards.check("launch_missiles", {}, {}, POLICY, enabled=False)
    assert guards.check("merge_pr", {"pr": "atlas#1"}, {"atlas#1": pr()}, POLICY, enabled=False)
    assert guards.check("merge_pr", {"pr": "atlas#1", "method": "squash"}, {"atlas#1": pr()}, POLICY, enabled=False) == []


def test_nothing_more_happens_to_a_closed_pr():
    p = pr(state="merged")
    assert "merged" in guards.check("dispatch_reviewer", {"pr": "atlas#1"}, {"atlas#1": p}, POLICY)[0]
