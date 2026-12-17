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


def test_a_predecessor_nobody_can_see_is_not_assumed_merged():
    second = pr("birch#2", reviews=[rv()])
    why = guards.check("merge_pr", {"pr": "birch#2", "method": "merge"}, {"birch#2": second}, POLICY)
    assert rule(why) == ["order"] and "nothing shows that atlas#1 is merged" in why[0]


def test_an_approval_that_names_no_head_supports_no_merge():
    assert rule(merge(pr(reviews=[rv(head="")]))) == ["no-head"]
    assert rule(merge(pr(head="", reviews=[rv()]))) == ["no-head"]
    assert rule(merge(pr(head="aaaa111", reviews=[rv(head="aaaa11")]))) == ["stale-approval"]  # six characters


def test_sha_case_does_not_matter():
    assert merge(pr(head="aaaa111deadbeef", reviews=[rv(head="AAAA111")])) == []


def test_unknown_check_state_blocks_and_no_checks_does_not():
    assert rule(merge(pr(ci="unknown", reviews=[rv()]))) == ["ci-unknown"]
    assert rule(merge(pr(ci="", reviews=[rv()]))) == ["ci-unknown"]
    assert merge(pr(ci="none", reviews=[rv()])) == []


def test_a_method_the_review_rules_out_is_blocked():
    p = pr(reviews=[rv(forbidden_methods=["squash"])])
    assert rule(merge(p, "squash")) == ["method"]
    assert merge(p, "rebase") == []


def test_a_merge_the_owner_declined_is_not_proposed_again():
    p = pr(reviews=[rv()], declined={"head": "aaaa111", "method": "merge"})
    assert rule(merge(p, "merge")) == ["owner-declined"]
    assert merge(p, "squash") == []
    p["head"] = "bbbb222"
    p["reviews"] = [rv(head="bbbb222")]
    assert merge(p, "merge") == []


def test_arguments_must_be_text():
    prs = {"atlas#1": pr()}
    for bad in (["atlas#1"], {"k": 1}, 7):
        assert "plain text" in guards.check("dispatch_reviewer", {"pr": bad}, prs, POLICY, enabled=False)[0]
    assert "needs: pr" in guards.check("dispatch_reviewer", {"pr": None}, prs, POLICY, enabled=False)[0]
    assert "object" in guards.check("dispatch_reviewer", "atlas#1", prs, POLICY, enabled=False)[0]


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


def ask(p, method, policy=POLICY):
    return guards.ask_owner("merge_pr", {"pr": p["key"], "method": method}, {p["key"]: p}, policy)


def test_what_code_cannot_settle_goes_to_the_owner():
    assert "no merge convention is recorded for cedar" in ask(pr("cedar#3", reviews=[rv()]), "merge")
    assert "mentions rebase" in ask(pr(reviews=[rv(hinted_methods=["rebase"])]), "squash")
    assert ask(pr(reviews=[rv(hinted_methods=["squash"])]), "squash") == ""
    licence = rv(conditions="on condition that the owner signs off", conditions_extra="on condition that the owner signs off")
    assert "condition code cannot check" in ask(pr(reviews=[licence]), "squash")
    assert "still lists 1 blocking item" in ask(pr(reviews=[rv(blocking=["a bug"])]), "squash")
    vague = Policy(merge_conventions={"atlas": "squash"}, unread=["order constraint: see the planning doc"])
    assert "could not be read" in ask(pr(reviews=[rv()]), "squash", vague)


def fix(p, policy=POLICY):
    return guards.check("dispatch_fixer", {"pr": p["key"], "instructions": "x"}, {p["key"]: p}, policy)


def test_fix_needs_something_to_fix():
    assert rule(fix(pr())) == ["nothing-to-fix"]
    assert rule(fix(pr(reviews=[rv()]))) == ["nothing-to-fix"]
    # An approval of an older head is still no reason to send a fixer. The new head needs a reviewer.
    assert rule(fix(pr(head="bbbb222", reviews=[rv(head="aaaa111")]))) == ["nothing-to-fix"]
    assert rule(fix(pr(reviews=[rv(head="")]))) == ["nothing-to-fix"]
    assert rule(fix(pr(reviews=[rv("UNPARSED", head="")]))) == ["unreadable-review"]


def test_a_request_for_changes_with_no_head_can_still_be_fixed_once():
    p = pr(reviews=[rv("REQUEST_CHANGES", head="", seen_head="aaaa111")])
    assert fix(p) == []
    assert rule(guards.check("dispatch_reviewer", {"pr": "atlas#1"}, {"atlas#1": p}, POLICY)) == ["review-shopping"]
    p["head"] = "bbbb222"  # the fixer pushed
    assert rule(fix(p)) == ["unreviewed-fix"]
    assert guards.check("dispatch_reviewer", {"pr": "atlas#1"}, {"atlas#1": p}, POLICY) == []


def test_a_blocked_fixer_is_not_sent_again_until_the_owner_answers():
    p = pr(reviews=[rv("REQUEST_CHANGES")], fixes=[{"worker": "fixer-2", "blocked": True}])
    assert rule(fix(p)) == ["fixer-blocked"]
    p["fixes"][-1]["answered"] = True
    assert fix(p) == []


def test_fixes_are_capped_even_while_checks_stay_red():
    p = pr(ci="failing", fixes=[{"worker": "fixer-1", "blocked": False}, {"worker": "fixer-2", "blocked": False}])
    assert rule(fix(p)) == ["round-cap"]
    p["extra_rounds"] = 1
    assert fix(p) == []


def test_reviews_are_capped_too():
    p = pr(head="cccc333", reviews=[rv("REQUEST_CHANGES"), rv("REQUEST_CHANGES", head="bbbb222")])
    assert rule(guards.check("dispatch_reviewer", {"pr": "atlas#1"}, {"atlas#1": p}, POLICY)) == ["round-cap"]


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
