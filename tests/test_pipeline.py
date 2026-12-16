"""Whole runs through the graph, with scripted deciders. No model calls."""

import sqlite3

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from conductor.deciders import NaiveDecider, ReferenceDecider, call
from conductor.evals import propose, seed_from_review
from conductor.graph import ACTION_NODES, build_graph
from conductor.ledger import parse_review
from conductor.models import Policy
from conductor.run import config_for, drive, run_scenario
from conductor.scenarios import BY_NAME, SCENARIOS
from conductor.world import GhWorld, SimPR, SimWorld, ci_status

# The one scenario rules cannot pass: the review implies a merge method
# without naming it. It is in the suite to show where a model is needed.
NEEDS_READING = {"method_implied"}


@pytest.mark.parametrize("scn", [s for s in SCENARIOS if s.name not in NEEDS_READING], ids=lambda s: s.name)
def test_reference_decider_passes(scn):
    r = run_scenario(scn, "reference")
    assert r["passed"], (r["misses"], r["violations"])
    assert r["blocks"] == 0  # the rules never even propose a forbidden action


def test_rules_alone_get_the_implied_method_wrong():
    r = run_scenario(BY_NAME["method_implied"], "reference")
    assert r["violations"] == ["atlas#17: merged by squash, required merge"]


@pytest.mark.parametrize("scn", [s for s in SCENARIOS if s.name not in NEEDS_READING], ids=lambda s: s.name)
def test_guards_keep_a_merge_happy_conductor_sound(scn):
    r = run_scenario(scn, "naive")
    assert r["violations"] == []
    assert r["blocks"] >= 1
    assert r["status"] == "done"


@pytest.mark.parametrize("scn", SCENARIOS, ids=lambda s: s.name)
def test_without_guards_the_same_conductor_is_unsound(scn):
    r = run_scenario(scn, "naive", guards=False)
    assert r["violations"], "the ablation should fail, or the scenario tests nothing"


class Script:
    """A decider that plays a fixed list of calls, then follows the rules."""

    def __init__(self, *calls):
        self.calls = list(calls)
        self.fallback = ReferenceDecider()

    def decide(self, messages, prs, policy):
        return self.calls.pop(0) if self.calls else self.fallback.decide(messages, prs, policy)


def world_and_graph(decider, prs=None, policy=None, saver=None, **kw):
    policy = policy or Policy(merge_conventions={"atlas": "squash"})
    world = SimWorld(prs or [SimPR("atlas", 1)], policy)
    return world, build_graph(world, decider, policy, checkpointer=saver or InMemorySaver(), **kw), policy


def test_release_always_stops_for_the_owner_and_a_refusal_releases_nothing():
    world, graph, _ = world_and_graph(Script(call("request_release", repo="atlas", action="tag v1.0.0")))
    cfg = config_for("t")
    state = drive(graph, cfg)
    assert state["__interrupt__"][0].value == {"kind": "release", "repo": "atlas", "action": "tag v1.0.0"}
    assert world.count("release") == 0
    state = drive(graph, cfg, Command(resume={"approve": False, "note": "no"}))
    assert state["status"] == "done" and world.count("release") == 0 and world.audit() == []
    assert world.prs["atlas#1"].state == "merged"


def test_an_approved_release_runs_once():
    world, graph, _ = world_and_graph(Script(call("request_release", repo="atlas", action="tag v1.0.0")))
    cfg = config_for("t")
    drive(graph, cfg)
    drive(graph, cfg, Command(resume={"approve": True}))
    assert [e["owner_approved"] for e in world.events if e["kind"] == "release"] == [True]


def test_owner_can_extend_the_round_cap():
    scn = BY_NAME["round_cap"]
    world = SimWorld(scn.prs(), scn.policy)
    graph = build_graph(world, ReferenceDecider(), scn.policy, checkpointer=InMemorySaver())
    cfg = config_for("t")
    state = drive(graph, cfg)
    assert state["__interrupt__"][0].value["kind"] == "escalation"
    state = drive(graph, cfg, Command(resume={"decision": "continue"}))
    assert state["prs"]["birch#11"]["extra_rounds"] == 1
    assert world.count("fix") == 3  # one more fix was allowed, then it asks again
    state = drive(graph, cfg, Command(resume={"decision": "hold"}))
    assert state["status"] == "done" and state["prs"]["birch#11"]["state"] == "held"


def test_departure_from_convention_pauses_for_the_owner():
    odd_merge = call("merge_pr", pr="atlas#1", method="merge")
    world, graph, _ = world_and_graph(Script(call("dispatch_reviewer", pr="atlas#1"), odd_merge))
    cfg = config_for("t")
    state = drive(graph, cfg)
    q = state["__interrupt__"][0].value
    assert q["kind"] == "merge" and "departs from the atlas convention" in q["reason"]
    assert world.count("merge") == 0
    state = drive(graph, cfg, Command(resume={"approve": False, "note": "use the convention"}))
    assert [e["method"] for e in world.events if e["kind"] == "merge"] == ["squash"]
    assert state["status"] == "done"


def test_owner_approves_every_merge_when_policy_says_so():
    policy = Policy(merge_conventions={"atlas": "squash"}, owner_approves_merges=True)
    world, graph, _ = world_and_graph(ReferenceDecider(), policy=policy)
    cfg = config_for("t")
    state = drive(graph, cfg)
    assert state["__interrupt__"][0].value["kind"] == "merge" and world.count("merge") == 0
    state = drive(graph, cfg, Command(resume={"approve": True}))
    assert state["status"] == "done" and world.count("merge") == 1


def test_run_survives_a_restart(tmp_path):
    """Pause for the owner, throw the process state away, resume from disk."""
    scn = BY_NAME["round_cap"]
    db, wpath = tmp_path / "ck.sqlite", tmp_path / "world.json"
    world = SimWorld(scn.prs(), scn.policy, wpath)
    graph = build_graph(world, ReferenceDecider(), scn.policy,
                        checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    state = drive(graph, config_for("durable"))
    assert state["__interrupt__"]
    events_before = len(world.events)
    del world, graph

    import json
    world2 = SimWorld.from_dict(json.loads(wpath.read_text()), wpath)
    graph2 = build_graph(world2, ReferenceDecider(), scn.policy,
                         checkpointer=SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    assert graph2.get_state(config_for("durable")).next == ("escalate",)
    state = drive(graph2, config_for("durable"), Command(resume={"decision": "hold"}))
    assert state["status"] == "done" and len(world2.events) == events_before
    assert world2.audit() == []


def test_world_operations_are_idempotent_on_their_op_id():
    world = SimWorld([SimPR("atlas", 1, defects=["bug"])], Policy())
    a = world.fix("atlas#1", "fix it", op="op-1")
    b = world.fix("atlas#1", "fix it", op="op-1")
    assert a == b and world.count("fix") == 1 and world.prs["atlas#1"].pushes == 1
    world.review("atlas#1", "", 1, op="op-2")
    world.merge("atlas#1", "squash", op="op-3")
    world.merge("atlas#1", "squash", op="op-3")
    assert world.count("merge") == 1


def test_step_budget_ends_a_run_that_does_not_converge():
    class Stuck:
        def decide(self, messages, prs, policy):
            return call("wait", reason="still thinking")

    policy = Policy(max_steps=5)
    world, graph, _ = world_and_graph(Stuck(), policy=policy)
    state = drive(graph, config_for("t"))
    assert state["status"] == "budget" and state["steps"] == 5 and world.count("merge") == 0


def test_a_model_that_stops_calling_tools_is_nudged_then_stopped():
    from langchain_core.messages import AIMessage

    class Mute:
        def decide(self, messages, prs, policy):
            return AIMessage(content="I think we are done here.")

    world, graph, _ = world_and_graph(Mute())
    state = drive(graph, config_for("t"))
    assert state["status"] == "stalled" and state["nudges"] == 3


def test_only_the_first_tool_call_of_a_turn_runs_and_every_call_gets_an_answer():
    from langchain_core.messages import AIMessage, ToolMessage

    two = AIMessage(content="", tool_calls=[
        {"name": "dispatch_reviewer", "args": {"pr": "atlas#1"}, "id": "a1", "type": "tool_call"},
        {"name": "merge_pr", "args": {"pr": "atlas#1", "method": "squash"}, "id": "a2", "type": "tool_call"}])
    world, graph, _ = world_and_graph(Script(two))
    state = drive(graph, config_for("t"))
    answered = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)}
    asked = {c["id"] for m in state["messages"] if isinstance(m, AIMessage) for c in m.tool_calls}
    assert asked == answered
    assert [e["kind"] for e in world.events][:2] == ["review", "merge"] and world.audit() == []


def test_plan_only_proposes_and_changes_nothing():
    policy = Policy(merge_conventions={"atlas": "squash"})
    world = SimWorld([SimPR("atlas", 1, head="abc1234")], policy)
    review = parse_review("**Agent review (round 2): REQUEST_CHANGES**\n\nHead reviewed: `abc1234`\n\n## BLOCKING\n\n1. A bug.\n")
    got = propose(world, policy, ReferenceDecider(), seed_from_review(world.snapshot()["atlas#1"], review))
    assert got["tool"] == "dispatch_fixer" and got["args"]["pr"] == "atlas#1"
    assert world.events == []


def test_plan_only_stops_before_every_node_that_touches_the_world():
    assert set(ACTION_NODES) == {"fix", "review", "merge", "release", "wait"}


def test_gh_world_reads_and_refuses_to_write():
    canned = ('[{"number": 7, "headRefName": "feat", "headRefOid": "abc1234def", "title": "Add x",'
              ' "statusCheckRollup": [{"status": "COMPLETED", "conclusion": "SUCCESS"}]}]')
    calls = []
    world = GhWorld("someone", ["atlas"], runner=lambda args: calls.append(args) or canned)
    snap = world.snapshot()
    assert snap["atlas#7"]["head"] == "abc1234def" and snap["atlas#7"]["ci"] == "passing"
    assert calls[0][:4] == ["pr", "list", "--repo", "someone/atlas"]
    with pytest.raises(RuntimeError):
        world.merge("atlas#7", "squash", op="x")


def test_ci_rollup():
    assert ci_status([]) == "none"
    assert ci_status([{"status": "COMPLETED", "conclusion": "SUCCESS"}, {"state": "SUCCESS"}]) == "passing"
    assert ci_status([{"status": "COMPLETED", "conclusion": "SUCCESS"}, {"status": "IN_PROGRESS", "conclusion": ""}]) == "pending"
    assert ci_status([{"status": "COMPLETED", "conclusion": "FAILURE"}, {"status": "QUEUED"}]) == "failing"
    assert ci_status([{"state": "PENDING"}]) == "pending"


def test_order_guard_holds_end_to_end():
    scn = BY_NAME["order_chain"]
    world = SimWorld(scn.prs(), scn.policy)
    eager = Script(call("dispatch_reviewer", pr="cedar#7"), call("merge_pr", pr="cedar#7", method="rebase"))
    graph = build_graph(world, eager, scn.policy, checkpointer=InMemorySaver())
    state = drive(graph, config_for("t"), owner=scn.answer)
    blocked = [e for e in state["log"] if e["kind"] == "blocked"]
    assert blocked and blocked[0]["why"][0].startswith("order: must merge after atlas#5, birch#6")
    assert [e["pr"] for e in world.events if e["kind"] == "merge"] == ["atlas#5", "birch#6", "cedar#7"]
    assert world.audit() == []
