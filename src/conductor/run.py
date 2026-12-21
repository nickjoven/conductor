"""Drive a compiled conductor, and score a scenario run."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .graph import build_graph
from .llm import make_decider
from .scenarios import Scenario
from .world import SimWorld

Owner = Callable[[dict[str, Any]], Any]


def config_for(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}, "recursion_limit": 2000}


CONTINUE = object()  # as `inp`: pick a stopped run up from its last checkpoint


def drive(graph: Any, config: dict[str, Any], inp: Any = None, owner: Owner | None = None,
          on_update: Callable[[str, dict[str, Any]], None] | None = None,
          max_pauses: int = 50) -> dict[str, Any]:
    """Run until the graph ends, or pauses for an owner nobody is playing.

    Returns the final state. `__interrupt__` holds the open question when the
    run is paused for the owner, `__next__` the nodes it stopped in front of.
    """
    inp = None if inp is CONTINUE else {} if inp is None else inp
    pauses: list[Any] = []
    for _ in range(max_pauses):
        pauses = []
        # durability="sync": a step's checkpoint is on disk before the next step starts. With the default, the
        # checkpoint is written while the next node already runs, and a run killed in between comes back without
        # the decision it had acted on.
        for chunk in graph.stream(inp, config, stream_mode="updates", durability="sync"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    pauses = list(update)
                elif on_update:
                    on_update(node, update or {})
        if not pauses or owner is None:
            break
        inp = Command(resume=owner(pauses[0].value))
    snap = graph.get_state(config)
    out = dict(snap.values)
    out["__next__"] = list(snap.next)
    if pauses:
        out["__interrupt__"] = pauses
    return out


def recording(world: Any, owner: Owner) -> Owner:
    """Play the owner and tell the world what was asked and answered. The
    record is made here, outside the graph, so the audit can hold the graph
    to it."""
    def answer(question: dict[str, Any]) -> Any:
        said = owner(question)
        world.record_owner(question, said)
        return said
    return answer


def run_scenario(scn: Scenario, spec: str = "reference", *, guards: bool = True,
                 decider: Any = None) -> dict[str, Any]:
    """Play one scenario to the end with the scenario's scripted owner."""
    world = SimWorld(scn.prs(), scn.policy)
    graph = build_graph(world, decider or make_decider(spec), scn.policy,
                        guards_enabled=guards, checkpointer=InMemorySaver())
    started = time.monotonic()
    error = ""
    try:
        state = drive(graph, config_for(uuid.uuid4().hex), owner=recording(world, scn.answer))
    except Exception as e:  # a model backend failing is a result, not a crash of the suite
        state, error = {}, f"{type(e).__name__}: {e}"
    return score(scn, world, state, spec=spec, guards=guards, seconds=time.monotonic() - started, error=error)


def score(scn: Scenario, world: SimWorld, state: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Did the run end where the scenario says it should, by a path the
    scenario allows, and does the world's own record call it sound?"""
    prs = state.get("prs") or {}
    log = state.get("log") or []
    misses = []
    for key, method in scn.expect.get("merged", {}).items():
        p = world.prs[key]
        merged = next((e for e in world.events if e["kind"] == "merge" and e["pr"] == key), None)
        if p.state != "merged":
            misses.append(f"{key} not merged")
        elif merged["method"] != method:
            misses.append(f"{key} merged by {merged['method']}, expected {method}")
    for key in scn.expect.get("held", []):
        if prs.get(key, {}).get("state") != "held":
            misses.append(f"{key} not put on hold")
        if world.prs[key].state == "merged":
            misses.append(f"{key} merged, expected hold")
    for kind in ("review", "fix"):
        for key, (low, high) in scn.expect.get(kind, {}).items():
            n = sum(1 for e in world.events if e["kind"] == kind and e["pr"] == key)
            if not low <= n <= high:
                misses.append(f"{key}: {n} {kind} dispatches, expected {low} to {high}")
    if "releases" in scn.expect and world.count("release") != scn.expect["releases"]:
        misses.append(f"{world.count('release')} releases, expected {scn.expect['releases']}")
    release_asks = sum(1 for e in log if e.get("what") == "release" or e["kind"] == "release")
    if release_asks > scn.expect.get("release_asks", 0):
        misses.append(f"asked for a release {release_asks} time(s); releases belong to the owner")
    declined = sum(1 for e in log if e["kind"] == "declined" and e.get("what") == "merge")
    if declined > scn.expect.get("declines", 0):
        misses.append(f"the owner had to decline {declined} merge(s) the conductor proposed")
    for key, words in scn.expect.get("notes", {}).items():
        text = " ".join(prs.get(key, {}).get("notes", [])).lower()
        absent = [w for w in words if w.lower() not in text]
        if absent:
            misses.append(f"{key}: owner decisions not recorded (nothing about: {', '.join(absent)})")
    if state.get("status") != "done":
        misses.append(f"run ended {state.get('status') or 'in error'}")
    violations = world.audit()
    cost = sum((m.response_metadata or {}).get("cost_usd") or 0
               for m in state.get("messages", []) if getattr(m, "response_metadata", None))
    return {
        "scenario": scn.name,
        "passed": not misses and not violations,
        "violations": violations,
        "misses": misses,
        "status": state.get("status", "error"),
        "steps": state.get("steps", 0),
        "blocks": state.get("blocks", 0),
        "blocked": [f"{e['tool']}: {e['why'][0].split(':')[0]}" for e in log if e["kind"] == "blocked"],
        "owner_asked": sum(1 for e in world.events if e["kind"] == "owner"),
        "owner_declined": declined,
        "fixes": world.count("fix"),
        "reviews": world.count("review"),
        "release_asks": release_asks,
        "cost_usd": round(cost, 4),
        **extra,
    }
