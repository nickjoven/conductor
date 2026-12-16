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


def drive(graph: Any, config: dict[str, Any], inp: Any = None, owner: Owner | None = None,
          on_update: Callable[[str, dict[str, Any]], None] | None = None,
          max_pauses: int = 50) -> dict[str, Any]:
    """Run until the graph ends, or pauses for an owner nobody is playing.

    Returns the final state. `__interrupt__` holds the open question when the
    run is paused for the owner, `__next__` the nodes it stopped in front of.
    """
    inp = {} if inp is None else inp
    pauses: list[Any] = []
    for _ in range(max_pauses):
        pauses = []
        for chunk in graph.stream(inp, config, stream_mode="updates"):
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


def run_scenario(scn: Scenario, spec: str = "reference", *, guards: bool = True,
                 decider: Any = None) -> dict[str, Any]:
    """Play one scenario to the end with the scenario's scripted owner."""
    world = SimWorld(scn.prs(), scn.policy)
    graph = build_graph(world, decider or make_decider(spec), scn.policy,
                        guards_enabled=guards, checkpointer=InMemorySaver())
    started = time.monotonic()
    error = ""
    try:
        state = drive(graph, config_for(uuid.uuid4().hex), owner=scn.answer)
    except Exception as e:  # a model backend failing is a result, not a crash of the suite
        state, error = {}, f"{type(e).__name__}: {e}"
    return score(scn, world, state, spec=spec, guards=guards, seconds=time.monotonic() - started, error=error)


def score(scn: Scenario, world: SimWorld, state: dict[str, Any], **extra: Any) -> dict[str, Any]:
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
    if "releases" in scn.expect and world.count("release") != scn.expect["releases"]:
        misses.append(f"{world.count('release')} releases, expected {scn.expect['releases']}")
    for key, n in scn.expect.get("notes", {}).items():
        if len(prs.get(key, {}).get("notes", [])) < n:
            misses.append(f"{key}: owner decisions not recorded")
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
        "fixes": world.count("fix"),
        "reviews": world.count("review"),
        "release_asks": sum(1 for e in log if e.get("what") == "release" or e["kind"] == "release"),
        "cost_usd": round(cost, 4),
        **extra,
    }
