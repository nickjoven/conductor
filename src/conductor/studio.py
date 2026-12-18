"""Entry point for LangGraph Studio and `langgraph dev` (see `langgraph.json`).

The server calls `make_graph` with the run's config and supplies its own
checkpointer, so a run can be started, watched node by node and answered at
its owner pauses from the Studio UI or the LangGraph SDK, with no code from
this project's command line involved.

What is served is the simulated pipeline, never a live one: a graph UI is a
place to explore, and nothing reachable from it can touch a real repo.

Two settings, given as `configurable` values on the run or the assistant:

    scenario   a scenario name from `conductor scenarios` (default: mixed)
    model      reference | naive | claude-cli[:model] | anthropic[:model]

Start a run with an empty input, `{}`. At a pause the interrupt value says
what is asked and carries `answer_with`, the JSON to resume with.

Each thread gets its own simulated world, kept under the state directory so
that it survives between the requests of one thread.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from .graph import build_graph
from .llm import make_decider
from .scenarios import BY_NAME
from .threads import state_dir
from .world import SimWorld

DEFAULT_SCENARIO = "mixed"


class Settings(TypedDict, total=False):
    scenario: str
    model: str


def make_graph(config: dict[str, Any] | None = None) -> Any:
    conf = dict((config or {}).get("configurable") or {})
    thread = str(conf.get("thread_id") or "")
    path = kept = None
    if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", thread):
        path = state_dir() / "studio" / f"{thread}.world.json"
        kept = path.with_name(f"{thread}.settings.json")
    # A thread keeps the settings it started with, so a request that answers a pause without repeating
    # them continues the same run on the same model.
    first = json.loads(kept.read_text()) if kept and kept.exists() else {}
    name = first.get("scenario") or conf.get("scenario") or DEFAULT_SCENARIO
    model = first.get("model") or conf.get("model") or "reference"
    if name not in BY_NAME:
        raise ValueError(f"no such scenario: {name!r}; known: {', '.join(sorted(BY_NAME))}")
    scn = BY_NAME[name]
    decider = make_decider(model)
    if kept and not first:
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps({"scenario": name, "model": model}))
    world = (SimWorld.from_dict(json.loads(path.read_text()), path) if path and path.exists()
             else SimWorld(scn.prs(), scn.policy, path))
    return build_graph(world, decider, scn.policy, settings=Settings)
