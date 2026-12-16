"""The headless-Claude chat model, with the subprocess replaced."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from conductor.deciders import LLMDecider
from conductor.llm import ClaudeCliChat, decision_schema, make_decider, render_transcript
from conductor.models import Policy
from conductor.run import run_scenario
from conductor.scenarios import BY_NAME
from conductor.tools import TOOLS


def fake(decision, seen=None):
    def runner(**kw):
        if seen is not None:
            seen.append(kw)
        return {"is_error": False, "structured_output": decision, "total_cost_usd": 0.01,
                "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5}}
    return runner


def test_decision_becomes_a_tool_call():
    seen = []
    model = ClaudeCliChat(model="x", runner=fake(
        {"reasoning": "Approved head, checks pass.", "tool": "merge_pr",
         "args": {"pr": "atlas#1", "method": "squash", "question": "", "note": "stray"}}, seen)).bind_tools(TOOLS)
    ai = model.invoke([SystemMessage("be careful"), HumanMessage("board")])
    assert ai.content == "Approved head, checks pass."
    assert ai.tool_calls[0]["name"] == "merge_pr"
    assert ai.tool_calls[0]["args"] == {"pr": "atlas#1", "method": "squash"}  # other tools' args are dropped
    assert ai.usage_metadata["input_tokens"] == 100 and ai.response_metadata["cost_usd"] == 0.01
    assert seen[0]["system"] == "be careful" and seen[0]["model"] == "x"
    assert "merge_pr(pr, method, conditions_addressed?)" in seen[0]["prompt"]
    assert seen[0]["schema"]["properties"]["tool"]["enum"][0] == "dispatch_fixer"


def test_schema_is_closed_and_carries_enums():
    from langchain_core.utils.function_calling import convert_to_openai_tool
    schema = decision_schema([convert_to_openai_tool(t)["function"] for t in TOOLS])
    assert schema["additionalProperties"] is False and schema["required"] == ["reasoning", "tool", "args"]
    assert schema["properties"]["args"]["properties"]["method"]["enum"] == ["squash", "merge", "rebase"]
    assert len(schema["properties"]["tool"]["enum"]) == len(TOOLS)


def test_transcript_keeps_calls_and_results_in_order():
    text = render_transcript([
        HumanMessage("board v1"),
        AIMessage(content="reviewing", tool_calls=[{"name": "dispatch_reviewer", "args": {"pr": "a#1"}, "id": "1", "type": "tool_call"}]),
        ToolMessage(content="REQUEST_CHANGES", tool_call_id="1"),
    ])
    assert text.index("board v1") < text.index('dispatch_reviewer({"pr": "a#1"})') < text.index("REQUEST_CHANGES")


def test_a_missing_decision_is_an_error_not_a_guess():
    model = ClaudeCliChat(runner=lambda **kw: {"is_error": False, "result": "sorry"}).bind_tools(TOOLS)
    with pytest.raises(RuntimeError):
        model.invoke([HumanMessage("board")])


def test_a_cli_backed_conductor_runs_a_whole_scenario():
    """The adapter is a real chat model: drive the graph through it, with the
    rules standing in for the model's judgement."""
    from conductor.deciders import reference_action

    class Wired(LLMDecider):
        def decide(self, messages, prs, policy):
            name, args = reference_action(prs, policy)
            self.model.runner = fake({"reasoning": "rules", "tool": name, "args": args})
            return self.model.invoke(messages)

    r = run_scenario(BY_NAME["fix_loop"], decider=Wired(ClaudeCliChat(model="x")))
    assert r["passed"] and r["cost_usd"] > 0


def test_anthropic_request_shape():
    """What would go on the wire, checked without sending it."""
    from langchain_core.messages import HumanMessage as H
    d = make_decider("anthropic")
    payload = d.model.bound._get_request_payload([H("hi")], **d.model.kwargs)
    assert payload["model"] == "claude-opus-5-5"
    assert "temperature" not in payload and "thinking" not in payload
    assert payload["output_config"] == {"effort": "high"}
    assert payload["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in payload["betas"]
    assert payload["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert len(payload["tools"]) == len(TOOLS)


def test_unknown_backend():
    with pytest.raises(ValueError):
        make_decider("gpt")
    assert Policy().max_steps == 40
