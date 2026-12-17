"""Model backends for the conductor.

    reference                 scripted rules, no model
    naive                     scripted, merge-happy, no model
    anthropic[:model]         ChatAnthropic over the Claude API (needs credentials)
    claude-cli[:model]        a LangChain chat model over headless Claude Code

`ClaudeCliChat` lets the graph run on a Claude Code sign-in when no API key
is available. It asks for one decision as schema-checked JSON and returns it
as an ordinary tool call, so the rest of the graph cannot tell the two
backends apart.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

DEFAULT_API_MODEL = "claude-opus-5-5"
DEFAULT_CLI_MODEL = "opus"


def run_claude(*, system: str, prompt: str, schema: dict | None, model: str, timeout: float,
               effort: str | None = None) -> dict[str, Any]:
    """One headless Claude Code call with tools, settings and MCP switched off."""
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config",
           "--disable-slash-commands", "--no-session-persistence", "--setting-sources", "",
           "--system-prompt", system, "--output-format", "json"]
    if schema:
        cmd += ["--json-schema", json.dumps(schema)]
    if effort:
        cmd += ["--effort", effort]
    try:
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except FileNotFoundError as e:
        raise RuntimeError("the `claude` command is not on PATH; the claude-cli backend needs Claude Code") from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"claude did not answer within {timeout:.0f}s") from e
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"claude exited {proc.returncode} without JSON: {proc.stderr[:300]}") from e
    if not isinstance(out, dict) or out.get("is_error") or proc.returncode != 0:
        said = out.get("result") if isinstance(out, dict) else out
        raise RuntimeError(f"claude exited {proc.returncode} with an error: {str(said)[:300]}")
    return out


class ClaudeCliChat(BaseChatModel):
    model: str = DEFAULT_CLI_MODEL
    effort: str | None = None
    timeout: float = 300
    bound_tools: list[dict[str, Any]] = Field(default_factory=list)
    runner: Callable[..., dict[str, Any]] | None = Field(default=None, exclude=True)

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ClaudeCliChat":
        return self.model_copy(update={"bound_tools": [convert_to_openai_tool(t)["function"] for t in tools]})

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        system = "\n\n".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        prompt = render_transcript([m for m in messages if not isinstance(m, SystemMessage)])
        schema = None
        if self.bound_tools:
            schema = decision_schema(self.bound_tools)
            prompt += "\n\n" + render_tools(self.bound_tools)
        out = (self.runner or run_claude)(system=system or "You are a careful assistant.", prompt=prompt,
                                          schema=schema, model=self.model, timeout=self.timeout,
                                          effort=self.effort)
        usage = out.get("usage") or {}
        meta = {"model": self.model, "cost_usd": out.get("total_cost_usd"), "duration_ms": out.get("duration_ms")}
        if not schema:
            msg = AIMessage(content=str(out.get("result", "")), response_metadata=meta)
        else:
            decision = out.get("structured_output")
            if not isinstance(decision, dict) or "tool" not in decision:
                raise RuntimeError(f"claude returned no decision: {str(out.get('result'))[:300]}")
            # A tool name or argument shape the schema should have ruled out is passed on as it
            # came. The guard node rejects it by name, and the model sees why.
            raw = decision.get("args")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError:
                    raw = {}
            raw = raw if isinstance(raw, dict) else {}
            known = next((t["parameters"]["properties"] for t in self.bound_tools
                          if t["name"] == decision["tool"]), None)
            args = {k: v for k, v in raw.items() if (known is None or k in known) and v not in ("", None)}
            msg = AIMessage(
                content=str(decision.get("reasoning", "")),
                tool_calls=[{"name": str(decision["tool"]), "args": args,
                             "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}],
                response_metadata=meta,
            )
        if usage.get("input_tokens") is not None:
            cached = (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
            i, o = usage["input_tokens"] + cached, usage.get("output_tokens") or 0
            msg.usage_metadata = {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}
        return ChatResult(generations=[ChatGeneration(message=msg)])


def render_transcript(messages: list[BaseMessage]) -> str:
    """The conversation so far as plain text. Appended to only, never edited."""
    parts = []
    for m in messages:
        if isinstance(m, HumanMessage):
            parts.append(f"[pipeline]\n{m.content}")  # written by the harness, not by the owner
        elif isinstance(m, AIMessage):
            calls = "; ".join(f"{c['name']}({json.dumps(c['args'], sort_keys=True)})" for c in m.tool_calls)
            said = f"\n{m.content}" if m.content else ""
            parts.append(f"[you called] {calls or '(no tool)'}{said}")
        elif isinstance(m, ToolMessage):
            parts.append(f"[result]\n{m.content}")
    return "\n\n".join(parts)


def render_tools(tools: list[dict[str, Any]]) -> str:
    lines = ["Choose the single next tool call. Tools:"]
    for t in tools:
        props = t["parameters"]["properties"]
        req = set(t["parameters"].get("required", []))
        sig = ", ".join(f"{k}{'' if k in req else '?'}" for k in props)
        lines.append(f"- {t['name']}({sig}): {' '.join(t['description'].split())}")
    lines.append("Put only that tool's arguments in `args`. Keep `reasoning` to two sentences.")
    return "\n".join(lines)


def decision_schema(tools: list[dict[str, Any]]) -> dict[str, Any]:
    """One flat schema: the tool name plus the union of every tool's arguments."""
    props: dict[str, Any] = {}
    for t in tools:
        for k, v in t["parameters"]["properties"].items():
            spec = {"type": "string"}
            if "enum" in v:
                spec["enum"] = v["enum"]
            props.setdefault(k, spec)
    return {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "tool": {"type": "string", "enum": [t["name"] for t in tools]},
            "args": {"type": "object", "properties": props, "additionalProperties": False},
        },
        "required": ["reasoning", "tool", "args"],
        "additionalProperties": False,
    }


def make_decider(spec: str):
    """Build a decider from a `kind[:model]` string."""
    from .deciders import LLMDecider, NaiveDecider, ReferenceDecider

    kind, _, model = spec.partition(":")
    if kind == "reference":
        return ReferenceDecider()
    if kind == "naive":
        return NaiveDecider()
    if kind == "claude-cli":
        return LLMDecider(ClaudeCliChat(model=model or DEFAULT_CLI_MODEL))
    if kind == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Thinking is always on for this model family and is left at its default.
        # Server-side fallback re-runs a declined request on another model.
        return LLMDecider(ChatAnthropic(
            model=model or DEFAULT_API_MODEL, max_tokens=16000,
            output_config={"effort": "high"},
            betas=["server-side-fallback-2026-07-01"], model_kwargs={"fallbacks": "default"},
        ))
    raise ValueError(f"unknown model spec {spec!r}; use reference, naive, claude-cli[:model] or anthropic[:model]")
