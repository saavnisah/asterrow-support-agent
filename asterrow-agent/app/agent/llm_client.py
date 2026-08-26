"""LLM provider clients.

Anthropic and Gemini use genuinely different message/tool-calling formats
(Anthropic: content blocks with tool_use/tool_result; Gemini: Content/Part
objects with function_call/function_response). Rather than leak either
format into app/agent/graph.py, each client owns its *entire* multi-turn
tool-calling loop internally and exposes one provider-agnostic method:
run_conversation(). graph.py only ever sees plain text history in and a
ConversationResult out - swapping providers is then just picking which
class to instantiate, not touching orchestration code.

Bug diary #4: the first version of the Gemini client set no request timeout.
On a slow/lossy network the request could hang indefinitely instead of
failing. Fixed with an explicit timeout.

Bug diary #6: Gemini's newer "thinking" models (gemini-3.x) attach an
invisible thought_signature to function-call responses that MUST be echoed
back exactly as received on the next turn, or the API rejects the follow-up
call with a 400 error. Reconstructing the conversation history by hand (e.g.
extracting just name/id/input and building new objects, the way you'd do it
for Anthropic) silently drops this signature. The fix: never rebuild the
model's turn - append candidate.content (Gemini's raw response object)
straight back into the conversation unmodified.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

REQUEST_TIMEOUT_SECONDS = 30


@dataclass
class ToolCallRecord:
    name: str
    input: dict
    result: dict


@dataclass
class ConversationResult:
    text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


ToolExecutor = Callable[[str, dict], dict]


class AnthropicLLMClient:
    def __init__(self, model: str | None = None):
        import anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self._client = anthropic.Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")

    def run_conversation(
        self,
        system: str,
        history: list[dict],
        user_message: str,
        tools: list[dict],
        tool_executor: ToolExecutor,
    ) -> ConversationResult:
        anthropic_tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tools
        ]

        messages = [{"role": h["role"], "content": h["content"]} for h in history]
        messages.append({"role": "user", "content": user_message})

        tool_calls: list[ToolCallRecord] = []

        for _ in range(4):  # bounded loop - never spin forever on repeated tool calls
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system,
                messages=messages,
                tools=anthropic_tools,
            )

            text_parts = [b.text for b in resp.content if b.type == "text"]
            calls = [b for b in resp.content if b.type == "tool_use"]

            if not calls:
                return ConversationResult(text="\n".join(text_parts).strip(), tool_calls=tool_calls)

            assistant_content = []
            if text_parts:
                assistant_content.append({"type": "text", "text": "\n".join(text_parts)})
            for c in calls:
                assistant_content.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
            messages.append({"role": "assistant", "content": assistant_content})

            tool_result_blocks = []
            for c in calls:
                result = tool_executor(c.name, c.input)
                tool_calls.append(ToolCallRecord(name=c.name, input=c.input, result=result))
                tool_result_blocks.append({"type": "tool_result", "tool_use_id": c.id, "content": str(result)})
            messages.append({"role": "user", "content": tool_result_blocks})

        return ConversationResult(
            text="I need a moment to look into this further - let me connect you with our support team.",
            tool_calls=tool_calls,
        )


class GeminiLLMClient:
    def __init__(self, model: str | None = None):
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        # Explicit timeout in milliseconds - see bug diary #4. Without this,
        # a slow/lossy connection hangs indefinitely instead of raising.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
        )
        self._types = types
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

    def run_conversation(
        self,
        system: str,
        history: list[dict],
        user_message: str,
        tools: list[dict],
        tool_executor: ToolExecutor,
    ) -> ConversationResult:
        types = self._types

        gemini_tool = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=t["name"], description=t["description"], parameters=t["parameters"]
                )
                for t in tools
            ]
        )
        config = types.GenerateContentConfig(system_instruction=system, tools=[gemini_tool])

        def to_content(role: str, text: str):
            gemini_role = "model" if role == "assistant" else "user"
            return types.Content(role=gemini_role, parts=[types.Part(text=text)])

        contents = [to_content(h["role"], h["content"]) for h in history]
        contents.append(to_content("user", user_message))

        tool_calls: list[ToolCallRecord] = []

        for _ in range(4):
            resp = self._client.models.generate_content(model=self.model, contents=contents, config=config)

            candidate = resp.candidates[0]
            parts = candidate.content.parts or []
            function_calls = [p.function_call for p in parts if getattr(p, "function_call", None)]
            text_parts = [p.text for p in parts if getattr(p, "text", None)]

            if not function_calls:
                return ConversationResult(text="\n".join(text_parts).strip(), tool_calls=tool_calls)

            # Echo the model's turn back into history EXACTLY as returned
            # (not rebuilt from scratch) - this is what preserves
            # thought_signature. See bug diary #6.
            contents.append(candidate.content)
            response_parts = []
            for fc in function_calls:
                args = dict(fc.args) if fc.args else {}
                result = tool_executor(fc.name, args)
                tool_calls.append(ToolCallRecord(name=fc.name, input=args, result=result))
                response_parts.append(
                    types.Part.from_function_response(name=fc.name, response={"result": result})
                )
            contents.append(types.Content(role="user", parts=response_parts))

        return ConversationResult(
            text="I need a moment to look into this further - let me connect you with our support team.",
            tool_calls=tool_calls,
        )


def get_llm_client(model: str | None = None):
    """Picks the provider based on LLM_PROVIDER env var (default: anthropic).
    Set LLM_PROVIDER=gemini and GEMINI_API_KEY in .env to switch - no other
    code changes needed anywhere else in the project."""
    provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()
    if provider == "gemini":
        return GeminiLLMClient(model=model)
    if provider == "anthropic":
        return AnthropicLLMClient(model=model)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (expected 'anthropic' or 'gemini')")