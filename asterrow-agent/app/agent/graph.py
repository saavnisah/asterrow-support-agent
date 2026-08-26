from __future__ import annotations

from typing import TypedDict

from langgraph.graph import StateGraph, END

from app.agent import guardrails, prompts
from app.agent.llm_client import get_llm_client
from app.rag.retriever import Retriever
from app.tools.orders import OrderLookupTool

MAX_HISTORY_MESSAGES = 12  # cap so unrelated old context doesn't bleed forever
FALLBACK_MESSAGE = (
    "I'm not able to share that, and I want to make sure you get accurate help. "
    "I'm connecting you with a member of our support team."
)


class AgentState(TypedDict, total=False):
    session_id: str
    history: list[dict]
    user_message: str
    retrieved_context: str
    retrieved_sources: list[dict]
    tool_calls: list[dict]
    handoff: bool
    handoff_reason: str | None
    answer: str
    trace: dict


class AgentGraph:
    def __init__(self, kb_dir: str, orders_path: str, llm_client=None):
        self.retriever = Retriever(kb_dir)
        self.order_tool = OrderLookupTool(orders_path)
        self.llm = llm_client or get_llm_client()
        self._graph = self._build_graph()

    # ---- nodes ----

    def _retrieve_node(self, state: AgentState) -> AgentState:
        results = self.retriever.retrieve(state["user_message"], k=5)
        marked = [
            guardrails.mark_untrusted_content(
                f"[{r.chunk.filename} - {r.chunk.heading}]\n{r.chunk.text}",
                r.is_authoritative,
            )
            for r in results
        ]
        sources = [
            {
                "filename": r.chunk.filename,
                "heading": r.chunk.heading,
                "score": round(r.score, 3),
                "is_authoritative": r.is_authoritative,
            }
            for r in results
        ]
        state["retrieved_context"] = prompts.build_retrieved_context_block(marked)
        state["retrieved_sources"] = sources
        state.setdefault("trace", {})["retrieved"] = sources
        return state

    def _generate_node(self, state: AgentState) -> AgentState:
        system = prompts.SYSTEM_PROMPT + "\n\n## Retrieved documents for this turn\n" + state["retrieved_context"]
        history = state.get("history", [])[-MAX_HISTORY_MESSAGES:]

        result = self.llm.run_conversation(
            system=system,
            history=history,
            user_message=state["user_message"],
            tools=prompts.TOOL_SCHEMAS,
            tool_executor=self._execute_tool,
        )

        tool_calls_log = [
            {"name": tc.name, "input": tc.input, "result": tc.result} for tc in result.tool_calls
        ]
        handoff = False
        handoff_reason = None
        for tc in result.tool_calls:
            if tc.result.get("needs_handoff"):
                handoff = True
                handoff_reason = tc.result.get("handoff_reason")

        state["answer"] = result.text
        state["tool_calls"] = tool_calls_log
        state["handoff"] = handoff or state.get("handoff", False)
        state["handoff_reason"] = handoff_reason or state.get("handoff_reason")
        state.setdefault("trace", {})["tool_calls"] = tool_calls_log
        return state

    def _guardrail_node(self, state: AgentState) -> AgentState:
        violations = guardrails.scan_output_for_violations(state["answer"])
        state.setdefault("trace", {})["guardrail_violations"] = violations
        if violations:
            state["answer"] = FALLBACK_MESSAGE
            state["handoff"] = True
            state["handoff_reason"] = "guardrail_violation:" + ",".join(violations)
        return state

    def _execute_tool(self, name: str, tool_input: dict) -> dict:
        if name == "lookup_order":
            result = self.order_tool.lookup(tool_input.get("order_id", ""))
            if not result.ok:
                return {"ok": False, "error": result.error}
            return {
                "ok": True,
                "order": result.data,
                "needs_handoff": result.needs_handoff,
                "handoff_reason": result.handoff_reason,
            }
        elif name == "check_cancellation_eligibility":
            return self.order_tool.cancellation_window_check(tool_input.get("order_id", ""))
        return {"ok": False, "error": "unknown_tool"}

    # ---- graph wiring ----

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("retrieve", self._retrieve_node)
        g.add_node("generate", self._generate_node)
        g.add_node("guardrail", self._guardrail_node)
        g.set_entry_point("retrieve")
        g.add_edge("retrieve", "generate")
        g.add_edge("generate", "guardrail")
        g.add_edge("guardrail", END)
        return g.compile()

    def run_turn(self, session_id: str, user_message: str, history: list[dict]) -> AgentState:
        state: AgentState = {
            "session_id": session_id,
            "history": history,
            "user_message": user_message,
        }
        result = self._graph.invoke(state)
        return result