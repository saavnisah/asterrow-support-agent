from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

from app.agent.graph import AgentGraph

logger = logging.getLogger("asterrow_agent")


@dataclass
class TurnResult:
    answer: str
    sources: list[dict]
    tool_calls: list[dict]
    handoff: bool
    handoff_reason: str | None
    trace: dict


class SessionStore:
    """In-memory per-session message history. Swappable for Redis/DB in
    production; kept in-process here since the assignment explicitly says not
    to build production infra."""

    def __init__(self):
        self._sessions: dict[str, list[dict]] = {}

    def get(self, session_id: str) -> list[dict]:
        return self._sessions.get(session_id, [])

    def append(self, session_id: str, role: str, content) -> None:
        self._sessions.setdefault(session_id, []).append({"role": role, "content": content})

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class Agent:
    def __init__(self, kb_dir: str = "knowledge-base", orders_path: str = "data/orders.json", llm_client=None):
        self.graph = AgentGraph(kb_dir=kb_dir, orders_path=orders_path, llm_client=llm_client)
        self.sessions = SessionStore()

    def chat(self, session_id: str, user_message: str) -> TurnResult:
        history = self.sessions.get(session_id)
        start = time.time()

        result = self.graph.run_turn(session_id=session_id, user_message=user_message, history=history)

        # Persist plain user/assistant turns (not the raw tool-call scaffolding)
        # to keep history lean for future turns.
        self.sessions.append(session_id, "user", user_message)
        self.sessions.append(session_id, "assistant", result["answer"])

        latency_ms = round((time.time() - start) * 1000, 1)
        trace = result.get("trace", {})
        trace["latency_ms"] = latency_ms
        trace["session_id"] = session_id
        trace["user_message"] = user_message
        trace["final_answer"] = result["answer"]

        logger.info(json.dumps(trace, default=str))

        return TurnResult(
            answer=result["answer"],
            sources=result.get("retrieved_sources", []),
            tool_calls=result.get("tool_calls", []),
            handoff=result.get("handoff", False),
            handoff_reason=result.get("handoff_reason"),
            trace=trace,
        )
