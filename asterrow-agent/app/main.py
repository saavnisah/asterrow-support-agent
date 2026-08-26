import logging
import os

from fastapi import FastAPI
from pydantic import BaseModel

from app.agent.session import Agent

logging.basicConfig(level=logging.INFO, format="%(message)s")

app = FastAPI(title="Aster & Row Support Agent")
_agent: Agent | None = None


def get_agent() -> Agent:
    global _agent
    if _agent is None:
        _agent = Agent(
            kb_dir=os.environ.get("KB_DIR", "knowledge-base"),
            orders_path=os.environ.get("ORDERS_PATH", "data/orders.json"),
        )
    return _agent


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    handoff: bool
    handoff_reason: str | None = None


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    result = get_agent().chat(req.session_id, req.message)
    return ChatResponse(
        answer=result.answer,
        sources=result.sources,
        handoff=result.handoff,
        handoff_reason=result.handoff_reason,
    )


@app.get("/health")
def health():
    return {"status": "ok"}
