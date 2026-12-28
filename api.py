"""Week 4 FastAPI Wrapper for TicketPilot Support Ticket Triage Agent.

Exposes:
- GET  /health       — liveness check
- POST /triage       — triages one ticket via the shared triage_ticket() engine
- POST /triage/batch — stretch goal: batch triage with per-ticket & total latency

Logs every triage request (no API keys or secrets) to logs/triage_log.jsonl.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from google import genai
from pydantic import BaseModel, Field, field_validator

from config import load_config
from main import format_safe_error
from rag import PolicyRetriever
from triage_agent import triage_ticket

PROJECT_DIR = Path(__file__).resolve().parent
LOG_DIR = PROJECT_DIR / "logs"
LOG_PATH = LOG_DIR / "triage_log.jsonl"

app = FastAPI(
    title="TicketPilot Triage API",
    description="Multi-tool Gemini support ticket triage agent with RAG and guardrails.",
    version="1.0.0",
)

# Lazily initialized shared client & cached retriever so TestClient imports stay fast.
_CLIENT: genai.Client | None = None
_MODEL: str = "gemini-3.5-flash-lite"
_RETRIEVER: PolicyRetriever | None = None


def _get_runtime() -> tuple[genai.Client, str, PolicyRetriever]:
    global _CLIENT, _MODEL, _RETRIEVER
    if _CLIENT is None or _RETRIEVER is None:
        cfg = load_config()
        _CLIENT = genai.Client(api_key=cfg.api_key)
        _MODEL = cfg.model
        _RETRIEVER = PolicyRetriever(client=_CLIENT)
    return _CLIENT, _MODEL, _RETRIEVER


def _log_request(result: dict[str, Any]) -> None:
    """Append a structured JSONL audit entry locally (no secrets logged)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": result.get("ticket_id"),
        "category": result.get("category"),
        "confidence": result.get("confidence"),
        "tools_called": result.get("tools_called"),
        "escalated": result.get("escalated"),
        "guardrail_triggered": result.get("guardrail_triggered"),
        "latency_ms": result.get("latency_ms"),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


class TicketRequest(BaseModel):
    ticket_id: str = Field(default="TKT-API", min_length=1, max_length=64)
    subject: str = Field(..., min_length=1, max_length=300)
    body: str = Field(..., min_length=1, max_length=4000)
    customer_email: str | None = Field(default=None, max_length=200)
    order_id: str | None = Field(default=None, max_length=64)

    @field_validator("subject", "body", "ticket_id")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be empty or whitespace only.")
        return stripped


class BatchTicketRequest(BaseModel):
    tickets: list[TicketRequest] = Field(..., min_length=1, max_length=25)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ticketpilot-triage-api"}


@app.post("/triage")
def triage_endpoint(payload: TicketRequest) -> dict[str, Any]:
    try:
        client, model, retriever = _get_runtime()
        result = triage_ticket(
            ticket=payload.model_dump(),
            client=client,
            model=model,
            retriever=retriever,
            enable_rag=True,
            enable_guardrails=True,
            max_rounds=5,
            verbose=False,
        )
        _log_request(result)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=format_safe_error(exc)) from exc


@app.post("/triage/batch")
def triage_batch_endpoint(payload: BatchTicketRequest) -> dict[str, Any]:
    """Stretch goal: triage multiple tickets and report per-ticket + total latency."""
    started = time.perf_counter()
    try:
        client, model, retriever = _get_runtime()
        results: list[dict[str, Any]] = []
        per_ticket_latency_ms: dict[str, float] = {}
        for item in payload.tickets:
            res = triage_ticket(
                ticket=item.model_dump(),
                client=client,
                model=model,
                retriever=retriever,
                enable_rag=True,
                enable_guardrails=True,
                max_rounds=5,
                verbose=False,
            )
            _log_request(res)
            results.append(res)
            per_ticket_latency_ms[res["ticket_id"]] = res["latency_ms"]

        total_latency_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "count": len(results),
            "total_latency_ms": total_latency_ms,
            "per_ticket_latency_ms": per_ticket_latency_ms,
            "results": results,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=format_safe_error(exc)) from exc
