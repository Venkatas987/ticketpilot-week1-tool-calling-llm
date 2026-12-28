"""Week 4 Evaluation Suite for TicketPilot.

Runs all 12 ground-truth tickets in eval_tickets.json through the REAL shared
`triage_ticket()` path (plus verifies FastAPI `/health`, `/triage`, malformed
422 handling, and the zero-tool policy guardrail).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from google import genai

from api import app
from config import load_config
from rag import PolicyRetriever
from triage_agent import triage_ticket

PROJECT_DIR = Path(__file__).resolve().parent
EVAL_PATH = PROJECT_DIR / "eval_tickets.json"


def _test_api_validation_and_health() -> tuple[bool, str]:
    client = TestClient(app)
    r_health = client.get("/health")
    r_empty = client.post("/triage", json={"ticket_id": "BAD-1", "subject": "   ", "body": ""})
    ok = r_health.status_code == 200 and r_empty.status_code == 422
    return ok, f"health={r_health.status_code}, empty_body={r_empty.status_code}"


def _test_zero_tool_policy_guardrail() -> tuple[bool, str]:
    """Verify guardrail forces escalation if model calls 0 tools on a policy ticket."""

    class _LazyResponse:
        function_calls: list[Any] = []
        candidates: list[Any] = []
        text = '{"category": "billing", "draft_reply": "Maybe 30 days?", "escalated": false}'

    class _LazyModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            return _LazyResponse()

    class _LazyClient:
        models = _LazyModels()

    res = triage_ticket(
        ticket={
            "ticket_id": "GRD-01",
            "subject": "Refund policy question",
            "body": "What is your refund policy deadline?",
            "customer_email": "test@example.com",
            "order_id": None,
        },
        client=_LazyClient(),  # type: ignore[arg-type]
        enable_rag=True,
        enable_guardrails=True,
        verbose=False,
    )
    ok = res["guardrail_triggered"] is True and res["escalated"] is True
    return ok, f"guardrail={res['guardrail_triggered']}, escalated={res['escalated']}, reasons={res['guardrail_reasons']}"


def run_evaluation() -> int:
    print("\n" + "=" * 72)
    print("TICKETPILOT WEEK 4 — EVALUATION & GUARDRAIL SUITE")
    print("=" * 72)

    cfg = load_config()
    client = genai.Client(api_key=cfg.api_key)
    retriever = PolicyRetriever(client=client)
    index_stats = retriever.ensure_index()
    print(f"[RAG INDEX] {index_stats}\n")

    # 1. API health & malformed input validation
    api_ok, api_detail = _test_api_validation_and_health()
    print(f"[{'PASS' if api_ok else 'FAIL'}] API validation (/health + empty POST /triage -> 422) — {api_detail}")

    # 2. Guardrail unit check (zero tools called on policy-related ticket)
    grd_ok, grd_detail = _test_zero_tool_policy_guardrail()
    print(f"[{'PASS' if grd_ok else 'FAIL'}] Guardrail forces escalation on zero-tool policy reply — {grd_detail}\n")

    # 3. Ground-truth eval over all 12 tickets
    eval_tickets = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    passed = 0
    failed = 0

    for idx, item in enumerate(eval_tickets):
        if idx > 0:
            # Stay comfortably under Gemini free-tier 15 RPM limit.
            time.sleep(6.0)
        res = triage_ticket(
            ticket=item,
            client=client,
            model=cfg.model,
            retriever=retriever,
            enable_rag=True,
            enable_guardrails=True,
            max_rounds=5,
            verbose=False,
        )

        cat_ok = res["category"] == item["expected_category"]
        exp_policy = item["expected_policy"]
        pol_ok = True if exp_policy is None else (exp_policy in res["policy_sources"])
        esc_ok = res["escalated"] == item["expect_escalated"]

        # Extra check for uncovered policy ticket EVAL-11: must admit uncertainty
        uncertain_ok = True
        if item["ticket_id"] == "EVAL-11":
            lowered = res["draft_reply"].lower()
            uncertain_ok = any(
                phrase in lowered
                for phrase in ("cannot confirm", "not covered", "unable to confirm", "don't have", "no policy")
            )

        ok = cat_ok and pol_ok and esc_ok and uncertain_ok
        if ok:
            passed += 1
        else:
            failed += 1

        print(
            f"[{'PASS' if ok else 'FAIL'}] {item['ticket_id']} | "
            f"cat={res['category']}(exp:{item['expected_category']}) | "
            f"pol={res['policy_sources']}(exp:{exp_policy}) | "
            f"esc={res['escalated']}(exp:{item['expect_escalated']}) | "
            f"tools={res['tools_called']} | {res['latency_ms']}ms"
        )
        if not ok:
            print(f"       -> reply: {res['draft_reply'][:200]}")

    total = len(eval_tickets)
    pct = round((passed / total) * 100, 1) if total else 0.0
    print("\n" + "-" * 72)
    print(f"EVAL ACCURACY: {passed}/{total} ({pct}%) | API={api_ok} | GUARDRAIL={grd_ok}")
    print("-" * 72)

    # Live FastAPI endpoint smoke check using real TestClient -> POST /triage
    print("\n[API SMOKE TEST] POST /triage with real ticket EVAL-01...")
    tc = TestClient(app)
    r_live = tc.post(
        "/triage",
        json={
            "ticket_id": "API-LIVE-01",
            "subject": "Where is my laptop order A123?",
            "body": "Can you check order A123 status and estimated delivery?",
            "customer_email": "rahul@example.com",
            "order_id": "A123",
        },
    )
    live_ok = r_live.status_code == 200 and r_live.json().get("category") == "shipping"
    print(f"[{'PASS' if live_ok else 'FAIL'}] POST /triage live -> HTTP {r_live.status_code} | cat={r_live.json().get('category')} | tools={r_live.json().get('tools_called')}")

    return 0 if (failed == 0 and api_ok and grd_ok and live_ok) else 1


if __name__ == "__main__":
    sys.exit(run_evaluation())
