"""TicketPilot Multi-Tool Triage Agent (Weeks 2, 3 & 4).

Single shared agent code path used by:
- Week 2: Batch triage over tickets.json (--week2, enable_rag=False)
- Week 3: Policy-grounded RAG triage (--week3, enable_rag=True)
- Week 4: FastAPI wrapper (api.py) and evaluation suite (evaluate.py)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import load_config
from rag import PolicyRetriever
from tools import (
    ESCALATION_LOG,
    check_refund_eligibility,
    classify_ticket_category,
    escalate_to_human,
    lookup_order_status,
)

PROJECT_DIR = Path(__file__).resolve().parent
TICKETS_PATH = PROJECT_DIR / "tickets.json"

POLICY_TRIGGER_PATTERN = re.compile(
    r"\b(refund|refunds|return|returns|policy|policies|deadline|window|"
    r"shipping rule|miss(?:ed)? (?:the )?courier|warranty|cancel|cancellation|"
    r"dispute|double charge|charged twice|chargeback|invoice|discount|crypto|cryptocurrency)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Tool Declarations (Official google-genai Schema Format)
# ---------------------------------------------------------------------------

LOOKUP_ORDER_DECL = types.FunctionDeclaration(
    name="lookup_order_status",
    description=(
        "Look up the current shipping status, customer name, product, and "
        "estimated delivery date of an order by its order ID (e.g., A123, B456)."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order ID such as 'A123'."}
        },
        "required": ["order_id"],
    },
)

CLASSIFY_TICKET_DECL = types.FunctionDeclaration(
    name="classify_ticket_category",
    description=(
        "Classify a support ticket into 'billing', 'shipping', 'bug', or 'other' "
        "using deterministic keyword rules. Call this first on every ticket."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Combined subject and body text of the support ticket.",
            }
        },
        "required": ["text"],
    },
)

CHECK_REFUND_DECL = types.FunctionDeclaration(
    name="check_refund_eligibility",
    description=(
        "Check whether a specific order ID is eligible for a refund or "
        "pre-shipment cancellation. Always call this alongside lookup_order_status "
        "whenever a customer mentions a refund, return, delay compensation, or cancellation."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order ID such as 'E202' or 'F303'."}
        },
        "required": ["order_id"],
    },
)

ESCALATE_DECL = types.FunctionDeclaration(
    name="escalate_to_human",
    description=(
        "Escalate a ticket to a Tier-2 human support specialist when the customer "
        "reports duplicate charges/payment disputes, blocking technical bugs (HTTP 500, "
        "broken login), missing order IDs needing verification, low classification confidence, "
        "or policy questions not covered in policy docs."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Concise reason explaining why human escalation is required.",
            }
        },
        "required": ["reason"],
    },
)

SEARCH_POLICY_DECL = types.FunctionDeclaration(
    name="search_policy_docs",
    description=(
        "Search internal company policy documents (refund, shipping, escalation, "
        "warranty/returns, billing/disputes) using semantic cosine similarity. "
        "Always call this BEFORE drafting any reply that mentions a refund, return window, "
        "deadline, dispute, warranty, discount, or policy rule."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Concise natural-language policy question to search.",
            },
            "top_k": {
                "type": "integer",
                "description": "Number of policy chunks to retrieve (default 3, max 5).",
            },
        },
        "required": ["query"],
    },
)

SYSTEM_PROMPT_WEEK2 = (
    "You are TicketPilot, an autonomous customer support triage agent.\n"
    "For every incoming ticket:\n"
    "1. Call `classify_ticket_category` with the ticket subject and body.\n"
    "2. If an order ID is present, call `lookup_order_status`.\n"
    "3. Always check order and refund status (`check_refund_eligibility`) before replying "
    "about a refund, return, cancellation, or delayed-order compensation.\n"
    "4. Call `escalate_to_human` for duplicate charges/disputes, blocking bugs (HTTP 500 / "
    "unresponsive login), unknown order IDs needing manual follow-up, or low-confidence tickets.\n"
    "5. After gathering tool results, respond ONLY with a JSON object:\n"
    '   {"category": "<billing|shipping|bug|other>", "draft_reply": "<concise helpful reply>", '
    '"escalated": <true|false>, "summary": "<one-line triage note>"}'
)

SYSTEM_PROMPT_WEEK3 = (
    "You are TicketPilot, a policy-grounded customer support triage agent.\n"
    "For every incoming ticket:\n"
    "1. Call `classify_ticket_category` with the ticket subject and body.\n"
    "2. If an order ID is present, call `lookup_order_status`.\n"
    "3. Always call `check_refund_eligibility` alongside `lookup_order_status` before replying "
    "about any refund, return, cancellation, or delayed-order compensation.\n"
    "4. Always call `search_policy_docs` BEFORE drafting any reply that mentions a refund, "
    "return window, deadline, shipping rule, missed delivery, duplicate charge, dispute, "
    "discount, warranty, or policy rule.\n"
    "5. Cite the exact `chunk_id` (for example `[refund_policy.txt#chunk-3]`) next to every "
    "policy claim in `draft_reply`.\n"
    "6. HONESTY RULE: If a requested policy/topic (such as student discounts or cryptocurrency "
    "refunds) is NOT explicitly covered in the retrieved chunks, clearly state "
    "'I cannot confirm this from our current policies' — NEVER invent a rule — and call "
    "`escalate_to_human`.\n"
    "7. Also call `escalate_to_human` for duplicate charges/disputes, blocking bugs (HTTP 500 / "
    "unresponsive login), unknown orders needing proof of purchase, or low-confidence tickets.\n"
    "8. CATEGORY RULE: Keep the exact category returned by `classify_ticket_category`. "
    "For refund, return, or cancellation requests involving delayed or processing orders, "
    "classify as `billing` (not `shipping`).\n"
    "9. Respond ONLY with a JSON object:\n"
    '   {"category": "<billing|shipping|bug|other>", "draft_reply": "<concise grounded reply with [chunk_id] citations>", '
    '"cited_chunks": ["<chunk_id>"], "escalated": <true|false>, "summary": "<one-line triage note>"}'
)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from Gemini output, tolerating ```json fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            try:
                parsed = json.loads(brace_match.group(1))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {"draft_reply": raw_text.strip(), "summary": "Unstructured model response"}


def is_policy_related_ticket(subject: str, body: str) -> bool:
    """Return True if the ticket mentions policy-sensitive terms."""
    combined = f"{subject} {body}"
    return bool(POLICY_TRIGGER_PATTERN.search(combined))


def triage_ticket(
    ticket: dict[str, Any],
    client: genai.Client,
    model: str = "gemini-3.5-flash-lite",
    retriever: PolicyRetriever | None = None,
    enable_rag: bool = True,
    enable_guardrails: bool = True,
    max_rounds: int = 5,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one support ticket through the multi-round TicketPilot agent loop."""
    started = time.perf_counter()

    ticket_id = str(ticket.get("ticket_id") or "TKT-UNKNOWN")
    subject = str(ticket.get("subject") or "").strip()
    body = str(ticket.get("body") or "").strip()
    customer_email = str(ticket.get("customer_email") or "").strip()
    order_id = ticket.get("order_id")

    if not subject or not body:
        raise ValueError("Ticket subject and body must both be non-empty strings.")

    declarations = [
        LOOKUP_ORDER_DECL,
        CLASSIFY_TICKET_DECL,
        CHECK_REFUND_DECL,
        ESCALATE_DECL,
    ]
    tool_registry: dict[str, Callable[..., dict[str, Any]]] = {
        "lookup_order_status": lookup_order_status,
        "classify_ticket_category": classify_ticket_category,
        "check_refund_eligibility": check_refund_eligibility,
        "escalate_to_human": escalate_to_human,
    }

    if enable_rag and retriever is not None:
        declarations.append(SEARCH_POLICY_DECL)
        tool_registry["search_policy_docs"] = retriever.search_policy_docs
        system_prompt = SYSTEM_PROMPT_WEEK3
    else:
        system_prompt = SYSTEM_PROMPT_WEEK2

    ticket_prompt = (
        f"Ticket ID: {ticket_id}\n"
        f"Customer Email: {customer_email or 'not provided'}\n"
        f"Order ID: {order_id or 'none provided'}\n"
        f"Subject: {subject}\n"
        f"Body: {body}"
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=ticket_prompt)])
    ]
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[types.Tool(function_declarations=declarations)],
        temperature=0.0,
    )

    tool_trace: list[dict[str, Any]] = []
    tools_called: list[str] = []
    retrieved_chunks: list[dict[str, Any]] = []
    classifier_result: dict[str, Any] | None = None
    escalated_by_tool = False
    escalation_reason: str | None = None
    hit_safety_cap = False
    parsed_final: dict[str, Any] = {}

    if verbose:
        print("\n" + "=" * 72)
        print(f"[{ticket_id}] {subject}")
        print("=" * 72)

    for round_num in range(1, max_rounds + 1):
        response = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                break
            except genai_errors.APIError as exc:
                if getattr(exc, "code", None) == 429 and attempt < 2:
                    wait_s = 25 * (attempt + 1)
                    if verbose:
                        print(f"  [RATE LIMIT 429] Waiting {wait_s}s before retry {attempt + 1}/2...")
                    time.sleep(wait_s)
                    continue
                raise
        assert response is not None
        function_calls = response.function_calls or []

        if not function_calls:
            parsed_final = _extract_json_object(response.text or "")
            break

        contents.append(response.candidates[0].content)
        response_parts: list[types.Part] = []

        for fc in function_calls:
            fn_name = fc.name
            fn_args = dict(fc.args or {})
            tools_called.append(fn_name)

            fn = tool_registry.get(fn_name)
            if fn is None:
                result: dict[str, Any] = {"error": f"Unknown tool: {fn_name}"}
            else:
                try:
                    result = fn(**fn_args)
                except Exception as exc:
                    result = {"error": f"Tool execution error: {type(exc).__name__}"}

            if fn_name == "classify_ticket_category":
                classifier_result = result
            elif fn_name == "escalate_to_human" and result.get("escalated"):
                escalated_by_tool = True
                escalation_reason = result.get("reason")
            elif fn_name == "search_policy_docs":
                for c in result.get("chunks", []):
                    retrieved_chunks.append(c)

            tool_trace.append({"round": round_num, "tool": fn_name, "args": fn_args, "result": result})
            if verbose:
                print(f"  [Round {round_num}] TOOL CALL -> {fn_name}({json.dumps(fn_args)})")

            response_parts.append(
                types.Part.from_function_response(name=fn_name, response=result)
            )

        contents.append(types.Content(role="user", parts=response_parts))
    else:
        hit_safety_cap = True
        warn_msg = f"[SAFETY CAP WARNING] Ticket {ticket_id} hit max_rounds={max_rounds}; stopping loop and escalating."
        print(f"  {warn_msg}")
        esc = escalate_to_human(f"Hit max_rounds={max_rounds} safety cap on {ticket_id}")
        escalated_by_tool = True
        escalation_reason = esc["reason"]
        parsed_final = {
            "category": (classifier_result or {}).get("category", "other"),
            "draft_reply": (
                "This ticket requires manual specialist review because automated "
                "triage reached its safety limit. Our team will follow up shortly."
            ),
            "escalated": True,
            "summary": warn_msg,
        }

    # Resolve category & confidence
    category = str(
        parsed_final.get("category")
        or (classifier_result or {}).get("category")
        or "other"
    ).lower()
    if category not in ("billing", "shipping", "bug", "other"):
        category = (classifier_result or {}).get("category", "other")
    confidence = (classifier_result or {}).get("confidence", "low")

    # Week 4 Guardrails: never guess on low-confidence or ungrounded policy tickets.
    guardrail_triggered = False
    guardrail_reasons: list[str] = []
    policy_related = is_policy_related_ticket(subject, body)

    if enable_guardrails:
        if confidence == "low" and category == "other":
            guardrail_triggered = True
            guardrail_reasons.append("Low classification confidence (category='other').")
        if policy_related and len(tools_called) == 0:
            guardrail_triggered = True
            guardrail_reasons.append("Zero tools called on a policy-related ticket.")
        elif enable_rag and policy_related and "search_policy_docs" not in tools_called:
            guardrail_triggered = True
            guardrail_reasons.append("Policy-related ticket skipped search_policy_docs retrieval.")

        if guardrail_triggered and not escalated_by_tool:
            reason = "Guardrail triggered: " + " ".join(guardrail_reasons)
            esc = escalate_to_human(reason)
            escalated_by_tool = True
            escalation_reason = esc["reason"]

    retrieved_ids = sorted({c["chunk_id"] for c in retrieved_chunks if "chunk_id" in c})
    retrieved_sources = sorted({c["source"] for c in retrieved_chunks if "source" in c})
    cited_chunks = parsed_final.get("cited_chunks") or [
        cid for cid in retrieved_ids if cid in str(parsed_final.get("draft_reply", ""))
    ]

    escalated = bool(escalated_by_tool or parsed_final.get("escalated") or guardrail_triggered)
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    output = {
        "ticket_id": ticket_id,
        "category": category,
        "confidence": confidence,
        "tools_called": tools_called,
        "tool_trace": tool_trace,
        "policy_sources": retrieved_sources,
        "retrieved_chunk_ids": retrieved_ids,
        "cited_chunks": cited_chunks,
        "draft_reply": str(parsed_final.get("draft_reply") or "").strip(),
        "escalated": escalated,
        "escalation_reason": escalation_reason,
        "guardrail_triggered": guardrail_triggered,
        "guardrail_reasons": guardrail_reasons,
        "hit_safety_cap": hit_safety_cap,
        "rounds_used": min(len({t["round"] for t in tool_trace}) + (0 if hit_safety_cap else 1), max_rounds),
        "latency_ms": latency_ms,
    }

    if verbose:
        print(f"  CATEGORY : {output['category']} (confidence={output['confidence']})")
        print(f"  TOOLS    : {output['tools_called']}")
        if retrieved_sources:
            print(f"  POLICIES : {retrieved_ids}")
        if escalated:
            print(f"  ESCALATED: True ({escalation_reason})")
        print(f"  REPLY    : {output['draft_reply']}")
        print(f"  LATENCY  : {latency_ms} ms")

    return output


def test_safety_cap() -> int:
    """Deterministically prove the max_rounds safety cap halts runaway tool loops."""

    class _LoopingPart:
        def __init__(self) -> None:
            self.function_call = None

    class _LoopingResponse:
        def __init__(self) -> None:
            self.function_calls = [
                types.FunctionCall(name="classify_ticket_category", args={"text": "confusing ticket"})
            ]
            self.candidates = [
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(
                                name="classify_ticket_category",
                                args={"text": "confusing ticket"},
                            )
                        ],
                    )
                )
            ]
            self.text = ""

    class _LoopingModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            return _LoopingResponse()

    class _LoopingClient:
        models = _LoopingModels()

    print("\n" + "=" * 72)
    print("SAFETY CAP VERIFICATION (max_rounds=5 on deliberately looping model)")
    print("=" * 72)
    ESCALATION_LOG.clear()
    res = triage_ticket(
        ticket={
            "ticket_id": "TKT-CAP-TEST",
            "subject": "Confusing looping ticket",
            "body": "Refund shipping bug maybe billing please check again forever.",
            "customer_email": "test@example.com",
            "order_id": None,
        },
        client=_LoopingClient(),  # type: ignore[arg-type]
        enable_rag=False,
        enable_guardrails=False,
        max_rounds=5,
        verbose=True,
    )
    ok = res["hit_safety_cap"] is True and len(res["tools_called"]) == 5 and res["escalated"] is True
    print(f"\n[{'PASS' if ok else 'FAIL'}] Safety cap stopped at {len(res['tools_called'])} rounds and escalated.")
    return 0 if ok else 1


def show_prompt_description_fix() -> None:
    """Demonstrate a real Week 2 classification fix (multi-signal bug vs billing)."""
    tricky = "Checkout crashes with HTTP 500 during payment when I click Pay Now."
    print("\n" + "=" * 72)
    print("WEEK 2 CLASSIFICATION TIE-BREAK FIX DEMONSTRATION")
    print("=" * 72)
    print(f"Ticket: {tricky!r}")
    print("Before fix (naive billing-first keyword check): would return 'billing' on 'payment'")
    actual = classify_ticket_category(tricky)
    print(f"After fix  (bug > billing > shipping priority): {actual}")


def run_batch(enable_rag: bool = False) -> None:
    """Run triage over all tickets in tickets.json."""
    cfg = load_config()
    client = genai.Client(api_key=cfg.api_key)
    retriever = PolicyRetriever(client=client) if enable_rag else None
    if retriever is not None:
        stats = retriever.ensure_index()
        print(f"[RAG INDEX READY] {stats}")

    tickets = json.loads(TICKETS_PATH.read_text(encoding="utf-8"))
    ESCALATION_LOG.clear()
    results = []
    for t in tickets:
        results.append(
            triage_ticket(
                ticket=t,
                client=client,
                model=cfg.model,
                retriever=retriever,
                enable_rag=enable_rag,
                enable_guardrails=False,
                max_rounds=5,
                verbose=True,
            )
        )

    multi_tool = sum(1 for r in results if len(set(r["tools_called"])) >= 2)
    rag_used = sum(1 for r in results if "search_policy_docs" in r["tools_called"])
    escalated_cnt = sum(1 for r in results if r["escalated"])
    print("\n" + "-" * 72)
    print(
        f"BATCH SUMMARY (mode={'Week 3 RAG' if enable_rag else 'Week 2 Multi-Tool'}): "
        f"{len(results)} tickets | {multi_tool} multi-tool | "
        f"{rag_used} used RAG | {escalated_cnt} escalated | "
        f"ESCALATION_LOG={len(ESCALATION_LOG)}"
    )
    print("-" * 72)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--week3"
    if arg == "--week2":
        run_batch(enable_rag=False)
    elif arg == "--week3":
        run_batch(enable_rag=True)
    elif arg == "--test-cap":
        sys.exit(test_safety_cap())
    elif arg == "--test-prompt-fix":
        show_prompt_description_fix()
    else:
        print("Usage: python triage_agent.py [--week2 | --week3 | --test-cap | --test-prompt-fix]")
        sys.exit(1)
