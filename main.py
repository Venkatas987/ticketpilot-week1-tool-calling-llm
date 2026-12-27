"""TicketPilot — Week 1: Gemini Tool-Calling Order Status Assistant.

Implements the complete, genuine LLM function-calling workflow using the
official Google Gen AI Python SDK (`google-genai`):

    Customer Query -> Gemini LLM -> FunctionCall Request -> Python Execution
                   -> FunctionResponse (role='user') -> Gemini Final Answer
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import load_config
from tools import lookup_order_status

# ---------------------------------------------------------------------------
# Tool Declaration & Dispatch Registry
# ---------------------------------------------------------------------------

LOOKUP_ORDER_STATUS_DECLARATION = types.FunctionDeclaration(
    name="lookup_order_status",
    description=(
        "Look up the current shipping status, customer name, product, and "
        "estimated delivery date of an order using its exact order ID "
        "(for example: A123, B456, C789)."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The unique order ID provided by the customer (e.g., 'A123').",
            }
        },
        "required": ["order_id"],
    },
)

ORDER_TOOLS = types.Tool(
    function_declarations=[LOOKUP_ORDER_STATUS_DECLARATION]
)

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
}

SYSTEM_INSTRUCTION = (
    "You are TicketPilot, a friendly and accurate order status assistant. "
    "When a customer asks about a specific order, call the `lookup_order_status` tool "
    "with the exact order ID instead of guessing. "
    "If the customer asks a general greeting or unrelated question, answer normally "
    "without calling any tool. "
    "If the tool returns 'Order not found' or an invalid order ID error, explain that "
    "honestly and ask the customer to verify their order ID."
)


# ---------------------------------------------------------------------------
# Error Formatting (never leaks API keys or sensitive headers)
# ---------------------------------------------------------------------------

def format_safe_error(exc: Exception) -> str:
    """Return a clean, user-friendly error message without exposing secrets."""
    if isinstance(exc, genai_errors.APIError):
        status = getattr(exc, "code", None)
        if status in (401, 403):
            return (
                f"API authentication error (HTTP {status}). "
                "Please verify your GEMINI_API_KEY configuration."
            )
        if status == 429:
            return (
                "API quota or rate limit exceeded (HTTP 429). "
                "Please wait and try again later."
            )
        if status == 404:
            return (
                "Requested Gemini model was not found (HTTP 404). "
                "Check GEMINI_MODEL in your configuration."
            )
        return f"Gemini API error (HTTP {status}): request could not be completed."

    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return "Network connection error while contacting the Gemini API."

    return f"Unexpected error: {type(exc).__name__}."


# ---------------------------------------------------------------------------
# Core Function-Calling Workflow
# ---------------------------------------------------------------------------

def process_customer_query(
    client: genai.Client,
    model: str,
    query: str,
    max_steps: int = 3,
) -> dict[str, Any]:
    """Process one customer query through the genuine Gemini tool-calling loop.

    Returns a summary dict containing whether a tool was called, any raw tool
    calls/results, the final text answer, and any error message.
    """
    print("\n" + "=" * 72)
    print(f"[STAGE 1 - CUSTOMER QUERY] {query}")
    print("=" * 72)

    if not isinstance(query, str) or not query.strip():
        msg = "Please enter a non-empty question or order ID."
        print(f"[VALIDATION] {msg}")
        return {"tool_called": False, "calls": [], "answer": msg, "error": None}

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=query)],
        )
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[ORDER_TOOLS],
        temperature=0.0,
    )

    recorded_calls: list[dict[str, Any]] = []

    try:
        for step in range(1, max_steps + 1):
            print(f"[STAGE 2 - GEMINI REQUEST] Sending conversation to '{model}' (step {step})...")
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )

            function_calls = response.function_calls or []

            if not function_calls:
                final_answer = (response.text or "").strip()
                if not recorded_calls:
                    print("[STAGE 3 - TOOL DECISION] No tool call needed; answering directly.")
                print(f"\n[STAGE 5 - FINAL RESPONSE]\n{final_answer}")
                return {
                    "tool_called": bool(recorded_calls),
                    "calls": recorded_calls,
                    "answer": final_answer,
                    "error": None,
                }

            # Append Gemini's exact Content (which holds the function_call part)
            # before appending our function_response Content.
            contents.append(response.candidates[0].content)

            response_parts: list[types.Part] = []

            for fc in function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args or {})
                print(
                    "[STAGE 3 - RAW TOOL CALL] "
                    f"name={fn_name!r}, args={json.dumps(fn_args)}"
                )

                fn = TOOL_REGISTRY.get(fn_name)
                if fn is None:
                    result: dict[str, Any] = {
                        "found": False,
                        "error": f"Unknown tool requested: {fn_name}",
                    }
                elif fn_name == "lookup_order_status":
                    raw_order_id = fn_args.get("order_id", "")
                    result = fn(raw_order_id)
                else:
                    result = fn(**fn_args)

                print(
                    "[STAGE 4 - PYTHON TOOL RESULT] "
                    f"{json.dumps(result, indent=2)}"
                )

                recorded_calls.append(
                    {"name": fn_name, "args": fn_args, "result": result}
                )

                response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response=result,
                    )
                )

            # Gemini generate_content expects role='user' for function responses.
            contents.append(types.Content(role="user", parts=response_parts))

        raise RuntimeError(f"Exceeded maximum tool-calling steps ({max_steps}).")

    except Exception as exc:
        safe_msg = format_safe_error(exc)
        print(f"[ERROR] {safe_msg}")
        return {
            "tool_called": bool(recorded_calls),
            "calls": recorded_calls,
            "answer": "",
            "error": safe_msg,
        }


# ---------------------------------------------------------------------------
# Built-in Demo & Verification Runner
# ---------------------------------------------------------------------------

def run_demo_suite() -> None:
    """Run the 4 core live Gemini demo queries plus safe edge-case checks."""
    config = load_config()
    client = genai.Client(api_key=config.api_key)

    demo_queries = [
        "Where is my order A123?",
        "Check order B456.",
        "Where is order XYZ999?",
        "Hello, how are you?",
    ]

    for query in demo_queries:
        process_customer_query(client=client, model=config.model, query=query)


# ---------------------------------------------------------------------------
# Reproducible Offline Self-Test Suite (--self-test)
# ---------------------------------------------------------------------------

def run_self_tests() -> int:
    """Run reproducible offline checks for tool logic and secret-safe errors.

    Does not touch GEMINI_API_KEY, load .env, or alter the live Gemini workflow.

    Returns:
        Exit code 0 if all tests pass, or 1 if any test fails.
    """
    print("\n" + "=" * 72)
    print("TICKETPILOT WEEK 1 — SELF-TEST SUITE (OFFLINE & SECRET-SAFE)")
    print("=" * 72)

    synthetic_secret = "SYNTHETIC_SECRET_TOKEN_DO_NOT_LEAK_999"

    class _FailingModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise genai_errors.APIError(
                401,
                {"error": {"message": f"Invalid key: {synthetic_secret}"}},
            )

    class _FailingClient:
        models = _FailingModels()

    def _test_valid_order_a123() -> tuple[bool, str]:
        res = lookup_order_status("A123")
        order = res.get("order", {})
        ok = (
            res.get("found") is True
            and order.get("order_id") == "A123"
            and order.get("customer_name") == "Rahul"
            and order.get("status") == "Shipped"
        )
        return ok, f"status={order.get('status')!r}, customer={order.get('customer_name')!r}"

    def _test_valid_order_b456() -> tuple[bool, str]:
        res = lookup_order_status("B456")
        order = res.get("order", {})
        ok = (
            res.get("found") is True
            and order.get("order_id") == "B456"
            and order.get("customer_name") == "Priya"
            and order.get("status") == "Out for Delivery"
        )
        return ok, f"status={order.get('status')!r}, customer={order.get('customer_name')!r}"

    def _test_valid_order_normalized() -> tuple[bool, str]:
        res = lookup_order_status("  c789  ")
        order = res.get("order", {})
        ok = res.get("found") is True and order.get("order_id") == "C789"
        return ok, f"normalized_id={order.get('order_id')!r}"

    def _test_unknown_order() -> tuple[bool, str]:
        res = lookup_order_status("XYZ999")
        ok = res.get("found") is False and res.get("error") == "Order not found"
        return ok, f"found={res.get('found')!r}, error={res.get('error')!r}"

    def _test_empty_order_id() -> tuple[bool, str]:
        res = lookup_order_status("")
        ok = res.get("found") is False and res.get("error") == "Invalid order ID"
        return ok, f"error={res.get('error')!r}"

    def _test_whitespace_order_id() -> tuple[bool, str]:
        res = lookup_order_status("   \t\n  ")
        ok = res.get("found") is False and res.get("error") == "Invalid order ID"
        return ok, f"error={res.get('error')!r}"

    def _test_non_string_none() -> tuple[bool, str]:
        res = lookup_order_status(None)  # type: ignore[arg-type]
        ok = res.get("found") is False and res.get("error") == "Invalid order ID"
        return ok, f"error={res.get('error')!r}"

    def _test_non_string_int() -> tuple[bool, str]:
        res = lookup_order_status(12345)  # type: ignore[arg-type]
        ok = res.get("found") is False and res.get("error") == "Invalid order ID"
        return ok, f"error={res.get('error')!r}"

    def _test_api_error_401_no_leak() -> tuple[bool, str]:
        exc = genai_errors.APIError(
            401, {"error": {"message": f"Bad key {synthetic_secret}"}}
        )
        msg = format_safe_error(exc)
        ok = "authentication error" in msg.lower() and synthetic_secret not in msg
        return ok, f"msg={msg!r}, secret_leaked={synthetic_secret in msg}"

    def _test_api_error_429_no_leak() -> tuple[bool, str]:
        exc = genai_errors.APIError(
            429, {"error": {"message": f"Quota hit {synthetic_secret}"}}
        )
        msg = format_safe_error(exc)
        ok = "quota" in msg.lower() and synthetic_secret not in msg
        return ok, f"msg={msg!r}, secret_leaked={synthetic_secret in msg}"

    def _test_api_error_404_no_leak() -> tuple[bool, str]:
        exc = genai_errors.APIError(
            404, {"error": {"message": f"Missing model {synthetic_secret}"}}
        )
        msg = format_safe_error(exc)
        ok = "model" in msg.lower() and synthetic_secret not in msg
        return ok, f"msg={msg!r}, secret_leaked={synthetic_secret in msg}"

    def _test_connection_and_unexpected_errors_no_leak() -> tuple[bool, str]:
        conn_msg = format_safe_error(ConnectionError(f"down {synthetic_secret}"))
        rt_msg = format_safe_error(RuntimeError(f"trace {synthetic_secret}"))
        ok = (
            "network connection error" in conn_msg.lower()
            and "RuntimeError" in rt_msg
            and synthetic_secret not in conn_msg
            and synthetic_secret not in rt_msg
        )
        return (
            ok,
            f"secret_leaked={(synthetic_secret in conn_msg) or (synthetic_secret in rt_msg)}",
        )

    def _test_isolated_client_error_path() -> tuple[bool, str]:
        res = process_customer_query(
            client=_FailingClient(),  # type: ignore[arg-type]
            model="synthetic-test-model",
            query="Where is my order A123?",
        )
        err = res.get("error") or ""
        ok = (
            bool(err)
            and res.get("answer") == ""
            and synthetic_secret not in err
            and "authentication error" in err.lower()
        )
        return ok, f"error_handled={bool(err)}, secret_leaked={synthetic_secret in err}"

    tests: list[tuple[str, Callable[[], tuple[bool, str]]]] = [
        ("Valid order ID (A123)", _test_valid_order_a123),
        ("Valid order ID (B456)", _test_valid_order_b456),
        ("Valid order ID normalization ('  c789  ')", _test_valid_order_normalized),
        ("Unknown order ID (XYZ999)", _test_unknown_order),
        ("Empty order ID ('')", _test_empty_order_id),
        ("Whitespace-only order ID ('   \\t\\n  ')", _test_whitespace_order_id),
        ("Non-string order ID (None)", _test_non_string_none),
        ("Non-string order ID (12345)", _test_non_string_int),
        ("API error formatting & secret mask (401)", _test_api_error_401_no_leak),
        ("API error formatting & secret mask (429)", _test_api_error_429_no_leak),
        ("API error formatting & secret mask (404)", _test_api_error_404_no_leak),
        ("Connection & unexpected errors secret mask", _test_connection_and_unexpected_errors_no_leak),
        ("Isolated client error path (no leak)", _test_isolated_client_error_path),
    ]

    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"raised {type(exc).__name__}"

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"[{status}] {name} — {detail}")

    print("\n" + "-" * 72)
    print(f"SELF-TEST SUMMARY: {passed} passed, {failed} failed (total: {len(tests)})")
    print("-" * 72)
    return 0 if failed == 0 else 1


def main() -> None:
    """CLI entrypoint: supports --self-test, a custom prompt, or the demo suite."""
    try:
        if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
            sys.exit(run_self_tests())
        elif len(sys.argv) > 1:
            config = load_config()
            client = genai.Client(api_key=config.api_key)
            custom_query = " ".join(sys.argv[1:])
            process_customer_query(client=client, model=config.model, query=custom_query)
        else:
            run_demo_suite()
    except ValueError as exc:
        print(f"[CONFIG ERROR] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
