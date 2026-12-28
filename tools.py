"""Mock databases and Python tool functions for TicketPilot (Weeks 1–4).

All records below are fictional demonstration data — no real customer info.
"""

from __future__ import annotations

import re
from typing import Any

# Hardcoded demonstration database (Week 1 schema preserved verbatim).
ORDER_DATABASE: dict[str, dict[str, str]] = {
    "A123": {
        "order_id": "A123",
        "customer_name": "Rahul",
        "product": "Laptop",
        "status": "Shipped",
        "estimated_delivery": "30 December 2026",
    },
    "B456": {
        "order_id": "B456",
        "customer_name": "Priya",
        "product": "Mechanical Keyboard",
        "status": "Out for Delivery",
        "estimated_delivery": "28 December 2026",
    },
    "C789": {
        "order_id": "C789",
        "customer_name": "Rohan",
        "product": "27-inch 4K Monitor",
        "status": "Processing",
        "estimated_delivery": "4 January 2027",
    },
    "D101": {
        "order_id": "D101",
        "customer_name": "Ananya",
        "product": "Noise-Cancelling Headphones",
        "status": "Delivered",
        "estimated_delivery": "24 December 2026",
    },
    "E202": {
        "order_id": "E202",
        "customer_name": "Kabir",
        "product": "USB-C Docking Station",
        "status": "Delayed",
        "estimated_delivery": "2 January 2027",
    },
    "F303": {
        "order_id": "F303",
        "customer_name": "Sneha",
        "product": "Ergonomic Mouse",
        "status": "Cancelled",
        "estimated_delivery": "N/A (Order cancelled)",
    },
}

# Supplementary fictional refund metadata (kept separate so ORDER_DATABASE stays clean).
REFUND_METADATA: dict[str, dict[str, Any]] = {
    "A123": {
        "days_since_delivery": None,
        "days_delayed": 0,
        "eligible": False,
        "reason": "Order is currently Shipped (in transit) and not yet delayed past 5 days.",
        "refund_type": "Return after delivery within 14 days",
    },
    "B456": {
        "days_since_delivery": None,
        "days_delayed": 0,
        "eligible": False,
        "reason": "Order is Out for Delivery today; refund opens after delivery within 14 days.",
        "refund_type": "Return after delivery within 14 days",
    },
    "C789": {
        "days_since_delivery": None,
        "days_delayed": 0,
        "eligible": True,
        "reason": "Order is still Processing and has not shipped yet, so pre-shipment cancellation is eligible.",
        "refund_type": "Full pre-shipment cancellation refund",
    },
    "D101": {
        "days_since_delivery": 4,
        "days_delayed": 0,
        "eligible": True,
        "reason": "Delivered 4 days ago (within the 14-day return window for electronics).",
        "refund_type": "Full refund upon unopened/good-condition return",
    },
    "E202": {
        "days_since_delivery": None,
        "days_delayed": 6,
        "eligible": True,
        "reason": "Delayed 6 days past original promise (exceeds 5-day shipping delay threshold).",
        "refund_type": "Full refund or free priority reshipment",
    },
    "F303": {
        "days_since_delivery": None,
        "days_delayed": 0,
        "eligible": True,
        "reason": "Order was already Cancelled before dispatch; full refund is approved.",
        "refund_type": "Automatic full cancellation refund",
    },
}

# Keyword rules for Week 2 ticket classification.
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "billing": (
        "refund",
        "charge",
        "charged",
        "invoice",
        "payment",
        "billing",
        "double charge",
        "card",
        "dispute",
        "cancel",
        "cancellation",
        "return",
        "money back",
        "receipt",
    ),
    "shipping": (
        "shipping",
        "shipped",
        "delivery",
        "delivered",
        "tracking",
        "track",
        "delayed",
        "courier",
        "package",
        "arrive",
        "where is my order",
        "out for delivery",
        "processing",
        "dispatch",
        "missing order",
    ),
    "bug": (
        "crash",
        "crashes",
        "error 500",
        "http 500",
        "bug",
        "freeze",
        "freezes",
        "unresponsive",
        "broken",
        "exception",
        "not working",
        "login button",
        "glitch",
        "fail",
    ),
}

# In-memory escalation log for Week 2 stretch goal & Week 4 guardrails.
ESCALATION_LOG: list[dict[str, str]] = []


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up an order's current shipping status by its order ID.

    Args:
        order_id: The unique order identifier (e.g., 'A123', 'B456').

    Returns:
        A JSON-serializable dictionary containing either:
        - {'found': True, 'order': {...}} when the order exists.
        - {'found': False, 'error': 'Order not found', ...} when missing.
        - {'found': False, 'error': 'Invalid order ID', ...} when empty/invalid.
    """
    if not isinstance(order_id, str):
        return {
            "found": False,
            "error": "Invalid order ID",
            "message": "Order ID must be a non-empty string.",
        }

    normalized_id = order_id.strip().upper()
    if not normalized_id:
        return {
            "found": False,
            "error": "Invalid order ID",
            "message": "Order ID cannot be empty.",
        }

    order = ORDER_DATABASE.get(normalized_id)
    if order is None:
        return {
            "found": False,
            "error": "Order not found",
            "order_id": normalized_id,
            "message": f"Order '{normalized_id}' was not found in the system.",
        }

    return {
        "found": True,
        "order": dict(order),
    }


def classify_ticket_category(text: str) -> dict[str, Any]:
    """Classify a support ticket into billing, shipping, bug, or other.

    Uses transparent keyword matching (whole-phrase/word regex) so triage
    decisions are deterministic and easy to inspect.
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "category": "other",
            "confidence": "low",
            "matched_keywords": [],
            "scores": {"billing": 0, "shipping": 0, "bug": 0},
        }

    lowered = text.lower()
    scores: dict[str, int] = {}
    matched: dict[str, list[str]] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        hits: list[str] = []
        for kw in keywords:
            pattern = r"\b" + re.escape(kw) + r"\b"
            if re.search(pattern, lowered):
                hits.append(kw)
        matched[category] = hits
        scores[category] = len(hits)

    # Priority tie-break: bug > billing > shipping when scores tie (>0).
    # (Example: "checkout crashes during payment" is a bug first.)
    best_cat = "other"
    best_score = 0
    for cat in ("bug", "billing", "shipping"):
        if scores[cat] > best_score:
            best_cat = cat
            best_score = scores[cat]

    if best_score == 0:
        confidence = "low"
    elif best_score == 1:
        # Single keyword hit is medium confidence unless another category also matched.
        other_hits = sum(1 for c, s in scores.items() if c != best_cat and s > 0)
        confidence = "low" if other_hits > 0 else "medium"
    else:
        confidence = "high"

    return {
        "category": best_cat,
        "confidence": confidence,
        "matched_keywords": matched.get(best_cat, []),
        "scores": scores,
    }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether an order is eligible for a refund or cancellation."""
    if not isinstance(order_id, str) or not order_id.strip():
        return {
            "found": False,
            "eligible": False,
            "error": "Invalid order ID",
            "message": "Order ID must be a non-empty string.",
        }

    normalized_id = order_id.strip().upper()
    order = ORDER_DATABASE.get(normalized_id)
    meta = REFUND_METADATA.get(normalized_id)

    if order is None or meta is None:
        return {
            "found": False,
            "eligible": False,
            "order_id": normalized_id,
            "error": "Order not found",
            "message": f"Cannot evaluate refund: order '{normalized_id}' was not found.",
        }

    return {
        "found": True,
        "order_id": normalized_id,
        "status": order["status"],
        "product": order["product"],
        "eligible": meta["eligible"],
        "refund_type": meta["refund_type"],
        "reason": meta["reason"],
        "days_since_delivery": meta["days_since_delivery"],
        "days_delayed": meta["days_delayed"],
    }


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Escalate a ticket to a human support specialist (Week 2 stretch goal)."""
    clean_reason = str(reason or "").strip() or "Low confidence or policy ambiguity."
    entry = {
        "escalation_id": f"ESC-{len(ESCALATION_LOG) + 1:03d}",
        "reason": clean_reason,
    }
    ESCALATION_LOG.append(entry)
    return {
        "escalated": True,
        "escalation_id": entry["escalation_id"],
        "reason": clean_reason,
        "total_escalations": len(ESCALATION_LOG),
        "queue": "tier2-human-support",
    }
