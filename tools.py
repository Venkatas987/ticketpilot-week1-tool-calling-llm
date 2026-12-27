"""Mock order database and Python tool functions for TicketPilot Week 1.

All records below are fake demonstration data — no real customer information.
"""

from __future__ import annotations

from typing import Any

# Hardcoded demonstration database with 6 orders covering distinct statuses.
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
