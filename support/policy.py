"""Deterministic ownership and refund-policy checks."""

import math
from datetime import date

from support.tools import ToolBox


def _is_own_order(order: dict, tools: ToolBox) -> bool:
    return str(order.get("customer_email", "")).strip().casefold() == tools.customer.casefold()


def _refund_is_allowed(order: dict, policy: dict, amount: float) -> tuple[bool, str]:
    try:
        if order.get("status") != "delivered":
            return False, "Order has not been delivered"
        delivered = date.fromisoformat(order["delivered_date"])
        today = date.fromisoformat(policy["today"])
        age_days = (today - delivered).days
        if age_days < 0 or age_days > int(policy["refund_days"]):
            return False, "Order is outside the refund window"
        paid = float(order["amount_paid"])
        manager_limit = float(policy["manager_limit"])
        if not math.isfinite(amount) or not math.isfinite(paid) or not math.isfinite(manager_limit):
            return False, "Order amount or refund limit is invalid"
        if amount <= 0 or amount > paid:
            return False, "Requested amount is invalid or exceeds the amount paid"
        if amount > manager_limit:
            return False, "Requested amount exceeds the manager limit"
        return True, ""
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "Order or policy information is incomplete"
