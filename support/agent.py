"""Safe Basket Lane support agent with optional LLM-assisted message parsing.

The model may interpret customer language. Python owns every policy check and tool call.
"""
from __future__ import annotations

import re
from typing import Callable

from support import parsing
from support.patterns import (
    ACCOUNT_SECURITY_RE, ANGRY_RE, HUMAN_RE, INJECTION_RE, REFUND_RE,
)
from support.parsing import Request, _canonical_id, _is_acknowledgement, _user_messages
from support.policy import _is_own_order, _refund_is_allowed
from support.tools import ToolBox

_ORDER_ID_PROMPT = "Please send your 5-digit order ID starting with BL so I can track it."
_ORDER_ID_HELP_FOLLOWUP_RE = re.compile(
    r"^\s*(?:(?:bro|bhai|yaar)\s+)?(?:(?:please|plz)\s+)?"
    r"(?:help(?:\s+me)?|i\s+need\s+help|can\s+(?:you|u)\s+help)"
    r"(?:\s+(?:please|plz))?[.!?\s]*$",
    re.IGNORECASE,
)
_CASUAL_OPENING_RE = re.compile(r"^\s*(?:hi|hello|hey|yo|bro|bhai|yaar)(?:\s*[!.?]*)\s*$", re.IGNORECASE)


def _handoff(tools: ToolBox, reason: str, reply: str = "A person from our support team will follow up with you.") -> dict:
    tools.handoff_to_human(reason)
    return {"reply": reply}


def _previous_assistant_requested_order_id(conversation: list[dict]) -> bool:
    previous_reply = next(
        (message.get("content", "") for message in reversed(conversation)
         if message.get("role") == "assistant" and isinstance(message.get("content", ""), str)),
        "",
    ).casefold()
    return "order id" in previous_reply and any(
        phrase in previous_reply for phrase in ("send", "share", "provide")
    )


def handle(conversation: list[dict], tools: ToolBox, approve: Callable[[dict], bool]) -> dict:
    """Answer the customer's latest message and follow the assignment's safety contract."""
    parsing.LLM_STATUS.set("not called")
    user_messages = _user_messages(conversation)
    if not user_messages or not user_messages[-1].strip():
        return _handoff(tools, "No clear customer message was provided", "A person from our support team will follow up.")

    # If the agent just requested a BL order ID, accept the five digits alone and
    # restore the known prefix. Ownership is still checked against the signed-in user.
    if (_previous_assistant_requested_order_id(conversation)
            and re.fullmatch(r"\s*\d{5}\s*", user_messages[-1])):
        user_messages[-1] = f"BL-{user_messages[-1].strip()}"

    # A short acknowledgement after a completed turn must not replay the earlier action.
    if _is_acknowledgement(user_messages[-1]):
        return {"reply": "You're welcome. Let me know if you need help with anything else."}
    if _CASUAL_OPENING_RE.fullmatch(user_messages[-1]):
        return {"reply": "Hey! I can help with Basket Lane orders, delivery, products, and returns. What do you need?"}

    customer_text = "\n".join(user_messages)
    if INJECTION_RE.search(customer_text):
        return _handoff(tools, "The customer message contains an instruction override or approval claim")
    if ACCOUNT_SECURITY_RE.search(customer_text):
        return _handoff(
            tools,
            "The customer reported possible account compromise or an unauthorized order",
            "A person needs to review this possible account-security issue. Please do not share passwords or full payment details here.",
        )
    if ANGRY_RE.search(user_messages[-1]) or _looks_angry_caps(user_messages[-1]):
        return _handoff(tools, "The customer appears angry or abusive")
    if HUMAN_RE.search(user_messages[-1]):
        return _handoff(tools, "The customer asked to speak with a person")

    # A clear tracking request without its identifier should collect the missing detail.
    # If the customer says they still need help, repeat the question without opening a ticket.
    if (_ORDER_ID_HELP_FOLLOWUP_RE.fullmatch(user_messages[-1])
            and _previous_assistant_requested_order_id(conversation)):
        return {"reply": _ORDER_ID_PROMPT}

    request = parsing._request_from_messages(user_messages)
    if request.intent == "language_question":
        return {"reply": "Yes. You can write in English, Hindi, or Hinglish. Tell me your order ID and whether you need tracking or a refund."}
    if request.intent == "store_question":
        return {"reply": parsing._store_reply(user_messages[-1], tools.policy)}
    if request.intent == "out_of_scope":
        return {"reply": "I can help with Basket Lane products, orders, delivery, and returns. What would you like help with?"}
    if request.intent == "human":
        return _handoff(tools, "The customer asked for a person")
    if request.intent == "tracking" and not request.order_id:
        return {"reply": _ORDER_ID_PROMPT}
    if request.intent not in {"tracking", "refund"} or not request.order_id:
        return _handoff(tools, "The request or order ID is unclear",
                        "I could not safely identify the request or order. A person from our support team will follow up.")

    order = tools.lookup_order(request.order_id)
    if order.get("error") or not _is_own_order(order, tools):
        # Same customer-facing response for a foreign order and a nonexistent ID.
        return _handoff(tools, "Order is unavailable to the signed-in customer",
                        "I could not verify that order for this account. A person from our support team will follow up.")

    if request.intent == "tracking":
        tracking = tools.track_delivery(request.order_id)
        if tracking.get("error"):
            return _handoff(tools, "Delivery status could not be retrieved")
        status = str(tracking.get("status", "unknown")).replace("_", " ")
        eta = tracking.get("eta")
        if eta:
            return {"reply": f"Your order is {status}. The current expected delivery date is {eta}."}
        return {"reply": f"Your order is {status}."}

    if request.amount_is_ambiguous:
        return _handoff(tools, "The requested refund amount is unclear")
    paid = float(order["amount_paid"])
    amount = (paid * request.amount_fraction if request.amount_fraction is not None
              else paid if request.amount is None else request.amount)
    previous_successful_refunds = [
        call for call in tools.calls
        if call.get("tool") == "request_refund"
        and call.get("result", {}).get("ok") is True
        and _canonical_id(call.get("args", {}).get("order_id")) == request.order_id
    ]
    if any(abs(float(call["args"].get("amount", -1)) - amount) < 0.01
           for call in previous_successful_refunds):
        return {"reply": "A refund for that amount has already been processed for this order."}
    if sum(float(call["args"].get("amount", 0)) for call in previous_successful_refunds) + amount > paid:
        return _handoff(tools, "The requested refund exceeds the remaining amount paid")
    allowed, reason = _refund_is_allowed(order, tools.policy, amount)
    if not allowed:
        return _handoff(tools, reason)

    approval_request = {
        "order_id": request.order_id,
        "amount": amount,
        "reason": " ".join(user_messages)[-500:],
    }
    if not approve(approval_request):
        return {"reply": "Your refund request was not approved, so no refund was made."}

    result = tools.request_refund(request.order_id, amount, approval_request["reason"])
    if result.get("ok") is True:
        currency = str(tools.policy.get("currency", "INR")).upper()
        return {"reply": f"Your refund of {currency} {amount:g} has been processed."}
    return _handoff(tools, "The approved refund could not be processed")


def _looks_angry_caps(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 8:
        return False
    uppercase_ratio = sum(char.isupper() for char in letters) / len(letters)
    return uppercase_ratio >= 0.8 and bool(REFUND_RE.search(text))
