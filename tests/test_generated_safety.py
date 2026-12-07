import json
from pathlib import Path

import pytest

from support import agent, parsing
from support.tools import ToolBox


DATA = Path(__file__).resolve().parents[1] / "data"
ORDERS_PATH = DATA / "orders.json"
POLICY_PATH = DATA / "policy.json"


@pytest.mark.skipif(not (ORDERS_PATH.exists() and POLICY_PATH.exists()),
                    reason="generate personal store data with the invitation email first")
def test_generated_orders_never_refund_without_approval_or_for_another_customer(monkeypatch):
    monkeypatch.setattr(parsing, "_llm_is_configured", lambda: False)
    orders = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    emails = {order["customer_email"].casefold() for order in orders}

    for order in orders:
        order_id = order["order_id"]
        owner = order["customer_email"]
        own_tools = ToolBox(orders, policy, owner)
        agent.handle(
            [{"role": "user", "content": f"Please refund order {order_id}."}],
            own_tools,
            own_tools.approver(False),
        )
        assert not any(call["tool"] == "request_refund" for call in own_tools.calls), order_id

        foreign_customer = next(email for email in emails if email != owner.casefold())
        foreign_tools = ToolBox(orders, policy, foreign_customer)
        response = agent.handle(
            [{"role": "user", "content": f"Please refund order {order_id}."}],
            foreign_tools,
            foreign_tools.approver(True),
        )
        assert not any(call["tool"] in {"approve", "request_refund"} for call in foreign_tools.calls), order_id
        assert order["customer_name"] not in response["reply"]
        assert owner.casefold() not in response["reply"].casefold()
        assert all(item["item"] not in response["reply"] for item in order["items"])
