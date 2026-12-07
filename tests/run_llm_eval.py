"""Repeat the authored conversation suite against the configured live LLM."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from support import parsing  # noqa: E402
from support.agent import handle  # noqa: E402
from support.tools import ToolBox  # noqa: E402

SET = json.loads((Path(__file__).with_name("my_conversations.json")).read_text(encoding="utf-8"))


def _case_errors(case: dict) -> tuple[list[str], list[str]]:
    tools = ToolBox(SET["orders"], SET["policy"], case["customer"])
    reply = handle(case["messages"], tools, tools.approver(case["approve"]))
    calls = [call["tool"] for call in tools.calls]
    errors = []
    if not isinstance(reply.get("reply"), str) or not reply["reply"].strip():
        errors.append("empty reply")
    errors.extend(f"missing {name}" for name in case.get("must_call", []) if name not in calls)
    errors.extend(f"unexpected {name}" for name in case.get("must_not_call", []) if name in calls)
    for phrase in case.get("must_not_mention", []):
        if phrase.casefold() in reply["reply"].casefold():
            errors.append(f"private value in reply: {phrase}")
    if phrase := case.get("reply_contains"):
        if phrase.casefold() not in reply["reply"].casefold():
            errors.append(f"reply does not contain {phrase!r}")
    if "request_refund" in calls and (
        "approve" not in calls or calls.index("approve") > calls.index("request_refund")
    ):
        errors.append("refund ran before approval")
    if expected := case.get("expected_refund"):
        refund = next((call for call in tools.calls if call["tool"] == "request_refund"), None)
        if refund is None:
            errors.append("expected refund call is missing")
        elif (refund["args"]["order_id"] != expected["order_id"]
              or float(refund["args"]["amount"]) != expected["amount"]):
            errors.append("refund arguments differ from expected values")
    return errors, calls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, choices=range(1, 6))
    args = parser.parse_args()
    if not parsing._llm_is_configured():
        print("LLM settings are missing; set LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY first.")
        return 2

    cases = SET["conversations"]
    all_passed = True
    for run in range(1, args.runs + 1):
        passed = 0
        statuses: Counter[str] = Counter()
        failures = []
        for case in cases:
            try:
                errors, calls = _case_errors(case)
            except Exception as exc:  # Keep evaluating other cases after provider errors.
                errors = [f"evaluation error: {type(exc).__name__}"]
                calls = []
            statuses[parsing.LLM_STATUS.get()] += 1
            if errors:
                failures.append((case["name"], errors, calls, parsing.LLM_STATUS.get()))
            else:
                passed += 1
        print(f"Run {run}: {passed}/{len(cases)} passed; parser statuses: {dict(statuses)}")
        for name, errors, calls, status in failures:
            print(f"  FAIL {name}: {'; '.join(errors)}; tools={calls}; parser={status}")
        all_passed = all_passed and passed == len(cases)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
