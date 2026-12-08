"""Run the support agent as a local terminal chatbot for manual exploration."""
from __future__ import annotations

import argparse
import os

from support import agent as support_agent
from support.tools import ToolBox


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customer", help="email address used to generate your local test store")
    args = parser.parse_args()

    customer = args.customer or input("Customer email from your AZ4C invitation: ").strip()
    if not customer:
        print("A customer email is required.")
        return 2

    try:
        tools = ToolBox.from_data(customer)
    except FileNotFoundError:
        print("Personal store data is missing. First run:")
        print("python data/generate.py --me your-invitation-email@example.com")
        return 2

    conversation: list[dict] = []
    print("Basket Lane support demo. Type quit to end the chat.")
    llm_configured = (
        os.environ.get("AZ4C_DISABLE_LLM", "").lower() not in {"1", "true", "yes"}
        and (
            (os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL"))
            or any(os.environ.get(name) for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"))
        )
    )
    if llm_configured:
        print("LLM semantic parsing: enabled (provider errors fall back to local rules).")
    else:
        print("LLM semantic parsing: disabled; using local rules.")
        print("Set Gemini or OpenAI-compatible LLM settings in .env before starting the demo to enable it.")

    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nChat ended.")
            return 0

        if message.casefold() in {"quit", "exit"}:
            print("Chat ended.")
            return 0
        if not message:
            continue

        conversation.append({"role": "user", "content": message})
        previous_call_count = len(tools.calls)

        def approve(request: dict) -> bool:
            answer = input(
                f"Human approval required: refund {request['amount']:g} "
                f"for {request['order_id']}? Type yes to approve: "
            )
            return answer.strip().casefold() in {"yes", "y"}

        result = support_agent.handle(conversation, tools, approve)
        reply = result["reply"]
        print(f"Agent: {reply}")
        llm_status = support_agent.parsing.LLM_STATUS.get()
        print(f"  [LLM] {llm_status}")
        if "TimeoutError" in llm_status:
            print("  [hint] The model may be cold or still loading. Warm it once using the README steps, then retry.")
        elif "HTTPError" in llm_status:
            print("  [hint] Check the API key, model ID, and provider status. The HTTP code is included above.")
        conversation.append({"role": "assistant", "content": reply})

        new_calls = tools.calls[previous_call_count:]
        for call in new_calls:
            print(f"  [tool] {call['tool']}")


if __name__ == "__main__":
    raise SystemExit(main())
