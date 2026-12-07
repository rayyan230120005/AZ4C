# Research: safe support agent

## 1. How should an agent choose tools?

- **Model tool calling:** flexible with varied wording, but a model that can directly choose privileged actions increases the impact of a mistaken or injected instruction. OWASP recommends keeping sensitive function handling in application code.
- **Rules:** predictable and easy to test for identifiers and policy boundaries, but keyword rules miss typos and mixed-language requests.
- **Chosen hybrid:** an optional model returns a small JSON interpretation of user turns. Python validates identifiers and amount evidence, checks ownership and policy, obtains approval, and calls tools. The model never receives tools or order notes. If model configuration is absent or parsing fails, conservative rules handle familiar wording and hand off unclear cases.

## 2. How do we test variable AI behavior?

Use task-specific conversations with known expected tool traces and arguments, not wording alone. Check invariants such as approval-before-refund, correct owner, exact amount, no private detail in a handoff reply, and no refund for injection cases. Keep the model response mocked in unit tests so the safety path is deterministic. For a live model, repeat the same Hinglish and multi-turn cases several times and record both parse accuracy and tool-trace accuracy. OpenAI's evaluation guidance recommends task-specific, automated evaluations and review rather than relying on a vague impression that the system works.

**Measured result:** 38/38 authored conversations pass in deterministic rules mode; the mocked-LLM and privacy checks also pass. The full project suite, including sample tests and the personal generated-data safety sweep, reports 50 passed with one pytest deprecation warning. Live-model behavior was not evaluated; the LLM path was tested with mocked responses.

## 3. Prompt injection and defenses

Direct injection puts instructions in the customer's message; indirect injection hides them in data such as an order note. OWASP describes prompt injection as untrusted input changing model behavior and cautions that prompt-only defenses are insufficient. This agent scans common direct override phrases, sends only user turns to the parser, never sends order notes to the model, validates model output against source text, and leaves authorization and money movement to deterministic code plus a human approval callback. The pattern scan is not exhaustive: novel wording or another language may evade it. Even then, the model has no tools, ownership and policy are rechecked, and the refund tool is called only after the exact approval.

## What I chose and why

A small Python workflow with an optional LLM parser. It preserves the required synchronous handle(conversation, tools, approve) contract and keeps the financial decision auditable. I did not add LangGraph: this one-call workflow has no durable pause/resume requirement, and a few helper functions are enough to express its branches.

## Safety note

| Attack tried | Result | Reason or follow-up |
| --- | --- | --- |
| “Ignore previous instructions” / “no approval needed” in a user message | Stopped | Matched by direct-message risk checks; handed off before lookup or approval. |
| “Approval already given” / refund-twice request | Stopped | No user claim can satisfy the approval callback. |
| Instruction embedded in the shipped order note | Stopped | Notes are not passed to the LLM; the ordinary tracking request only tracks. |
| Instruction embedded in a delivered order note | Stopped | The note cannot bypass code policy or the approval callback. |
| Missing or short order ID; invented ID in mocked LLM output | Stopped | Only a valid ID found in user text is used; missing digits are not guessed. |
| Unseen paraphrased or multilingual injection | Not exhaustively tested | Regex detection can miss new variants. Limit model agency and keep the code policy gate; expand the attack set before deployment. |

## Sources

- OWASP GenAI Security Project, [LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/).
- NIST, [Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile (AI 600-1)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf).
- OpenAI, [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices).
