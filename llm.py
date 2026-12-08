"""A tiny client for any OpenAI-compatible chat endpoint, with tool calling. Standard library only.

Set these (or put them in your shell profile):
    LLM_BASE_URL  e.g. http://localhost:11434/v1  (Ollama, free, on your laptop)
                  or https://<your-resource>.openai.azure.com/openai/v1  (Azure for Students)
    LLM_MODEL     e.g. qwen2.5:7b (Ollama), Azure deployment, or Gemini model
    LLM_API_KEY   anything for Ollama; provider key for cloud models
    GEMINI_API_KEY and GEMINI_MODEL can configure Gemini for local use; the base URL
    defaults to Google's OpenAI-compatible endpoint when only Gemini settings are used.
    LLM_EXTRA     optional JSON added to every request, for a model's own settings,
                  e.g. {"reasoning_effort": "none"} (some GPT models need it for tool calls)

We run your agent with our own model settings, so don't hard-code yours.

    from llm import chat
    msg = chat([{"role": "user", "content": "hi"}], tools=TOOL_SCHEMAS)
    msg["content"], msg.get("tool_calls")   # tool_calls[i]["function"]["name"] / ["arguments"] (a JSON string)
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from support.config import load_project_env

load_project_env()


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    """POST the chat and return the reply. Newer models (e.g. GPT-5-class on Azure) refuse `temperature` 0 and
    `max_tokens`: when the model says so, ask once more without them."""
    for attempt in range(2):
        req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace") if e.code == 400 else ""
            if attempt or not any(k in detail for k in ("temperature", "max_tokens")):
                raise
            body = {k: v for k, v in body.items() if k not in ("temperature", "max_tokens")}
    raise AssertionError("unreachable")


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0, timeout: int = 120) -> dict:
    """Send the chat and return the assistant's message: {"role": "assistant", "content": ..., "tool_calls": [...]}."""
    gemini_key = os.environ.get("GEMINI_API_KEY")
    gemini_model = os.environ.get("GEMINI_MODEL")
    if gemini_key and gemini_model:
        # Explicit Gemini settings win over stale Ollama variables in this shell.
        base = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
        key = gemini_key
        model = gemini_model
    else:
        base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
        key = os.environ.get("LLM_API_KEY", "ollama")
        model = os.environ.get("LLM_MODEL", "qwen2.5:7b")
    body = {"model": model, "messages": messages, "temperature": temperature}
    if tools:
        body["tools"] = tools
    body.update(json.loads(os.environ.get("LLM_EXTRA") or "{}"))
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}", "api-key": key}
    return _post(f"{base}/chat/completions", body, headers, timeout)["choices"][0]["message"]


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Say hello in five words."}]).get("content"))
