"""
llm.py — thin wrapper around the OpenAI SDK.

Centralises model names, JSON-mode chat, embeddings, and the function-calling
loop so the rest of the codebase doesn't repeat the same boilerplate. The
OPENAI_API_KEY env var must be set before any of these helpers are called.
"""

import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional

# Default models. Cheap, fast, and capable enough for this assignment.
# Override via env vars if you want to experiment.
CHAT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def get_client():
    """Lazy import + construct so the module loads even without openai installed
    (helpful for unit-testing pieces that don't need the network)."""
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("ERROR: the `openai` package is not installed. "
                 "Run: pip install -r requirements.txt")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("ERROR: OPENAI_API_KEY environment variable is not set.")
    return OpenAI()


def chat_json(
    system: str,
    user: str,
    *,
    temperature: float = 0.4,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Chat completion that returns parsed JSON.

    Uses OpenAI's JSON mode so the model is constrained to emit valid JSON.
    Retries on JSON parse failures because the model very occasionally returns
    syntactically broken JSON despite the mode.
    """
    client = get_client()
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        text = resp.choices[0].message.content or ""
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            last_err = e
            if attempt == max_retries:
                raise RuntimeError(
                    f"LLM returned invalid JSON after {max_retries + 1} attempts: "
                    f"{text[:200]}..."
                ) from e
    # unreachable
    raise RuntimeError(f"chat_json exhausted retries: {last_err}")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of strings. Batched in a single API call when possible."""
    client = get_client()
    # OpenAI accepts a list directly.
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def chat_with_tools(
    system: str,
    user: str,
    tools: List[Dict[str, Any]],
    tool_handlers: Dict[str, Callable[..., Any]],
    *,
    temperature: float = 0.3,
    max_iters: int = 6,
    on_tool_call=None,
) -> str:
    """Function-calling loop.

    Lets the model call tools (defined by `tools`) until it produces a normal
    text reply. `tool_handlers` maps each tool name to a Python callable that
    receives the tool arguments dict and returns a JSON-serializable result.

    `on_tool_call`, if provided, is invoked as `on_tool_call(name, args, result)`
    each time a tool executes — used by the REPL to show the user what the LLM
    is asking for.
    """
    client = get_client()
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    for _ in range(max_iters):
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=temperature,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            return msg.content or ""

        # Append assistant message that requested tool calls.
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })

        # Execute each tool call and append the result.
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            handler = tool_handlers.get(name)
            if handler is None:
                result = {"error": f"unknown tool: {name}"}
            else:
                try:
                    result = handler(**args)
                except Exception as e:
                    result = {"error": f"tool {name} raised: {e}"}
            if on_tool_call:
                on_tool_call(name, args, result)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, default=str),
            })

    return "(model exceeded tool-call iteration limit without producing a final answer)"
