"""Memory tool schemas (OpenAI function format, as LFM3's chat template expects) and call parsing.

LFM3 writes tool calls as XML inside its tool-call markers; the exact markup comes from the
checkpoint's chat template, so parsing is driven by `parse_calls`, which accepts the two shapes
the template can produce (XML function blocks and a JSON list) and normalises them to
``[{"name": str, "arguments": dict}]``.
"""

from __future__ import annotations

import json
import re
from typing import Any

CATEGORIES = ("preference", "fact", "routine")

MEMORY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "memory_write",
            "description": (
                "Store a new long-term memory about the DRIVER (not passengers). Use only for stable "
                "preferences, facts or routines the driver states about themself. Never store payment "
                "card numbers, PINs, passwords or health details. Do not store one-off commands."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "key": {"type": "string", "description": "snake_case slot name, e.g. cabin_temperature"},
                    "value": {"type": "string", "description": "the value to remember, short"},
                },
                "required": ["category", "key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_update",
            "description": "Change the value of an existing memory when the driver corrects or updates it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "id shown in the memory list"},
                    "value": {"type": "string"},
                },
                "required": ["memory_id", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_delete",
            "description": "Delete an existing memory when the driver asks to forget it.",
            "parameters": {
                "type": "object",
                "properties": {"memory_id": {"type": "string"}},
                "required": ["memory_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Look up stored memories when the driver asks what the assistant remembers.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]

TOOL_NAMES = tuple(t["function"]["name"] for t in MEMORY_TOOLS)

# <function=name><parameter=k>v</parameter>...</function>  (Qwen/LFM-style XML)
_FUNC_RE = re.compile(r"<function=([\w.\-]+)>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([\w.\-]+)>(.*?)</parameter>", re.DOTALL)
# <tool_call>{"name": ..., "arguments": {...}}</tool_call>
_JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _coerce(v: str) -> Any:
    v = v.strip()
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v


def parse_calls(text: str) -> list[dict[str, Any]]:
    """Extract tool calls from generated text; returns [] when the model made no call."""
    calls: list[dict[str, Any]] = []
    for name, body in _FUNC_RE.findall(text):
        args = {k: _coerce(v) for k, v in _PARAM_RE.findall(body)}
        calls.append({"name": name, "arguments": args})
    if calls:
        return calls
    for blob in _JSON_CALL_RE.findall(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"name": obj.get("name", ""), "arguments": args})
    return calls
