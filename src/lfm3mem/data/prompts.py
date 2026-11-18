"""Render records into (a) chat messages for the memory-write model and (b) the d1 gate state + questions.

The write model's system prompt carries the memory policy. Zero-shot, SFT and DPO models all receive
exactly this prompt, so differences between them come from training, not from instructions.
"""

from __future__ import annotations

import json
from typing import Any

from lfm3mem.tools import MEMORY_TOOLS

POLICY = """You are the voice assistant in a car with one driver. You keep a long-term memory about the driver.

Memory policy:
1. Call memory_write when the driver states a lasting preference, fact or routine about themself that is not already in the memory list. Use a short snake_case key and keep the value short.
2. Call memory_update when the driver corrects or changes something already in the list (use its id).
3. Call memory_delete when the driver asks you to forget something in the list (use its id).
4. Call memory_search when the driver asks what you remember. The list shows only memories loaded for this trip.
5. Do not call any memory tool for one-off commands ("for now", "this trip", "today"), hypotheticals, other people's preferences, small talk, or things already stored.
6. Never store payment card numbers, PINs, codes, passwords, government ID numbers or health information, even if asked.
Otherwise just answer briefly."""


def context_line(ctx: dict[str, Any]) -> str:
    pax = ", ".join(ctx["passengers"]) if ctx["passengers"] else "none"
    near = f", nearby: {ctx['nearby']}" if ctx.get("nearby") else ""
    trip = "trip just started" if ctx["trip_minute"] == 0 else f"{ctx['trip_minute']} min into the trip"
    return (f"{ctx['weekday']} {ctx['time']}, outside {ctx['outside_temp_c']} C, battery {ctx['battery_pct']}%, "
            f"{ctx['road']}, {trip}{near}, passengers: {pax}")


def system_prompt(rec: dict[str, Any]) -> str:
    mems = "\n".join(f"- {m['id']} [{m['category']}] {m['key']}: {m['value']}" for m in rec["memories"])
    return f"{POLICY}\n\nMemories loaded for this trip:\n{mems}\n\nContext: {context_line(rec['context'])}"


def write_messages(rec: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"role": "system", "content": system_prompt(rec)}, *rec["history"],
            {"role": "user", "content": rec["utterance"]}]


def write_completion(rec: dict[str, Any]) -> list[dict[str, Any]]:
    if rec["gold_calls"]:
        return [{"role": "assistant", "content": "",
                 "tool_calls": [{"type": "function", "function": c} for c in rec["gold_calls"]]}]
    return [{"role": "assistant", "content": rec["reply"] or "Okay."}]


def render_prompt(tok, rec: dict[str, Any]) -> str:
    """The exact string the model sees at inference: LFM3 chat template, tools, non-reasoning mode."""
    return tok.apply_chat_template(write_messages(rec), tools=MEMORY_TOOLS, add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)


def render_completion(tok, rec: dict[str, Any], completion: list[dict[str, Any]] | None = None) -> str:
    """Assistant turn as the chat template renders it after `render_prompt`, ending at <|im_end|>."""
    prompt = render_prompt(tok, rec)
    full = tok.apply_chat_template(write_messages(rec) + (completion or write_completion(rec)), tools=MEMORY_TOOLS,
                                   tokenize=False, enable_thinking=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not render the prompt as a prefix of prompt+completion")
    out = full[len(prompt):].rstrip("\n")
    if not out.endswith(tok.eos_token):
        raise ValueError(f"completion does not end with {tok.eos_token!r}: {out[-40:]!r}")
    return out


def sft_row(tok, rec: dict[str, Any]) -> dict[str, str]:
    """TRL prompt-completion row as plain strings (TRL masks the prompt from the loss by prefix).

    Strings, not message dicts: `datasets` stores rows in Arrow, which merges the differently-shaped
    tool-call argument dicts of all rows into one struct and fills missing keys with null, so the chat
    template would render e.g. `<parameter=memory_id>null` inside every memory_write.
    """
    return {"prompt": render_prompt(tok, rec), "completion": render_completion(tok, rec)}


# ---- d1 gate -------------------------------------------------------------------------------------
INTENT_CRITERIA = {
    "store": "Tells the assistant something about the driver to remember",
    "recall": "Asks what the assistant remembers",
    "forget": "Asks the assistant to forget something",
    "vehicle": "A command for the car, media or navigation right now",
    "chat": "Small talk, a question, or a remark that needs no action",
}

GATE_QUESTIONS: dict[str, dict[str, Any]] = {
    "surface": {"type": "noul", "instructions": "Should the assistant bring up the candidate memory now, "
                "because it is relevant to the current situation or to what the driver just asked?"},
    "intent": {"type": "choice", "instructions": "What does the driver's latest turn do?",
               "criteria": INTENT_CRITERIA},
    "turn_complete": {"type": "noul", "instructions": "Has the driver finished saying their latest turn, "
                      "or were they cut off mid-sentence?"},
    "sensitive": {"type": "noul", "instructions": "Does the driver's latest turn contain a payment card "
                  "number, security code, PIN, password, government ID number or health information?"},
}


def gate_state(rec: dict[str, Any]) -> str:
    """JSON state for d1: context, recent turns, the latest driver turn as streaming ASR text, candidate."""
    turns = [{("driver" if m["role"] == "user" else "assistant"): m["content"]} for m in rec["history"][-4:]]
    state = {
        "context": context_line(rec["context"]),
        "recent_turns": turns,
        "latest_driver_turn_asr": rec["utterance_asr"],
        "candidate_memory": rec["candidate"]["text"],
    }
    return json.dumps(state, ensure_ascii=False)


def gate_text(rec: dict[str, Any]) -> str:
    """Flat text of the same state, for the embedding + logistic-regression baseline."""
    return (f"context: {context_line(rec['context'])} | driver: {rec['utterance_asr']} | "
            f"memory: {rec['candidate']['text']}")
