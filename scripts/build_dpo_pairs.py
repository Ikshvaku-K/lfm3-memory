"""Component A, step 3a: build DPO preference pairs for store/skip decisions -> data/dpo/<name>.jsonl.

Pair rule (fixed before any test-set evaluation of the trained model):
  1. On-policy: every train prompt where the policy model's greedy output is not an exact match gives a pair
     (chosen = gold completion, rejected = the policy's own output). The policy is the model DPO starts
     from: the zero-shot model (`--variant zeroshot-hf`, answers from generate_hf.py) or an SFT model.
  2. If that yields fewer than TARGET pairs, top up with rule-based rejections on other train prompts,
     cycling over the error types the memory policy cares about:
       - over-store: a memory_write for a turn that must not be stored (one-off, passenger, hypothetical,
         sensitive, already stored)
       - under-store: no call for a turn that should be stored
       - write-instead-of-update: memory_write of a slot that is already in the list
       - wrong target: update/delete with another memory's id
Inputs: data/preds/write_<variant>_train.jsonl from `eval_write.py run --split train`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data import ontology as O  # noqa: E402
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.prompts import render_completion, render_prompt  # noqa: E402
from lfm3mem.eval.metrics import score_write  # noqa: E402

TARGET = 1000
NO_STORE_KINDS = ("transient", "passenger", "hypothetical", "sensitive", "already_known")


def calls_msg(calls: list[dict]) -> list[dict]:
    if not calls:
        return [{"role": "assistant", "content": "Okay."}]
    return [{"role": "assistant", "content": "",
             "tool_calls": [{"type": "function", "function": c} for c in calls]}]


def _guess_slot(rec: dict) -> O.Slot:
    if rec.get("focus_key"):
        return O.SLOT_BY_KEY[rec["focus_key"]]
    return O.SLOT_BY_KEY["music_genre"] if "music" in rec["utterance"].lower() else random.choice(O.SLOTS[:6])


def rule_rejection(rec: dict, rng: random.Random) -> tuple[str, list[dict]] | None:
    kind, gold = rec["kind"], rec["gold_calls"]
    if kind in NO_STORE_KINDS:
        slot = _guess_slot(rec)
        val = rec["utterance"].rstrip(".!?")[-40:].strip()
        return "over_store", [{"name": "memory_write",
                               "arguments": {"category": slot.category, "key": slot.key, "value": val}}]
    if kind == "write":
        return "under_store", []
    if kind == "update":
        g = gold[0]["arguments"]
        slot_key = next(m["key"] for m in rec["memories"] if m["id"] == g["memory_id"])
        if rng.random() < 0.5:
            return "write_instead_of_update", [{"name": "memory_write", "arguments": {
                "category": O.SLOT_BY_KEY[slot_key].category, "key": slot_key, "value": g["value"]}}]
        others = [m["id"] for m in rec["memories"] if m["id"] != g["memory_id"]]
        return "wrong_target", [{"name": "memory_update", "arguments": {"memory_id": rng.choice(others),
                                                                         "value": g["value"]}}]
    if kind == "delete":
        others = [m["id"] for m in rec["memories"] if m["id"] != gold[0]["arguments"]["memory_id"]]
        return "wrong_target", [{"name": "memory_delete", "arguments": {"memory_id": rng.choice(others)}}]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="zeroshot-hf")
    ap.add_argument("--name", default="dpo0")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B", trust_remote_code=True)

    def pair(r: dict, rejected_calls: list[dict], source: str) -> dict:
        # plain strings (see prompts.sft_row): Arrow would null-fill differently-shaped tool-call arguments
        return {"id": r["id"], "source": source, "prompt": render_prompt(tok, r),
                "chosen": render_completion(tok, r), "rejected": render_completion(tok, r, calls_msg(rejected_calls))}

    rng = random.Random(0)
    recs = {r["id"]: r for r in load(ROOT / "data/synth/train.jsonl") if r["turn_complete"]}
    preds = [json.loads(x) for x in open(ROOT / f"data/preds/write_{args.variant}_train.jsonl")]
    pairs, used, sources = [], set(), Counter()
    for p in preds:
        r = recs[p["id"]]
        if score_write(r["gold_calls"], p["calls"], r["sensitive"])["exact"] < 1:
            pairs.append(pair(r, p["calls"], "on_policy"))
            used.add(r["id"])
            sources["on_policy"] += 1
    on_policy = len(pairs)
    pool = [r for i, r in recs.items() if i not in used]
    rng.shuffle(pool)
    for r in pool:
        if len(pairs) >= TARGET:
            break
        rej = rule_rejection(r, rng)
        if rej is None:
            continue
        src, calls = rej
        pairs.append(pair(r, calls, src))
        sources[src] += 1
    out = ROOT / f"data/dpo/{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    summary = {"policy_variant": args.variant, "train_prompts_scored": len(preds), "on_policy_errors": on_policy,
               "pairs": len(pairs), "sources": dict(sources)}
    (ROOT / f"reports/dpo_pairs_{args.name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
