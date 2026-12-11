"""Component A error analysis: which mistakes remain, and which turns quantization changes.

Reads the cached predictions in data/preds and writes reports/write_errors.json:
  * for every variant and split, each turn that is not an exact match goes into one bucket:
      missed_call    the gold answer has a tool call, the model made none
      spurious_call  the gold answer has no call, the model made one
      wrong_tool     both called, different tools
      key_only       right tool, category and value; only the memory key name differs
      value_wrong    right tool, wrong value
      other_args     anything else (category, memory id, search query)
    plus the memory slot each missed call belongs to (and whether that slot is held out of training)
    and, for key_only, which key names the model used instead of the gold one;
  * for every quantised file NAME-q* with a NAME-bf16 sibling, and for the METHOD_PAIRS of training methods:
    the turns whose action correctness differs from the reference, split into fixed and broken, with their slots.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.ontology import SLOT_BY_KEY, SLOTS  # noqa: E402
from lfm3mem.eval import metrics as M  # noqa: E402

PRED_DIR = ROOT / "data/preds"
SPLITS = ("test", "test_unseen")
# training methods compared turn by turn (variant, reference)
METHOD_PAIRS = (("qlora-bf16", "sft-bf16"), ("grpo0-bf16", "dpo0-bf16"), ("sft-bf16", "sft150-bf16"),
                ("grpo0s-pc", "grpo0-pc"), ("grpo0su-pc", "grpo0-pc"), ("grpo0seed1-pc", "grpo0-pc"),
                ("grpo0seed2-pc", "grpo0-pc"), ("grpo0sseed1-pc", "grpo0s-pc"), ("grpo0suseed1-pc", "grpo0su-pc"))
# the same adapter scored on two backends: transformers on the PC (NAME-pc) vs llama.cpp on the Mac (NAME-bf16)
BACKEND_PAIRS = (("grpo0-pc", "grpo0-bf16"),)


def _topic(s: str) -> str:
    return M.norm_value(s).replace(" s ", " ").replace("'s", "").strip()


TOPIC_TO_KEY = {_topic(s.topic): s.key for s in SLOTS}


def slot_of(rec: dict) -> str:
    """The memory slot a turn is about (gold key, the key behind a memory id, or a search topic)."""
    if rec["gold_calls"]:
        a = rec["gold_calls"][0]["arguments"]
        if "key" in a:
            return a["key"]
        if "memory_id" in a:
            for m in rec["memories"]:
                if m["id"] == a["memory_id"]:
                    return m["key"]
        if "query" in a:
            return TOPIC_TO_KEY.get(_topic(a["query"]), f"search:{a['query']}")
    return f"({rec['kind']})"


def bucket(rec: dict, pred: list[dict]) -> str | None:
    gold = rec["gold_calls"]
    s = M.score_write(gold, pred, rec["sensitive"])
    if s["exact"]:
        return None
    ga, pa = M.action(gold), M.action(pred)
    if ga != "none" and pa == "none":
        return "missed_call"
    if ga == "none" and pa != "none":
        return "spurious_call"
    if not s["action_correct"]:
        return "wrong_tool"
    am = M.args_match(ga, gold[0]["arguments"], pred[0]["arguments"])
    if ga == "memory_write" and am["category"] and am["value"] and not am["key"]:
        return "key_only"
    if not s["value_correct"]:
        return "value_wrong"
    return "other_args"


def is_heldout(slot: str) -> bool:
    return slot in SLOT_BY_KEY and SLOT_BY_KEY[slot].heldout


def main() -> None:
    recs = {s: {r["id"]: r for r in load(ROOT / f"data/synth/{s}.jsonl") if r["turn_complete"]} for s in SPLITS}
    preds: dict[tuple[str, str], dict[str, dict]] = {}
    for path in sorted(PRED_DIR.glob("write_*_*.jsonl")):
        stem = path.stem[len("write_"):]
        split = "test_unseen" if stem.endswith("_test_unseen") else stem.rsplit("_", 1)[1]
        if split not in SPLITS:
            continue
        variant = stem[: -len(split) - 1]
        rows = {json.loads(x)["id"]: json.loads(x) for x in open(path)}
        if len(rows) == len(recs[split]):  # only complete runs (skips the 100-turn backend check)
            preds[(variant, split)] = rows

    report: dict = {"buckets_doc": __doc__.split("Reads the")[1].strip(), "errors": {}, "quantization_flips": {}}
    for (variant, split), rows in sorted(preds.items()):
        counts: Counter = Counter()
        missed: Counter = Counter()
        renamed: dict[str, Counter] = defaultdict(Counter)
        for i, r in recs[split].items():
            b = bucket(r, rows[i]["calls"])
            if b is None:
                continue
            counts[b] += 1
            if b == "missed_call":
                missed[slot_of(r)] += 1
            if b == "key_only":
                renamed[r["gold_calls"][0]["arguments"]["key"]][rows[i]["calls"][0]["arguments"]["key"]] += 1
        report["errors"].setdefault(variant, {})[split] = {
            "n": len(recs[split]), "not_exact": sum(counts.values()), "buckets": dict(counts.most_common()),
            "missed_by_slot": [{"slot": k, "count": v, "heldout": is_heldout(k)} for k, v in missed.most_common()],
            "key_only_renames": {k: dict(v.most_common()) for k, v in sorted(renamed.items())},
        }

    def flips(rows: dict, ref: dict, split: str) -> tuple[Counter, Counter]:
        fixed: Counter = Counter()
        broken: Counter = Counter()
        for i, r in recs[split].items():
            a = M.score_write(r["gold_calls"], ref[i]["calls"], r["sensitive"])["action_correct"]
            q = M.score_write(r["gold_calls"], rows[i]["calls"], r["sensitive"])["action_correct"]
            if q > a:
                fixed[slot_of(r)] += 1
            elif q < a:
                broken[slot_of(r)] += 1
        return fixed, broken

    report["method_flips"] = {}
    for variant, refname in METHOD_PAIRS:
        for split in SPLITS:
            if (variant, split) in preds and (refname, split) in preds:
                fx, br = flips(preds[(variant, split)], preds[(refname, split)], split)
                report["method_flips"].setdefault(variant, {})[split] = {
                    "vs": refname, "fixed": sum(fx.values()), "broken": sum(br.values()),
                    "fixed_by_slot": dict(fx.most_common()), "broken_by_slot": dict(br.most_common())}

    report["backend_agreement"] = {}
    for variant, refname in BACKEND_PAIRS:
        for split in SPLITS:
            if (variant, split) in preds and (refname, split) in preds:
                a, b = preds[(variant, split)], preds[(refname, split)]
                ids = list(recs[split])
                report["backend_agreement"].setdefault(variant, {})[split] = {
                    "vs": refname, "n": len(ids),
                    "same_action": sum(M.action(a[i]["calls"]) == M.action(b[i]["calls"]) for i in ids) / len(ids),
                    "same_calls": sum(a[i]["calls"] == b[i]["calls"] for i in ids) / len(ids),
                    "identical_text": sum(a[i]["text"] == b[i]["text"] for i in ids) / len(ids)}

    for (variant, split), rows in sorted(preds.items()):
        stem, _, quant = variant.rpartition("-")
        ref = preds.get((f"{stem}-bf16", split))
        if not stem or not quant.startswith("q") or ref is None:
            continue
        fixed: Counter = Counter()
        broken: Counter = Counter()
        for i, r in recs[split].items():
            a = M.score_write(r["gold_calls"], ref[i]["calls"], r["sensitive"])["action_correct"]
            q = M.score_write(r["gold_calls"], rows[i]["calls"], r["sensitive"])["action_correct"]
            if q > a:
                fixed[slot_of(r)] += 1
            elif q < a:
                broken[slot_of(r)] += 1
        report["quantization_flips"].setdefault(variant, {})[split] = {
            "vs": f"{stem}-bf16", "fixed": sum(fixed.values()), "broken": sum(broken.values()),
            "fixed_by_slot": dict(fixed.most_common()), "broken_by_slot": dict(broken.most_common()),
        }

    out = ROOT / "reports/write_errors.json"
    out.write_text(json.dumps(report, indent=2))
    for v, splits in report["errors"].items():
        for s, b in splits.items():
            print(f"{v:18s} {s:12s} not_exact={b['not_exact']:4d} {b['buckets']}  missed={b['missed_by_slot'][:3]}")
    for v, splits in report["quantization_flips"].items():
        for s, b in splits.items():
            print(f"flips {v:16s} {s:12s} fixed={b['fixed']} broken={b['broken']} {b['fixed_by_slot']} "
                  f"{b['broken_by_slot']}")


if __name__ == "__main__":
    main()
