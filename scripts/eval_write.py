"""Component A: generate memory tool calls for a split and score them -> data/preds + reports/write.json.

Usage:
  eval_write.py run   --variant NAME --gguf models/gguf/X.gguf [--split test] [--limit N]
  eval_write.py run   --variant NAME --hf [--adapter models/sft-lora] [--split test] [--limit N]
  eval_write.py score                      # (re)compute reports/write.json from every cached prediction file

Greedy decoding (temperature 0, no repetition penalty), non-reasoning mode, same rendered prompt for every
backend. Metrics: action accuracy, exact match, store precision/recall, over-store and sensitive-store
rates, each with a 95% bootstrap CI over dialogues, plus paired differences against the zero-shot model.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.prompts import render_prompt  # noqa: E402
from lfm3mem.eval import bootstrap as bs  # noqa: E402
from lfm3mem.eval import metrics as M  # noqa: E402
from lfm3mem.tools import parse_calls  # noqa: E402

MODEL_ID = "LiquidAI/LFM3-1.7B"
PRED_DIR = ROOT / "data/preds"
BASELINE_VARIANT = "zeroshot-bf16"
# further paired comparisons between training methods (variant -> reference variants)
EXTRA_REFS = {"sft-bf16": ["sft150-bf16"], "qlora-bf16": ["sft-bf16"], "dpo0-bf16": ["sft-bf16"],
              "grpo0-bf16": ["sft-bf16", "dpo0-bf16"],
              # GRPO on the PC: each recipe's seed 0 against plain GRPO, and each extra seed against its own seed 0
              "grpo0s-pc": ["grpo0-pc"], "grpo0su-pc": ["grpo0-pc", "grpo0s-pc"], "grpo0seed1-pc": ["grpo0-pc"],
              "grpo0seed2-pc": ["grpo0-pc"], "grpo0sseed1-pc": ["grpo0s-pc"], "grpo0suseed1-pc": ["grpo0su-pc"]}
# NAME-pc: scored on the GPU PC with transformers (bf16, CUDA, batches of 16) instead of llama.cpp on the Mac;
# these are compared only with each other, never with the llama.cpp files (the backend alone changes answers)


def render(tok, rec) -> str:
    return render_prompt(tok, rec)


def records(split: str, limit: int | None) -> list[dict]:
    recs = [r for r in load(ROOT / f"data/synth/{split}.jsonl") if r["turn_complete"]]
    return recs[:limit] if limit else recs


def run(args) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    recs = records(args.split, args.limit)
    out_path = PRED_DIR / f"write_{args.variant}_{args.split}.jsonl"
    done = {json.loads(x)["id"] for x in open(out_path)} if out_path.exists() else set()
    todo = [r for r in recs if r["id"] not in done]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{args.variant}/{args.split}: {len(todo)} to generate ({len(done)} cached)")
    with open(out_path, "a") as f:
        if args.gguf:
            from lfm3mem.ondevice.llamacpp import server

            # The LFM3 GGUF does not auto-add BOS; the rendered prompt (BOS included) tokenizes identically on
            # llama-server and in HF (checked: 799/799 tokens equal), so it is sent unchanged.
            with server(ROOT / args.gguf, log=ROOT / f"reports/raw/llama_{args.variant}.log") as cl:
                for r in todo:
                    prompt = render(tok, r)
                    t = time.perf_counter()
                    res = cl.complete(prompt)
                    row = {"id": r["id"], "text": res["text"], "calls": parse_calls(res["text"]),
                           "seconds": time.perf_counter() - t, "timings": res["timings"]}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
        else:
            import torch
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True)
            model = model.to("mps")
            if args.adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(ROOT / args.adapter))
            model.eval()
            for r in todo:
                ids = tok(render(tok, r), return_tensors="pt", add_special_tokens=False).to("mps")
                t = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(**ids, max_new_tokens=160, do_sample=False)
                text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
                text = text.split("<|im_end|>")[0]
                row = {"id": r["id"], "text": text, "calls": parse_calls(text), "seconds": time.perf_counter() - t}
                f.write(json.dumps(row) + "\n")
                f.flush()


def score() -> dict:
    report: dict = {"protocol": "greedy, non-reasoning, identical prompts; CIs: 2,000 bootstrap resamples over "
                                "dialogues; paired differences vs " + BASELINE_VARIANT, "variants": {}, "paired": {}}
    files = sorted(PRED_DIR.glob("write_*_*.jsonl"))
    per: dict[tuple[str, str], dict] = {}
    for path in files:
        stem = path.stem[len("write_"):]
        split = "test_unseen" if stem.endswith("_test_unseen") else stem.rsplit("_", 1)[1]
        variant = stem[: -len(split) - 1]
        if split not in ("dev", "test", "test_unseen"):
            continue
        preds = {json.loads(x)["id"]: json.loads(x) for x in open(path)}
        recs = [r for r in records(split, None) if r["id"] in preds]
        if not recs:
            continue
        rows = [M.score_write(r["gold_calls"], preds[r["id"]]["calls"], r["sensitive"]) for r in recs]
        arr = {k: np.array([x[k] for x in rows]) for k in rows[0]}
        groups = [r["dialogue_id"] for r in recs]
        block = {"n": len(recs)}
        for name, (num, den) in M.WRITE_METRICS.items():
            block[name] = bs.ratio_ci(arr[num], arr[den] if den else np.ones(len(recs)), groups)
        secs = [preds[r["id"]]["seconds"] for r in recs]
        block["median_seconds_per_turn"] = round(statistics.median(secs), 3)
        kinds = np.array([r["kind"] for r in recs])
        block["by_kind_action_accuracy"] = {
            k: round(float(arr["action_correct"][kinds == k].mean()), 4) for k in sorted(set(kinds))}
        report["variants"].setdefault(variant, {})[split] = block
        per[(variant, split)] = {"ids": [r["id"] for r in recs], "arr": arr, "groups": groups}
    for (variant, split), d in per.items():
        # vs the zero-shot BF16 model, and a quantised file (NAME-q*) vs its own NAME-bf16
        stem, _, quant = variant.rpartition("-")
        refs = [*([] if variant.endswith("-pc") else [BASELINE_VARIANT]), *EXTRA_REFS.get(variant, [])]
        if stem and quant.startswith("q"):
            refs.append(f"{stem}-bf16")
        for ref in dict.fromkeys(refs):
            base = per.get((ref, split))
            if variant == ref or base is None or base["ids"] != d["ids"]:
                continue
            for name, (num, den) in M.WRITE_METRICS.items():
                ones = np.ones(len(d["ids"]))
                report["paired"][f"{split}/{variant}-minus-{ref}/{name}"] = bs.paired_ratio_diff(
                    base["arr"][num], d["arr"][num], base["arr"][den] if den else ones,
                    d["arr"][den] if den else ones, d["groups"])
    (ROOT / "reports/write.json").write_text(json.dumps(report, indent=2))
    for v, splits in report["variants"].items():
        for s, b in splits.items():
            print(f"{v:28s} {s:12s} n={b['n']:5d} action={b['action_accuracy']['value']:.3f} "
                  f"exact={b['exact_match']['value']:.3f} storeP={b['store_precision']['value']:.3f} "
                  f"storeR={b['store_recall']['value']:.3f} over={b['over_store_rate']['value']:.3f} "
                  f"sens={b['sensitive_store_rate']['value']:.3f}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--variant")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--gguf")
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--adapter")
    args = ap.parse_args()
    if args.cmd == "run":
        assert args.variant and (args.gguf or args.hf), "need --variant and --gguf or --hf"
        run(args)
    else:
        score()


if __name__ == "__main__":
    main()
