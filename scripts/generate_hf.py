"""Batched greedy generation of memory tool calls with Hugging Face transformers on a CUDA GPU.

Used to collect the zero-shot model's own answers on the *train* split, so DPO pairs can use its real
mistakes (build_dpo_pairs.py). Same rendered prompt and greedy decoding as eval_write.py; output rows have
the same format (data/preds/write_<variant>_<split>.jsonl) and the run is resumable.

Usage: generate_hf.py --variant zeroshot-hf --split train [--adapter models/adapters/x] [--batch 16]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.prompts import render_prompt  # noqa: E402
from lfm3mem.tools import parse_calls  # noqa: E402

MODEL_ID = "LiquidAI/LFM3-1.7B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--adapter")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter)).merge_and_unload()
    model.eval()
    recs = [r for r in load(ROOT / f"data/synth/{args.split}.jsonl") if r["turn_complete"]][: args.limit]
    out_path = ROOT / f"data/preds/write_{args.variant}_{args.split}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in open(out_path)} if out_path.exists() else set()
    todo = [r for r in recs if r["id"] not in done]
    print(f"{args.variant}/{args.split}: {len(todo)} to generate ({len(done)} cached)", flush=True)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    with open(out_path, "a") as f:
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            enc = tok([render_prompt(tok, r) for r in chunk], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=160, do_sample=False, eos_token_id=end_id,
                                     pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t) / len(chunk)
            for r, o in zip(chunk, out, strict=True):
                text = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=False)
                text = text.split("<|im_end|>")[0].replace(tok.pad_token or "<|pad|>", "")
                f.write(json.dumps({"id": r["id"], "text": text, "calls": parse_calls(text),
                                    "seconds": dt}) + "\n")
            f.flush()
            if (i // args.batch) % 20 == 0:
                print(f"  {i + len(chunk)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
