"""Smoke test for a small CUDA GPU (8 GB): which LFM3-1.7B training set-ups fit, and how fast are they?

One set-up per process (so GPU memory starts clean), each on real SFT rows from data/synth/train.jsonl:
  lora-bf16    bf16 base + LoRA r=16, gradient checkpointing
  qlora-nf4    4-bit NF4 base (bitsandbytes, double quant, bf16 compute) + LoRA r=16, gradient checkpointing
  gen-nf4      sampling speed for GRPO-style groups: 8 completions per prompt from the 4-bit model
  gen-bf16     the same with the bf16 model
Each training set-up runs STEPS optimizer steps (no accumulation) and records the median seconds per step
after WARMUP steps, training tokens/s and peak reserved GPU memory; out-of-memory is recorded, not raised.
Results are merged into reports/smoke_cuda.json. Nothing here is a model-quality metric.

Usage: smoke_cuda.py lora-bf16 [--batch 2]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.prompts import render_prompt, sft_row  # noqa: E402
from lfm3mem.tools import parse_calls  # noqa: E402

MODEL_ID = "LiquidAI/LFM3-1.7B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"]
STEPS, WARMUP = 15, 3
OUT = ROOT / "reports/smoke_cuda.json"


def load_model(kind: str):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kw = {"dtype": torch.bfloat16, "trust_remote_code": True, "device_map": {"": 0}}
    if kind == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, **kw)


def train_setup(name: str, batch: int, tok, recs) -> dict:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class Timer(TrainerCallback):
        def __init__(self):
            self.t0, self.dur = 0.0, []

        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.dur.append(time.perf_counter() - self.t0)

    model = load_model("nf4" if name.startswith("qlora") else "bf16")
    ds = Dataset.from_list([sft_row(tok, r) for r in recs[: STEPS * batch + 8]])
    cfg = SFTConfig(output_dir=str(ROOT / ".tools/smoke_cuda_out"), max_steps=STEPS, per_device_train_batch_size=batch,
                    gradient_accumulation_steps=1, learning_rate=2e-4, logging_steps=5, save_strategy="no", bf16=True,
                    gradient_checkpointing=True, report_to="none", max_length=2048, seed=0)
    timer = Timer()
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, callbacks=[timer],
                         peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                                task_type="CAUSAL_LM"))
    n_tok = statistics.median(len(trainer.train_dataset[i]["input_ids"]) for i in range(min(20, len(ds))))
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    sps = statistics.median(timer.dur[WARMUP:])
    return {"batch": batch, "steps": STEPS, "median_tokens_per_example": n_tok,
            "median_seconds_per_step": round(sps, 3), "train_tokens_per_second": round(batch * n_tok / sps, 1),
            "seconds_per_example": round(sps / batch, 3), "final_loss": result.training_loss,
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            "step_seconds": [round(x, 3) for x in timer.dur]}


def gen_setup(name: str, tok, recs, group: int = 8) -> dict:
    model = load_model("nf4" if name.endswith("nf4") else "bf16")
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for r in recs[:4]:
        ids = tok(render_prompt(tok, r), return_tensors="pt", add_special_tokens=False).to(0)
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=96, do_sample=True, temperature=1.0, top_p=1.0,
                                 num_return_sequences=group)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        texts = [tok.decode(o[ids["input_ids"].shape[1]:], skip_special_tokens=False).split("<|im_end|>")[0]
                 for o in out]
        new = [len(tok(x, add_special_tokens=False)["input_ids"]) for x in texts]
        rows.append({"prompt_tokens": int(ids["input_ids"].shape[1]), "seconds": round(dt, 3),
                     "new_tokens_max": max(new), "parsed": sum(bool(parse_calls(x)) for x in texts)})
    return {"group": group, "max_new_tokens": 96, "groups": rows,
            "median_seconds_per_group": round(statistics.median(x["seconds"] for x in rows[1:]), 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("setup", choices=("lora-bf16", "qlora-nf4", "gen-nf4", "gen-bf16"))
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    recs = [r for r in load(ROOT / "data/synth/train.jsonl") if r["turn_complete"]]
    key = args.setup if args.setup.startswith("gen") else f"{args.setup}-b{args.batch}"
    try:
        res = gen_setup(args.setup, tok, recs) if args.setup.startswith("gen") else train_setup(
            args.setup, args.batch, tok, recs)
        res["status"] = "ok"
    except torch.OutOfMemoryError as e:
        res = {"status": "out_of_memory", "error": str(e)[:300]}
    report = json.loads(OUT.read_text()) if OUT.exists() else {}
    p = torch.cuda.get_device_properties(0)
    report["gpu"] = {"name": p.name, "total_gb": round(p.total_memory / 1e9, 2), "torch": torch.__version__,
                     "cuda": torch.version.cuda}
    report.setdefault("setups", {})[key] = res
    OUT.write_text(json.dumps(report, indent=2))
    print(key, json.dumps({k: v for k, v in res.items() if k not in ("step_seconds", "groups")}))


if __name__ == "__main__":
    main()
