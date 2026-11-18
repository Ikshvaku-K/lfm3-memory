"""Component A, step 2: LoRA SFT of LFM3-1.7B on memory tool calls (TRL, PyTorch MPS).

LoRA settings follow Liquid AI's lfm3_sft_with_trl notebook (r=16, alpha=32, dropout 0.05, all attention,
conv and MLP projections). Loss is on the completion (assistant turn) only. Writes the adapter to
models/sft-lora and the training log to reports/train_sft.json.

Usage: train_sft.py [--epochs 2] [--max-steps N] [--out models/sft-lora]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.prompts import sft_row  # noqa: E402

MODEL_ID = "LiquidAI/LFM3-1.7B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--out", default="models/sft-lora")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported())
    recs = [r for r in load(ROOT / "data/synth/train.jsonl") if r["turn_complete"]]
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    ds = Dataset.from_list([sft_row(tok, r) for r in recs]).shuffle(seed=0)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16 if use_bf16 else torch.float16,
                                                 trust_remote_code=True).to(device)
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                             task_type="CAUSAL_LM")
    out = ROOT / args.out
    cfg = SFTConfig(
        output_dir=str(out), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=0.05, max_length=2048,
        logging_steps=10, save_strategy="steps", save_steps=50, save_total_limit=2,
        bf16=use_bf16, fp16=not use_bf16, report_to="none", dataloader_pin_memory=False, seed=0,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    resume = any(out.glob("checkpoint-*"))
    t = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    wall = time.perf_counter() - t
    trainer.save_model(str(out))
    log = {
        "model": MODEL_ID, "device": device, "machine": platform.machine(), "torch": torch.__version__,
        "train_examples": len(ds), "epochs": args.epochs, "effective_batch": args.batch * args.accum,
        "steps": result.global_step, "wall_seconds": round(wall, 1), "resumed": resume,
        "train_loss": result.training_loss,
        "loss_curve": [{"step": h["step"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h],
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": LORA_TARGETS},
    }
    if device == "mps":
        log["peak_mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    (ROOT / "reports/train_sft.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
