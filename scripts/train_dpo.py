"""Component A, step 3b: DPO on store/skip pairs, starting from the SFT model (TRL, PyTorch MPS).

The SFT adapter is merged into the base weights in memory; DPO then trains a fresh LoRA on top, so the
DPO reference model (adapter disabled) is the SFT model, not the zero-shot base. Settings follow Liquid
AI's lfm3_dpo_with_trl notebook: sigmoid DPO loss + SFT loss on chosen (weights 1:1), beta 0.1, lr 2e-5,
cosine, 1 epoch, effective batch 16.

Usage: train_dpo.py [--sft models/sft-lora] [--out models/dpo-lora]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
MODEL_ID = "LiquidAI/LFM3-1.7B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="models/sft-lora")
    ap.add_argument("--out", default="models/dpo-lora")
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cuda"
    rows = [json.loads(x) for x in open(ROOT / "data/dpo/pairs.jsonl")]
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows]).shuffle(seed=0)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, str(ROOT / args.sft)).merge_and_unload().to(device)
    cfg = DPOConfig(
        output_dir=str(ROOT / args.out), num_train_epochs=1, max_steps=args.max_steps,
        per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=2e-5,
        loss_type=["sigmoid", "sft"], loss_weights=[1.0, 1.0], beta=0.1, lr_scheduler_type="cosine",
        warmup_steps=0.1, max_length=2048, logging_steps=5, save_strategy="steps", save_steps=25,
        save_total_limit=2, bf16=True, report_to="none", dataloader_pin_memory=False, seed=0,
    )
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                             task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    out = ROOT / args.out
    resume = any(out.glob("checkpoint-*"))
    t = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    wall = time.perf_counter() - t
    trainer.save_model(str(out))
    hist = trainer.state.log_history
    log = {"model": MODEL_ID, "reference": "merged SFT", "device": device, "pairs": len(ds),
           "steps": result.global_step, "wall_seconds": round(wall, 1), "train_loss": result.training_loss,
           "curve": [{k: h[k] for k in h if k in ("step", "loss", "rewards/accuracies", "rewards/margins")}
                     for h in hist if "loss" in h]}
    if device == "mps":
        log["peak_mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    (ROOT / "reports/train_dpo.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
