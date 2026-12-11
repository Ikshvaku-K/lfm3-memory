"""Component A, step 3b: DPO on store/skip preference pairs (TRL; MPS or CUDA).

With --sft, that adapter is merged into the base weights first and DPO trains a fresh LoRA on top, so the
reference model (adapter disabled) is the SFT model. Without --sft, DPO starts from the zero-shot model and
the reference is the zero-shot model. Settings follow Liquid AI's lfm3_dpo_with_trl notebook: sigmoid DPO
loss + SFT loss on chosen (weights 1:1), beta 0.1, lr 2e-5, cosine, 1 epoch, effective batch 16. On CUDA,
gradient checkpointing is on so the run fits an 8 GB GPU.

Reads data/dpo/<name>.jsonl (build_dpo_pairs.py); writes models/adapters/<name> and reports/train_<name>.json.
Usage: train_dpo.py --name dpo0 [--sft models/adapters/sft] [--max-steps N]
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
    ap.add_argument("--name", default="dpo0")
    ap.add_argument("--sft", default="", help="SFT adapter to start from; empty = the zero-shot model")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps"
    rows = [json.loads(x) for x in open(ROOT / f"data/dpo/{args.name}.jsonl")]
    ds = Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows]).shuffle(seed=0)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True)
    if args.sft:
        model = PeftModel.from_pretrained(model, str(ROOT / args.sft)).merge_and_unload()
    model = model.to(device)
    out = ROOT / "models/adapters" / args.name
    cfg = DPOConfig(
        output_dir=str(out), num_train_epochs=1, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum, learning_rate=2e-5,
        loss_type=["sigmoid", "sft"], loss_weights=[1.0, 1.0], beta=0.1, lr_scheduler_type="cosine",
        warmup_steps=0.1, max_length=2048, logging_steps=5, save_strategy="steps", save_steps=25,
        save_total_limit=2, bf16=True, gradient_checkpointing=device == "cuda", report_to="none",
        dataloader_pin_memory=False, seed=0,
    )
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGETS,
                             task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    resume = any(out.glob("checkpoint-*"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    wall = time.perf_counter() - t
    trainer.save_model(str(out))
    st = trainer.state
    pairs_report = ROOT / f"reports/dpo_pairs_{args.name}.json"
    log = {"model": MODEL_ID, "name": args.name, "method": "DPO (sigmoid + SFT loss), LoRA r=16",
           "start": args.sft or "zero-shot LFM3-1.7B", "reference": "merged SFT" if args.sft else "zero-shot",
           "device": torch.cuda.get_device_name(0) if device == "cuda" else device, "pairs": len(ds),
           "pairs_summary": json.loads(pairs_report.read_text()) if pairs_report.exists() else None,
           "beta": cfg.beta, "learning_rate": cfg.learning_rate, "effective_batch": args.batch * args.accum,
           "steps_done": st.global_step, "steps_planned": st.max_steps, "wall_seconds": round(wall, 1),
           "train_loss": result.training_loss,
           "curve": [{k: h[k] for k in h if k in ("step", "loss", "rewards/accuracies", "rewards/margins")}
                     for h in st.log_history if "loss" in h]}
    if device == "cuda":
        log["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    (ROOT / f"reports/train_{args.name}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
