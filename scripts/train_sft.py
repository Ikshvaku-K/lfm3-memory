"""Component A, step 2: LoRA (or QLoRA) SFT of LFM3-1.7B on memory tool calls (TRL; MPS or CUDA).

LoRA settings follow Liquid AI's lfm3_sft_with_trl notebook (r=16, alpha=32, dropout 0.05, all attention,
conv and MLP projections). Loss is on the completion (assistant turn) only. Effective batch 16, lr 2e-4,
cosine, 2 epochs. With --qlora the frozen base is loaded in 4-bit NF4 (bitsandbytes, CUDA only) and the
LoRA weights train in bf16. On CUDA, gradient checkpointing is on so the run fits an 8 GB GPU.

Writes the adapter to models/adapters/<name> and the run summary to reports/train_<name>.json.
Usage: train_sft.py --name sft [--qlora] [--epochs 2] [--batch 4 --accum 4] [--max-steps N]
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


def load_base(device: str, qlora: bool):
    if qlora:
        from transformers import BitsAndBytesConfig

        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True,
                                                    quantization_config=q, device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True)
    return model.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sft")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    assert not args.qlora or device == "cuda", "QLoRA (bitsandbytes 4-bit) needs a CUDA GPU"
    recs = [r for r in load(ROOT / "data/synth/train.jsonl") if r["turn_complete"]]
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    ds = Dataset.from_list([sft_row(tok, r) for r in recs]).shuffle(seed=0)
    model = load_base(device, args.qlora)
    lora = {"r": 16, "alpha": 32, "dropout": 0.05, "targets": sorted(LORA_TARGETS)}
    peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    out = ROOT / "models/adapters" / args.name
    cfg = SFTConfig(
        output_dir=str(out), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=0.05, max_length=2048,
        logging_steps=10, save_strategy="steps", save_steps=50, save_total_limit=2,
        bf16=True, gradient_checkpointing=device == "cuda", report_to="none",
        dataloader_pin_memory=False, seed=0,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    resume = any(out.glob("checkpoint-*"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    wall = time.perf_counter() - t
    trainer.save_model(str(out))
    st = trainer.state
    log = {
        "model": MODEL_ID, "name": args.name, "method": "QLoRA (4-bit NF4 base)" if args.qlora else "LoRA (bf16 base)",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else f"{device} ({platform.machine()})",
        "torch": torch.__version__, "checkpoint": f"models/adapters/{args.name}", "train_examples": len(ds),
        "steps_done": st.global_step, "steps_planned": st.max_steps, "epochs_done": round(st.epoch, 3),
        "epochs_planned": args.epochs, "per_device_batch": args.batch, "grad_accum": args.accum,
        "effective_batch": args.batch * args.accum, "learning_rate": cfg.learning_rate, "lr_schedule": "cosine",
        "max_length": cfg.max_length, "seed": cfg.seed, "gradient_checkpointing": cfg.gradient_checkpointing,
        "lora": lora, "wall_seconds": round(wall, 1), "resumed": resume, "train_loss": result.training_loss,
        "loss_curve": [{"step": h["step"], "loss": h["loss"], "token_accuracy": h.get("mean_token_accuracy")}
                       for h in st.log_history if "loss" in h],
        "note": "",
    }
    if device == "cuda":
        log["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    elif device == "mps":
        log["peak_mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    (ROOT / f"reports/train_{args.name}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
