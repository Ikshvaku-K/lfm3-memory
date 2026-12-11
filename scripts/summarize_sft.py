"""Write reports/train_<name>.json from a saved SFT checkpoint (trainer state, training args, LoRA config).

Used when a run did not reach its last step: train_sft.py writes the same report itself when it finishes.
Usage: summarize_sft.py models/sft-lora/checkpoint-150 --name sft150 [--note "why the run stopped"]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--note", default="")
    ap.add_argument("--name", default="sft150")
    args = ap.parse_args()
    ck = ROOT / args.checkpoint
    state = json.loads((ck / "trainer_state.json").read_text())
    lora = json.loads((ck / "adapter_config.json").read_text())
    import torch  # training_args.bin is a pickle written by our own run of train_sft.py

    targs = torch.load(ck / "training_args.bin", weights_only=False)
    hist = [h for h in state["log_history"] if "loss" in h]
    n_train = sum(1 for x in open(ROOT / "data/synth/train.jsonl") if json.loads(x)["turn_complete"])
    rep = {
        "model": lora["base_model_name_or_path"],
        "checkpoint": args.checkpoint, "train_examples": n_train,
        "steps_done": state["global_step"], "steps_planned": state["max_steps"],
        "epochs_done": state["epoch"], "epochs_planned": state["num_train_epochs"],
        "per_device_batch": targs.per_device_train_batch_size,
        "grad_accum": targs.gradient_accumulation_steps,
        "effective_batch": targs.per_device_train_batch_size * targs.gradient_accumulation_steps,
        "learning_rate": targs.learning_rate, "lr_schedule": str(targs.lr_scheduler_type.value),
        "max_length": targs.max_length, "seed": targs.seed,
        "lora": {"r": lora["r"], "alpha": lora["lora_alpha"], "dropout": lora["lora_dropout"],
                 "targets": sorted(lora["target_modules"])},
        "loss_curve": [{"step": h["step"], "loss": h["loss"], "token_accuracy": h.get("mean_token_accuracy")}
                       for h in hist],
        "note": args.note,
    }
    (ROOT / f"reports/train_{args.name}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
