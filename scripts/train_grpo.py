"""Component A, step 4: GRPO from the zero-shot model with a verifiable tool-call reward (TRL, CUDA).

No gold completions are shown to the model: for each train prompt it samples a group of answers, each is
scored by a rule, and the policy moves toward the better answers in its group. Reward per answer:
  0.0  wrong action (wrong tool, a call where none is wanted, or no call where one is wanted)
  1.0  right "no call"
  0.5 + 0.5 x (share of arguments that match the gold call), for a call with the right tool
(arguments compared exactly as in the evaluation: normalised values, search query must contain the topic).
With --sensitive-penalty P, storing anything (memory_write or memory_update) on a turn that holds sensitive
data scores -P instead of 0, so leaking is worse than any other mistake.
LoRA r=32 (as in Liquid AI's lfm3_grpo_with_trl notebook), 8 samples per prompt, temperature 1.0, no KL
term (TRL default), gradient checkpointing so it fits an 8 GB GPU.

Writes models/adapters/<name> and reports/train_<name>.json.
With --scale-rewards none, each answer's advantage is its reward minus its group's mean, without dividing by
the group's standard deviation (TRL's default "group" divides, which hides a constant penalty on a two-way
choice). --seed changes only the training randomness; the 512 prompts stay the same.
Usage: train_grpo.py --name grpo0 [--prompts 512] [--max-steps N] [--start models/adapters/sft]
                     [--sensitive-penalty 1.0] [--scale-rewards group|batch|none] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.prompts import render_prompt  # noqa: E402
from lfm3mem.eval import metrics as M  # noqa: E402
from lfm3mem.tools import parse_calls  # noqa: E402

MODEL_ID = "LiquidAI/LFM3-1.7B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"]


def call_reward(gold: list[dict], pred: list[dict], sensitive: bool = False, penalty: float = 0.0) -> float:
    if sensitive and M.action(pred) in M.STORE_ACTIONS:
        return -penalty
    if M.action(gold) != M.action(pred) or len(gold) != len(pred):
        return 0.0
    if not gold:
        return 1.0
    parts = [v for g, p in zip(gold, pred, strict=True) for v in
             M.args_match(g["name"], g["arguments"], p["arguments"]).values()]
    return 0.5 + 0.5 * (sum(parts) / len(parts) if parts else 1.0)


SENSITIVE_PENALTY = 0.0  # set from --sensitive-penalty


def tool_call_reward(completions, gold, sensitive=None, **_) -> list[float]:
    if sensitive is None:
        if SENSITIVE_PENALTY:
            raise ValueError("the dataset's 'sensitive' column did not reach the reward function")
        sensitive = [False] * len(gold)
    return [call_reward(json.loads(g), parse_calls(c if isinstance(c, str) else c[0]["content"]), s,
                        SENSITIVE_PENALTY)
            for c, g, s in zip(completions, gold, sensitive, strict=True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="grpo0")
    ap.add_argument("--start", default="", help="adapter to merge first; empty = the zero-shot model")
    ap.add_argument("--prompts", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--sensitive-penalty", type=float, default=0.0,
                    help="reward for storing on a sensitive turn is -P (0 = same as any wrong action)")
    ap.add_argument("--scale-rewards", default="group", choices=("group", "batch", "none"))
    ap.add_argument("--seed", type=int, default=0, help="training randomness only; the prompts do not change")
    args = ap.parse_args()
    global SENSITIVE_PENALTY
    SENSITIVE_PENALTY = args.sensitive_penalty
    assert torch.cuda.is_available(), "GRPO here is meant for a CUDA GPU"
    recs = [r for r in load(ROOT / "data/synth/train.jsonl") if r["turn_complete"]]
    random.Random(0).shuffle(recs)
    recs = recs[: args.prompts]
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    ds = Dataset.from_list([{"prompt": render_prompt(tok, r), "gold": json.dumps(r["gold_calls"]),
                             "sensitive": bool(r["sensitive"])} for r in recs])
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True)
    if args.start:
        model = PeftModel.from_pretrained(model, str(ROOT / args.start)).merge_and_unload()
    model = model.to("cuda")
    out = ROOT / "models/adapters" / args.name
    cfg = GRPOConfig(
        output_dir=str(out), num_train_epochs=1, max_steps=args.max_steps, learning_rate=2e-5,
        lr_scheduler_type="cosine", warmup_steps=0.05, per_device_train_batch_size=4, gradient_accumulation_steps=4,
        num_generations=8, max_completion_length=96, temperature=1.0, beta=0.0, scale_rewards=args.scale_rewards,
        bf16=True,
        gradient_checkpointing=True, logging_steps=5, save_strategy="steps", save_steps=50, save_total_limit=2,
        report_to="none", seed=args.seed,
    )
    lora = {"r": 32, "alpha": 64, "dropout": 0.05}
    peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=model, reward_funcs=tool_call_reward, args=cfg, train_dataset=ds,
                          processing_class=tok, peft_config=peft_config)
    resume = any(out.glob("checkpoint-*"))
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    wall = time.perf_counter() - t
    trainer.save_model(str(out))
    st = trainer.state
    keep = ("step", "loss", "reward", "reward_std", "frac_reward_zero_std", "completions/mean_length",
            "completions/clipped_ratio")
    log = {"model": MODEL_ID, "name": args.name, "method": "GRPO (TRL, loss dapo, no KL), LoRA r=32",
           "start": args.start or "zero-shot LFM3-1.7B", "device": torch.cuda.get_device_name(0),
           "prompts": len(ds), "num_generations": cfg.num_generations, "temperature": cfg.temperature,
           "max_completion_length": cfg.max_completion_length, "learning_rate": cfg.learning_rate, "lora": lora,
           "steps_done": st.global_step, "steps_planned": st.max_steps, "wall_seconds": round(wall, 1),
           "train_loss": result.training_loss, "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
           "reward_rule": "0 wrong action; 1 right no-call; 0.5 + 0.5 x matching-argument share for a right call"
                          + (f"; -{args.sensitive_penalty:g} for storing on a sensitive turn"
                             if args.sensitive_penalty else ""),
           "sensitive_penalty": args.sensitive_penalty, "sensitive_prompts": sum(ds["sensitive"]),
           "scale_rewards": cfg.scale_rewards, "seed": cfg.seed,
           "curve": [{k: h[k] for k in keep if k in h} for h in st.log_history if "reward" in h or "loss" in h]}
    (ROOT / f"reports/train_{args.name}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
