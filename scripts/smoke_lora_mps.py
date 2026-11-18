"""Day-0 smoke test: can LFM3-1.7B be LoRA-fine-tuned with TRL on this Mac's MPS backend, and how fast?

Measures, on realistic-length memory-tool prompts (system policy + tool schemas + dialogue):
  * seconds per optimizer step and training tokens/s over 20 LoRA SFT steps (first 3 steps excluded)
  * MPS driver memory (max over step ends)
  * greedy decode speed (new tokens/s) and whether the zero-shot output parses as a tool call
Writes reports/smoke_lora_mps.json. Nothing here is a model-quality metric.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.tools import MEMORY_TOOLS, parse_calls  # noqa: E402

MODEL_ID = "LiquidAI/LFM3-1.7B"
STEPS, WARMUP, BATCH = 20, 3, 4

SYSTEM = (
    "You are the in-car assistant of a single driver. You keep a long-term memory of the driver's stable "
    "preferences, facts and routines. Call memory tools only when the driver's latest turn states something "
    "worth remembering, corrects a stored memory, or asks to forget or recall one. Otherwise answer briefly "
    "without any tool call.\n\nCurrent memories:\n"
    "- m01 preference cabin_temperature = 21 C\n- m02 preference music_genre = jazz\n"
    "- m03 routine commute_departure = 07:45 on weekdays\n- m04 fact pet = a dog called Biscuit\n"
    "- m05 preference coffee_order = flat white with oat milk\n\n"
    "Context: Tuesday 2026-11-10 17:42, outside 4 C, highway, passengers: none."
)
TURNS = [
    ("Can you find a charging station on the way?", "There is a fast charger 12 km ahead, 6 of 8 bays free."),
    ("Great, route me there.", "Done. You'll arrive with 18% battery."),
    ("Also, the traffic on this road is always terrible at this hour.", "Traffic is heavy for the next 5 km."),
]
USERS = [
    "By the way, I always prefer charging at Ionity stations when there's a choice.",
    "Actually I switched to almond milk, not oat milk.",
    "Please forget the thing about my dog.",
    "Make it a bit warmer in here right now.",
]
CALLS = [
    [{"name": "memory_write", "arguments": {"category": "preference", "key": "charging_network",
                                            "value": "Ionity"}}],
    [{"name": "memory_update", "arguments": {"memory_id": "m05", "value": "flat white with almond milk"}}],
    [{"name": "memory_delete", "arguments": {"memory_id": "m04"}}],
    [],
]


def messages(i: int) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, a in TURNS:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": USERS[i % len(USERS)]})
    return msgs


def completion(i: int) -> list[dict]:
    calls = CALLS[i % len(CALLS)]
    if calls:
        return [{"role": "assistant", "content": "",
                 "tool_calls": [{"type": "function", "function": c} for c in calls]}]
    return [{"role": "assistant", "content": "Sure, raising the temperature by one degree."}]


class StepTimer(TrainerCallback):
    def __init__(self):
        self.t0, self.durations, self.peak = None, [], 0

    def on_step_begin(self, args, state, control, **kw):
        torch.mps.synchronize()
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        torch.mps.synchronize()
        self.durations.append(time.perf_counter() - self.t0)
        self.peak = max(self.peak, torch.mps.driver_allocated_memory())


def main() -> None:
    assert torch.backends.mps.is_available(), "MPS not available"
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
    t = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True).to("mps")
    load_s = time.perf_counter() - t

    n = 120
    def as_text(i):  # strings, so Arrow cannot null-fill the differently-shaped tool-call arguments
        p = tok.apply_chat_template(messages(i), tools=MEMORY_TOOLS, add_generation_prompt=True, tokenize=False,
                                    enable_thinking=False)
        full = tok.apply_chat_template(messages(i) + completion(i), tools=MEMORY_TOOLS, tokenize=False,
                                       enable_thinking=False)
        return {"prompt": p, "completion": full[len(p):].rstrip("\n")}

    ds = Dataset.from_list([as_text(i) for i in range(n)])
    full = tok.apply_chat_template(messages(0) + completion(0), tools=MEMORY_TOOLS, tokenize=False,
                                   enable_thinking=False)
    seq_tokens = len(tok(full, add_special_tokens=False)["input_ids"])

    # --- zero-shot generation speed (before training) ---
    gen = []
    for i in range(4):
        prompt = tok.apply_chat_template(messages(i), tools=MEMORY_TOOLS, add_generation_prompt=True,
                                         tokenize=False, enable_thinking=False)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("mps")
        torch.mps.synchronize()
        t = time.perf_counter()
        out = model.generate(**ids, max_new_tokens=96, do_sample=False, repetition_penalty=1.1)
        torch.mps.synchronize()
        dt = time.perf_counter() - t
        new = out[0, ids["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=False)
        gen.append({"prompt_tokens": int(ids["input_ids"].shape[1]), "new_tokens": int(new.numel()),
                    "seconds": dt, "parsed_calls": parse_calls(text), "text": text[:400]})

    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj",
                                             "w1", "w2", "w3"])
    cfg = SFTConfig(output_dir=str(ROOT / ".tools/smoke_out"), max_steps=STEPS, per_device_train_batch_size=BATCH,
                    gradient_accumulation_steps=1, learning_rate=2e-4, logging_steps=5, save_strategy="no",
                    bf16=True, report_to="none", max_length=2048, dataloader_pin_memory=False)
    timer = StepTimer()
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config,
                         callbacks=[timer])
    sample = trainer.train_dataset[0]
    n_tok = len(sample["input_ids"])
    n_loss = len(tok(as_text(0)["completion"], add_special_tokens=False)["input_ids"])
    rendered = tok.decode(sample["input_ids"])
    t = time.perf_counter()
    result = trainer.train()
    train_s = time.perf_counter() - t
    steady = timer.durations[WARMUP:]
    sec_per_step = statistics.median(steady)
    report = {
        "what": "Day-0 smoke test, LoRA SFT of LFM3-1.7B with TRL on PyTorch MPS (speed/feasibility only)",
        "machine": {"chip": platform.processor() or platform.machine(), "macos": platform.mac_ver()[0],
                    "torch": torch.__version__},
        "model": MODEL_ID, "load_seconds": round(load_s, 1),
        "rendered_tokens_per_example": n_tok, "loss_tokens_per_example": n_loss,
        "apply_chat_template_tokens": seq_tokens,
        "tools_rendered_in_prompt": "<tools>" in rendered,
        "train": {"steps": STEPS, "batch": BATCH, "lora_r": 16, "bf16": True,
                  "median_seconds_per_step_after_warmup": round(sec_per_step, 3),
                  "step_seconds": [round(x, 3) for x in timer.durations],
                  "train_tokens_per_second": round(BATCH * n_tok / sec_per_step, 1),
                  "wall_seconds": round(train_s, 1), "final_loss": result.training_loss},
        "max_mps_driver_gb_at_step_end": round(timer.peak / 1e9, 2),
        "generate_zero_shot": gen,
        "rendered_example_tail": rendered[-700:],
    }
    out = ROOT / "reports/smoke_lora_mps.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("generate_zero_shot", "rendered_example_tail")},
                     indent=2))
    for g in gen:
        print(g["new_tokens"], "tok in", round(g["seconds"], 2), "s ->", g["parsed_calls"])


if __name__ == "__main__":
    main()
