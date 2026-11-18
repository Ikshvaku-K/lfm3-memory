"""Run Liquid AI's d1 decision models (PyTorch, MPS) as the System-1 gate: one forward pass per turn
answers the surface / intent / turn_complete / sensitive questions together."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from lfm3mem.data.prompts import GATE_QUESTIONS, INTENT_CRITERIA, gate_state

INTENTS = tuple(INTENT_CRITERIA)


def load(model_id: str, device: str | None = None):
    import torch
    from transformers import AutoModel

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    return AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device)


def parse(ans: dict[str, Any]) -> dict[str, Any]:
    probs = ans["intent"].get("probabilities") or {}
    return {
        "p_surface": float(ans["surface"]["noul"]),
        "p_turn_complete": float(ans["turn_complete"]["noul"]),
        "p_sensitive": float(ans["sensitive"]["noul"]),
        "intent": ans["intent"]["choice"],
        "intent_probs": {k: float(probs.get(k, 0.0)) for k in INTENTS},
    }


def run(model, records: list[dict[str, Any]], out_path: Path, batch: int = 16) -> list[dict[str, Any]]:
    """Answer the four gate questions for every record; cache raw outputs as JSONL (resumable)."""
    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    todo = [r for r in records if r["id"] not in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            t = time.perf_counter()
            outs = model.system_one_batch([(gate_state(r), GATE_QUESTIONS) for r in chunk])
            dt = (time.perf_counter() - t) / len(chunk)
            for r, o in zip(chunk, outs, strict=True):
                row = {"id": r["id"], **parse(o["answers"]), "seconds_per_turn_batched": dt}
                done[r["id"]] = row
                f.write(json.dumps(row) + "\n")
            f.flush()
    return [done[r["id"]] for r in records]
