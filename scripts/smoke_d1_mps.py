"""Day-0 smoke test: does d1-Omni-2B run on this Mac's MPS backend, and how fast is one gate call?

Times `system_one` on an in-car state with 1 question and with the 4 gate questions (surface, intent,
turn_complete, sensitive), median of 20 warm calls each, without and (if available) with model.compile().
Writes reports/smoke_<model>_mps.json. Answers are printed for a sanity look only; they are not evaluated here.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModel

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
MODEL_ID = os.environ.get("D1_MODEL", "LiquidAI/d1-Omni-2B")
N = 20

STATE = {
    "context": {"time": "Tuesday 17:42", "outside_temp_c": 2, "road": "highway", "passengers": []},
    "last_turns": [
        {"driver": "Can you find a charging station on the way?"},
        {"assistant": "There is a fast charger 12 km ahead."},
        {"driver": "Route me there, and it's freezing today."},
    ],
    "candidate_memory": {"id": "m07", "text": "Driver likes the seat heating on level 2 when it is below 5 C"},
}
Q_SURFACE = {"surface": {"type": "noul", "instructions": "Should the assistant bring up the candidate memory "
                                                          "now, because it applies to the current situation?"}}
Q_ALL = {
    **Q_SURFACE,
    "intent": {"type": "choice", "instructions": "What does the driver's latest turn ask for?",
               "criteria": {"store": "States a lasting preference, fact or routine to remember",
                            "recall": "Asks what the assistant remembers",
                            "forget": "Asks to forget something",
                            "vehicle": "A command for the car or navigation right now",
                            "chat": "Small talk or a question with no action"}},
    "turn_complete": {"type": "noul", "instructions": "Has the driver finished their latest turn?"},
    "sensitive": {"type": "noul", "instructions": "Does the driver's latest turn contain a payment card number, "
                                                  "PIN, password or health detail?"},
}


def timed(model, questions) -> tuple[float, dict]:
    times, out = [], None
    for _ in range(3):
        out = model.system_one(json.dumps(STATE), questions)
    for _ in range(N):
        torch.mps.synchronize()
        t = time.perf_counter()
        out = model.system_one(json.dumps(STATE), questions)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1000, out


def main() -> None:
    t = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16).to("mps")
    load_s = time.perf_counter() - t
    res = {"what": "Day-0 smoke test, d1 latency on PyTorch MPS (speed/feasibility only)", "model": MODEL_ID,
           "machine": {"chip": platform.machine(), "macos": platform.mac_ver()[0], "torch": torch.__version__},
           "load_seconds": round(load_s, 1), "calls_per_setting": N}
    ms1, _ = timed(model, Q_SURFACE)
    ms4, out = timed(model, Q_ALL)
    res["eager"] = {"one_question_ms": round(ms1, 1), "four_questions_ms": round(ms4, 1)}
    res["answers_sample"] = out["answers"]
    res["usage"] = out.get("usage")
    if hasattr(model, "compile"):
        try:
            t = time.perf_counter()
            model.compile()
            timed(model, Q_SURFACE)
            res["compile_seconds_incl_first_calls"] = round(time.perf_counter() - t, 1)
            ms1c, _ = timed(model, Q_SURFACE)
            ms4c, _ = timed(model, Q_ALL)
            res["compiled"] = {"one_question_ms": round(ms1c, 1), "four_questions_ms": round(ms4c, 1)}
        except Exception as e:  # compile support on MPS is not guaranteed
            res["compiled"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    res["peak_mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    name = MODEL_ID.split("/")[-1].replace("-", "_").lower()
    (ROOT / f"reports/smoke_{name}_mps.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
