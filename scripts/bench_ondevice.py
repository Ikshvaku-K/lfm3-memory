"""Component D: on-device speed and memory of each GGUF on this Mac (llama.cpp v0.9.0, Metal).

For every models/gguf/*.gguf (or the files given):
  * llama-bench: prefill (pp512) and decode (tg128) tokens/s, 3 repetitions
  * llama-server on 30 real memory-write prompts from the test split: time to first token (prompt eval
    time of the request), decode tokens/s, end-to-end latency per turn, and peak RSS of the server process
    (sampled every 50 ms), plus the Metal model buffer size from the server log.
Writes reports/ondevice.json.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.data.prompts import render_prompt  # noqa: E402
from lfm3mem.ondevice import llamacpp  # noqa: E402

BIN = ROOT / ".tools/llama.cpp/build/bin"
N_PROMPTS = 30


def bench(gguf: Path) -> dict:
    out = subprocess.run([str(BIN / "llama-bench"), "-m", str(gguf), "-p", "512", "-n", "128", "-r", "3",
                          "-ngl", "99", "-o", "json"], capture_output=True, text=True, check=True).stdout
    rows = json.loads(out)
    res = {}
    for r in rows:
        key = "prefill_pp512_tok_s" if r["n_prompt"] else "decode_tg128_tok_s"
        res[key] = {"mean": round(r["avg_ts"], 1), "sd": round(r["stddev_ts"], 1)}
    return res


def peak_rss_sampler(pid: int, stop: threading.Event, out: list[int]) -> None:
    peak = 0
    while not stop.is_set():
        r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if r:
            peak = max(peak, int(r))
        time.sleep(0.05)
    out.append(peak)


def serve_profile(gguf: Path, prompts: list[str]) -> dict:
    log = ROOT / f"reports/raw/bench_{gguf.stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with llamacpp.server(gguf, log=log) as cl:
        pid = int(subprocess.run(["pgrep", "-f", f"llama-server -m {gguf}"], capture_output=True,
                                 text=True).stdout.split()[0])
        stop, peak = threading.Event(), []
        th = threading.Thread(target=peak_rss_sampler, args=(pid, stop, peak))
        th.start()
        ttft, dec, e2e = [], [], []
        for p in prompts:
            t = time.perf_counter()
            r = cl.complete(p)
            e2e.append(time.perf_counter() - t)
            tm = r["timings"]
            ttft.append(tm["prompt_ms"])
            if tm.get("predicted_n", 0) > 1:
                dec.append(tm["predicted_per_second"])
        stop.set()
        th.join()
    text = log.read_text()
    buf = [float(x) for x in re.findall(r"model buffer size\s*=\s*([\d.]+) MiB", text)]
    return {"prompts": len(prompts), "median_prompt_tokens": None,
            "ttft_ms_median": round(statistics.median(ttft), 1),
            "decode_tok_s_median": round(statistics.median(dec), 1) if dec else None,
            "e2e_s_median": round(statistics.median(e2e), 3),
            "peak_rss_mb": round(peak[0] / 1024, 1), "model_buffers_mib": buf}


def main() -> None:
    from transformers import AutoTokenizer

    files = [Path(a) for a in sys.argv[1:]] or sorted((ROOT / "models/gguf").glob("*.gguf"))
    tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B", trust_remote_code=True)
    recs = [r for r in load(ROOT / "data/synth/test.jsonl") if r["turn_complete"]][:N_PROMPTS]
    prompts = [render_prompt(tok, r) for r in recs]  # BOS included; the GGUF does not auto-add it
    lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    path = ROOT / "reports/ondevice.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    report["machine"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                       text=True).stdout.strip() + ", " + str(
        round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30)
    ) + " GB"
    report["llama_cpp"] = "v0.9.0 (Metal)"
    report["prompt_tokens_median"] = statistics.median(lens)
    report.setdefault("files", {})
    for f in files:
        print("benchmarking", f.name, flush=True)
        entry = {"file_mb": round(f.stat().st_size / 2**20, 1), **bench(f), **serve_profile(f, prompts)}
        entry["median_prompt_tokens"] = statistics.median(lens)
        report["files"][f.stem] = entry
        path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
