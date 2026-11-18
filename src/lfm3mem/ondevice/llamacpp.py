"""Thin client for a local llama.cpp server (v0.9.0, Metal) and helpers to start/stop it.

Prompts are rendered in Python with the checkpoint's own chat template (identical to the HF path), sent
to the raw /completion endpoint, and parsed with `lfm3mem.tools.parse_calls`, so no server-side tool
parser is involved.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[3]))
BIN = ROOT / ".tools/llama.cpp/build/bin"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


@contextmanager
def server(gguf: Path, ctx: int = 4096, extra: tuple[str, ...] = (), log: Path | None = None):
    port = _free_port()
    cmd = [str(BIN / "llama-server"), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
           "-ngl", "99", "--parallel", "1", "--no-webui", *extra]
    logf = open(log or os.devnull, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.5)
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early: {' '.join(cmd)}")
        else:
            raise TimeoutError("llama-server did not become healthy")
        yield Client(base)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()


class Client:
    def __init__(self, base: str):
        self.base = base

    def complete(self, prompt: str, n_predict: int = 160) -> dict:
        """Greedy completion of a fully rendered prompt; returns text plus server timings."""
        r = _post(self.base + "/completion", {
            "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "repeat_penalty": 1.0,
            "cache_prompt": False, "special": True, "stop": ["<|im_end|>"],
        })
        return {"text": r["content"], "timings": r.get("timings", {}), "tokens_evaluated": r.get("tokens_evaluated")}

    def tokenize(self, text: str) -> list[int]:
        return _post(self.base + "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def systemone(self, state: str, questions: dict) -> dict:
        return _post(self.base + "/v1/systemone", {"state": state, "questions": questions})
