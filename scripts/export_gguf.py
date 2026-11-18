"""Component D: merge a LoRA adapter into LFM3-1.7B and export GGUF files with llama.cpp v0.9.0.

Usage: export_gguf.py --name zeroshot                     (base model, no adapter)
       export_gguf.py --name sft --adapter models/sft-lora
       export_gguf.py --name dpo --base-adapter models/sft-lora --adapter models/dpo-lora
Writes models/gguf/<name>-{BF16,Q8_0,Q4_K_M,Q4_0}.gguf and reports/gguf_<name>.json (file sizes).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
MODEL_ID = "LiquidAI/LFM3-1.7B"
LLAMA = ROOT / ".tools/llama.cpp"
QUANTS = ("Q8_0", "Q4_K_M", "Q4_0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--base-adapter", help="merged first (e.g. the SFT adapter under a DPO adapter)")
    ap.add_argument("--quants", nargs="*", default=list(QUANTS))
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    base_dir = Path(snapshot_download(MODEL_ID, local_files_only=True))
    src = base_dir
    if args.adapter:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        src = ROOT / f"models/merged/{args.name}"
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=True)
        if args.base_adapter:
            model = PeftModel.from_pretrained(model, str(ROOT / args.base_adapter)).merge_and_unload()
        model = PeftModel.from_pretrained(model, str(ROOT / args.adapter)).merge_and_unload()
        model.save_pretrained(src, safe_serialization=True)
        AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True).save_pretrained(src)
        for f in base_dir.iterdir():  # custom model code + exact chat template of the base checkpoint
            if f.suffix in (".py", ".jinja") or f.name == "generation_config.json":
                shutil.copy(f, src / f.name)
    out_dir = ROOT / "models/gguf"
    out_dir.mkdir(parents=True, exist_ok=True)
    bf16 = out_dir / f"{args.name}-BF16.gguf"
    subprocess.run([sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(src), "--outtype", "bf16",
                    "--outfile", str(bf16)], check=True)
    sizes = {"BF16": bf16.stat().st_size}
    for q in args.quants:
        dst = out_dir / f"{args.name}-{q}.gguf"
        subprocess.run([str(LLAMA / "build/bin/llama-quantize"), str(bf16), str(dst), q], check=True,
                       stdout=subprocess.DEVNULL)
        sizes[q] = dst.stat().st_size
    rep = {"name": args.name, "adapter": args.adapter, "base_adapter": args.base_adapter, "llama_cpp": "v0.9.0",
           "file_mb": {k: round(v / 2**20, 1) for k, v in sizes.items()}}
    (ROOT / f"reports/gguf_{args.name}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
