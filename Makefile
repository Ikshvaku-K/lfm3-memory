# Everything this project installs or writes stays inside this folder:
#   .tools/python     uv-managed CPython (not the system or conda Python)
#   .tools/uv-cache   package cache
#   .tools/hf         Hugging Face cache (model weights)
#   .tools/llama.cpp  llama.cpp source + Metal build
#   .venv             project environment
#   data/, models/, reports/
# Delete the folder and nothing is left behind.

export UV_CACHE_DIR           := $(CURDIR)/.tools/uv-cache
export UV_PYTHON_INSTALL_DIR  := $(CURDIR)/.tools/python
export UV_PYTHON_PREFERENCE   := only-managed
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv
export HF_HOME                := $(CURDIR)/.tools/hf
export HF_HUB_DISABLE_TELEMETRY := 1
export TOKENIZERS_PARALLELISM := false
export PYTORCH_ENABLE_MPS_FALLBACK := 0
export LFM3MEM_ROOT           := $(CURDIR)

PYVER := 3.12
# -I: isolated mode, so downloaded files can never shadow imports
PY    := $(CURDIR)/.venv/bin/python -I

SFT_CKPT ?= models/sft-lora/checkpoint-150
ADAPTERS := sft qlora dpo0 grpo0
WRITE_GGUFS := zeroshot-BF16 zeroshot-Q4_K_M sft150-BF16 sft150-Q8_0 sft150-Q4_K_M sft150-Q4_0 \
  sft-BF16 qlora-BF16 dpo0-BF16 grpo0-BF16

.PHONY: setup smoke smoke-cuda data retrieval gate sft gpu-train gpu-score export writes bench report test lint

setup:
	uv python install $(PYVER)
	uv venv --python $(PYVER) .venv
	uv pip install --python .venv/bin/python -e ".[ml,dev]"

data:
	$(PY) scripts/make_data.py

retrieval:
	$(PY) scripts/eval_retrieval.py dev
	$(PY) scripts/eval_retrieval.py test

gate:
	$(PY) scripts/eval_gate.py LiquidAI/d1-Omni-2B

# Component A. The interrupted Mac run is summarised from $(SFT_CKPT) (reports/train_sft150.json).
sft:
	$(PY) scripts/train_sft.py --name sft
	$(PY) scripts/summarize_sft.py $(SFT_CKPT) --name sft150

# The training runs on a CUDA GPU (8 GB is enough), one after another
gpu-train:
	$(PY) scripts/train_sft.py --name sft
	$(PY) scripts/generate_hf.py --variant zeroshot-hf --split train
	$(PY) scripts/build_dpo_pairs.py --variant zeroshot-hf --name dpo0
	$(PY) scripts/train_dpo.py --name dpo0
	$(PY) scripts/train_grpo.py --name grpo0 --prompts 512
	$(PY) scripts/train_grpo.py --name grpo0s --prompts 512 --sensitive-penalty 1.0
	$(PY) scripts/train_grpo.py --name grpo0su --prompts 512 --sensitive-penalty 1.0 --scale-rewards none
	$(PY) scripts/train_grpo.py --name grpo0seed1 --prompts 512 --seed 1
	$(PY) scripts/train_grpo.py --name grpo0seed2 --prompts 512 --seed 2
	$(PY) scripts/train_grpo.py --name grpo0sseed1 --prompts 512 --sensitive-penalty 1.0 --seed 1
	$(PY) scripts/train_grpo.py --name grpo0suseed1 --prompts 512 --sensitive-penalty 1.0 --scale-rewards none --seed 1
	$(PY) scripts/train_sft.py --name qlora --qlora

# The GRPO runs (plain GRPO, the leak penalty and the unscaled leak penalty, every seed) scored on the CUDA GPU with
# transformers, as NAME-pc;
# they are compared with each other only, since the backend alone changes some answers
gpu-score:
	for a in grpo0 grpo0seed1 grpo0seed2 grpo0s grpo0sseed1 grpo0su grpo0suseed1; do for s in test test_unseen; do \
	  $(PY) scripts/generate_hf.py --variant $$a-pc --adapter models/adapters/$$a --split $$s || exit 1; done; done
	$(PY) scripts/eval_write.py score
	$(PY) scripts/analyze_write.py

export:
	$(PY) scripts/export_gguf.py --name zeroshot
	$(PY) scripts/export_gguf.py --name sft150 --adapter $(SFT_CKPT)
	for a in $(ADAPTERS); do $(PY) scripts/export_gguf.py --name $$a --adapter models/adapters/$$a --quants || exit 1; done

writes:
	for g in $(WRITE_GGUFS); do for s in test test_unseen; do \
	  $(PY) scripts/eval_write.py run --variant $$(echo $$g | tr A-Z a-z) --gguf models/gguf/$$g.gguf --split $$s \
	  || exit 1; done; done
	$(PY) scripts/eval_write.py score
	$(PY) scripts/analyze_write.py

# Component D
bench:
	$(PY) scripts/bench_ondevice.py models/gguf/zeroshot-BF16.gguf models/gguf/zeroshot-Q8_0.gguf \
	  models/gguf/zeroshot-Q4_K_M.gguf models/gguf/zeroshot-Q4_0.gguf

report:
	$(PY) -m lfm3mem.report

smoke:
	$(PY) scripts/smoke_lora_mps.py
	$(PY) scripts/smoke_d1_mps.py

smoke-cuda:
	for a in "qlora-nf4 --batch 4" "lora-bf16 --batch 2" "lora-bf16 --batch 4" gen-nf4 gen-bf16; do \
	  $(PY) scripts/smoke_cuda.py $$a || exit 1; done

test:
	$(PY) -m pytest

lint:
	$(CURDIR)/.venv/bin/ruff check src tests scripts
