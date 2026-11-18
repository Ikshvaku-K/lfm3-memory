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
WRITE_GGUFS := zeroshot-BF16 zeroshot-Q4_K_M sft150-BF16 sft150-Q8_0 sft150-Q4_K_M sft150-Q4_0

.PHONY: setup smoke data retrieval gate sft export writes bench report test lint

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

# Component A. The README's adapter is $(SFT_CKPT); summarize_sft.py writes reports/train_sft.json from it.
sft:
	$(PY) scripts/train_sft.py
	$(PY) scripts/summarize_sft.py $(SFT_CKPT)

export:
	$(PY) scripts/export_gguf.py --name zeroshot
	$(PY) scripts/export_gguf.py --name sft150 --adapter $(SFT_CKPT)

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

test:
	$(PY) -m pytest

lint:
	$(CURDIR)/.venv/bin/ruff check src tests scripts
