"""Write the synthetic turn records to data/synth/{train,dev,test,test_unseen}.jsonl (+ summary.json)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import write_all  # noqa: E402

if __name__ == "__main__":
    summary = write_all(ROOT / "data/synth")
    (ROOT / "reports/data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
