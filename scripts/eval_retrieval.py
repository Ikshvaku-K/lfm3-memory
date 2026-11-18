"""Component B: retrieval over per-car memory banks -> reports/retrieval.json.

Every car's bank is loaded into its own SQLite MemoryStore; each query searches only its own car.
Systems: BM25, dense (two embedders), and RRF hybrids. hit@1/3/5 and MRR with 95% CIs from a bootstrap
that resamples cars (queries of one car are correlated); paired CIs against the best single system.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.episodic import build  # noqa: E402
from lfm3mem.eval import bootstrap as bs  # noqa: E402
from lfm3mem.eval import metrics as M  # noqa: E402
from lfm3mem.memory.encoders import ENCODERS, STEncoder  # noqa: E402
from lfm3mem.memory.store import MemoryStore  # noqa: E402

KS = (1, 3, 5)


def run(split: str) -> dict:
    mems, queries = build(split)
    cars = sorted({m.car for m in mems})
    by_car = {c: [m for m in mems if m.car == c] for c in cars}
    systems: dict[str, list[list[str]]] = {}
    timing: dict[str, dict[str, float]] = {}

    # BM25 needs no model
    ranked = []
    for q in queries:
        st = MemoryStore()
        bank = by_car[q.car]
        st.bulk_load([m.id for m in bank], [m.text for m in bank], None)
        ranked.append(st.search(q.text, k=10, mode="bm25"))
    systems["bm25"] = ranked

    for name in ENCODERS:
        enc = STEncoder(name)
        t = time.perf_counter()
        doc_emb = {c: enc.docs([m.text for m in by_car[c]]) for c in cars}
        t_docs = time.perf_counter() - t
        t = time.perf_counter()
        q_emb = enc.queries([q.text for q in queries])
        t_q = time.perf_counter() - t
        timing[name] = {"docs_per_s": round(len(mems) / t_docs, 1), "queries_per_s": round(len(queries) / t_q, 1)}
        stores = {}
        for c in cars:
            st = MemoryStore()
            st.bulk_load([m.id for m in by_car[c]], [m.text for m in by_car[c]], doc_emb[c])
            stores[c] = st
        systems[f"dense:{name}"] = [stores[q.car].search(q.text, 10, "dense", q_emb[i])
                                    for i, q in enumerate(queries)]
        systems[f"hybrid:{name}+bm25"] = [stores[q.car].search(q.text, 10, "hybrid", q_emb[i])
                                          for i, q in enumerate(queries)]

    gold = [q.gold for q in queries]
    groups = [q.car for q in queries]
    ones = np.ones(len(queries))
    out = {"split": split, "cars": len(cars), "memories": len(mems), "queries": len(queries),
           "memories_per_car": round(len(mems) / len(cars), 1),
           "query_kinds": {k: sum(q.kind == k for q in queries) for k in sorted({q.kind for q in queries})},
           "encoder_throughput_mps": timing, "systems": {}}
    per_sys = {}
    for s, r in systems.items():
        res = {}
        for k in KS:
            per_sys[(s, k)] = M.hit_at_k(r, gold, k)
            res[f"hit@{k}"] = bs.ratio_ci(per_sys[(s, k)], ones, groups)
        rr = M.reciprocal_rank(r, gold)
        res["mrr"] = bs.ratio_ci(rr, ones, groups)
        sem = np.array([q.kind == "semantic" for q in queries], float)
        res["hit@1_semantic"] = bs.ratio_ci(per_sys[(s, 1)] * sem, sem, groups)
        res["hit@1_episodic"] = bs.ratio_ci(per_sys[(s, 1)] * (1 - sem), 1 - sem, groups)
        out["systems"][s] = res
    best = max(systems, key=lambda s: out["systems"][s]["hit@1"]["value"])
    out["best_by_hit@1"] = best
    out["paired_vs_best_hit@1"] = {
        s: bs.paired_ratio_diff(per_sys[(best, 1)], per_sys[(s, 1)], ones, ones, groups)
        for s in systems if s != best}
    return out


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    out = run(split)
    path = ROOT / f"reports/retrieval_{split}.json"
    path.write_text(json.dumps(out, indent=2))
    for s, r in out["systems"].items():
        print(f"{s:40s} " + "  ".join(f"{m}={r[m]['value']:.3f}" for m in ("hit@1", "hit@3", "hit@5", "mrr")))


if __name__ == "__main__":
    main()
