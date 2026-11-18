"""Component C: d1 (zero-shot) vs embedding + logistic regression for the four gate questions.

Usage: eval_gate.py [d1 model ids ...]   (default: LiquidAI/d1-Omni-2B)
Writes reports/gate.json. d1 raw outputs are cached in data/preds/ so metrics can be recomputed.
Protocol (fixed before looking at test):
  * Platt recalibration and the decision threshold (max F1) are fitted on dev, then frozen.
  * Baseline C is chosen on dev log-loss; the baseline is trained on train only.
  * 95% CIs: bootstrap over dialogues (a turn and its partial copy move together), 2,000 resamples;
    d1 vs baseline differences are paired.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(os.environ.get("LFM3MEM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from lfm3mem.data.generator import load  # noqa: E402
from lfm3mem.eval import bootstrap as bs  # noqa: E402
from lfm3mem.eval import metrics as M  # noqa: E402
from lfm3mem.gate import baseline as BL  # noqa: E402
from lfm3mem.gate import d1 as D1  # noqa: E402

EVAL_SPLITS = ("test", "test_unseen")
BINARY = ("surface", "turn_complete", "sensitive")
ENCODER = "lfm2.5-embedding-350m"
CURVE_SIZES = (50, 100, 200, 500, 1000, 2000)
CURVE_SEEDS = (0, 1, 2)


def binary_block(y, p_raw, p_cal, thr, groups) -> dict:
    y = np.asarray(y)
    n = len(y)
    pred = (p_cal >= thr).astype(float)
    yf = y.astype(float)
    return {
        "n": n, "positives": int(y.sum()),
        "auroc": bs.stat_ci(lambda i: M.safe_auc(y[i], p_cal[i]), n, groups),
        "auprc": bs.stat_ci(lambda i: M.safe_ap(y[i], p_cal[i]), n, groups),
        "ece_raw": bs.stat_ci(lambda i: M.ece(y[i], p_raw[i]), n, groups),
        "ece_platt": bs.stat_ci(lambda i: M.ece(y[i], p_cal[i]), n, groups),
        "brier_raw": M.brier(y, p_raw), "brier_platt": M.brier(y, p_cal),
        "threshold_from_dev": thr,
        "precision": bs.ratio_ci(pred * yf, pred, groups),
        "recall": bs.ratio_ci(pred * yf, yf, groups),
        "f1": bs.stat_ci(lambda i: f1_score(y[i], pred[i], zero_division=0), n, groups),
        "reliability_platt": M.reliability(y, p_cal),
    }


def intent_block(y, probs, groups) -> dict:
    labels = list(D1.INTENTS)
    y = np.asarray(y)
    pred = np.array([labels[k] for k in probs.argmax(1)])
    conf = probs.max(1)
    correct = (pred == y).astype(float)
    n = len(y)
    return {
        "n": n,
        "accuracy": bs.ratio_ci(correct, np.ones(n), groups),
        "macro_f1": bs.stat_ci(lambda i: f1_score(y[i], pred[i], labels=labels, average="macro",
                                                  zero_division=0), n, groups),
        "top_label_ece": bs.stat_ci(lambda i: M.ece(correct[i], conf[i]), n, groups),
        "per_class_f1": dict(zip(labels, f1_score(y, pred, labels=labels, average=None, zero_division=0)
                                 .round(4).tolist(), strict=True)),
    }


def d1_scores(rows, task):
    if task == "intent":
        return np.array([[r["intent_probs"][k] for k in D1.INTENTS] for r in rows])
    return np.array([r[f"p_{task}"] for r in rows])


def main() -> None:
    d1_models = sys.argv[1:] or ["LiquidAI/d1-Omni-2B"]
    data = {s: load(ROOT / f"data/synth/{s}.jsonl") for s in ("train", "dev", *EVAL_SPLITS)}
    report: dict = {"protocol": __doc__.split("Protocol")[1].strip(), "systems": {}, "paired": {}}

    # ---------------- d1 ----------------
    d1_preds: dict[str, dict[str, list]] = {}
    for mid in d1_models:
        name = mid.split("/")[-1]
        model = None
        d1_preds[name] = {}
        for s in ("dev", *EVAL_SPLITS):
            path = ROOT / f"data/preds/{name}_{s}.jsonl"
            cached = path.exists() and sum(1 for _ in open(path)) == len(data[s])
            if not cached and model is None:
                model = D1.load(mid)
            d1_preds[name][s] = D1.run(model, data[s], path) if not cached else [
                json.loads(x) for x in open(path)]
        lat = [r["seconds_per_turn_batched"] for r in d1_preds[name]["test"]]
        report.setdefault("d1_latency_ms_per_turn_batched16", {})[name] = round(1000 * float(np.median(lat)), 1)
        del model

    # ---------------- baseline embeddings ----------------
    from lfm3mem.memory.encoders import STEncoder

    enc = STEncoder(ENCODER)
    emb: dict[tuple[str, str], np.ndarray] = {}
    for task in ("surface", "utterance"):
        for s, recs in data.items():
            texts = [BL.task_text(r, "surface" if task == "surface" else "intent") for r in recs]
            emb[(task, s)] = enc.docs(texts)

    def feats(s, task, idx):
        return emb[("surface" if task == "surface" else "utterance", s)][idx]

    for task in (*BINARY, "intent"):
        idx = {s: [i for i, r in enumerate(data[s]) if r in BL.task_rows([r], task)] for s in data}
        y = {s: np.array([BL.task_label(data[s][i], task) for i in idx[s]]) for s in data}
        groups = {s: [data[s][i]["dialogue_id"] for i in idx[s]] for s in data}
        sys_scores: dict[str, dict[str, np.ndarray]] = {}
        for name in d1_preds:
            sys_scores[f"d1:{name}"] = {s: d1_scores([d1_preds[name][s][i] for i in idx[s]], task)
                                        for s in ("dev", *EVAL_SPLITS)}
        xtr, xdev = feats("train", task, idx["train"]), feats("dev", task, idx["dev"])
        c = BL.choose_c(xtr, y["train"], xdev, y["dev"])
        clf = BL.fit(xtr, y["train"], c)
        order = list(D1.INTENTS) if task == "intent" else [0, 1]
        cols = [list(clf.classes_).index(k) for k in order]
        prob = {s: clf.predict_proba(feats(s, task, idx[s]))[:, cols] for s in ("dev", *EVAL_SPLITS)}
        sys_scores[f"lr:{ENCODER}"] = {s: (prob[s] if task == "intent" else prob[s][:, 1]) for s in prob}
        report.setdefault("baseline_C", {})[task] = c

        for sysname, sc in sys_scores.items():
            block = {}
            if task == "intent":
                for s in EVAL_SPLITS:
                    block[s] = intent_block(y[s], sc[s], groups[s])
            else:
                cal = M.Platt().fit(sc["dev"], y["dev"])
                thr = M.best_f1_threshold(y["dev"], cal(sc["dev"]))
                for s in EVAL_SPLITS:
                    block[s] = binary_block(y[s], sc[s], cal(sc[s]), thr, groups[s])
            report["systems"].setdefault(sysname, {})[task] = block

        # paired: each d1 vs the baseline
        for name in d1_preds:
            a, b = f"lr:{ENCODER}", f"d1:{name}"
            for s in EVAL_SPLITS:
                n = len(y[s])
                if task == "intent":
                    pa, pb = sys_scores[a][s].argmax(1), sys_scores[b][s].argmax(1)
                    lab = np.array([list(D1.INTENTS).index(v) for v in y[s]])
                    d = bs.paired_stat_diff(
                        lambda i, p=pa, lab=lab: f1_score(lab[i], p[i], average="macro", zero_division=0),
                        lambda i, p=pb, lab=lab: f1_score(lab[i], p[i], average="macro", zero_division=0),
                        n, groups[s])
                    report["paired"][f"{task}/{s}/{b}-minus-{a}/macro_f1"] = d
                else:
                    ys = y[s]
                    calA = M.Platt().fit(sys_scores[a]["dev"], y["dev"])
                    calB = M.Platt().fit(sys_scores[b]["dev"], y["dev"])
                    pa, pb = calA(sys_scores[a][s]), calB(sys_scores[b][s])
                    report["paired"][f"{task}/{s}/{b}-minus-{a}/auroc"] = bs.paired_stat_diff(
                        lambda i, p=pa, ys=ys: M.safe_auc(ys[i], p[i]), lambda i, p=pb, ys=ys: M.safe_auc(ys[i], p[i]),
                        n, groups[s])
                    report["paired"][f"{task}/{s}/{b}-minus-{a}/ece_platt"] = bs.paired_stat_diff(
                        lambda i, p=pa, ys=ys: M.ece(ys[i], p[i]), lambda i, p=pb, ys=ys: M.ece(ys[i], p[i]),
                        n, groups[s])

        # learning curve for the baseline (test split, point estimates averaged over seeds)
        curve = []
        for size in CURVE_SIZES:
            if size > len(idx["train"]):
                continue
            vals = []
            for seed in CURVE_SEEDS:
                rng = np.random.default_rng(seed)
                sub = rng.choice(len(idx["train"]), size, replace=False)
                if len(np.unique(y["train"][sub])) < (5 if task == "intent" else 2):
                    continue
                m = BL.fit(xtr[sub], y["train"][sub], c, seed)
                pt = m.predict_proba(feats("test", task, idx["test"]))
                if task == "intent":
                    vals.append(f1_score(y["test"], m.classes_[pt.argmax(1)], average="macro", zero_division=0))
                else:
                    vals.append(M.safe_auc(y["test"], pt[:, list(m.classes_).index(1)]))
            if vals:
                curve.append({"train_size": size, "metric": "macro_f1" if task == "intent" else "auroc",
                              "mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)),
                              "seeds": len(vals)})
        report.setdefault("baseline_learning_curve_test", {})[task] = curve

    out = ROOT / "reports/gate.json"
    out.write_text(json.dumps(report, indent=2))
    for sysname, tasks in report["systems"].items():
        for task, block in tasks.items():
            t = block["test"]
            key = "macro_f1" if task == "intent" else "auroc"
            print(f"{sysname:34s} {task:14s} test {key}={t[key]['value']:.3f}  "
                  f"unseen {key}={block['test_unseen'][key]['value']:.3f}")


if __name__ == "__main__":
    main()
