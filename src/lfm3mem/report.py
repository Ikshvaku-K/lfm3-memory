"""`make report`: regenerate the README result sections from reports/*.json (never typed by hand).

Each section lives between `<!-- NAME:start -->` and `<!-- NAME:end -->` markers in README.md. A section
whose report file does not exist yet is replaced by a "not run yet" line. The findings section is prose
assembled from the same files; its wording depends on the confidence intervals (e.g. a difference is
only called a win when its 95% CI excludes zero).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"

FT, ZS = "sft150-bf16", "zeroshot-bf16"  # fine-tuned and zero-shot memory writers (BF16 GGUF)
WRITE_COLS = ["action_accuracy", "exact_match", "store_precision", "store_recall", "over_store_rate",
              "sensitive_store_rate"]
WRITE_HEAD = ["action acc.", "exact match", "store P", "store R", "over-store", "sensitive stored"]


def _j(name: str) -> dict | None:
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def ci(d: dict, pct: bool = False, nd: int = 3) -> str:
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.{nd}f}")
    return f"{f(d['value'])} ({f(d['lo'])}–{f(d['hi'])})"


def diff(d: dict, nd: int = 3) -> str:
    return f"{d['diff']:+.{nd}f} ({d['lo']:+.{nd}f} to {d['hi']:+.{nd}f})"


def v3(d: dict) -> str:
    return f"{d['value']:.3f}"


def sig(d: dict) -> int:
    """+1 / -1 when the 95% CI of a difference excludes zero, else 0."""
    return 1 if d["lo"] > 0 else (-1 if d["hi"] < 0 else 0)


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _and(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# ------------------------------------------------------------------------------------------ sections
def sec_data() -> str | None:
    d = _j("data_summary.json")
    if not d:
        return None
    rows = [[s, str(v["complete"]), str(v["partial"]), str(v["any_call"]), str(v["store"]), str(v["sensitive"]),
             str(v["surface_pos"])] for s, v in d.items()]
    return table(["split", "turns", "ASR partials", "gold tool call", "store (write/update)", "sensitive",
                  "surface = yes"], rows)


def sec_retrieval() -> str | None:
    d = _j("retrieval_test.json")
    if not d:
        return None
    rows = [[f"`{s}`", ci(r["hit@1"]), ci(r["hit@3"]), ci(r["hit@5"]), ci(r["mrr"]), ci(r["hit@1_semantic"]),
             ci(r["hit@1_episodic"])] for s, r in d["systems"].items()]
    head = (f"{d['queries']} queries over {d['cars']} cars ({d['memories_per_car']} memories per car); "
            f"95% CIs resample cars.\n\n")
    pair = "\n".join(f"- `{s}` minus `{d['best_by_hit@1']}`, hit@1: {diff(v)}" for s, v in
                     d["paired_vs_best_hit@1"].items())
    thr = "\n".join(f"- `{k}` on MPS: {v['docs_per_s']} memories/s, {v['queries_per_s']} queries/s"
                    for k, v in d["encoder_throughput_mps"].items())
    return head + table(["system", "hit@1", "hit@3", "hit@5", "MRR", "hit@1 semantic", "hit@1 episodic"],
                        rows) + "\n\nPaired differences:\n" + pair + "\n\nEncoding throughput:\n" + thr


def sec_gate() -> str | None:
    d = _j("gate.json")
    if not d:
        return None
    parts = []
    for task in ("surface", "turn_complete", "sensitive"):
        rows = []
        for sysname, tasks in d["systems"].items():
            for split in ("test", "test_unseen"):
                b = tasks[task][split]
                rows.append([f"`{sysname}`", split, str(b["n"]), ci(b["auroc"]), ci(b["auprc"]), ci(b["ece_raw"]),
                             ci(b["ece_platt"]), ci(b["precision"]), ci(b["recall"]), ci(b["f1"])])
        parts.append(f"**{task}**\n\n" + table(["system", "split", "n", "AUROC", "AUPRC", "ECE raw",
                                                 "ECE Platt(dev)", "precision", "recall", "F1"], rows))
    rows = []
    for sysname, tasks in d["systems"].items():
        for split in ("test", "test_unseen"):
            b = tasks["intent"][split]
            rows.append([f"`{sysname}`", split, str(b["n"]), ci(b["accuracy"]), ci(b["macro_f1"]),
                         ci(b["top_label_ece"])])
    parts.append("**intent** (5 classes)\n\n" + table(["system", "split", "n", "accuracy", "macro-F1",
                                                       "top-label ECE"], rows))
    parts.append("Paired differences (d1 minus baseline):\n" + "\n".join(
        f"- {k}: {diff(v)}" for k, v in d["paired"].items()))
    curve = []
    for task, pts in d["baseline_learning_curve_test"].items():
        curve.append(f"- {task}: " + ", ".join(f"{p['train_size']}→{p['mean']:.3f}" for p in pts))
    parts.append("Baseline learning curve on test (train labels → mean over 3 seeds):\n" + "\n".join(curve))
    if "d1_latency_ms_per_turn_batched16" in d:
        parts.append("d1 throughput on MPS (batches of 16 turns, all four questions in one pass): " + ", ".join(
            f"`{k}` {v} ms/turn" for k, v in d["d1_latency_ms_per_turn_batched16"].items()))
    return "\n\n".join(parts)


def sec_train() -> str | None:
    t = _j("train_sft.json")
    if not t:
        return None
    lo = t["lora"]
    curve = ", ".join(f"{p['step']}→{p['loss']:.4f}" for p in t["loss_curve"])
    out = (f"LoRA SFT of `{t['model']}` with TRL on the Mac (PyTorch MPS, bf16): rank {lo['r']}, alpha {lo['alpha']}, "
           f"dropout {lo['dropout']}, on {', '.join(f'`{x}`' for x in lo['targets'])}. {t['train_examples']} training "
           f"turns, effective batch {t['effective_batch']}, learning rate {t['learning_rate']:g} ({t['lr_schedule']}), "
           f"loss on the assistant turn only.\n\n"
           f"The evaluated adapter is `{t['checkpoint'].split('/')[-1]}`: step {t['steps_done']} of "
           f"{t['steps_planned']} planned ({t['epochs_done']} of {t['epochs_planned']} epochs). {t['note']}\n\n"
           f"Training loss (step→loss): {curve}.")
    s = _j("smoke_lora_mps.json")
    if s:
        tr = s["train"]
        out += (f"\n\nSmoke test on the same Mac: {tr['median_seconds_per_step_after_warmup']} s per step at batch "
                f"{tr['batch']} × {s['rendered_tokens_per_example']} tokens, peak {s['max_mps_driver_gb_at_step_end']} "
                f"GB of MPS memory.")
    return out


def _comp_kind(comp: str) -> str | None:
    """'quant' for NAME-q* minus NAME-bf16, 'finetune' for a BF16 variant minus zero-shot, else None."""
    a, b = comp.split("-minus-")
    stem, _, quant = a.rpartition("-")
    if b == f"{stem}-bf16":
        return "quant"
    return "finetune" if quant == "bf16" else None


def sec_write() -> str | None:
    d = _j("write.json")
    if not d:
        return None
    rows = []
    for v, splits in d["variants"].items():
        if v.endswith("-hf"):  # backend-agreement check, reported separately below
            continue
        for s, b in splits.items():
            rows.append([f"`{v}`", s, str(b["n"])] + [ci(b[c]) for c in WRITE_COLS] +
                        [str(b["median_seconds_per_turn"])])
    out = table(["model", "split", "n", *WRITE_HEAD, "s/turn"], rows)
    comps: dict[tuple[str, str], dict] = {}
    for k, v in d["paired"].items():
        split, comp, metric = k.split("/")
        comps.setdefault((comp, split), {})[metric] = v
    for kind, title in (("finetune", "Fine-tuning effect (same turns, 95% CI over dialogues)"),
                        ("quant", "Quantization effect, each file against the same model's BF16 file")):
        prow = [[f"`{c.replace('-minus-', '` − `')}`", s] + [diff(m[x]) if x in m else "" for x in WRITE_COLS]
                for (c, s), m in comps.items() if _comp_kind(c) == kind]
        if prow:
            out += f"\n\n{title}:\n\n" + table(["comparison", "split", *WRITE_HEAD], prow)
    e = _j("write_errors.json")
    if e:
        names = ["missed_call", "spurious_call", "wrong_tool", "key_only", "value_wrong", "other_args"]
        erow = [[f"`{v}`", str(sp["test_unseen"]["not_exact"])] +
                [str(sp["test_unseen"]["buckets"].get(n, 0)) for n in names]
                for v, sp in e["errors"].items() if "test_unseen" in sp]
        out += ("\n\nWhere the `test_unseen` errors are (turns that are not an exact match; `key only` = right tool, "
                "category and value under a different key name):\n\n" +
                table(["model", "not exact", "missed call", "spurious call", "wrong tool", "key only", "wrong value",
                       "other"], erow))
    agree = _j("hf_vs_llamacpp.json")
    if agree:
        out += (f"\n\nBackend check ({agree['note']}): same action {agree['same_action']:.2f}, same normalised "
                f"calls {agree['same_calls_normalised']:.2f}, identical text {agree['identical_text']:.2f}.")
    return out


def sec_ondevice() -> str | None:
    d = _j("ondevice.json")
    if not d:
        return None
    rows = [[f"`{k}`", str(v["file_mb"]), f"{v['prefill_pp512_tok_s']['mean']}", f"{v['decode_tg128_tok_s']['mean']}",
             str(v["ttft_ms_median"]), str(v["e2e_s_median"]), str(v["peak_rss_mb"])] for k, v in d["files"].items()]
    return (f"{d['machine']}, llama.cpp {d['llama_cpp']}; serving numbers use {len(rows)} files × 30 "
            f"memory-write prompts (median {d['prompt_tokens_median']:.0f} prompt tokens).\n\n" +
            table(["GGUF", "MB", "prefill tok/s (pp512)", "decode tok/s (tg128)", "TTFT ms", "turn s", "peak RSS MB"],
                  rows))


# ------------------------------------------------------------------------------------------ findings
def _f_finetune(w: dict) -> str | None:
    if not (FT in w["variants"] and ZS in w["variants"]):
        return None
    zu, fu, ft = w["variants"][ZS]["test_unseen"], w["variants"][FT]["test_unseen"], w["variants"][FT]["test"]
    d = w["paired"][f"test_unseen/{FT}-minus-{ZS}/action_accuracy"]
    lead = ("Fine-tuning teaches the memory policy, and it carries over to memory types never seen in training."
            if sig(d) > 0 else "Fine-tuning effect on memory writes.")
    return (f"**{lead}** On `test_unseen`, LoRA SFT of LFM3-1.7B moves action accuracy from "
            f"{v3(zu['action_accuracy'])} to {v3(fu['action_accuracy'])} (paired difference {diff(d)}). The share of "
            f"sensitive turns that get stored goes from {v3(zu['sensitive_store_rate'])} to "
            f"{v3(fu['sensitive_store_rate'])}, and over-storing from {v3(zu['over_store_rate'])} to "
            f"{v3(fu['over_store_rate'])}. On `test`, which reuses the training templates, it scores "
            f"{v3(ft['action_accuracy'])} on action accuracy: that split is saturated, so `test_unseen` is the one to "
            f"read.")


def _f_errors(e: dict) -> str | None:
    b = e["errors"].get(FT, {}).get("test_unseen")
    if not b:
        return None
    ko = b["buckets"].get("key_only", 0)
    ex = next(((g, next(iter(p))) for g, p in b["key_only_renames"].items()), None)
    lead = ("Most remaining errors are naming, not judgement." if ko > b["not_exact"] / 2
            else "Remaining errors.")
    out = (f"**{lead}** Of the {b['not_exact']} `test_unseen` turns the fine-tuned model does not match exactly, "
           f"{ko} store the right value under a key name it chose itself")
    out += f" (for example `{ex[0]}` → `{ex[1]}`)." if ex else "."
    if b["missed_by_slot"]:
        miss = _and([f"`{m['slot']}` ({m['count']}{', held out' if m['heldout'] else ''})"
                     for m in b["missed_by_slot"]])
        out += (f" The policy failures are {b['buckets'].get('missed_call', 0)} turns with a gold call that get no "
                f"call: {miss}.")
        if b["missed_by_slot"][0]["slot"] == "partner_name":
            out += (" For a partner's name the model answers as if to a passenger remark and stores nothing, which "
                    "suggests the passenger-preference negatives in training taught it too broad a rule.")
    return out


def _f_quant(w: dict, e: dict | None) -> str | None:
    p = w["paired"]
    get = lambda v, ref, m: p.get(f"test_unseen/{v}-minus-{ref}/{m}")  # noqa: E731
    q8, q4km = get("sft150-q8_0", FT, "action_accuracy"), get("sft150-q4_k_m", FT, "action_accuracy")
    zq = get("zeroshot-q4_k_m", ZS, "action_accuracy")
    if not (q8 and q4km and zq):
        return None
    safe = all(abs(x["diff"]) < 0.01 for x in (q8, q4km)) and sig(zq) < 0
    lead = "4-bit is safe after fine-tuning, but not before." if safe else "Quantization effect on memory writes."
    out = (f"**{lead}** Against the same model's BF16 file on `test_unseen`, the fine-tuned model's action accuracy "
           f"changes by {diff(q8)} at Q8_0 and {diff(q4km)} at Q4_K_M. The zero-shot model at Q4_K_M changes by "
           f"{diff(zq)}, with over-storing {diff(get('zeroshot-q4_k_m', ZS, 'over_store_rate'))} and sensitive "
           f"storing {diff(get('zeroshot-q4_k_m', ZS, 'sensitive_store_rate'))}.")
    q40 = get("sft150-q4_0", FT, "action_accuracy")
    fl = (e or {}).get("quantization_flips", {}).get("sft150-q4_0", {}).get("test_unseen")
    if q40 and fl and sig(q40) > 0 and fl["broken"] == 0:
        slots = _and([f"`{k}`" for k in fl["fixed_by_slot"]])
        out += (f" Q4_0 looks better than BF16 ({diff(q40)}), but every turn it changes is one BF16 got wrong "
                f"({fl['fixed']} turns, all in {slots}), and its exact match moves by only "
                f"{diff(get('sft150-q4_0', FT, 'exact_match'))}")
        errs = (e or {}).get("errors", {})
        vw = [errs.get(v, {}).get("test_unseen", {}).get("buckets", {}).get("value_wrong", 0)
              for v in (FT, "sft150-q4_0")]
        out += (f" because its wrong values rise from {vw[0]} to {vw[1]} turns." if vw[1] > vw[0] else ".")
        out += " Rounding noise tipping one borderline cluster is the likely explanation, not a real gain."
    return out


def _f_ondevice(o: dict, w: dict | None) -> str | None:
    f = o["files"]
    b16, q40 = next((v for k, v in f.items() if k.endswith("BF16")), None), next(
        (v for k, v in f.items() if k.endswith("Q4_0")), None)
    if not (b16 and q40):
        return None
    pre = [v["prefill_pp512_tok_s"]["mean"] for v in f.values()]
    ttft = [v["ttft_ms_median"] for v in f.values()]
    ratio = q40["decode_tg128_tok_s"]["mean"] / b16["decode_tg128_tok_s"]["mean"]
    out = (f"**On the Mac, Q4_0 decodes {ratio:.1f}× faster than BF16** ({q40['decode_tg128_tok_s']['mean']} vs "
           f"{b16['decode_tg128_tok_s']['mean']} tok/s) and peaks at {q40['peak_rss_mb']:.0f} MB of memory instead of "
           f"{b16['peak_rss_mb']:.0f} MB. Prompt processing is about the same for every file ({min(pre):.0f}–"
           f"{max(pre):.0f} tok/s), so the {o['prompt_tokens_median']:.0f}-token memory prompt costs "
           f"{min(ttft):.0f}–{max(ttft):.0f} ms before the first token.")
    if w and FT in w["variants"] and "sft150-q4_0" in w["variants"]:
        out += (f" A full memory-write turn with the fine-tuned model takes a median "
                f"{w['variants'][FT]['test_unseen']['median_seconds_per_turn']} s at BF16 and "
                f"{w['variants']['sft150-q4_0']['test_unseen']['median_seconds_per_turn']} s at Q4_0.")
    return out


GATE_NAMES = {"surface": "deciding whether to bring a memory up now",
              "turn_complete": "telling whether the driver has finished speaking",
              "sensitive": "spotting sensitive data", "intent": "intent"}


def _f_gate(g: dict) -> str | None:
    d1 = next((k for k in g["systems"] if k.startswith("d1:")), None)
    lr = next((k for k in g["systems"] if k.startswith("lr:")), None)
    if not (d1 and lr):
        return None
    win, lose, tie = [], [], []
    for task in ("surface", "turn_complete", "sensitive", "intent"):
        m = "macro_f1" if task == "intent" else "auroc"
        d = g["paired"][f"{task}/test_unseen/{d1}-minus-{lr}/{m}"]
        (win if sig(d) > 0 else lose if sig(d) < 0 else tie).append(f"{GATE_NAMES[task]} ({diff(d)})")
    out = ("**The gate splits by question.** On `test_unseen` (paired differences, d1 minus classifier: AUROC, or "
           "macro-F1 for intent), zero-shot d1-Omni-2B with no training at all")
    out += f" is better than the trained embedding classifier at {_and(win)}" if win else ""
    out += f"; the classifier is better at {_and(lose)}" if lose else ""
    out += f"; they are tied on {_and(tie)}" if tie else ""
    out += "."
    binary = ("surface", "turn_complete", "sensitive")
    raw = [g["systems"][d1][t]["test_unseen"]["ece_raw"]["value"] for t in binary]
    cal = [g["systems"][d1][t]["test_unseen"]["ece_platt"]["value"] for t in binary]
    better = [t for t in binary if sig(g["paired"][f"{t}/test_unseen/{d1}-minus-{lr}/ece_platt"]) < 0]
    out += (f" d1's raw probabilities are poorly calibrated (ECE {min(raw):.3f}–{max(raw):.3f} on the yes/no "
            f"questions); Platt scaling fitted on dev brings that to {min(cal):.3f}–{max(cal):.3f}")
    out += (f", better calibrated than the classifier on {_and([f'`{t}`' for t in better])}." if better else ".")
    need = []
    for task, pts in g["baseline_learning_curve_test"].items():
        m = "macro_f1" if task == "intent" else "auroc"
        target = g["systems"][d1][task]["test"][m]["value"]
        hit = next((p["train_size"] for p in pts if p["mean"] >= target), None)
        if hit is not None:
            need.append(f"`{task}` {'≤' if hit == pts[0]['train_size'] else '~'}{hit}")
    if need:
        out += (f" The classifier's learning curve shows how many labelled turns it needs to match zero-shot d1 on "
                f"`test`: {_and(need)}.")
    lat = g.get("d1_latency_ms_per_turn_batched16", {})
    if lat:
        out += f" One d1 call answering all four questions takes {next(iter(lat.values()))} ms per turn on the Mac."
    return out


def _f_retrieval(r: dict) -> str | None:
    best = r["best_by_hit@1"]
    ties = [f"`{s}` ({diff(v)})" for s, v in r["paired_vs_best_hit@1"].items() if sig(v) == 0]
    bm = next((v for k, v in r["systems"].items() if k == "bm25"), None)
    out = f"**Retrieval:** `{best}` is best at hit@1 ({v3(r['systems'][best]['hit@1'])})"
    out += f", statistically tied with {_and(ties)}" if ties else ""
    out += f"; BM25 alone reaches {v3(bm['hit@1'])}." if bm else "."
    thr = r["encoder_throughput_mps"]
    if len(thr) == 2:
        (a, va), (b, vb) = sorted(thr.items(), key=lambda kv: -kv[1]["docs_per_s"])
        out += f" `{a}` also encodes {va['docs_per_s'] / vb['docs_per_s']:.1f}× faster than `{b}` on the Mac."
    return out


def sec_findings() -> str | None:
    w, e, g, o, r = (_j(n) for n in ("write.json", "write_errors.json", "gate.json", "ondevice.json",
                                     "retrieval_test.json"))
    items = [w and _f_finetune(w), e and _f_errors(e), w and _f_quant(w, e), o and _f_ondevice(o, w),
             g and _f_gate(g), r and _f_retrieval(r)]
    items = [x for x in items if x]
    if not items:
        return None
    return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))


SECTIONS = {"findings": sec_findings, "data": sec_data, "retrieval": sec_retrieval, "gate": sec_gate,
            "train": sec_train, "write": sec_write, "ondevice": sec_ondevice}


def main() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text()
    for name, fn in SECTIONS.items():
        body = fn() or "_Not run yet._"
        pat = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.DOTALL)
        text = pat.sub(lambda m, b=body: m.group(1) + b + "\n" + m.group(2), text)
    readme.write_text(text)


if __name__ == "__main__":
    main()
