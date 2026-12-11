"""`make report`: regenerate the README result sections from reports/*.json (never typed by hand).

Each section lives between `<!-- NAME:start -->` and `<!-- NAME:end -->` markers in README.md. A section
whose report file does not exist yet is replaced by a "not run yet" line. The findings section is prose
assembled from the same files; its wording depends on the confidence intervals (e.g. a difference is
only called a win when its 95% CI excludes zero).
"""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"

ZS = "zeroshot-bf16"  # zero-shot memory writer (BF16 GGUF)
QB = "sft150-bf16"  # the SFT model whose quantised files were evaluated
# training runs in display order: (report name, write variant, short label, what the model learns from)
RUNS = [("sft150", "sft150-bf16", "SFT, Mac (checkpoint-150)", "gold answers"),
        ("sft", "sft-bf16", "SFT", "gold answers"),
        ("qlora", "qlora-bf16", "QLoRA SFT", "gold answers, 4-bit base"),
        ("dpo0", "dpo0-bf16", "DPO from zero-shot", "gold answer vs its own mistake"),
        ("grpo0", "grpo0-bf16", "GRPO from zero-shot", "a reward only, no answers"),
        ("grpo0seed1", "grpo0seed1-pc", "GRPO, second seed", "a reward only (as GRPO, seed 1)"),
        ("grpo0seed2", "grpo0seed2-pc", "GRPO, third seed", "a reward only (as GRPO, seed 2)"),
        ("grpo0s", "grpo0s-pc", "GRPO + leak penalty", "a reward that punishes storing sensitive data"),
        ("grpo0sseed1", "grpo0sseed1-pc", "GRPO + leak penalty, second seed", "as GRPO + leak penalty, seed 1"),
        ("grpo0su", "grpo0su-pc", "GRPO + leak penalty, unscaled", "the same reward, advantages not divided by std"),
        ("grpo0suseed1", "grpo0suseed1-pc", "GRPO + leak penalty, unscaled, second seed",
         "as the unscaled penalty, seed 1")]
PC_NOTE = "transformers bf16 on the RTX 3060 Ti, batches of 16, greedy"  # how NAME-pc variants were scored


def ft_variant(variants: dict) -> str:
    """The main fine-tuned writer: the full SFT run when it exists, else the Mac checkpoint."""
    return "sft-bf16" if "sft-bf16" in variants else QB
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


def _ends(curve: list[dict], key: str, k: int = 5) -> tuple[float, float] | None:
    """Mean of `key` over the first and the last k log entries (single entries are noisy)."""
    xs = [p[key] for p in curve if key in p]
    if not xs:
        return None
    return sum(xs[:k]) / len(xs[:k]), sum(xs[-k:]) / len(xs[-k:])


def _run_row(name: str, label: str, signal: str, t: dict) -> list[str]:
    if name == "sft150":
        device, wall, mem = "Apple M4 Pro (MPS)", "interrupted", "—"
    else:
        device = t.get("device", "")
        wall = f"{t['wall_seconds'] / 60:.0f} min" if "wall_seconds" in t else ""
        mem = f"{t['peak_reserved_gb']} GB" if "peak_reserved_gb" in t else ""
    if "loss_curve" in t:
        size = f"{t['train_examples']} turns × {t['epochs_done']:g} epochs"
        e = _ends(t["loss_curve"], "loss")
        end = f"loss {e[0]:.3f} → {e[1]:.4f}" if e else ""
    elif "prompts" in t:
        e = _ends(t["curve"], "reward")
        size = f"{t['prompts']} prompts × {t['num_generations']} samples"
        end = f"mean reward {e[0]:.2f} → {e[1]:.2f}" if e else ""
    else:
        e = _ends(t["curve"], "rewards/accuracies")
        size = f"{t['pairs']} pairs × 1 epoch"
        end = f"pair accuracy {e[0]:.2f} → {e[1]:.2f}" if e else ""
    return [label, signal, size, f"{t['steps_done']}/{t['steps_planned']}", device, wall, mem, end]


def sec_train() -> str | None:
    runs = [(n, lab, sig_, _j(f"train_{n}.json")) for n, _, lab, sig_ in RUNS]
    runs = [r for r in runs if r[3]]
    if not runs:
        return None
    out = table(["run", "learns from", "data", "steps", "device", "time", "peak GPU memory",
                 "start → end (first / last 5 logs)"],
                [_run_row(n, lab, sig_, t) for n, lab, sig_, t in runs])
    main = next((t for n, _, _, t in runs if n == "sft"), None) or next(t for n, _, _, t in runs)
    lo = main["lora"]
    targets = ", ".join(f"`{x}`" for x in lo["targets"])
    out += (f"\n\nSFT and QLoRA: LoRA rank {lo['r']}, alpha {lo['alpha']}, dropout {lo['dropout']}, on {targets}; "
            f"effective batch {main['effective_batch']}, learning rate {main['learning_rate']:g} "
            f"({main['lr_schedule']}), loss on the assistant turn only. QLoRA keeps the frozen base in 4-bit NF4 and "
            f"trains the same LoRA in bf16; for export, its adapter is merged into the bf16 base.")
    d, g = _j("train_dpo0.json"), _j("train_grpo0.json")
    if d:
        out += (f" DPO: sigmoid loss plus SFT loss on the chosen answer, beta {d['beta']}, learning rate "
                f"{d['learning_rate']:g}, effective batch {d['effective_batch']}; the rejected answer in every pair is "
                f"the zero-shot model's own wrong answer on a train prompt.")
    if g:
        out += (f" GRPO: LoRA rank {g['lora']['r']}, {g['num_generations']} samples per prompt at temperature "
                f"{g['temperature']}, learning rate {g['learning_rate']:g}, no KL term; reward: {g['reward_rule']}.")
        z, clip = _ends(g["curve"], "frac_reward_zero_std"), _ends(g["curve"], "completions/clipped_ratio")
        if z:
            out += (f" The share of prompt groups whose samples all got the same reward (and so carried no learning "
                    f"signal) went from {z[0]:.0%} to {z[1]:.0%} over the run")
            out += (f"; {clip[1]:.0%} of samples near the end hit the {g['max_completion_length']}-token cap."
                    if clip else ".")
    gs = _j("train_grpo0s.json")
    if g and gs:
        out += (f" GRPO with a leak penalty is the same run with one change to the reward: storing anything on a "
                f"turn that holds sensitive data scores -{gs['sensitive_penalty']:g} instead of 0, so a leak is worse "
                f"than every other mistake ({gs['sensitive_prompts']} of its {gs['prompts']} prompts are sensitive).")
    gu = _j("train_grpo0su.json")
    if gs and gu:
        out += (f" GRPO with the leak penalty, unscaled, keeps that reward but sets "
                f"`scale_rewards=\"{gu['scale_rewards']}\"`: an answer's advantage is its reward minus its group's "
                "mean, without dividing by the group's spread.")
    parts = []
    for lab, names in (("plain GRPO", ("grpo0seed1", "grpo0seed2")), ("the leak penalty", ("grpo0sseed1",)),
                       ("the unscaled leak penalty", ("grpo0suseed1",))):
        seeds = [str(t["seed"]) for t in (_j(f"train_{n}.json") for n in names) if t]
        if g and seeds:
            parts.append(f"{lab} with seed{'s' if len(seeds) > 1 else ''} {_and(seeds)}")
    if parts:
        out += (f" To measure run-to-run variation, the GRPO recipes also ran on the same prompts with other seeds "
                f"(the runs above use seed 0): {_and(parts)}.")
    sft150 = next((t for n, _, _, t in runs if n == "sft150"), None)
    if sft150 and sft150.get("note"):
        out += f"\n\nThe Mac run: {sft150['note']}"
    if main.get("loss_curve"):
        out += "\n\nSFT training loss (step→loss): " + ", ".join(
            f"{p['step']}→{p['loss']:.4f}" for p in main["loss_curve"][::4]) + "."
    s, c = _j("smoke_lora_mps.json"), _j("smoke_cuda.json")
    if s and c:
        rows = [["Apple M4 Pro (MPS)", "LoRA bf16", str(s["train"]["batch"]),
                 f"{s['train']['median_seconds_per_step_after_warmup'] / s['train']['batch']:.2f}",
                 f"{s['max_mps_driver_gb_at_step_end']}"]]
        for k, v in c["setups"].items():
            if v.get("status") == "ok" and "seconds_per_example" in v:
                rows.append([c["gpu"]["name"], "QLoRA nf4" if k.startswith("qlora") else "LoRA bf16", str(v["batch"]),
                             f"{v['seconds_per_example']:.2f}", f"{v['peak_reserved_gb']}"])
        out += ("\n\nTraining speed, measured before the runs (one LoRA step on real ~730-token rows; the GPU "
                "set-ups use gradient checkpointing):\n\n" +
                table(["hardware", "set-up", "batch", "s per example", "peak memory GB"], rows))
    return out


def _comp_kind(comp: str) -> str | None:
    """'quant' for NAME-q* minus NAME-bf16, 'finetune' for a BF16 variant minus zero-shot, 'method' for one
    trained BF16 variant minus another, else None (redundant comparisons)."""
    a, b = comp.split("-minus-")
    stem, _, quant = a.rpartition("-")
    if b == f"{stem}-bf16":
        return "quant"
    if quant != "bf16":
        return None
    return "finetune" if b == ZS else "method"


def sec_write() -> str | None:
    d = _j("write.json")
    if not d:
        return None
    rows = []
    for v, splits in d["variants"].items():
        if v.endswith(("-hf", "-pc")):  # other backends, reported separately below
            continue
        for s, b in splits.items():
            rows.append([f"`{v}`", s, str(b["n"])] + [ci(b[c]) for c in WRITE_COLS] +
                        [str(b["median_seconds_per_turn"])])
    out = table(["model", "split", "n", *WRITE_HEAD, "s/turn"], rows)
    comps: dict[tuple[str, str], dict] = {}
    for k, v in d["paired"].items():
        split, comp, metric = k.split("/")
        comps.setdefault((comp, split), {})[metric] = v
    for kind, title in (("finetune", "Training effect against the zero-shot model (same turns, 95% CI over dialogues)"),
                        ("method", "Training methods against each other"),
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
    pc = [[f"`{v}`", s, str(b["n"])] + [ci(b[c]) for c in WRITE_COLS]
          for v, splits in d["variants"].items() if v.endswith("-pc") for s, b in splits.items()]
    if pc:
        prow = [[f"`{c.replace('-minus-', '` − `')}`", s] + [diff(m[x]) if x in m else "" for x in WRITE_COLS]
                for (c, s), m in comps.items() if c.endswith("-pc") and c.split("-minus-")[1].endswith("-pc")]
        out += (f"\n\nThe GRPO runs scored on the GPU PC ({PC_NOTE}), so they can be compared on one backend:"
                f"\n\n" + table(["model", "split", "n", *WRITE_HEAD], pc))
        if prow:
            out += "\n\n" + table(["comparison", "split", *WRITE_HEAD], prow)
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
    FT = ft_variant(w["variants"])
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


def _f_methods(w: dict, e: dict | None = None) -> str | None:
    v, p = w["variants"], w["paired"]
    have = [(n, var, lab) for n, var, lab, _ in RUNS
            if n != "sft150" and var.endswith("-bf16") and var in v and "test_unseen" in v[var]]
    if len(have) < 2 or ZS not in v:
        return None

    def acc(var: str, split: str = "test_unseen") -> float:
        return v[var][split]["action_accuracy"]["value"]

    ranked = sorted(have, key=lambda x: acc(x[1]))
    out = ("**Which training signal generalises?** On `test_unseen`, action accuracy is "
           f"{acc(ZS):.3f} zero-shot, then " + ", ".join(f"{lab} {acc(var):.3f}" for _, var, lab in ranked) + ".")
    gaps = [f"{lab} {acc(var, 'test') - acc(var):+.3f}" for _, var, lab in have if "test" in v[var]]
    out += f" Seen-template `test` minus `test_unseen`: {', '.join(gaps)}."
    gd = p.get("test_unseen/grpo0-bf16-minus-dpo0-bf16/action_accuracy")
    if gd:
        out += f" GRPO minus DPO: {diff(gd)}."
    sens = {lab: v[var]["test_unseen"]["sensitive_store_rate"]["value"] for _, var, lab in have}
    leaky = [lab for lab, x in sens.items() if x > 0]
    if leaky:
        out += (f" {_and(leaky)} still store{'s' if len(leaky) == 1 else ''} some sensitive data on `test_unseen` ("
                + ", ".join(f"{sens[lab]:.3f}" for lab in leaky) + ")")
        if "GRPO from zero-shot" in leaky:
            pair = "test_unseen/{}-minus-" + GRPO_RECIPES["plain"][0] + "/sensitive_store_rate"
            seeds = [r for r in _seeds(v, "plain")[1:] if pair.format(r) in p and sig(p[pair.format(r)])]
            out += ("; GRPO's reward gives every wrong action the same 0, so nothing marks storing a card number "
                    "as worse than any other mistake (the leak-penalty runs below test whether a penalty fixes that"
                    + (", and plain GRPO's other seeds show that the size of the leak changes with the seed"
                       if seeds else "") + ")")
        out += "."
    q = p.get("test_unseen/qlora-bf16-minus-sft-bf16/action_accuracy")
    tq, ts = _j("train_qlora.json"), _j("train_sft.json")
    if q:
        verb = "matches" if sig(q) == 0 else ("beats" if sig(q) > 0 else "falls behind")
        out += f" QLoRA {verb} plain LoRA SFT ({diff(q)})"
        if tq and ts and "peak_reserved_gb" in tq and "peak_reserved_gb" in ts:
            out += (f" with a 4-bit frozen base: peak GPU memory {tq['peak_reserved_gb']} GB vs "
                    f"{ts['peak_reserved_gb']} GB")
        out += "."
        fl = (e or {}).get("method_flips", {}).get("qlora-bf16", {}).get("test_unseen")
        if fl and sig(q) != 0 and fl["fixed_by_slot"]:
            top, n = next(iter(fl["fixed_by_slot"].items()))
            if n >= 0.8 * fl["fixed"]:
                out += (f" That difference is {n} of its {fl['fixed']} gained turns in one slot (`{top}`, against "
                        f"{fl['broken']} lost), the same borderline decision that 4-bit inference tips (see the "
                        f"quantization finding); with one seed per method it is better read as training noise than "
                        f"as an advantage of 4-bit training.")
    return out


# GRPO recipes and their runs (seed 0 first), all scored on the GPU PC
GRPO_RECIPES = {"plain": ("grpo0-pc", "grpo0seed1-pc", "grpo0seed2-pc"),
                "penalty": ("grpo0s-pc", "grpo0sseed1-pc"),
                "unscaled": ("grpo0su-pc", "grpo0suseed1-pc")}
_NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def _seeds(v: dict, recipe: str) -> list[str]:
    return [r for r in GRPO_RECIPES[recipe] if r in v and all(s in v[r] for s in ("test", "test_unseen"))]


def _counts(v: dict, runs: list[str], split: str) -> str:
    """Sensitive turns each run stores on `split`, e.g. "42/102 and 30/102"."""
    def one(r: str) -> str:
        b = v[r][split]["sensitive_store_rate"]
        return f"{round(b['value'] * b['n'])}/{b['n']}"
    return _and([one(r) for r in runs])


def _values(v: dict, runs: list[str], split: str, metric: str) -> str:
    return _and([f"{v[r][split][metric]['value']:.3f}" for r in runs if metric in v[r][split]])


def _against(v: dict, runs: list[str], refs: list[str], ref: str = "plain GRPO") -> str:
    """"30/102 and 42/102 sensitive turns on `test` over two runs, against ... over plain GRPO's three seeds; ..."."""
    own = "in one run" if len(runs) == 1 else f"over {_NUM.get(len(runs), len(runs))} runs"
    theirs = f"in {ref}'s one run" if len(refs) == 1 else f"over {ref}'s {_NUM.get(len(refs), len(refs))} seeds"
    return (f"{_counts(v, runs, 'test')} sensitive turns on `test` {own}, against {_counts(v, refs, 'test')} "
            f"{theirs}; on `test_unseen`, {_counts(v, runs, 'test_unseen')} against {_counts(v, refs, 'test_unseen')}")


def _side(v: dict, runs: list[str], refs: list[str], split: str = "test") -> int:
    """+1 when every run stores more sensitive turns than every reference run on `split`, -1 when fewer, else 0."""
    a = [v[r][split]["sensitive_store_rate"]["value"] for r in runs]
    b = [v[r][split]["sensitive_store_rate"]["value"] for r in refs]
    return 1 if min(a) > max(b) else -1 if max(a) < min(b) else 0


def _chance(n1: int, n2: int) -> tuple[str, float] | None:
    """How often n1 runs and n2 runs of two recipes that make no difference split this cleanly (all of one group above
    all of the other, either way) by luck alone, in words and as a probability; None when the groups are too small
    for that to mean anything."""
    total = math.comb(n1 + n2, n1)
    if total <= 2:
        return None
    g = math.gcd(2, total)
    k, n = 2 // g, total // g
    return f"{k} time{'s' if k > 1 else ''} in {n}", 2 / total


def _runs_of(n: int, verb: str) -> str:
    """'its one run leaks' / 'both of its runs leak' / 'all three of its runs leak'."""
    return (f"its one run {verb}s" if n == 1 else f"both of its runs {verb}" if n == 2
            else f"all {_NUM.get(n, n)} of its runs {verb}")


def _verdict(p: float) -> str:
    """What a chance probability is worth, in words."""
    return ("so chance alone is unlikely to explain it" if p <= 0.05 else "so it is a hint, not proof" if p <= 0.25
            else "so on its own it says little")


def _range(v: dict, refs: list[str], split: str = "test") -> tuple[str, str] | None:
    """The fewest and the most sensitive turns any reference run stores on `split`, e.g. ("4/102", "48/102")."""
    if len(refs) < 2:
        return None
    bs = sorted((v[r][split]["sensitive_store_rate"] for r in refs), key=lambda b: b["value"])
    return tuple(f"{round(b['value'] * b['n'])}/{b['n']}" for b in (bs[0], bs[-1]))


def _spread(n1: int, n2: int, side: int, name: str, rng: tuple[str, str] | None = None) -> str:
    """What a clean split between n1 runs with `name` and n2 runs without it is worth, or what an overlap means
    (`rng`: the fewest and most sensitive turns a run without it stores on `test`)."""
    if side == 0:
        if rng:
            return (f" The seed alone moves plain GRPO from {rng[0]} to {rng[1]} sensitive turns on `test`, so "
                    "run-to-run variation can account for any difference here.")
        return " Run-to-run variation alone can account for the difference."
    c = _chance(n1, n2)
    if c is None:
        return " With one run of each, the difference may still be run-to-run variation."
    words, p = c
    return (f" With {_NUM.get(n1, n1)} run{'s' if n1 > 1 else ''} against {_NUM.get(n2, n2)}, a split this clean "
            f"would happen by chance {words} even if {name} made no difference, {_verdict(p)}.")


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else 0.0


def _perm_p(a: list[float], b: list[float]) -> float | None:
    """Two-sided exact permutation p-value of a Spearman correlation: the share of all pairings of `b` with `a` whose
    correlation is at least as far from zero; None above 8 runs (too many orderings to list)."""
    if len(a) > 8:
        return None
    rho = abs(_spearman(a, b))
    hits = total = 0
    for perm in itertools.permutations(b):
        total += 1
        hits += abs(_spearman(a, list(perm))) >= rho - 1e-9
    return hits / total


def _recall_link(v: dict) -> str:
    """Across all GRPO runs, whether the ones that leak less also store less of what they should."""
    rs = [r for rec in GRPO_RECIPES for r in _seeds(v, rec) if "store_recall" in v[r]["test"]]
    if len(rs) < 4:
        return ""
    leak = [v[r]["test"]["sensitive_store_rate"]["value"] for r in rs]
    recall = [v[r]["test"]["store_recall"]["value"] for r in rs]
    rho = _spearman(leak, recall)
    corr = f"(rank correlation {rho:+.2f} between the leak and store recall on `test`)"
    n = _NUM.get(len(rs), len(rs))
    if abs(rho) < 0.5:
        return (f" Across all {n} GRPO runs, the leak is not clearly tied to how much of what it should a run stores "
                f"{corr}.")
    tie = "tend to store less of what they should too" if rho > 0 else "tend to store more of what they should"
    out = f" Across all {n} GRPO runs, the ones that leak less {tie} {corr}."
    p = _perm_p(leak, recall)
    if p is not None:
        out += (f" Over every way of pairing the {n} recalls with the {n} leaks, one at least that strong in either "
                f"direction turns up {p:.0%} of the time, {_verdict(p)}.")
    return out


_MECHANISM = (" The likely reason the penalty does not help is how GRPO turns rewards into a learning signal: TRL "
              "(`scale_rewards=\"group\"`, its default) compares each answer with the other answers to the same "
              "prompt, subtracting their mean and dividing by their spread. When a sensitive prompt's answers are "
              "only \"store\" or \"no call\", scores of 0 and 1 and scores of -1 and 1 give exactly the same signal, "
              "so the penalty only changes learning in groups that also hold a third kind of answer.")


def _f_leak(w: dict, e: dict | None = None) -> str | None:
    """GRPO with the leak penalty against plain GRPO, every seed of each, all scored on the PC."""
    v = w["variants"]
    runs, plain = _seeds(v, "penalty"), _seeds(v, "plain")
    if not runs or not plain:
        return None
    side = _side(v, runs, plain)
    what = "A leak penalty in the reward"
    lead = (f"{what} does not stop the leak: {_runs_of(len(runs), 'leak')} more than any plain GRPO run." if side > 0
            else f"{what} cuts the leak: {_runs_of(len(runs), 'leak')} less than any plain GRPO run." if side < 0
            else f"{what} does not clearly change the leak: the runs with and without it overlap.")
    out = (f"**{lead}** With one change to the reward (storing anything on a sensitive turn scores -1 instead of the 0 "
           f"every other mistake gets), GRPO stores {_against(v, runs, plain)}.")
    out += (f" Action accuracy on `test_unseen` is {_values(v, runs, 'test_unseen', 'action_accuracy')} with the "
            f"penalty and {_values(v, plain, 'test_unseen', 'action_accuracy')} without.")
    if side >= 0:
        out += _MECHANISM + (" That does not explain why the leak rose." if side > 0 else "")
    out += _spread(len(runs), len(plain), side, "the penalty", _range(v, plain))
    out += (f" All GRPO runs are scored the same way on the GPU PC ({PC_NOTE}), not with llama.cpp, so their counts "
            "are compared only with each other")
    ag = (e or {}).get("backend_agreement", {}).get(plain[0], {}).get("test_unseen")
    out += (f"; for plain GRPO the two backends give the same action on {ag['same_action']:.0%} of `test_unseen` "
            f"turns." if ag else ".")
    return out


def _f_leak_unscaled(w: dict) -> str | None:
    """The leak penalty with unscaled advantages (scale_rewards="none") against plain GRPO and the scaled penalty,
    every seed of each."""
    v = w["variants"]
    runs, plain, scaled = _seeds(v, "unscaled"), _seeds(v, "plain"), _seeds(v, "penalty")
    if not runs or not plain:
        return None
    side = _side(v, runs, plain)
    vs = _side(v, runs, scaled) if scaled else 0
    what = "With unscaled advantages, the leak penalty"
    if side:
        lead = (f"{what} cuts the leak: {_runs_of(len(runs), 'leak')} less than any plain GRPO run." if side < 0 else
                f"{what} does not stop the leak: {_runs_of(len(runs), 'leak')} more than any plain GRPO run.")
    else:
        undone = vs < 0 and _side(v, scaled, plain) > 0
        lead = (f"{what} {'no longer raises the leak, but it ' if undone else ''}does not clearly beat plain GRPO: the "
                "runs with and without it overlap.")
    out = (f"**{lead}** With `scale_rewards=\"none\"`, each answer's advantage is its reward minus its group's mean, "
           "not divided by the group's spread, so a -1 now pushes twice as hard as a 0 on a store-or-not prompt. GRPO "
           f"with this reward stores {_against(v, runs, plain)}.")
    out += (f" Action accuracy on `test_unseen` is {_values(v, runs, 'test_unseen', 'action_accuracy')} with it and "
            f"{_values(v, plain, 'test_unseen', 'action_accuracy')} for plain GRPO.")
    if all("store_recall" in v[r]["test"] for r in runs + plain):
        out += (f" Store recall on `test` is {_values(v, runs, 'test', 'store_recall')} with it and "
                f"{_values(v, plain, 'test', 'store_recall')} for plain GRPO.")
    out += _spread(len(runs), len(plain), side, "the penalty", _range(v, plain))
    if scaled:
        out += f" With the default scaling, the same penalty stores {_counts(v, scaled, 'test')} on `test`"
        c = _chance(len(runs), len(scaled))
        out += ("; every unscaled run leaks less than every scaled one"
                + (f", a split that would happen by chance {c[0]} if the scaling made no difference, {_verdict(c[1])}"
                   if c else "")
                + "." if vs < 0 else ".")
    out += _recall_link(v)
    out += (" Dropping the scaling also changes the step size on every prompt, not only on sensitive ones, so this "
            "recipe changes two things at once.")
    return out


def _f_errors(e: dict) -> str | None:
    b = e["errors"].get(ft_variant(e["errors"]), {}).get("test_unseen")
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
    q8, q4km = get("sft150-q8_0", QB, "action_accuracy"), get("sft150-q4_k_m", QB, "action_accuracy")
    zq = get("zeroshot-q4_k_m", ZS, "action_accuracy")
    if not (q8 and q4km and zq):
        return None
    safe = all(abs(x["diff"]) < 0.01 for x in (q8, q4km)) and sig(zq) < 0
    lead = "4-bit is safe after fine-tuning, but not before." if safe else "Quantization effect on memory writes."
    out = (f"**{lead}** Against the same model's BF16 file on `test_unseen`, the fine-tuned model's "
           f"(checkpoint-150) action accuracy changes by {diff(q8)} at Q8_0 and {diff(q4km)} at Q4_K_M. The zero-shot "
           f"model at Q4_K_M changes by "
           f"{diff(zq)}, with over-storing {diff(get('zeroshot-q4_k_m', ZS, 'over_store_rate'))} and sensitive "
           f"storing {diff(get('zeroshot-q4_k_m', ZS, 'sensitive_store_rate'))}.")
    q40 = get("sft150-q4_0", QB, "action_accuracy")
    fl = (e or {}).get("quantization_flips", {}).get("sft150-q4_0", {}).get("test_unseen")
    if q40 and fl and sig(q40) > 0 and fl["broken"] == 0:
        slots = _and([f"`{k}`" for k in fl["fixed_by_slot"]])
        out += (f" Q4_0 looks better than BF16 ({diff(q40)}), but every turn it changes is one BF16 got wrong "
                f"({fl['fixed']} turns, all in {slots}), and its exact match moves by only "
                f"{diff(get('sft150-q4_0', QB, 'exact_match'))}")
        errs = (e or {}).get("errors", {})
        vw = [errs.get(v, {}).get("test_unseen", {}).get("buckets", {}).get("value_wrong", 0)
              for v in (QB, "sft150-q4_0")]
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
    if w and QB in w["variants"] and "sft150-q4_0" in w["variants"]:
        out += (f" A full memory-write turn with the fine-tuned model takes a median "
                f"{w['variants'][QB]['test_unseen']['median_seconds_per_turn']} s at BF16 and "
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
    items = [w and _f_finetune(w), w and _f_methods(w, e), w and _f_leak(w, e), w and _f_leak_unscaled(w),
             e and _f_errors(e), w and _f_quant(w, e), o and _f_ondevice(o, w), g and _f_gate(g),
             r and _f_retrieval(r)]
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
