from lfm3mem import report as R


def test_sig_needs_ci_to_exclude_zero():
    assert R.sig({"diff": 0.1, "lo": 0.01, "hi": 0.2}) == 1
    assert R.sig({"diff": -0.1, "lo": -0.2, "hi": -0.01}) == -1
    assert R.sig({"diff": -0.06, "lo": -0.12, "hi": 0.0}) == 0
    assert R.sig({"diff": 0.0, "lo": 0.0, "hi": 0.0}) == 0


def test_comparison_kinds():
    assert R._comp_kind("sft150-q4_0-minus-sft150-bf16") == "quant"
    assert R._comp_kind("zeroshot-q4_k_m-minus-zeroshot-bf16") == "quant"
    assert R._comp_kind("sft150-bf16-minus-zeroshot-bf16") == "finetune"
    assert R._comp_kind("sft150-q4_0-minus-zeroshot-bf16") is None  # redundant, not shown
    assert R._comp_kind("qlora-bf16-minus-sft-bf16") == "method"


def test_markers_are_replaced_even_when_empty(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("a\n<!-- data:start -->\n<!-- data:end -->\nb\n")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "SECTIONS", {"data": lambda: "TABLE"})
    R.main()
    R.main()  # idempotent
    assert readme.read_text() == "a\n<!-- data:start -->\nTABLE\n<!-- data:end -->\nb\n"


def _grpo(**runs: tuple[float, float, float]) -> dict:
    """A write.json-like input: run name -> (leak on test, leak on test_unseen, store recall on test), as rates over
    100 and 40 sensitive turns."""
    blk = lambda x, n: {"value": x, "lo": x, "hi": x, "n": n}  # noqa: E731
    return {"paired": {}, "variants": {
        f"{k}-pc": {"test": {"sensitive_store_rate": blk(t, 100), "store_recall": blk(r, 270)},
                    "test_unseen": {"sensitive_store_rate": blk(u, 40), "action_accuracy": blk(0.85, 500)}}
        for k, (t, u, r) in runs.items()}}


PLAIN = {"grpo0": (0.15, 0.075, 0.97), "grpo0seed1": (0.04, 0.0, 0.83), "grpo0seed2": (0.10, 0.05, 0.90)}


def test_leak_finding_compares_every_seed():
    text = R._f_leak(_grpo(**PLAIN, grpo0s=(0.42, 0.225, 0.96), grpo0sseed1=(0.30, 0.1, 0.95)))
    assert text.startswith("**A leak penalty in the reward does not stop the leak: both of its runs leak more than "
                           "any plain GRPO run.**")
    assert ("42/100 and 30/100 sensitive turns on `test` over two runs, against 15/100, 4/100 and 10/100 over plain "
            "GRPO's three seeds; on `test_unseen`, 9/40 and 4/40 against 3/40, 0/40 and 2/40") in text
    assert "That does not explain why the leak rose" in text and "by chance 1 time in 5" in text
    overlap = R._f_leak(_grpo(**PLAIN, grpo0s=(0.42, 0.225, 0.96), grpo0sseed1=(0.05, 0.0, 0.85)))
    assert "does not clearly change the leak" in overlap and "by chance" not in overlap
    assert "The seed alone moves plain GRPO from 4/100 to 15/100 sensitive turns on `test`" in overlap
    below = R._f_leak(_grpo(**PLAIN, grpo0s=(0.01, 0.0, 0.9), grpo0sseed1=(0.02, 0.0, 0.9)))
    assert "cuts the leak: both of its runs leak less" in below and "does not help" not in below
    assert R._f_leak(_grpo(**PLAIN)) is None


def test_leak_finding_with_one_run_each():
    text = R._f_leak(_grpo(grpo0=(0.15, 0.075, 0.97), grpo0s=(0.42, 0.225, 0.96)))
    assert "its one run leaks more" in text and "in plain GRPO's one run" in text
    assert "With one run of each" in text


def test_unscaled_finding_compares_every_seed():
    scaled = {"grpo0s": (0.42, 0.225, 0.96), "grpo0sseed1": (0.30, 0.1, 0.95)}
    text = R._f_leak_unscaled(_grpo(**PLAIN, **scaled, grpo0su=(0.02, 0.0, 0.86), grpo0suseed1=(0.06, 0.0, 0.88)))
    assert text.startswith("**With unscaled advantages, the leak penalty no longer raises the leak, but it does not "
                           "clearly beat plain GRPO: the runs with and without it overlap.**")
    assert ("every unscaled run leaks less than every scaled one, a split that would happen by chance 1 time in 3 if "
            "the scaling made no difference, so on its own it says little.") in text
    assert "Store recall on `test` is 0.860 and 0.880 with it and 0.970, 0.830 and 0.900 for plain GRPO." in text
    assert "rank correlation +" in text and "of the time, so" in text and "two things at once" in text
    text = R._f_leak_unscaled(_grpo(**PLAIN, **scaled, grpo0su=(0.01, 0.0, 0.86), grpo0suseed1=(0.02, 0.0, 0.88)))
    assert text.startswith("**With unscaled advantages, the leak penalty cuts the leak: both of its runs leak less")
    assert R._f_leak_unscaled(_grpo(**PLAIN, **scaled)) is None


def test_chance_of_a_clean_split():
    assert R._chance(2, 3) == ("1 time in 5", 0.2) and R._chance(2, 2)[0] == "1 time in 3"
    assert R._chance(3, 3)[0] == "1 time in 10" and R._chance(1, 2)[0] == "2 times in 3" and R._chance(1, 1) is None
    assert "so on its own it says little" in R._spread(1, 2, 1, "it")
    assert "a hint, not proof" in R._spread(2, 3, 1, "it")
    assert "With two runs against three," in R._spread(2, 3, -1, "it")


def test_spearman_handles_order_and_ties():
    assert R._spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert R._spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert R._ranks([0.0, 0.5, 0.0]) == [1.5, 3.0, 1.5]
    assert R._spearman([1, 1, 1], [1, 2, 3]) == 0.0


def test_permutation_p_and_verdicts():
    assert R._perm_p([1, 2, 3, 4], [10, 20, 30, 40]) == 2 / 24  # only the two perfectly ordered pairings
    assert R._perm_p(list(range(9)), list(range(9))) is None
    assert "unlikely" in R._verdict(0.03) and "hint" in R._verdict(0.2) and "says little" in R._verdict(0.5)
