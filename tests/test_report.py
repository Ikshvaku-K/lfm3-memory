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


def test_markers_are_replaced_even_when_empty(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("a\n<!-- data:start -->\n<!-- data:end -->\nb\n")
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "SECTIONS", {"data": lambda: "TABLE"})
    R.main()
    R.main()  # idempotent
    assert readme.read_text() == "a\n<!-- data:start -->\nTABLE\n<!-- data:end -->\nb\n"
