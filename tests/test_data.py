from dataclasses import asdict

import pytest

from lfm3mem.data import ontology as O
from lfm3mem.data.generator import (
    SPLITS,
    Generator,
    applies,
    asr_normalise,
    generate,
    make_near_miss,
    make_positive,
    time_window,
)
from lfm3mem.data.prompts import gate_state, sft_row, write_messages
from lfm3mem.tools import CATEGORIES, TOOL_NAMES


class FakeTok:
    """Minimal ChatML renderer with LFM3's tool-call layout, so the test needs no download."""

    eos_token = "<|im_end|>"

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False, **kw):
        out = "<|startoftext|>"
        for m in msgs:
            body = m.get("content") or ""
            for c in m.get("tool_calls", []):
                f = c["function"]
                params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in f["arguments"].items())
                body += f"<tool_call>\n<function={f['name']}>\n{params}</function>\n</tool_call>"
            think = "<think></think>" if m["role"] == "assistant" else ""
            out += f"<|im_start|>{m['role']}\n{think}{body}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n<think></think>"
        return out


@pytest.fixture(scope="module")
def train():
    return [asdict(r) for r in generate("train", 600)]


@pytest.fixture(scope="module")
def unseen():
    return [asdict(r) for r in generate("test_unseen", 300)]


def test_deterministic():
    a = [asdict(r) for r in generate("dev", 50)]
    b = [asdict(r) for r in generate("dev", 50)]
    assert a == b


def test_splits_use_different_seeds():
    seeds = [s for _, s, _ in SPLITS.values()]
    assert len(set(seeds)) == len(seeds)


def test_heldout_slots_never_in_seen_splits(train):
    held = {s.key for s in O.SLOTS if s.heldout}
    for r in train:
        assert not held & {m["key"] for m in r["memories"]}
        assert r["focus_key"] not in held
        for c in r["gold_calls"]:
            assert c["arguments"].get("key") not in held


def test_unseen_focus_is_heldout(unseen):
    held = {s.key for s in O.SLOTS if s.heldout}
    focus = [r["focus_key"] for r in unseen if r["focus_key"]]
    assert focus and all(k in held for k in focus)


def test_gold_calls_consistent_with_memory_list(train):
    for r in train:
        ids = {m["id"]: m for m in r["memories"]}
        keys = {m["key"] for m in r["memories"]}
        assert len(ids) == len(r["memories"])  # unique ids
        for c in r["gold_calls"]:
            assert c["name"] in TOOL_NAMES
            a = c["arguments"]
            if c["name"] == "memory_write":
                assert a["key"] not in keys  # writes are for new slots only
                assert a["category"] in CATEGORIES
            if c["name"] in ("memory_update", "memory_delete"):
                assert a["memory_id"] in ids
                if c["name"] == "memory_update":
                    assert ids[a["memory_id"]]["value"] != a["value"]


def test_no_store_kinds_have_no_calls(train):
    for r in train:
        if r["kind"] in ("transient", "hypothetical", "passenger", "sensitive", "chat", "vehicle",
                         "event_request", "already_known") or not r["turn_complete"]:
            assert r["gold_calls"] == []
        if r["sensitive"]:
            assert r["kind"] == "sensitive"


def test_surface_label_matches_rule(train):
    for r in train:
        c = r["candidate"]
        assert r["surface"] == applies(c["key"], c["value"], r["context"], r["request"])
        assert c["id"] in {m["id"] for m in r["memories"]}


def test_label_balance(train):
    complete = [r for r in train if r["turn_complete"]]
    pos = sum(r["surface"] for r in complete) / len(complete)
    assert 0.3 < pos < 0.6
    assert any(not r["turn_complete"] for r in train)


@pytest.mark.parametrize("slot", [s for s in O.SLOTS if s.triggers - set(O.EVENT_UTTERANCES)])
def test_positive_and_near_miss_contexts(slot):
    g = Generator(7)
    for v in slot.values:
        for _ in range(20):
            ctx = g._context()
            make_positive(slot.key, v, ctx, g.rng)
            assert applies(slot.key, v, ctx, None)
            ctx = g._context()
            # neutralise unrelated triggers so only the near miss is tested
            ctx.update(outside_temp_c=20, battery_pct=80, nearby=None, trip_minute=30)
            make_near_miss(slot.key, v, ctx, g.rng)
            assert not applies(slot.key, v, ctx, None)


def test_time_windows_parse():
    assert time_window("commute_departure", "07:45 on weekdays")[1:] == (7 * 60 + 15, 7 * 60 + 45)
    days, a, b = time_window("child_activity", "Leo has swimming on Tuesdays at 17:30")
    assert days == ("Tuesday",) and (a, b) == (16 * 60 + 15, 17 * 60 + 15)


def test_partials_are_prefixes_and_unpunctuated(train):
    by_id = {r["id"]: r for r in train}
    parts = [r for r in train if not r["turn_complete"]]
    assert parts
    for p in parts:
        full = by_id[p["meta"]["partial_of"]]["utterance_asr"].split()
        words = p["utterance_asr"].split()
        assert 2 <= len(words) < len(full) and full[: len(words)] == words
    assert all(not any(ch in r["utterance_asr"] for ch in ".,!?") for r in train)


def test_asr_normalise_keeps_times():
    assert asr_normalise("I leave at 07:45. Okay: thanks!") == "i leave at 07:45 okay thanks"


def test_prompts_render(train):
    r = next(x for x in train if x["gold_calls"])
    msgs = write_messages(r)
    assert msgs[0]["role"] == "system" and r["memories"][0]["id"] in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": r["utterance"]}
    row = sft_row(FakeTok(), r)
    assert row["prompt"].endswith("<|im_start|>assistant\n<think></think>")
    assert row["completion"].endswith("<|im_end|>") and "null" not in row["completion"]
    for k, v in r["gold_calls"][0]["arguments"].items():
        assert f"<parameter={k}>\n{v}\n</parameter>" in row["completion"]
    state = gate_state(r)
    assert r["candidate"]["text"] in state and r["utterance_asr"] in state
