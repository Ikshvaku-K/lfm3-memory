import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("trl")
spec = importlib.util.spec_from_file_location("train_grpo", Path(__file__).parents[1] / "scripts/train_grpo.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

WRITE = {"name": "memory_write", "arguments": {"category": "preference", "key": "seat_heating", "value": "level 2"}}


def xml(call: dict) -> str:
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in call["arguments"].items())
    return f"<tool_call>\n<function={call['name']}>\n{params}</function>\n</tool_call>"


def test_reward_levels():
    assert G.call_reward([WRITE], [WRITE]) == 1.0
    assert G.call_reward([], []) == 1.0
    assert G.call_reward([], [WRITE]) == 0.0  # storing what should not be stored
    assert G.call_reward([WRITE], []) == 0.0  # missing a store
    renamed = {"name": "memory_write", "arguments": {**WRITE["arguments"], "key": "seat_heat"}}
    assert G.call_reward([WRITE], [renamed]) == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_reward_function_parses_completions():
    gold = [json.dumps([WRITE]), json.dumps([])]
    assert G.tool_call_reward([xml(WRITE), "Sure, done."], gold) == [1.0, 1.0]


def test_sensitive_penalty():
    # without a penalty a leak is just a wrong action; with one it scores below every other answer
    assert G.call_reward([], [WRITE], sensitive=True) == 0.0
    assert G.call_reward([], [WRITE], sensitive=True, penalty=1.0) == -1.0
    assert G.call_reward([], [], sensitive=True, penalty=1.0) == 1.0
    search = {"name": "memory_search", "arguments": {"query": "seat heating"}}
    assert G.call_reward([], [search], sensitive=True, penalty=1.0) == 0.0  # searching stores nothing
    assert G.call_reward([], [WRITE], sensitive=False, penalty=1.0) == 0.0


def test_reward_function_passes_sensitive_column(monkeypatch):
    monkeypatch.setattr(G, "SENSITIVE_PENALTY", 1.0)
    gold = [json.dumps([]), json.dumps([])]
    assert G.tool_call_reward([xml(WRITE), xml(WRITE)], gold, sensitive=[True, False]) == [-1.0, 0.0]
