from dataclasses import asdict

from lfm3mem.data.generator import generate
from lfm3mem.data.prompts import GATE_QUESTIONS, INTENT_CRITERIA, gate_text
from lfm3mem.gate import baseline as BL
from lfm3mem.gate.d1 import INTENTS, parse


def test_parse_d1_answers():
    ans = {
        "surface": {"noul": 0.81},
        "turn_complete": {"noul": 0.12},
        "sensitive": {"noul": 0.03},
        "intent": {"choice": "store", "confidence": 0.7,
                   "probabilities": {"store": 0.7, "recall": 0.1, "forget": 0.05, "vehicle": 0.1, "chat": 0.05}},
    }
    p = parse(ans)
    assert p["p_surface"] == 0.81 and p["intent"] == "store"
    assert list(p["intent_probs"]) == list(INTENTS)
    assert abs(sum(p["intent_probs"].values()) - 1) < 1e-9


def test_gate_questions_cover_tasks():
    assert set(GATE_QUESTIONS) == {"surface", "intent", "turn_complete", "sensitive"}
    assert tuple(GATE_QUESTIONS["intent"]["criteria"]) == tuple(INTENT_CRITERIA) == INTENTS


def test_task_rows_and_labels():
    recs = [asdict(r) for r in generate("dev", 80)]
    full = BL.task_rows(recs, "turn_complete")
    comp = BL.task_rows(recs, "surface")
    assert len(full) == len(recs) > len(comp)
    assert all(r["turn_complete"] for r in comp)
    r = comp[0]
    assert BL.task_label(r, "intent") in INTENTS
    assert BL.task_label(r, "surface") in (0, 1)
    assert BL.task_text(r, "surface") == gate_text(r)
    assert BL.task_text(r, "sensitive") == r["utterance_asr"]
