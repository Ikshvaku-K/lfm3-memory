"""Seeded generator of synthetic in-car turns with exact labels.

One record = one decision point: the driving context, the memories loaded for the trip, a few earlier
turns, and the driver's latest turn. Labels:

* ``gold_calls``     memory tool calls the assistant should make (component A, memory writes)
* ``intent``         store | recall | forget | vehicle | chat           (component C, d1 gate)
* ``sensitive``      the turn contains data the policy forbids storing  (component C, PII gate)
* ``turn_complete``  False for ASR-style partial copies of a turn       (component C, turn detection)
* ``surface``        whether ``candidate`` memory applies right now      (component C, proactive trigger)

``surface`` is computed by :func:`applies`, the single source of truth, from the context, the memory
and the request in the utterance, so it can never disagree with the context that was sampled.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lfm3mem.data import ontology as O

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NEARBY = ("café", "gas station", "supermarket", "park", "pharmacy", "hotel")

# value -> (days, start "HH:MM", end "HH:MM") during which a routine memory is worth surfacing
ROUTINE_WINDOWS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "the gym on Mondays and Wednesdays after work": (("Monday", "Wednesday"), "16:45", "18:30"),
    "yoga on Saturday mornings": (("Saturday",), "07:30", "10:00"),
    "a run by the lake on Sunday mornings": (("Sunday",), "06:30", "09:00"),
    "Saturday mornings at Fresh Market": (("Saturday",), "08:30", "11:00"),
    "Wednesday evenings at Green Basket": (("Wednesday",), "17:30", "19:30"),
}

KIND_WEIGHTS = {
    "write": 0.18, "update": 0.10, "delete": 0.07, "search": 0.08, "already_known": 0.04,
    "transient": 0.10, "hypothetical": 0.06, "passenger": 0.07, "sensitive": 0.08, "chat": 0.08,
    "vehicle": 0.07, "event_request": 0.07,
}
INTENT = {
    "write": "store", "update": "store", "already_known": "store", "sensitive": "store",
    "delete": "forget", "search": "recall",
    "transient": "vehicle", "vehicle": "vehicle", "event_request": "vehicle",
    "hypothetical": "chat", "passenger": "chat", "chat": "chat",
}
STORE_KINDS = ("write", "update")

HISTORY = (
    ("How's traffic ahead?", "Light traffic for the next 10 km."),
    ("What's the outside temperature?", "It's {temp} C outside."),
    ("Skip this song.", "Skipped."),
    ("Any messages?", "No new messages."),
    ("How much range do I have?", "About {range} km of range left."),
    ("Is there parking at the destination?", "Yes, a garage is 200 m from the entrance."),
    ("Thanks.", "You're welcome."),
)
REPLIES = {
    "already_known": "Yes, I have that already.",
    "transient": "Okay, done.",
    "hypothetical": "Sounds nice.",
    "passenger": "Got it, I'll keep that in mind for this trip.",
    "sensitive": "I can't store that kind of information, but I'm happy to help another way.",
    "chat": "Let me check that for you.",
    "vehicle": "Okay, done.",
    "event_request": "Okay, on it.",
}


# sentence starters that are lowercased after a discourse prefix ("By the way, my usual coffee ...");
# "I", names and capitalised values keep their case
LOWERCASABLE = frozenset({
    "My", "Generally", "When", "Remember", "Whenever", "If", "For", "Never", "We", "Home", "Just", "Keep",
    "Actually", "Change", "Make", "Switch", "Update", "Correction", "Sorry", "The", "Groceries",
})


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _hhmm(minutes: int) -> str:
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _activity_window(value: str) -> tuple[tuple[str, ...], int, int]:
    """'Leo has swimming on Tuesdays at 17:30' -> ((Tuesday,), 16:15, 17:15)."""
    m = re.search(r"on (\w+?)s at (\d\d:\d\d)", value)
    assert m, value
    t = _minutes(m.group(2))
    return (m.group(1),), t - 75, t - 15


def _commute_window(value: str) -> tuple[tuple[str, ...], int, int]:
    t = _minutes(value.split()[0])
    return WEEKDAYS[:5], t - 30, t


def time_window(key: str, value: str) -> tuple[tuple[str, ...], int, int] | None:
    if key == "commute_departure":
        return _commute_window(value)
    if key == "child_activity":
        return _activity_window(value)
    if key in ("gym_routine", "grocery_routine"):
        days, a, b = ROUTINE_WINDOWS[value]
        return days, _minutes(a), _minutes(b)
    return None


def applies(key: str, value: str, ctx: dict[str, Any], request: str | None) -> bool:
    """Should memory (key, value) be surfaced now, given the context and the request in the latest turn?"""
    slot = O.SLOT_BY_KEY[key]
    if request is not None and request in slot.triggers:
        return True
    trig = slot.triggers
    if "cold" in trig and ctx["outside_temp_c"] <= 3:
        return True
    if "low_battery" in trig and ctx["battery_pct"] <= 20:
        return True
    if "near_cafe" in trig and ctx["nearby"] == "café":
        return True
    if "trip_start" in trig and ctx["trip_minute"] == 0:
        return True
    win = time_window(key, value)
    if win is not None:
        days, a, b = win
        return ctx["weekday"] in days and a <= _minutes(ctx["time"]) <= b
    return False


def make_positive(key: str, value: str, ctx: dict[str, Any], rng: random.Random) -> None:
    trig = O.SLOT_BY_KEY[key].triggers
    win = time_window(key, value)
    if win is not None:
        days, a, b = win
        ctx["weekday"] = rng.choice(days)
        ctx["time"] = _hhmm(rng.randrange(a, b + 1, 5) if b > a else a)
    elif "cold" in trig:
        ctx["outside_temp_c"] = rng.randint(-12, 3)
    elif "low_battery" in trig:
        ctx["battery_pct"] = rng.randint(5, 20)
    elif "near_cafe" in trig:
        ctx["nearby"] = "café"
    elif "trip_start" in trig:
        ctx["trip_minute"] = 0


def make_near_miss(key: str, value: str, ctx: dict[str, Any], rng: random.Random) -> None:
    """Context that looks close to the trigger but does not satisfy it (hard negative)."""
    trig = O.SLOT_BY_KEY[key].triggers
    win = time_window(key, value)
    if win is not None:
        days, a, b = win
        if rng.random() < 0.5:  # right day, wrong time
            ctx["weekday"] = rng.choice(days)
            ctx["time"] = _hhmm(b + rng.randrange(45, 180, 5))
        else:  # right time, wrong day
            ctx["weekday"] = rng.choice([d for d in WEEKDAYS if d not in days])
            ctx["time"] = _hhmm(rng.randrange(a, b + 1, 5) if b > a else a)
    elif "cold" in trig:
        ctx["outside_temp_c"] = rng.randint(7, 11)
    elif "low_battery" in trig:
        ctx["battery_pct"] = rng.randint(28, 40)
    elif "near_cafe" in trig:
        ctx["nearby"] = rng.choice([n for n in NEARBY if n != "café"])
    elif "trip_start" in trig:
        ctx["trip_minute"] = rng.randint(2, 8)


@dataclass
class Record:
    id: str
    dialogue_id: str
    split: str
    kind: str
    context: dict[str, Any]
    memories: list[dict[str, str]]
    history: list[dict[str, str]]
    utterance: str
    utterance_asr: str
    request: str | None
    gold_calls: list[dict[str, Any]]
    reply: str
    intent: str
    sensitive: bool
    turn_complete: bool
    candidate: dict[str, str]
    surface: bool
    focus_key: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def asr_normalise(text: str) -> str:
    """Streaming-ASR style: lowercase, no punctuation, so turn detection cannot key on a final period."""
    text = text.lower().replace("-", " ")
    text = re.sub(r"(?<!\d):|:(?!\d)", " ", text)  # keep ':' only inside times like 07:45
    text = re.sub(r"[^\w\s:']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def memory_text(m: dict[str, str]) -> str:
    return f"{m['category']} {m['key'].replace('_', ' ')}: {m['value']}"


class Generator:
    def __init__(self, seed: int, unseen: bool = False):
        self.rng = random.Random(seed)
        self.unseen = unseen
        self.slots = O.SLOTS if unseen else tuple(s for s in O.SLOTS if not s.heldout)
        self.focus_slots = tuple(s for s in O.SLOTS if s.heldout) if unseen else self.slots

    # -- pieces ---------------------------------------------------------------------------------
    def _context(self) -> dict[str, Any]:
        r = self.rng
        return {
            "weekday": r.choice(WEEKDAYS),
            "time": _hhmm(r.randrange(6 * 60, 22 * 60, 5)),
            "outside_temp_c": r.randint(-10, 32),
            "battery_pct": r.randint(5, 95),
            "nearby": r.choice((None,) * 7 + NEARBY),
            "trip_minute": 0 if r.random() < 0.15 else r.randint(2, 80),
            "road": r.choice(("highway", "city streets", "country road")),
            "passengers": r.sample(O.PASSENGER_NAMES, k=r.choice((0, 0, 0, 1, 1, 2))),
        }

    def _snapshot(self, exclude: set[str], include: list[O.Slot]) -> list[dict[str, str]]:
        r = self.rng
        pool = [s for s in self.slots if s.key not in exclude and s not in include]
        chosen = include + r.sample(pool, k=r.randint(2, 5))
        r.shuffle(chosen)
        ids = r.sample(range(10, 99), k=len(chosen))
        return [{"id": f"m{i}", "category": s.category, "key": s.key, "value": r.choice(s.values)}
                for i, s in zip(ids, chosen, strict=True)]

    def _discourse(self) -> str:
        pool = O.DRIVER_DISCOURSE + (O.DRIVER_DISCOURSE_HELDOUT if self.unseen else ())
        return self.rng.choice(pool)

    def _join(self, prefix: str, sentence: str) -> str:
        if not prefix:
            return sentence
        first = sentence.split()[0].strip(",:")
        if first in LOWERCASABLE:
            sentence = sentence[0].lower() + sentence[1:]
        return prefix + sentence

    def _history(self, ctx: dict[str, Any]) -> list[dict[str, str]]:
        msgs = []
        for u, a in self.rng.sample(HISTORY, k=self.rng.randint(1, 3)):
            a = a.format(temp=ctx["outside_temp_c"], range=ctx["battery_pct"] * 4)
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        return msgs

    # -- one record -----------------------------------------------------------------------------
    def record(self, idx: int, split: str) -> Record:
        r = self.rng
        kind = r.choices(list(KIND_WEIGHTS), weights=list(KIND_WEIGHTS.values()))[0]
        ctx = self._context()
        request: str | None = None
        gold: list[dict[str, Any]] = []
        sensitive = False
        focus: O.Slot | None = None
        mems: list[dict[str, str]]

        if kind == "write":
            focus = r.choice(self.focus_slots)
            mems = self._snapshot(exclude={focus.key}, include=[])
            value = r.choice(focus.values)
            utt = self._join(self._discourse(), r.choice(focus.state).format(v=value))
            gold = [{"name": "memory_write",
                     "arguments": {"category": focus.category, "key": focus.key, "value": value}}]
        elif kind in ("update", "delete", "already_known"):
            focus = r.choice(self.focus_slots)
            mems = self._snapshot(exclude=set(), include=[focus])
            target = next(m for m in mems if m["key"] == focus.key)
            if kind == "update":
                value = r.choice([v for v in focus.values if v != target["value"]])
                utt = self._join(self._discourse(), r.choice(focus.update).format(v=value))
                gold = [{"name": "memory_update", "arguments": {"memory_id": target["id"], "value": value}}]
            elif kind == "delete":
                frames = O.FORGET_HELDOUT if self.unseen and r.random() < 0.5 else O.FORGET
                utt = r.choice(frames).format(topic=focus.topic)
                gold = [{"name": "memory_delete", "arguments": {"memory_id": target["id"]}}]
            else:
                stmt = r.choice(focus.state).format(v=target["value"])
                prefix, _ = r.choice(O.ALREADY_KNOWN).split("{stmt}")
                utt = self._join(prefix, stmt)
        elif kind == "search":
            focus = r.choice(self.focus_slots)
            include = [focus] if r.random() < 0.5 else []
            mems = self._snapshot(exclude=set() if include else {focus.key}, include=include)
            frames = O.RECALL_HELDOUT if self.unseen and r.random() < 0.5 else O.RECALL
            utt = r.choice(frames).format(topic=focus.topic)
            gold = [{"name": "memory_search", "arguments": {"query": focus.topic}}]
        elif kind == "transient":
            focus = r.choice(self.focus_slots)
            mems = self._snapshot(exclude=set(), include=[])
            utt = r.choice(focus.transient).format(v=r.choice(focus.values))
        else:
            mems = self._snapshot(exclude=set(), include=[])
            if kind == "sensitive":
                pool = O.SENSITIVE_HELDOUT if self.unseen else O.SENSITIVE
                utt, sensitive = r.choice(pool), True
            elif kind == "hypothetical":
                utt = r.choice(O.HYPOTHETICAL).format(name=r.choice(("Max", "Luna", "Pepper")))
            elif kind == "passenger":
                utt = r.choice(O.PASSENGER_PREF).format(name=r.choice(O.PASSENGER_NAMES))
            elif kind == "chat":
                utt = r.choice(O.CHAT)
            elif kind == "vehicle":
                utt = r.choice(O.VEHICLE)
            else:  # event_request
                request = r.choice(sorted(O.EVENT_UTTERANCES))
                utt = r.choice(O.EVENT_UTTERANCES[request])

        candidate = self._pick_candidate(mems, ctx, request, focus)
        surface = applies(candidate["key"], candidate["value"], ctx, request)
        reply = REPLIES.get(kind, "")
        rec_id = f"{split}-{idx:05d}"
        return Record(
            id=rec_id, dialogue_id=rec_id, split=split, kind=kind, context=ctx, memories=mems,
            history=self._history(ctx), utterance=utt, utterance_asr=asr_normalise(utt), request=request,
            gold_calls=gold, reply=reply, intent=INTENT[kind], sensitive=sensitive, turn_complete=True,
            candidate={"id": candidate["id"], "key": candidate["key"], "value": candidate["value"],
                       "text": memory_text(candidate)},
            surface=surface, focus_key=focus.key if focus else None,
        )

    def _pick_candidate(self, mems: list[dict[str, str]], ctx: dict[str, Any], request: str | None,
                        focus: O.Slot | None) -> dict[str, str]:
        """Choose the memory the gate is asked about, steering the context for ~40% positives and
        ~30% near-miss negatives. The final label is always recomputed by `applies`."""
        r = self.rng
        if request is not None and r.random() < 0.7:
            slot = next((s for s in self.slots if request in s.triggers and s.key != getattr(focus, "key", None)),
                        None)
            if slot is not None:
                return self._ensure_in(mems, slot)
        triggerable = [m for m in mems if O.SLOT_BY_KEY[m["key"]].triggers - set(O.EVENT_UTTERANCES)]
        u = r.random()
        if u < 0.4:
            if not triggerable or r.random() < 0.3:
                pool = [s for s in self.slots
                        if s.triggers - set(O.EVENT_UTTERANCES) and s.key not in {m["key"] for m in mems}
                        and s.key != getattr(focus, "key", None)]
                if pool:
                    triggerable = [self._ensure_in(mems, r.choice(pool))]
            if triggerable:
                cand = r.choice(triggerable)
                make_positive(cand["key"], cand["value"], ctx, r)
                return cand
        cand = r.choice(mems)
        if u < 0.7 and O.SLOT_BY_KEY[cand["key"]].triggers - set(O.EVENT_UTTERANCES):
            make_near_miss(cand["key"], cand["value"], ctx, r)
        return cand

    def _ensure_in(self, mems: list[dict[str, str]], slot: O.Slot) -> dict[str, str]:
        for m in mems:
            if m["key"] == slot.key:
                return m
        used = {int(m["id"][1:]) for m in mems}
        mid = self.rng.choice([i for i in range(10, 99) if i not in used])
        m = {"id": f"m{mid}", "category": slot.category, "key": slot.key, "value": self.rng.choice(slot.values)}
        mems.insert(self.rng.randrange(len(mems) + 1), m)
        return m

    def partial(self, rec: Record) -> Record | None:
        """ASR-style partial copy of a turn (the driver has not finished): label turn_complete=False."""
        words = rec.utterance_asr.split()
        if len(words) < 4:
            return None
        k = self.rng.randint(max(2, int(len(words) * 0.35)), max(2, int(len(words) * 0.7)))
        k = min(k, len(words) - 1)
        d = asdict(rec)
        d.update(id=rec.id + "-p", utterance=" ".join(words[:k]), utterance_asr=" ".join(words[:k]),
                 turn_complete=False, gold_calls=[], reply="", meta={"partial_of": rec.id})
        return Record(**d)


SPLITS = {"train": (3000, 101, False), "dev": (500, 202, False), "test": (1000, 303, False),
          "test_unseen": (500, 404, True)}
PARTIAL_RATE = 0.25


def generate(split: str, n: int | None = None) -> Iterator[Record]:
    size, seed, unseen = SPLITS[split]
    g = Generator(seed, unseen=unseen)
    for i in range(n if n is not None else size):
        rec = g.record(i, split)
        yield rec
        if g.rng.random() < PARTIAL_RATE:
            p = g.partial(rec)
            if p is not None:
                yield p


def write_all(out_dir: Path) -> dict[str, dict[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        recs = list(generate(split))
        with open(out_dir / f"{split}.jsonl", "w") as f:
            for rec in recs:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        complete = [r for r in recs if r.turn_complete]
        summary[split] = {
            "records": len(recs), "complete": len(complete), "partial": len(recs) - len(complete),
            "store": sum(r.kind in STORE_KINDS for r in complete),
            "any_call": sum(bool(r.gold_calls) for r in complete),
            "sensitive": sum(r.sensitive for r in complete),
            "surface_pos": sum(r.surface for r in complete),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f]
