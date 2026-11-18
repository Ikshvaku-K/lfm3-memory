"""Synthetic per-car memory banks for the retrieval evaluation (component B).

Each car holds its driver's semantic memories (one per slot) plus ~3 months of episodic trip logs
(charging sessions, café stops, trips, parking, calls, songs, errands). Queries are phrased differently
from the stored text and each one identifies exactly one memory in its car's bank; banks contain many
same-type distractors (other charging sessions, other trips to the same area ...).
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass

from lfm3mem.data import ontology as O
from lfm3mem.data.generator import memory_text

AREAS = ("Cedar Park", "Riverside Heights", "Maple Grove", "Old Mill district", "Harbourside", "Westfield",
         "Lakeview", "Stonebridge")
NETWORKS = ("Ionity", "Electrify America", "ChargePoint", "EVgo", "Fastned")
CAFES = ("Bean There", "Grindhouse", "Copper Kettle", "Little Owl", "Daily Grind")
DRINKS = ("flat white", "cappuccino", "iced latte", "cortado", "hot chocolate")
VERDICTS = ("excellent", "too bitter", "lukewarm", "great value", "overpriced")
DESTINATIONS = ("the airport", "the stadium", "the dentist", "the farmers market", "the climbing gym",
                "the conference centre", "the vet", "the cinema", "the hardware store", "the beach car park")
GARAGES = ("Central", "Plaza", "Riverside", "North Gate")
SONGS = (("Paper Lanterns", "The Quiet Hours"), ("Northbound", "Lumen"), ("Glass Harbour", "Mira Vale"),
         ("Slow Orbit", "Twin Pines"), ("Copper Sky", "The Low Tides"))
CONTACTS = ("Ana", "Jordan", "Priya", "Sam", "the plumber", "the school office", "Grandma")
ERRANDS = (("batteries", "the hardware store"), ("dog food", "the pet shop"), ("birthday candles", "the bakery"),
           ("printer ink", "the office supply store"), ("sunscreen", "the pharmacy"))

SEMANTIC_QUERIES = {
    "cabin_temperature": "what temperature do I like in the car",
    "seat_heating": "how warm do I want my seat when it's freezing",
    "music_genre": "what kind of songs do I like to listen to",
    "coffee_order": "what drink do I usually order at cafés",
    "charging_network": "which charging company do I prefer",
    "route_avoid": "what should navigation steer clear of for me",
    "ambient_light": "what colour do I like the interior lighting",
    "driving_mode": "which drive setting is my default",
    "home_area": "which neighbourhood do I live in",
    "workplace": "where is my job",
    "pet": "what animal do we have at home",
    "child_activity": "when is my kid's weekly class",
    "partner_name": "what is my partner called",
    "commute_departure": "what time do I set off to the office",
    "gym_routine": "when do I exercise",
    "grocery_routine": "when do we buy food for the week",
}


@dataclass(frozen=True)
class Memory:
    id: str
    car: str
    kind: str
    text: str
    attrs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Query:
    car: str
    text: str
    gold: str
    kind: str


def _date(day: dt.date) -> str:
    return f"{day.day} {day:%B %Y} ({day:%A})"


def build_car(car: str, rng: random.Random, n_episodes: int = 130) -> tuple[list[Memory], list[Query]]:
    mems: list[Memory] = []
    for s in O.SLOTS:
        m = {"category": s.category, "key": s.key, "value": rng.choice(s.values)}
        mems.append(Memory(f"{car}-s-{s.key}", car, "semantic", memory_text(m), (("slot", s.key),)))
    start = dt.date(2026, 8, 1)
    for i in range(n_episodes):
        day = start + dt.timedelta(days=rng.randrange(0, 92))
        kind = rng.choice(("charge", "cafe", "trip", "parking", "call", "song", "errand"))
        area, dest = rng.choice(AREAS), rng.choice(DESTINATIONS)
        if kind == "charge":
            net, mins, kwh = rng.choice(NETWORKS), rng.randint(14, 55), rng.randint(12, 60)
            text = (f"{_date(day)}: charged at a {net} station in {area}, {mins} minutes, {kwh} kWh, "
                    f"cost {kwh * 0.49:.2f} EUR.")
            attrs = (("area", area), ("month", f"{day:%B}"), ("network", net))
        elif kind == "cafe":
            cafe, drink, verdict = rng.choice(CAFES), rng.choice(DRINKS), rng.choice(VERDICTS)
            text = f"{_date(day)}: coffee stop at {cafe} in {area}; the driver said the {drink} was {verdict}."
            attrs = (("cafe", cafe), ("area", area))
        elif kind == "trip":
            text = (f"{_date(day)}: drove to {dest} in {area}, {rng.randint(4, 80)} km, "
                    f"arrived at {rng.randint(7, 21):02d}:{rng.choice((0, 15, 30, 45)):02d}.")
            attrs = (("dest", dest), ("area", area), ("month", f"{day:%B}"))
        elif kind == "parking":
            text = (f"{_date(day)}: parked on level {rng.randint(-3, 5)} of the {rng.choice(GARAGES)} garage "
                    f"next to {dest}.")
            attrs = (("dest", dest), ("month", f"{day:%B}"))
        elif kind == "call":
            who = rng.choice(CONTACTS)
            text = f"{_date(day)}: phoned {who} while driving to {dest}."
            attrs = (("dest", dest), ("who", who))
        elif kind == "song":
            song, artist = rng.choice(SONGS)
            text = f"{_date(day)}: the driver liked '{song}' by {artist} on the way to {dest}."
            attrs = (("dest", dest), ("artist", artist))
        else:
            item, store = rng.choice(ERRANDS)
            text = f"{_date(day)}: the driver asked to be reminded to pick up {item} at {store} in {area}."
            attrs = (("store", store), ("area", area))
        mems.append(Memory(f"{car}-e-{i:03d}", car, kind, text, attrs))
    return mems, _queries(car, mems, rng)


def _queries(car: str, mems: list[Memory], rng: random.Random) -> list[Query]:
    """Queries that pin down exactly one memory by the attributes they mention."""
    out: list[Query] = []
    by_kind: dict[str, list[Memory]] = {}
    for m in mems:
        by_kind.setdefault(m.kind, []).append(m)

    def unique(m: Memory, keys: tuple[str, ...]) -> bool:
        a = dict(m.attrs)
        return sum(all(dict(o.attrs).get(k) == a[k] for k in keys) for o in by_kind[m.kind]) == 1

    for m in mems:
        a = dict(m.attrs)
        if m.kind == "semantic":
            q = SEMANTIC_QUERIES[a["slot"]]
        elif m.kind == "charge" and unique(m, ("area", "month")):
            q = rng.choice((f"how long was my charging session around {a['area']} in {a['month']}",
                            f"what did charging near {a['area']} cost me back in {a['month']}"))
        elif m.kind == "cafe" and unique(m, ("cafe", "area")):
            q = f"what did I think of my drink at {a['cafe']} over in {a['area']}"
        elif m.kind == "trip" and unique(m, ("dest", "month")):
            q = f"what time did I reach {a['dest']} in {a['month']}"
        elif m.kind == "parking" and unique(m, ("dest", "month")):
            q = f"which floor did I leave the car on at {a['dest']} in {a['month']}"
        elif m.kind == "call" and unique(m, ("dest", "who")):
            q = f"when did I ring {a['who']} on a drive to {a['dest']}"
        elif m.kind == "song" and unique(m, ("dest", "artist")):
            q = f"which {a['artist']} track did I enjoy heading to {a['dest']}"
        elif m.kind == "errand" and unique(m, ("store", "area")):
            q = f"what was I supposed to buy at {a['store']} in {a['area']}"
        else:
            continue
        out.append(Query(car, q, m.id, m.kind))
    sem = [q for q in out if q.kind == "semantic"]
    epi = [q for q in out if q.kind != "semantic"]
    return rng.sample(sem, k=min(4, len(sem))) + rng.sample(epi, k=min(8, len(epi)))


def build(split: str) -> tuple[list[Memory], list[Query]]:
    n_cars, seed = {"dev": (15, 11), "test": (45, 22)}[split]
    rng = random.Random(seed)
    mems, qs = [], []
    for c in range(n_cars):
        m, q = build_car(f"{split}{c:02d}", rng)
        mems += m
        qs += q
    return mems, qs
