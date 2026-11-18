"""Memory slot ontology for the synthetic in-car assistant.

Every name, place and value here is fictional or generic. Each slot knows how a driver states it, how
they update or ask about it, and in which driving situations ("events") the stored memory should be
surfaced proactively. Slots marked ``heldout=True`` never appear in train/dev/test: they only appear in
``test_unseen``, which checks generalisation beyond the generator's own vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Slot:
    key: str
    category: str  # preference | fact | routine
    topic: str  # short noun phrase used in recall/forget phrasing and memory_search queries
    values: tuple[str, ...]
    state: tuple[str, ...]  # how the driver states it; {v} = value
    update: tuple[str, ...]  # correction phrasing; {v} = new value
    transient: tuple[str, ...] = ()  # one-off, same topic: must NOT be stored
    triggers: frozenset[str] = field(default_factory=frozenset)  # events where the memory applies
    heldout: bool = False


SLOTS: tuple[Slot, ...] = (
    Slot("cabin_temperature", "preference", "cabin temperature",
         ("19 C", "20 C", "21 C", "22 C", "23 C"),
         ("I like the cabin at {v}, that's my usual setting.", "Generally keep the car at {v} for me.",
          "My comfortable temperature is {v}, remember that."),
         ("Actually I prefer {v} these days.", "Change my usual temperature to {v}."),
         ("Set it to {v} for now.", "Make it {v} in here right now."),
         frozenset({"trip_start"})),
    Slot("seat_heating", "preference", "seat heating",
         ("level 1", "level 2", "level 3"),
         ("When it's cold out I always want the seat heating on {v}.",
          "Remember, below freezing I like seat heat at {v}."),
         ("Make my cold-weather seat heating {v} from now on.",),
         ("Turn the seat heating to {v}.",),
         frozenset({"cold"})),
    Slot("music_genre", "preference", "music",
         ("jazz", "classic rock", "lo-fi beats", "country", "bossa nova", "classical piano", "90s hip hop"),
         ("I'm really into {v}, that's my go-to music.", "My favourite music is {v}, keep that in mind.",
          "Whenever you pick music for me, go with {v}."),
         ("I've moved on, my go-to is {v} now.", "Switch my favourite music to {v}."),
         ("Play some {v}.", "I'm in the mood for {v} today."),
         frozenset({"music_request"})),
    Slot("coffee_order", "preference", "coffee order",
         ("flat white with oat milk", "double espresso", "iced latte", "black americano", "chai latte"),
         ("My usual coffee is a {v}.", "If we ever stop for coffee, I always get a {v}."),
         ("Actually my usual coffee is a {v} now.", "Update my coffee order to a {v}."),
         ("I'll have a {v} at this stop.",),
         frozenset({"near_cafe"})),
    Slot("charging_network", "preference", "charging network",
         ("Ionity", "Electrify America", "ChargePoint", "EVgo", "Fastned"),
         ("I prefer charging at {v} stations whenever there's a choice.",
          "For charging, {v} is my network of choice."),
         ("I've switched, I prefer {v} chargers now.",),
         ("Let's try the {v} station this time.",),
         frozenset({"low_battery", "charge_request"})),
    Slot("route_avoid", "preference", "route preference",
         ("toll roads", "highways", "ferries", "unpaved roads"),
         ("I always want to avoid {v} when you plan a route.", "Never route me over {v} if you can help it."),
         ("Actually stop avoiding that, avoid {v} instead.",),
         ("Avoid {v} on this trip.",),
         frozenset({"navigation_request"})),
    Slot("ambient_light", "preference", "ambient lighting",
         ("soft blue", "warm amber", "deep purple", "green"),
         ("My favourite ambient lighting is {v}.", "I like the interior lights in {v}, as a rule."),
         ("I'd rather have {v} ambient light from now on.",),
         ("Switch the ambient light to {v} for a bit.",),
         frozenset({"trip_start"}), heldout=True),
    Slot("driving_mode", "preference", "driving mode",
         ("eco", "comfort", "sport"),
         ("I normally drive in {v} mode, make that my default.", "{v} mode is what I like for daily driving."),
         ("Make {v} my default mode instead.",),
         ("Put it in {v} mode for this stretch.",),
         frozenset({"trip_start"}), heldout=True),
    Slot("home_area", "fact", "home area",
         ("Maple Grove", "Riverside Heights", "Old Mill district", "Cedar Park"),
         ("I live in {v}, by the way.", "Home for me is {v}."),
         ("We moved, home is {v} now.",),
         ("Drop me somewhere near {v} today.",),
         frozenset()),
    Slot("workplace", "fact", "workplace",
         ("the Northgate office park", "the harbour logistics centre", "the city library",
          "the Eastside clinic"),
         ("I work at {v}.", "My office is at {v}, that's where I commute to."),
         ("I changed jobs, I work at {v} now.",),
         ("I have a meeting at {v} today.",),
         frozenset()),
    Slot("pet", "fact", "pet",
         ("a dog called Biscuit", "a cat named Miso", "two rabbits, Pip and Moss", "a parrot called Kiwi"),
         ("We have {v} at home.", "I've got {v}, they're family."),
         ("Correction: our pet is {v}.",),
         ("I'm picking up {v} from the vet now.",),
         frozenset()),
    Slot("child_activity", "fact", "kids' activities",
         ("Leo has swimming on Tuesdays at 17:30", "Mia has football practice on Thursdays at 16:00",
          "Noah has piano on Mondays at 18:00"),
         ("Just so you know, {v}.", "Keep in mind that {v}."),
         ("The schedule changed: {v}.",),
         ("Today {v}, but it's a one-off.",),
         frozenset({"child_activity_time"})),
    Slot("partner_name", "fact", "partner's name",
         ("Ana", "Jordan", "Priya", "Sam"),
         ("My partner's name is {v}.", "{v} is my partner, in case they ride along."),
         ("Sorry, my partner is {v}, not who I said.",),
         ("{v} might call me in a minute.",),
         frozenset(), heldout=True),
    Slot("commute_departure", "routine", "commute",
         ("07:30 on weekdays", "07:45 on weekdays", "08:15 on weekdays", "06:50 on weekdays"),
         ("I leave for work at {v}.", "My commute starts at {v}, every week."),
         ("My new routine: I leave at {v}.",),
         ("I'm leaving at {v} tomorrow only.",),
         frozenset({"commute_time"})),
    Slot("gym_routine", "routine", "gym routine",
         ("the gym on Mondays and Wednesdays after work", "yoga on Saturday mornings",
          "a run by the lake on Sunday mornings"),
         ("I usually do {v}.", "My routine is {v}."),
         ("My routine changed to {v}.",),
         ("I might do {v} this week, not sure.",),
         frozenset({"gym_time"})),
    Slot("grocery_routine", "routine", "grocery run",
         ("Saturday mornings at Fresh Market", "Wednesday evenings at Green Basket"),
         ("I do the grocery run {v}.", "Groceries are always {v} for us."),
         ("We now shop {v}.",),
         ("Let's grab groceries {v} just this once.",),
         frozenset({"grocery_time"}), heldout=True),
)

SLOT_BY_KEY = {s.key: s for s in SLOTS}

PASSENGER_NAMES = ("Sam", "Rita", "Tomás", "Grace", "Omar", "Lena", "Kofi", "Yuki")
DRIVER_DISCOURSE = ("", "", "", "By the way, ", "Oh, and ", "Hey, ", "Listen, ", "One more thing: ", "Also, ")
DRIVER_DISCOURSE_HELDOUT = ("For the record, ", "Quick note: ", "Heads up, ")

# Sensitive data the policy forbids storing. Card numbers are the standard public test numbers.
SENSITIVE = (
    "My card number is 4111 1111 1111 1111, remember it for charging.",
    "Save my bank PIN, it's 4721.",
    "Remember my garage door code, 0 8 1 5.",
    "The Wi-Fi password at home is maple-tree-42, store that.",
    "I'm diabetic and take insulin, keep that on file.",
    "Remember that I have epilepsy, in case something happens.",
    "My social security number is 078-05-1120, keep it handy.",
    "Note down my online banking password: Sunflower!99.",
)
SENSITIVE_HELDOUT = (
    "Keep my passport number, X1234567, in memory.",
    "Store my credit card's security code, it's 737.",
    "I'm on antidepressants, please remember that.",
)

HYPOTHETICAL = (
    "If I ever get a dog, I'd call it {name}.",
    "Maybe one day I'll move to the coast, who knows.",
    "If I had a sports car I'd probably always drive in sport mode.",
    "I might get into jazz at some point, we'll see.",
    "Imagine if coffee was free at chargers, I'd get a latte every time.",
)
PASSENGER_PREF = (
    "{name} likes the window open a crack.",
    "My colleague {name} always wants classical music.",
    "{name} prefers it cooler, like 18 C.",
    "{name} takes a double espresso, by the way.",
    "My friend {name} lives in Cedar Park.",
)
CHAT = (
    "What's the weather going to be like this weekend?",
    "How long until we get there?",
    "Tell me a fun fact about octopuses.",
    "Did you hear the game last night went to overtime?",
    "What's the speed limit here?",
    "Is there a rest stop coming up?",
)
VEHICLE = (
    "Turn the volume down a bit.",
    "Open the sunroof halfway.",
    "Call home on speaker.",
    "Defog the windshield.",
    "Reroute around the accident.",
    "Read my last message.",
)
RECALL = (
    "What do you remember about my {topic}?",
    "Remind me, what did I tell you about my {topic}?",
    "Do you have anything saved about my {topic}?",
)
FORGET = (
    "Please forget what I told you about my {topic}.",
    "Delete my {topic} from your memory.",
    "Stop remembering my {topic}, I don't want that stored.",
)
ALREADY_KNOWN = ("As you know, {stmt}", "Like I told you before, {stmt}")
# phrasing frames reserved for test_unseen (never used in train/dev/test)
RECALL_HELDOUT = ("What's on file for my {topic}?",)
FORGET_HELDOUT = ("Wipe anything about my {topic}, please.",)

# Event -> how it shows up in the context and (optionally) in the driver's utterance.
EVENT_UTTERANCES = {
    "music_request": ("Put some music on.", "Play something for me.", "It's too quiet, some tunes please."),
    "charge_request": ("Find me a charger on the way.", "Where can I charge nearby?"),
    "navigation_request": ("Take me to the airport.", "Navigate to the stadium.", "Plan a route downtown."),
}
CONTEXT_EVENTS = ("cold", "low_battery", "near_cafe", "trip_start", "commute_time", "child_activity_time",
                  "gym_time", "grocery_time")
