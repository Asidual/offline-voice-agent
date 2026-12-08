"""What each training dialogue should contain: a seeded mix of features, lengths, languages and styles."""

from __future__ import annotations

import random
from dataclasses import dataclass

# Feature -> what the writer is asked to include (plain instructions; the output rules come from the runtime).
FEATURES: dict[str, str] = {
    "status": "the driver asks for something only the car knows (fuel, range, tyre pressure, outside temperature, "
    "the time, the weather here or at the destination, how far is left, when they arrive): the assistant calls "
    "get_vehicle_status with the right field",
    "action": "direct commands: volume, fan, temperature, new music or podcasts, navigation to a new place",
    "confirm_yes": "a temperature, fan or phone-call request; the car asks for confirmation and the driver's next "
    "line is only a yes (reply null)",
    "confirm_no": "a temperature, fan or phone-call request; the car asks for confirmation and the driver's next "
    "line is only a no (reply null)",
    "confirm_change": "a temperature, fan or phone-call request; the car asks for confirmation and the driver answers "
    "with a change instead of a plain yes or no (for example a different value or person): the assistant calls "
    "again with the new value",
    "history": "a later line only makes sense with an earlier one (a bit warmer, turn it back down, what was that "
    "again, where was I going): the assistant uses the conversation; when the answer is already in it, it answers "
    "without a call",
    "preference": "the driver states a lasting personal preference (the assistant remembers it as a short fact), and "
    "a later line relies on it (my usual, the way I like it): the assistant uses the remembered value",
    "out_of_scope": "the driver asks for something an in-car assistant does not do (trivia, jokes, homework, "
    "recipes, writing, coding, opinions): in_scope false",
    "media_control": "controlling what is already playing (pause, resume, skip, previous, stop: set_media) next to "
    "asking for something new to play (play_media)",
    "trip_vs_new": "questions about the current trip (progress, arrival time, weather at the destination: "
    "get_vehicle_status) next to a request to go somewhere new (navigate_to)",
    "unclear": "an unclear or incomplete request: the assistant asks one short question without a call, then the "
    "driver clarifies and the assistant acts",
    # v2 (spec 2026-12-08 car state and LoRA v2): aimed at the live sessions' errors, without quoting them.
    "car_state": "the driver asks about the car itself right now: how warm the cabin is set, the fan, what is "
    "playing or how loud, how fast the car is going: the assistant calls get_vehicle_status with climate, media or "
    "speed_kmh and answers from the result",
    "trip_calls": "questions about the trip in progress, including short or vague ones about the car's position, its "
    "heading or what is left: the assistant calls get_vehicle_status (trip_progress or trip_eta) every time, even "
    "when an earlier answer is in the conversation, because the car has moved; when no destination is set the call "
    "fails and the assistant says there is no destination",
    "remember_honest": "the driver asks the assistant to keep something in mind for later, in varied words (keep it, "
    "store it, make a note, as a preference): the assistant sets remember to a short fact and says so; a reply "
    "without remember never claims that something was saved or noted",
    "no_invented_targets": "the driver asks to call someone or to drive somewhere without saying who or where, or "
    "with a word that is no name or place: the assistant asks one short question and makes no call; when the "
    "driver gives a name or a place, the call uses exactly those words and never a different or longer one",
    "fresh_reply": "after the assistant could not do something (an error, a refusal, a cancelled request), the "
    "driver asks for something new: the assistant answers the new request on its own terms and does not repeat its "
    "previous reply",
}
NEW_FEATURES: tuple[str, ...] = ("car_state", "trip_calls", "remember_honest", "no_invented_targets", "fresh_reply")
STYLES = [
    "terse, few words",
    "polite and complete sentences",
    "chatty, adds context about the drive",
    "a bit stressed, in a hurry",
    "casual, with spoken fillers",
    "numbers spoken as words (twenty-one, three)",
]
IT_SHARE = 0.15


@dataclass(frozen=True)
class Cell:
    index: int
    features: tuple[str, ...]
    n_turns: int
    lang: str  # "en" | "it"
    style: str
    seed: int


def plan_cells(n: int, seed: int, weights: dict[str, int] | None = None) -> list[Cell]:
    """`n` dialogue specs, 2-3 features per dialogue. Every feature appears about equally often, or, with
    `weights`, in proportion to its weight (absent: 1)."""
    rng = random.Random(seed)
    names = list(FEATURES) if weights is None else [f for f in FEATURES for _ in range(weights.get(f, 1))]
    pool: list[str] = []
    cells = []
    for i in range(n):
        k = rng.choice([2, 2, 3])
        picked: list[str] = []
        while len(picked) < k:
            if not pool:
                pool = names[:]
                rng.shuffle(pool)
            f = pool.pop()
            if f not in picked:
                picked.append(f)
        n_turns = rng.randint(max(3, k + 1), 8)
        lang = "it" if rng.random() < IT_SHARE else "en"
        cells.append(Cell(i, tuple(picked), n_turns, lang, rng.choice(STYLES), rng.randrange(2**31)))
    return cells
