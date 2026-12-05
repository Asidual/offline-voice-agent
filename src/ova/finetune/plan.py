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
}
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


def plan_cells(n: int, seed: int) -> list[Cell]:
    """`n` dialogue specs. Every feature appears about equally often; 2-3 features per dialogue."""
    rng = random.Random(seed)
    names = list(FEATURES)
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
