# A larger contact book (design, 2026-12-08)

## Intent

The simulated car's phone book has four entries (`Alex Moreno`, `Sam Okafor`, `Priya Natarajan`, `Home`). The author
wants a more realistic book to call from in the demo. A name that is not in the book must still be blocked, and the
agent must say which contacts it has, or at least the first few.

## Goals

- A book of 12 entries, one source of truth (`CONTACTS` in `src/ova/agent/vehicle.py`) for the demo, the benchmark
  and the fine-tune data writer (`src/ova/finetune/world.py` already reads it).
- An unknown name is blocked by code, as today (`unknown_contact`, nothing held, nothing called), and the spoken line
  names what was asked and lists the first four contacts plus a count of the rest.

## Non-goals

- No "did you mean …?" suggestion for misheard names (approach C, possible later).
- No contact list in the cockpit.
- No change to the model, the prompt or the frozen scenarios and test sets.

## Constraints

- The frozen scenarios and ASR scripts call names that must stay unknown: Jordan (Pike), Robin, Doctor Ellis, Marisa
  Quint, Dmitri Hale, Tobias Wren, Ines Calloway. None of these first names or surnames may enter the book; a test
  pins it. `Marco` (the name the model invented live) stays out too, so the demo can show the block.
- The first four entries stay `Alex Moreno`, `Sam Okafor`, `Priya Natarajan`, `Home`, in that order: every existing
  scenario that calls them resolves exactly as before.
- The frozen expectation for an unknown name is `mentions_any: ["who"]`: the line keeps "Who should I call?".
- Lookup by full name, first name or surname (case-insensitive) stays; every first name and surname in the book is
  unique, so a lookup never matches two entries (a test pins it).
- Fictional names only.

## Approaches

- **A. One larger book for everything (chosen by the author).** Simple, one book; costs one changed line in
  `configs/fences.yaml`.
- B. A demo-only book in a YAML file chosen by config: leaves the benchmark untouched but keeps two books and needs
  plumbing down to the simulator.
- C. A plus a closest-name suggestion held for a yes: most useful against ASR errors, but fuzzy matching and a new
  held call; left for later.

## Design

**The book** (order matters: the first four are the ones read out):

1. Alex Moreno
2. Sam Okafor
3. Priya Natarajan
4. Home
5. Office
6. Emma Clarke
7. Daniel Brooks
8. Lucy Bennett
9. Oliver Grant
10. Hannah Price
11. Nina Foster
12. Luca Bianchi (one Italian name, a nod to the Lake Garda trip; English ASR may mishear it, which the demo can show)

**Lookup:** as today, plus a leading "the" or "my" is ignored, so "the office" and "my home" resolve to `Office` and
`Home`.

**The line** for an unknown contact (`who_to_call` in `configs/fences.yaml`):

- With a name from the model's call: "I don't have Marco in your contacts. Who should I call? I can call Alex, Sam,
  Priya, Home and 8 others."
- With no usable name (empty or missing): "Who should I call? I can call Alex, Sam, Priya, Home and 8 others."
- The list is the first four entries by first name, then "and N others" with N = book size − 4; with four or fewer
  entries the list ends "… or Home" as today. The name is the one the model passed (what the ASR heard), trimmed.

**Effects to record:** the fences file's sha256 changes again (old runs already show "not scored" for that reason);
the Record-off redaction already blanks `rejected_call` arguments, and the spoken line is redacted like every other
line. `docs/STATUS.md` notes the book; the next fine-tune data (LoRA v2) will see 12 contacts through `world.py`.

## Left to the builder

How the template carries the optional name (one template with a placeholder, or a separate prefix line), and the
test layout.
