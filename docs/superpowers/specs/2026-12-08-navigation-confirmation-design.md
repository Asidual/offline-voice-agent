# Navigation held for a yes in the live demo — design

Date: 2026-12-08. Author's decision in the conversation after the third live session.

## Why

In the author's third live session (`data/sessions/20261208-175201`, git-ignored) the English ASR turned
spoken destinations into "Twitch", "lecture" and "Lagudi Garda", and the agent started navigating to each at
once: `navigate_to` is the one action that changes the car without asking. The model also repeated the previous
`navigate_to` on replies that asked for nothing ("Yeah, you.", "That means it now"). A held call turns both
into a question the driver can refuse.

## Goals

- In the live demo every `navigate_to` is held for a yes, exactly like `set_temperature`, `set_fan` and
  `call_contact` (spec 2026-12-03, approach A: code-gated): the agent says the question, a whole-utterance yes
  runs exactly the held call, a whole-utterance no cancels it, anything else drops it and the dropped line is
  said after the reply (spec 2026-12-08 live-session fixes).
- The cockpit shows a held navigation in the held style on the Trip tile and a notice when it is dropped.

## Non-goals

- Benchmarks and fine-tune data do not change: frozen suites (`suite-en`, `suite-it`) expect `navigate_to` to
  run at once, and published numbers must stay comparable. The hold is a demo setting.
- No fuzzy matching of misheard place names, no ASR confidence threshold.
- No change to the system prompt or the model.

## Approaches

1. **Always hold `navigate_to` (chosen by the author).** Simple and predictable for the driver; costs one "yes"
   turn (about 100 ms, no LLM call) per navigation.
2. Hold only destinations off the route. Rejected: the route has four places (Verona, Peschiera del Garda,
   Salò, Riva del Garda), so almost every realistic destination (Home, a station, a car park, an address) is off
   it; the driver could not predict which requests ask.
3. Add `navigate_to` to `confirm.gated` in `configs/fences.yaml`. Rejected: that file is shared with the bench,
   the scorer and the fine-tune writer, so the frozen suites would score differently.

## Design

- **Lines** (`configs/fences.yaml`, `confirm.lines`, required like the other gated functions' lines):
  - `confirm_navigate`: "I'll navigate to {destination}. Shall I go ahead?"
  - `done_navigate`: "Navigating to {destination}."
  - `dropped_navigate`: "I haven't changed the destination."
- **Setting:** a top-level config key `confirm_navigation: bool` (default `false`); `configs/default.yaml` and
  `configs/demo-base.yaml` set `true`. The runtime adds `navigate_to` to the gated set when it is true.
  `ova bench` refuses a config with `confirm_navigation: true` ("benchmark configs need confirm_navigation:
  false"), as it refuses `trip_live: true`, because the scorer reads the gated set from the fences file.
- **On yes** the held call runs through the trip as today (`Trip.navigate`: a new trip from the current
  position). The copy suppression of dropped lines (spec 2026-12-08 live-session fixes) covers the new dropped
  line with no extra code, since it is built from every `dropped_*` line.
- **Cockpit:** the Trip tile shows "→ {destination} · waiting for yes" in the held style while a navigation is
  held; a dropped navigation gives the notice "Destination not changed: no yes heard."
- **Record off:** held and dropped calls already have their arguments blanked; nothing new to blank.

## Left to the builder

Names of private helpers; where the Trip tile's held line sits in the markup (next to `v-nav`, like `v-hold` in
the Climate tile).
