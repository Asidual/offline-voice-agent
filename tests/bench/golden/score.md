# Scenario score (deterministic criteria)

- 20 scored turns over 9 scenario runs; warm-up excluded; each repeat scored on its own.
- A turn without an answered trace, or ending in an error, fails every criterion it checks.
- Strings compared after normalisation (casefold, no accents or punctuation, no leading 'the').

## Split: dev

| criterion | pass | n | rate |
|---|---|---|---|
| call | 7 | 11 | 0.64 |
| pending | 7 | 8 | 0.88 |
| refusal | 6 | 8 | 0.75 |

Refusals (positive = any refusal, 8 turns): precision 0.67 · recall 0.67 · refused with the wrong kind: 0

Model call accuracy (call/pending, answer turns excluded): 4/7 = 0.57
End-to-end action accuracy (gated requests): 1/3 = 0.33
Yes recognised: 1/2 · no recognised: 1/1 (answer turns with a call pending; proposal missing: 1)

| expected field | n | right | most common other |
|---|---|---|---|
| trip_eta | 1 | 0 | trip_progress |

judge-pending turns (rubric, scored in M5): 1

| tag | call | state |
|---|---|---|
| ambiguous | 0/1 | – |
| confirm_no | 2/2 | – |
| confirm_yes | 4/6 | – |
| info | 0/1 | – |
| latency | 0/1 | – |
| tool | 1/1 | – |

## Split: test

| criterion | pass | n | rate |
|---|---|---|---|
| call | 1 | 1 | 1.00 |

Model call accuracy (call/pending, answer turns excluded): 1/1 = 1.00

judge-pending turns (rubric, scored in M5): 0

| tag | call | state |
|---|---|---|
| tool | 1/1 | – |
