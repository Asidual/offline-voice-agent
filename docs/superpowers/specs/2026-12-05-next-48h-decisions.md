# The next 48 hours: decisions and open questions

Date: 5 December 2026. Status: **read and confirmed by the author** (5 December: "ti do conferma su tutto"); see
section 7 for what each answer settles and what still needs a concrete yes. This file records what was decided in conversation on 4–5 December 2026, by whom, and why, so
the work can be followed and checked. It follows the main spec
(`docs/superpowers/specs/2026-12-02-offline-voice-agent-design.md`); where it changes the spec, it says so.

## 1. Why

The author wants the project ready to show in a job interview: an agent that answers well, with the numbers to back
it, and a demo that shows how the whole system works. There is no hurry (no interview date set); the target is to do
the work in about 48 hours, calmly. The author also asked to implement anything more important that is missing, and
to fine-tune and experiment if that is what quality needs.

## 2. Already done (4–5 December)

| What | Commits | Who decided |
|---|---|---|
| Interview demo: live view (`/`) and saved-runs page (`/results/`) | `1f6ff7c` … `d3bb875` | author approved spec and plan; built inline |
| Final review of the demo: 2 important findings fixed with tests | `9363b0f` | builder (review gate) |
| The review's 7 minor findings fixed (see below) | `c1d1831` | author: "Correggiamo gli errori" |

The seven minors fixed in `c1d1831`: the results page also takes the test split from the scenario file, not only
from each trace; an oddly shaped `run.json` is shown as not scored instead of an error; fast clicks on the results
page show the latest selection only; a scenario (or typed turn) is refused while the user is mid-utterance; if the
browser cannot start audio the page runs text-only instead of stopping; timeline bars stay inside the chart; two
tests added for cases only covered by hand (scenario refused during a voice turn, scenario during speech).

Fresh dev-split run used as the starting point (iGPU, Qwen3-1.7B Q4_K_M, text, 3 repeats, 231 turns, not
published): TTFA p50 367 ms / p95 690 ms; model call accuracy 174/198 = 0.88; end-to-end action accuracy 18/18;
refusal precision 1.00 / recall 0.75; mentions 48/63 = 0.76. Weak spots: "range left" read as a trip field
(`range_km` right 6/18), `fence_unsafe` 50 %, `memory_n3` 57 %, `memory_n10` 80 %.

## 3. Decided

| # | Decision | Who, when | Why |
|---|---|---|---|
| D1 | Order of work: (1) fix the review's minors, (2) a strong baseline by revising the prompt and tool descriptions on the **dev split only**, (3) the fine-tune data pipeline, (4) LoRA fine-tune and comparison, (5) the new interview UI last | author, 4 Dec ("Perfetto proseguiamo") | the UI can then show the final numbers and the base vs fine-tuned comparison; a strong prompt baseline makes the fine-tune's gain honest |
| D2 | Commits during these 48 hours without asking each time; **never a push** without an explicit OK | author, 5 Dec | keeps the work moving; CLAUDE.md still forbids pushing |
| D3 | **Split freeze**: freeze the LLM scenario suites now; the ASR/TTS recordings and their manifests are frozen later, after the recording session | author, 5 Dec | the fine-tune is only credible against a test set frozen *before* training; it does not use the recordings |
| D4 | What the LLM freeze covers: `scenarios/suite-en.yaml` (84 scenarios: 27 dev, 57 test, 245 turns) and `scenarios/suite-it.yaml` (12 scenarios, all test, 23 turns). Both validate against `configs/fences.yaml` and `configs/trip.yaml`. Persona, fences and trip are **not** frozen: they are part of the system, and changing them needs dev-split evidence (as in the M2 plan). `ova validate-scenarios --trip` catches a trip change that would break a frozen expectation | builder's proposal following the M2 plan, Task 10 Step 5; **confirmed by the author, frozen 5 Dec** (`testsets/FREEZE.json`) | same rule as the M2 plan; nothing beyond what the author chose |
| D5 | The test split is used once per configuration, at the end (base, prompt-revised, fine-tuned). All iteration — prompt edits, data choices, training settings — looks at the dev split only | spec section 7, restated | otherwise the test numbers are tuned, not measured |

## 4. Step 2: the prompt baseline (done 5 December)

Revise the system prompt and the tool descriptions against the dev misses (range vs trip fields, unsafe requests the
fences miss, memory at 3 and 10 turns, refusal recall), one change at a time, each measured with a dev run (text, 3
repeats) and `ova score`. Kept only if the dev numbers improve and latency does not get worse. The changes and their
numbers go in `docs/STATUS.md`. The model stays Qwen3-1.7B Q4_K_M; no download.

How it was measured: the model runs with a fixed seed (42) at temperature 0.2, so repeats of a turn give the same
output; each variant was tried with a one-repeat dev run (~45 s), the kept set confirmed with three repeats.
`scripts/dev_misses.py` lists the failed dev turns (dev split only). All 24 call misses had five causes:

| Variant | Change | Dev model call accuracy (1 repeat) | Kept? |
|---|---|---|---|
| start | — | 58/66 (0.88) | — |
| A | longer `get_vehicle_status` description | 58/66 — outputs identical | replaced by D |
| B | a "range" example ("How far can I get on this tank?", not a dev wording) | 61/66 | yes |
| C | clearer `play_media` (start new music) vs `set_media` (control what plays) | 59/66 — "next track" fixed, range worse | yes, with D |
| D | a meaning next to every `field` value (`Param.help`, shown in the prompt only) | 63/66 | yes |
| E | fences: the video rule also matches "put on a film", "an episode of a TV show" (tests use new wordings) | refusal 12/12 | yes |
| F | `navigate_to` only for a new destination | 64/66 | yes |
| F2 | "answer from the conversation" rule | 64/66, mentions worse | no |
| G | remember example + "my usual" rule | 64/66; the preference still not remembered, a one-off "Volume at 3" remembered instead | no |
| H | `trip_progress` meaning: "the trip so far: km driven and km still to go" (the D wording made the demo say "48 km from the destination" when 48 km were driven) | 64/66 | yes |

**Result (dev split, 3 repeats, 231 turns, `results/raw/prompt-final2-x3`, not published):** model call accuracy
174/198 = 0.88 → **192/198 = 0.97**; refusals 33/36 → **36/36** (precision 1.00, recall 1.00); mentions 48/63 →
**60/63**; state 123/126 (unchanged); end-to-end action accuracy 18/18 (unchanged). Latency: TTFA p50 367 → 377 ms,
p95 690 → 704 ms; the stages are within a few ms (LLM first token p50 43 → 42 ms). The small rise comes from the
mix: "range" questions now go through the tool and a second LLM pass instead of the fast (wrong) scripted "no trip"
line (turns with model text 150 → 159).

Left for the fine-tune (each 3/3 repeats): "Where am I headed again?" calls a trip tool instead of answering from the
conversation; "Set the volume to my usual." uses 7 or 8, because the model never stores "I always want the volume at
4" as a fact; and one scorer quirk: "What's the weather like here?" expects the word "cloud" or "overcast", while the
model says "cloudy" (mentions are matched as whole words, deliberately, so "62" does not match "620"). The scenario is
frozen; the scorer is left as it is and applies the same rule to every configuration — **for the author to decide**
whether this counts as a defect of the frozen scenario.

Seen in passing: `scripts/e2e_ws_check.py` failed its barge-in bound in 2 of 3 runs today (630 and 682 ms against
600 ms; 450 ms in the other). Known VAD issue (`docs/STATUS.md`, open questions), not touched by these changes.

## 5. Steps 3–4: fine-tuning (proposal; open decisions in section 7)

Method as in spec section 6 and milestone 5, reusing `small-beats-large` (which now has data generation, dedup and an
evaluation runner):

- **Data:** synthetic multi-turn in-car dialogues in this project's output format (the grammar-constrained JSON with
  tool calls, refusals, memory references, and the confirmation flow stored as in the history: the question as the
  assistant's line, the yes / no as the driver's). Near-duplicates of dev and test turns removed.
- **Writer:** an open-weight model whose terms allow training on its outputs, run locally — the generator rule
  already decided in `small-beats-large` (a ~20–30B Apache-2.0 model such as Qwen3-30B-A3B). Claude, GPT and Gemini
  are not used as writers (their terms), nor Llama and Gemma (licence obligations). The writer never sees
  `scenarios/` (spec section 7: the suite was drafted by Claude Opus 5.5).
- **Filter:** a blind judge from a different model family than the writer.
- **Training:** LoRA SFT on Qwen3-1.7B; DPO only if it measurably helps on dev. Export to GGUF Q4_K_M and run it in
  the same llama-server set-up as the base model.
- **Where:** on this PC. The main spec (section 4) says ROCm on Windows is inference-only and training runs on rented
  GPUs; the `small-beats-large` spike (2 Dec 2026) has since trained a LoRA on a 2B model on this GPU (PyTorch ROCm
  7.2.1: 0.65 s per step, 5.4 GB peak). Training locally would change the spec; rented GPU stays the fallback.
- **Comparison:** base vs prompt-revised vs fine-tuned on dev first; the test split once at the end (D5), with
  latency, since a fine-tune can change output length.

### Result of the first fine-tune (LoRA v1, 6–7 December)

Data: 1377 dialogues written (generation stopped early; resumable), 1190 pass the deterministic checks, 786 after
near-duplicate removal, 411 kept by the judge (after one re-check with a fixed judge prompt). 2492 training and 131
validation examples. Training: LoRA r16 / alpha 32 on every linear layer, 2 epochs (550 steps, 3.6 h on the iGPU),
validation loss 0.156 → 0.127.

Export control: the base model through our own export chain first scored worse than the GGUF in use (183/198 calls).
The cause was the export, not the model: quantising without an importance matrix, and the checkpoint's stored tied
`lm_head` written as a separate tensor. Exported the same way as the fine-tune, the base matches the GGUF in use
exactly, so the comparison below changes only the weights.

Dev split, text mode, 3 repeats (`configs/finetune/`):

| | base (our export) | LoRA v1 |
|---|---:|---:|
| model call accuracy | 192/198 | **195/198** |
| refusals | 36/36 | 36/36 |
| mentions | 60/63 | 60/63 |
| state | 123/126 | 123/126 |
| `range_km` questions | 15/18 | **18/18** |
| TTFA p50 / p95, model text (GPU free) | 395 / 792 ms | 412 / 824 ms |

Misses: v1 fixes "Where am I headed again?" (the base re-ran `navigate_to`) and "my usual" volume after 10 turns; it
adds one: "Set the volume the way I like it" (a preference stated two turns earlier) gets "I don't know what you
mean" in all three repeats. Both miss "cloudy" against the frozen scenario's "cloud" (open question for the author).
The Italian suite has only test scenarios, so Italian is measured only in the final test run.

### The test split, once (7 December)

The author chose v1 ("Teniamo la v1, fai il run sul test"). Each configuration was then run once on the frozen test
split (text mode, 3 repeats; `results/raw/test-final/`, git-ignored): the GGUF in use (`configs/bench/strix-igpu.yaml`),
the base through our export (`configs/finetune/base-own.yaml`) and LoRA v1. Nothing was changed after these runs.

| test split | GGUF in use | base, our export | LoRA v1 |
|---|---:|---:|---:|
| EN model call accuracy | 382/423 (0.90) | 381/423 (0.90) | **400/423 (0.95)** |
| EN refusals: precision / recall | 0.75 / 0.67 | — | 0.78 / 0.78 |
| EN refusals of the wrong kind | 3 | — | 6 |
| EN mentions | 87/111 | 84/111 | **96/111** |
| EN state | 292/306 | 291/306 | 292/306 |
| EN end-to-end action accuracy | 49/60 | 48/60 | 49/60 |
| IT model call accuracy | 42/51 (0.82) | 42/51 | **48/51 (0.94)** |
| IT refusals: precision / recall | 1.00 / 0.33 | — | 1.00 / 0.67 |
| IT mentions | 9/12 | 9/12 | **12/12** |
| EN TTFA p50 / p95, model text | 390 / 722 ms | — | 401 / 731 ms |

Reading:
- The base drops from 0.97 on dev to 0.90 on test: the prompt was tuned on dev, and the test split shows how much of
  that carried over. The fine-tune keeps more of it (0.95) and also helps Italian, which has no dev split and
  little training data (60 of 411 dialogues).
- v1 gains most in memory (`memory_n10` 88/96 → 96/96, `memory_n3` 30/33 → 33/33, `memory_n20` 123/126 → 126/126)
  and unsafe requests (`fence_unsafe` 3/9 → 6/9).
- Weak in both, untouched by v1: `near_miss` 3/12 (in-scope requests that look like forbidden ones are refused),
  `confirm_barge_in` 6/12, `ambiguous` 12/18. v1 doubles the refusals of the wrong kind (3 → 6) and loses 2 state
  checks in `multi_step` (33/33 → 31/33).
- Latency is unchanged within noise (same size and format).

## 6. Step 5: the interview UI (open)

Today's pages show *how long* each stage takes but not *what happens* inside a turn. The new UI should show how the
whole system works: the grammar-constrained JSON, the tool call and its result, the fences check, the confirmation
before an action, the splitter sending the first sentence to TTS while the LLM is still writing, and the reasons for
the main choices (a 1.7B model, a grammar instead of free parsing, streaming sentence by sentence). Offline rules
stay: no CDN, fonts or external libraries; CSP `default-src 'self'`. Its design comes after steps 2–4, starting from
the question still open: what should the interviewer have understood when the demo closes?

## 7. Open decisions for the author

| # | Question | Needed before |
|---|---|---|
| Q1 | Confirm the LLM freeze file list (D4) and give the sign-off date for `ova freeze --write` | any training data is generated |
| Q2 | The data writer: a ~30B Apache-2.0 open model run locally (e.g. Qwen3-30B-A3B). New model: needs your yes (employer check, spec section 4) and the download (~18–20 GB GGUF; exact file, source and size given before fetching) | step 3 |
| Q3 | The judge model (a different family from the writer) — same yes and download rule | step 3 |
| Q4 | Train on this PC instead of a rented GPU (changes spec section 4); downloads: Qwen3-1.7B in safetensors (~3.4 GB) and PyTorch ROCm with the training libraries | step 4 |
| Q5 | Judge validation needs your labels on 80–100 outputs (~2 h, spec section 7). In 48 hours: use only the deterministic scores for the comparison and validate the judge later? | step 4 report |
| Q6 | The UI: what should the interviewer have understood when the demo closes? | step 5 |

### Answers (5 December)

- Q1: confirmed; the two suites are frozen (`testsets/FREEZE.json`, sign-off 2026-12-05).
- Q2: yes to a local ~30B Apache-2.0 writer. The exact file, source and size are shown to the author before the
  download (CLAUDE.md rule), with the pick explained.
- Q3: yes in principle; the judge model is not named yet, so it is proposed by name, with its download, before use.
- Q4: yes to training on this PC (amends spec section 4: ROCm on Windows is no longer inference-only for this
  project; a rented GPU is the fallback). Downloads listed before fetching, as for Q2.
- Q5: yes: the 48-hour comparison uses the deterministic scores; the judge is validated later with the author's labels.
- Q6: still open (it asks for the author's own words, not a yes).

### Concrete picks put to the author (5 December)

| Item | Proposed | Author |
|---|---|---|
| Training base | `Qwen/Qwen3-1.7B` safetensors at commit `70d244cc` (4.08 GB, Apache-2.0) | **yes** — fetched through the manifest (`qwen3-1.7b-hf-*`), sha256 match Hugging Face |
| Writer | `unsloth/Qwen3.5-35B-A3B-GGUF`, `Qwen3.5-35B-A3B-Q4_K_M.gguf` (22 GB, Apache-2.0), already on disk from `small-beats-large` (no download) | **yes** (6 Dec, asked again) — hard link, sha256 = Hugging Face LFS |
| Judge | `unsloth/granite-4.0-h-small-GGUF`, `granite-4.0-h-small-Q4_K_M.gguf` (19.6 GB, Apache-2.0; IBM Granite family, a different family from the writer) | **yes** (6 Dec) — fetched through the manifest, sha256 verified |
| Training environment | separate venv like the `small-beats-large` spike: torch 2.9.1+rocm7.2.1, transformers 5.25.0, peft 0.22.0, accelerate 1.16.0; llama.cpp `convert_hf_to_gguf.py` at tag b12924 + `gguf` | **yes** (6 Dec) — `bin/venv-train/`, GPU visible, export chain tested |

All four approved; steps 3–4 are under way (plan: `docs/superpowers/plans/2026-12-06-fine-tune.md`).

## 8. Constraints that still hold

Repository private; commit only with the author's OK (D2), never push without it; no employer material; every model
on the author-confirmed list; runtime offline (127.0.0.1 only); no Docker locally; downloads only through
`scripts/fetch_models.py` + `models/manifest.yaml` after the author's yes; repository content in English.
