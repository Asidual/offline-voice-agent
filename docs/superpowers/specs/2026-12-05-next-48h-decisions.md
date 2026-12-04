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

## 4. Step 2: the prompt baseline (next, needs nothing from the author)

Revise the system prompt and the tool descriptions against the dev misses (range vs trip fields, unsafe requests the
fences miss, memory at 3 and 10 turns, refusal recall), one change at a time, each measured with a dev run (text, 3
repeats) and `ova score`. Kept only if the dev numbers improve and latency does not get worse. The changes and their
numbers go in `docs/STATUS.md`. The model stays Qwen3-1.7B Q4_K_M; no download.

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

## 8. Constraints that still hold

Repository private; commit only with the author's OK (D2), never push without it; no employer material; every model
on the author-confirmed list; runtime offline (127.0.0.1 only); no Docker locally; downloads only through
`scripts/fetch_models.py` + `models/manifest.yaml` after the author's yes; repository content in English.
