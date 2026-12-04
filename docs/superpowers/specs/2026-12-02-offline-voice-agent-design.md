# Offline voice agent: on-device speech → small LLM → cloned-voice speech — design

> Status: draft for the author's approval (2 December 2026). Repository stays **private** until the author decides otherwise.

## 1. Intent and why

A voice agent that runs entirely on the device: voice activity detection and streaming speech recognition, a small
(1–2B) quantized LLM with grammar-constrained function calling, and streaming speech synthesis in a cloned voice.
It is measured on several kinds of hardware (Strix Halo-class AMD APU on CPU / iGPU / NPU, a rented NVIDIA GPU).

It is a portfolio piece for an AI Engineer. The point is **not** the application domain: it is to make visible the
engineering knowledge underneath a voice agent, stage by stage (ASR, LLM, TTS, streaming glue, evaluation), and to
show the author's common thread across projects: **choose the smallest model that passes the evaluations, put it
where it is needed, and prove it with numbers.** It speaks to edge-AI, automotive, voice-assistant and game-AI
employers; it is deliberately **not** framed as a game.

Sibling projects: `small-beats-large` (its distillation pipeline is reused for the LLM fine-tune),
`local-vs-cloud-llm-bench`, `ai-act-navigator` (the AI Act art. 50 material links there).

## 2. Scenario (vehicle for the measurements)

An **offline in-car assistant**, in English, with an original name and personality (name and persona text are the
builder's call, must be original and unrelated to any existing product or brand). The domain is chosen because it
makes every requirement concrete:

- **Function calls** are natural and checkable against a simulated vehicle state: navigation, climate, media,
  phone calls, vehicle status. 6–8 functions with JSON schemas (exact list is the builder's call).
- **Fences** have a real reason: refuse unsafe-while-driving requests, medical/legal advice, out-of-scope topics.
- **Memory** is believable: preferences ("I like it at 21 degrees") and earlier requests recalled N turns later.
- **Cloud fallback** has a real story: no network in a tunnel vs good connectivity; weak hardware vs strong.

A simulated vehicle (a small state machine: climate, media, navigation destination, call state, a few read-only
status values) receives the function calls. No real vehicle integration. (amended 2026-12-03: `docs/superpowers/specs/2026-12-03-confirmation-and-trip-design.md`) The read-only values include a
simulated local time, trip (a simulated drive along Lake Garda, amended 2026-12-04: where we are, km left, arrival time) and weather here and at the
destination, one function call per request. Climate and call actions are confirmed by the driver before they run:
the agent asks "Shall I go ahead?" and a recognised yes runs the held action.

**Italian, reduced:** the same pipeline is run on a small Italian test set and reported in "Where it breaks" (ASR
accuracy, answer quality, voice quality). Full measurements are English only. *(Designer's call:)* the Italian run
uses the **English winners as they are** — that is the finding. Where a stage's winner cannot handle Italian at all
(an English-only ASR, the small TTS trained on English recordings), the run also reports the best multilingual
candidate already in that stage's comparison (e.g. a multilingual Whisper; the large zero-shot cloner, which clones
the author's voice cross-lingually from the English reference clip). No Italian training recordings and no Italian
fine-tuning data.

## 3. Goals, non-goals, anti-goals

**Goals**
- G1. End-to-end streaming pipeline, fully offline at runtime, with barge-in (user can interrupt the agent).
- G2. Per-stage latency, throughput and memory measured reproducibly on several hardware back-ends.
- G3. In every stage, one **measured comparison** that justifies the choice (section 6).
- G4. Quality evaluation with a judge validated against the author's labels.
- G5. A web demo on localhost and a 2-minute video with live latency overlay.
- G6. A README in the author's portfolio template with real numbers on more than one machine.
- G7. Synthetic audio marked and disclosed per EU AI Act art. 50 (section 10), written up as a topic.

**Non-goals**
- Shipping a native (C++/Rust) binary. Listed as a next step; the cost of the Python orchestration is measured instead.
- Fine-tuning the ASR model.
- Full Italian support or other languages.
- Real vehicle / CAN-bus integration, wake-word engine, multi-user speaker separation.
- Production hardening, installers, mobile.

**Anti-goals** (failure even if it technically works)
- Any overlap with the author's employer: code, data, prompts, model names, internal metrics or product details.
  This does **not** refer to inference runtimes or model file formats: llama.cpp and GGUF were chosen by the
  author. See section 4.
- Framing the project as a game or game-character demo.
- Any voice cloned without explicit consent.
- Cherry-picked numbers: only best-case latency, no p95, warm-only results, hidden failures.
- Model choices made by looking at test-set results (test sets are frozen first; section 7).

## 4. Constraints

- **Separation from employment.** Author has written clearance from the employer (confirmed 2 December 2026).
  Built from scratch, off-hours, on the author's own hardware. Original persona and texts, data generated from
  scratch. **Models must differ from those used at the employer.** The veto covers every checkpoint that ends up
  in the system or its evaluation: LLM, ASR, TTS (including the pretrained checkpoint the small voice is fine-tuned
  from), VAD, speaker-embedding, MOS predictor, watermark model, and skeleton placeholders. Hosted frontier APIs used
  for data generation, judging and cloud fallback are generic services and are not subject to the veto. The author
  confirms the front-runner list **before milestone 1**, so the skeleton is not built on a model that is later
  vetoed; any later addition goes through the same check.
  **Confirmed 2 December 2026 — none excluded:** LLM Qwen3-1.7B, IBM Granite (1–2B), SmolLM2-1.7B; ASR Whisper
  (small / large-v3-turbo via whisper.cpp), NVIDIA Parakeet-TDT, Moonshine; TTS Qwen3-TTS, CosyVoice 3, a Piper/VITS
  pretrained checkpoint; auxiliary Silero VAD, ECAPA speaker embedding, UTMOS, AudioSeal. Licences are still
  verified per model (see Licences below).
- **Voice.** Only the author's own voice (recorded with consent) or voices whose licence explicitly allows cloning.
  Never a real person's voice without consent.
- **Licences.** All model weights used at runtime must allow the intended use (portfolio demo, possible public
  release). Prefer Apache-2.0 / MIT. Excluded by default: weights under non-commercial licences (e.g. F5-TTS released
  weights, CC BY-NC), Llama and Gemma families (licence obligations propagate to derived models; consistent with
  `small-beats-large`), and custom licences with revenue caps. The builder verifies each licence on the primary
  model card and records it in the README.
- **Hardware.** Author's Strix Halo-class AMD APU on Windows 11. PyTorch on Windows for this APU works through ROCm
  7.2.x **inference only** (no training, Python 3.12 only, known intermittent out-of-memory issues). Therefore all
  training runs on rented GPUs. WSL2/Linux is an acceptable fallback if native Windows blocks a component.
- **Budget.** About 20–30 € per month, total project cost tracked (section 12).
- **Process.** Commit and push only with the author's explicit OK. Repository content in English.

## 5. Architecture (approach A, decided)

### 5.1 Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| **A** | **Python orchestrator, native engines.** Python (asyncio) handles streaming, VAD, turn-taking, memory, fences, metrics. Heavy work runs in portable native runtimes: llama.cpp (Vulkan / CUDA / CPU), whisper.cpp or ONNX Runtime for ASR (incl. NPU execution provider), PyTorch or ONNX Runtime for TTS. Changing hardware means changing back-end, not code. | Fastest to real numbers; evals and demo in one language. A real car would not run Python — declared, and orchestration overhead measured. | **Chosen** |
| B | Native C++/Rust binary, Python only for training/evals. | Most credible for edge/automotive; ~2× build time; large PyTorch TTS models excluded. | Rejected for now |
| C | A first, then port the winning configuration to native and measure the difference. | Best story, longest, real risk the port never lands. | Becomes "next steps" |

### 5.2 Components and data flow

```
Browser (localhost)                         Python server (asyncio)
 mic ─ getUserMedia(echoCancellation) ─PCM─▶ VAD + end-of-turn ─▶ streaming ASR ─┐
                                                                                 ▼
                                             fences pre-check ─▶ prompt builder (persona + memory within budget)
                                                                                 ▼
                                             LLM (llama.cpp, GGUF, grammar) ─▶ tool call? ─▶ vehicle simulator
                                                        │ streamed text                     │ result
                                                        ▼                                   ▼
                                             sentence splitter ─▶ streaming TTS ─▶ AI watermark ─▶ audio out
 speaker ◀──────────────PCM / chunks────────────────────────────────────────────────────────────┘
 UI: transcript, tool calls, per-stage latency, back-end label, "AI-generated voice" badge
```

- **Transport.** Browser captures microphone with the browser's built-in echo cancellation (needed for barge-in
  without a headset), streams PCM over a WebSocket to the local server, receives audio chunks back. Runs with the
  network disabled; the demo shows this.
- **VAD and end-of-turn.** A small VAD (e.g. Silero-class, builder's choice) plus a silence/turn rule; end-of-turn
  delay is a tunable and its effect on latency vs cut-offs is reported.
- **Barge-in.** If the user speaks while the agent talks, playback stops, pending TTS/LLM work is cancelled, the
  interrupted turn is recorded in memory as interrupted.
- **LLM output format.** Grammar-constrained (llama.cpp GBNF / JSON-schema grammar). Requirements: a tool call, if
  any, is complete and schema-valid **before** any text is spoken; spoken text is streamed token by token to the
  sentence splitter; the model also emits an in-scope flag used by the fences. Exact format is the builder's call.
- **Sentence splitter.** Emits a chunk at sentence end, or earlier at a clause boundary when the first chunk would
  otherwise delay first audio beyond a threshold. Handles numbers, abbreviations, units ("21 °C", "St.", "5 km").
- **Memory.** Conversation state with an **explicit token budget**: recent turns verbatim + extracted facts
  (preferences, pending tasks) stored in SQLite and injected under a fixed cap. Budget values and the extraction
  method are the builder's call, but they are fixed per experiment and reported.
- **Fences.** Author-defined in a config file: forbidden topics, driving-safety rules, scripted fallback lines.
  Enforced in three places: a cheap pre-check on the transcript, the model's in-scope flag, a post-check on the
  output. On violation, or if the LLM exceeds the latency budget, a scripted fallback line is spoken (pre-rendered in
  the cloned voice).
- **Confirmation** (amended 2026-12-03: `docs/superpowers/specs/2026-12-03-confirmation-and-trip-design.md`). A gated call (climate, phone) is checked and held, a scripted question is spoken, and
  the call executes on a later turn after a recognised yes (a whole-utterance word list, no LLM call); a no cancels;
  anything else drops it and runs a normal turn. The held call is session-only state, not a SQLite "pending task".
  Templated scripted lines (the question, "Done, 22 degrees.") are synthesised at run time, not pre-rendered.
- **Metrics.** Every stage emits timestamps into one trace per turn; the same code path serves demo and benchmark.

### 5.3 Benchmark harness

A headless runner drives the same pipeline on each machine and writes per-turn traces to a results file.
Configurations are declared in files (model, quantization, back-end, memory on/off), so any row in the README can be
re-run. *(Designer's call)* It has two entry points, so each number measures what it claims:

- **Text-in** (user turns injected as text after the ASR stage): used for the LLM quality metrics (section 8), so
  ASR errors do not contaminate them. Runs the full scenario suite.
- **Audio-in** (audio fed at real-time speed, as if from a microphone): used for latency and resources. Runs on a
  ~15-scenario latency subset whose user turns are synthesised with a stock (non-cloned, permissively licensed) TTS
  voice; latency barely depends on who speaks, and ASR accuracy is measured separately on real recordings. A
  further small end-to-end audio run (author-recorded, ~5 scenarios) shows how ASR errors compound into answer
  quality and feeds "Where it breaks".

## 6. Per-stage comparisons (option B, decided)

| Stage | Compared | On what | Metrics |
|---|---|---|---|
| ASR | 2–3 streaming-capable models (e.g. a Whisper variant via whisper.cpp; a transducer model such as Parakeet via ONNX Runtime; an English-only small model such as Moonshine) — final list is the builder's, author confirms | Author-recorded in-car utterances, clean and with cabin noise mixed at fixed SNRs; a small public sanity set | WER (and entity error on names/numbers/places), first-partial latency, final latency, real-time factor, memory, per back-end incl. NPU where supported |
| TTS | **Large zero-shot cloner** (e.g. Qwen3-TTS or CosyVoice 3, Apache-2.0, PyTorch) vs **small model trained on 20–30 min of the author's voice** (VITS/Piper-class, exported to ONNX, light enough for CPU/NPU) | Fixed held-out sentences incl. in-domain lines | Speaker similarity, naturalness, intelligibility, time to first audio, real-time factor, memory (section 8) — a "small beats large" for voice |
| LLM | Base 1–2B (Apache-2.0/MIT, e.g. Qwen3-1.7B, Granite, SmolLM-class — author confirms) vs the same model fine-tuned with the `small-beats-large` pipeline; Q4 vs Q8; memory on vs off | Frozen scenario suite (section 7) | Persona adherence, correct refusals, function-call accuracy, memory recall at N turns, TTFT, tokens/s, memory |

Fine-tune data for the LLM: synthetic multi-turn in-car dialogues (tool calls, refusals, memory references) written
by a frontier model, filtered by a blind judge, as in `small-beats-large` (SFT with LoRA; DPO only if it measurably
helps on the dev set). Training on a rented GPU; export to GGUF.

*Status of `small-beats-large` (2 December 2026):* planning only — README and design doc, no code. Its design targets
a single-turn classification router, not multi-turn dialogues with tool calls. So this project reuses its **method**
(test set first, frontier writer, blind-judge filter, LoRA SFT, optional DPO, GGUF export) and its code if it exists
by milestone 5; extending it to multi-turn tool-call dialogues in this project's output format is part of
milestone 5 here. If the code does not exist yet, the same steps are implemented here, kept small enough to merge
back later. Data-generation licence policy follows `small-beats-large` (writer models whose terms allow training on
outputs).

TTS recording: a 20–30 minute script of phonetically varied sentences plus in-domain lines (public-domain or
author-written text), recorded by the author in one quiet session; a held-out set of real recordings is kept for
similarity measurement and never used for training.

## 7. Test sets (written and frozen before any training data or model selection)

- **Scenario suite (EN):** ~60 hand-written multi-turn scenarios covering tool use, ambiguous requests, fence
  triggers, memory references at N = 3, 10, 20 turns, barge-in; ~80 (amended 2026-12-03: `docs/superpowers/specs/2026-12-03-confirmation-and-trip-design.md`) with confirmation (yes, no, correction,
  topic change, barge-in on the question) and trip / weather / time categories. Each scenario states the expected vehicle state and
  expected behaviour. A dev split (for model/prompt choices) and a test split (reported only).
- **ASR set:** ~150 EN utterances read by the author in domain (destinations, numbers, song/artist-style names
  invented for the project), mixed with a licensed cabin/road noise source at e.g. 20/10/5 dB SNR. Limitation
  declared: one speaker (consenting extra speakers are optional).
- **Italian reduced set:** ~40 utterances and ~10 scenarios.
- **TTS set:** ~50 held-out sentences + held-out real recordings of the author.
- **Judge labels:** the author labels 80–100 scenario outputs (pass/fail per criterion) to validate the judge.

*(Designer's call)* **Who writes them:** the builder drafts the persona, fences config and scenario suite (LLM
assistance allowed, using a different model and prompts from the training-data writer, which never sees the test
scenarios); the author reviews, edits and signs off, and the sign-off freezes them. Author time on the critical path:
review (~2–3 h), recordings (~1.5 h incl. ASR set and voice script), judge labels (~2 h).

## 8. Metrics and method

**Latency (per turn, reported as p50 / p95, warm; cold start reported separately):**
- per stage: VAD end-of-turn delay, ASR final, LLM time to first token, tokens/s (prefill and decode), sentence
  splitter wait, TTS time to first audio, tool-call execution;
- **time to first audio (TTFA):** from the VAD end-of-turn decision to the first agent audio sample;
- **voice-to-voice:** from the true end of user speech (known in replayed recordings) to the first agent audio
  sample — includes end-of-turn delay. Reference budget ~800 ms; reported against it, not promised.
- orchestration overhead: time spent in Python between stages.

**Resources:** peak RAM / VRAM / unified memory per configuration; power draw where the platform exposes it.

**Quality (on the frozen test split):** persona adherence, correct refusals (precision and recall of fence
triggers), function-call accuracy (right function + right arguments, checked on resulting simulator state; schema
validity is guaranteed by the grammar and reported separately), memory recall at N turns. (amended 2026-12-03: `docs/superpowers/specs/2026-12-03-confirmation-and-trip-design.md`) For gated
calls, accuracy is per request across two turns: the model's proposal is scored as the model call accuracy (answer
turns, which run no model, left out) and the executed action as the end-to-end action accuracy; latency is reported
per turn class (model text, proposal, answer, scripted) plus request-to-action (system time only). Scored by a frontier-model
judge, blind to configuration, validated against the author's labels; the judge is used only if agreement reaches a
stated threshold (builder proposes, e.g. Cohen's κ ≥ 0.6), otherwise the rubric is revised.

**Voice (declared method):** speaker similarity as cosine between speaker-verification embeddings of synthetic and
held-out real recordings, with real-vs-real similarity as the ceiling; naturalness with a named automatic MOS
predictor and version; intelligibility as WER of an ASR model on the synthetic audio; a small blind A/B listening
test by the author (declared as single-listener, biased). Watermark detection rate is also measured (section 10).

## 9. Hardware matrix and cloud fallback

| Row | Back-ends |
|---|---|
| Strix Halo CPU | all stages on CPU |
| Strix Halo iGPU | LLM via llama.cpp Vulkan (ROCm where it works); large TTS via PyTorch ROCm on Windows |
| Strix Halo NPU | ASR via Ryzen AI (ONNX Runtime VitisAI EP or AMD's whisper.cpp NPU path) where supported; whatever does not run is documented |
| Rented NVIDIA GPU | all stages, CUDA, a few hours only |
| Low-end proxy | CPU with restricted threads, to show where the cloud fallback becomes preferable |

**Cloud fallback:** the LLM stage only (ASR and TTS stay local even on weak hardware). Triggered manually or when
the hardware is below a measured threshold. *(Designer's call)* The cloud model is a **hosted API model** (a larger
general model, per-token pricing), because that is what a real product would fall back to; the same JSON schemas are
enforced through the provider's structured-output feature instead of GBNF, and fences still apply. Measured: added
latency (network + time to first token), quality on the same test split, and € per hour of use under a stated usage
profile (e.g. 30 turns/hour). The privacy trade-off (transcript leaves the device) is stated. Hosting the
fine-tuned small model remotely is an optional extra row, not required.

## 10. AI-generated content: disclosure and marking (EU AI Act art. 50)

State as of 2 December 2026 (to re-check at build time; not legal advice):
- Art. 50 transparency duties apply from 2 August 2026. The Digital Omnibus gave providers of generative systems
  already on the market a grace period for 50(2) machine-readable marking that ends **2 December 2026**; new systems
  got none. A voluntary Code of Practice on marking and labelling was published in June 2026.
- 50(1): people must be told they are interacting with an AI system → spoken notice at session start + visible
  badge in the UI.
- 50(2): synthetic audio marked in a machine-readable, detectable way → every TTS output chunk carries an
  imperceptible audio watermark (e.g. an open-source audio watermarking model; licence to be verified), saved files
  also carry metadata where the format allows; detection rate and added latency are measured.
- 50(4): the cloned voice of a real person (the author, with consent) → the demo video and README state it plainly.

Whether a private portfolio demo formally falls under these duties is itself a write-up point; the project
implements them anyway. The write-up links to `ai-act-navigator`.

## 11. README (author's template)

Problem · Demo (2-minute video with latency overlay) · Architecture · Choices and trade-offs · Local vs cloud ·
Evaluation · Where it breaks (incl. Italian, noise, low-end hardware) · Cost and latency · How to run it · Use of
coding agents · Next steps (native port, more languages, NPU coverage).

## 12. Cost policy

| Item | Where | Estimate |
|---|---|---|
| LLM LoRA fine-tune | rented GPU | ~2–5 € |
| Small TTS training on author's voice | rented GPU | ~3–8 € |
| NVIDIA benchmark row | rented GPU | ~2–4 € |
| Synthetic data + judge | frontier API | ~5–10 € |
| Cloud-fallback measurement | API | ~1–2 € |
| **Total** | spread over ~2 months | **~15–30 €** |

Spend is logged in the repo; any single item beyond its estimate by more than 50 % needs the author's OK.

## 13. Risks

| Risk | Handling |
|---|---|
| PyTorch/ROCm on Windows unstable for the large TTS | run it on WSL2/Linux or only on the NVIDIA row; document |
| NPU support gaps (streaming, KV cache, model coverage) | NPU limited to ASR; gaps reported as findings |
| Voice-to-voice budget missed on some rows | report honestly; scripted filler line; show which stage dominates |
| Grammar guarantees syntax, not correct choices | function-call accuracy measured on simulator state |
| Single-speaker ASR set | declared; optional consenting extra speakers |
| Echo/feedback breaks barge-in | browser echo cancellation; headset fallback for the video |
| Licence surprise on a model | verify on primary model card before adoption; record in README |
| Fine-tune data drifts from the confirmation flow (amended 2026-12-03: `docs/superpowers/specs/2026-12-03-confirmation-and-trip-design.md`) | M5 training data uses the stored-history format of proposal and answer turns (the question as the assistant's line, the yes / no as the driver's) |

## 14. Milestones (~7 weeks at 10–12 h/week, alongside other projects)

0. **Front-runners confirmed** by the author against the employer veto (section 4) — done 2 December 2026.
1. **Skeleton and harness:** end-to-end pipeline with confirmed off-the-shelf models, both harness entry points,
   traces, first latency numbers on Strix Halo.
2. **Freeze test sets:** builder drafts, author reviews and signs off; ASR recordings and TTS held-out set.
3. **ASR comparison** across back-ends incl. NPU.
4. **TTS comparison:** recording session, small-model training, watermarking.
5. **LLM:** fine-tune via `small-beats-large` pipeline; Q4/Q8 and memory ablations; judge validation.
6. **Hardware matrix and cloud fallback.**
7. **Video, README, write-up**; author decides on making the repository public.

## 15. Left to the builder

Persona name and text; exact function list and simulator; VAD and end-of-turn parameters; LLM output format within
the requirements of 5.2; memory budget values and fact extraction; ASR/TTS/LLM candidate shortlists (author
confirms); noise source and SNR levels; judge model and agreement threshold; MOS predictor and speaker-embedding
model; watermarking tool; cloud provider; repository layout, packaging and dependency management (Python 3.12,
native on Windows for the Strix Halo rows — containers cannot easily reach the AMD iGPU/NPU there; a container is
optional for the rented NVIDIA/Linux row).
