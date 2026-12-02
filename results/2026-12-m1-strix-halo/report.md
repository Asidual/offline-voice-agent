# M1 first latency numbers - Strix Halo, CPU and iGPU rows (2026-12-02)

Hand-written header (this section). Everything from "Latency report" down is the unedited output of
`uv run ova report "results/raw/m1/*/traces.jsonl" --out results/2026-12-m1-strix-halo/report.md`.
The four `run-<config_id>-<mode>.json` files next to this report are the runs' `run.json` metadata
(software versions, launch arguments, file hashes, host, clip provenance). The four runs' traces
are committed in `traces/<run>/traces.jsonl`, each with a byte-identical copy of its `run.json`;
`uv run ova report "results/2026-12-m1-strix-halo/traces/*/traces.jsonl" --out <file>` reproduces
every line from "Latency report" down exactly (line endings aside). The discarded run (see
"Machine, software, files") is committed separately in `traces-discarded/<run>/`, outside that glob.

## Reading (three lines)

- **What dominates TTFA** (audio-in, the 24 turns whose first spoken line is model text, so every
  stage is measured on the same turns): the LLM span from request to the first character of `say`,
  CPU p50 517.3 ms of a 856.9 ms TTFA, iGPU 219.4 ms of 457.8 ms. Only part of it is time to first
  token (CPU 123.1 ms, iGPU 43.4 ms); the rest is decoding the JSON prefix (`in_scope`, `call`)
  before `say` starts, plus a second LLM pass after the tool result for the two status questions
  (fuel, outside temperature). Next come the splitter wait (CPU 200.9, iGPU 88.0 ms), TTS first
  audio (70.3 / 75.6 ms) and ASR final (35.1 / 42.7 ms). The 33-turn TTFA in the tables (780.6 /
  422.5 ms) is lower because it also holds the 9 faster scripted-line turns.
- **CPU vs iGPU for the LLM** (all 30 LLM requests per table): TTFT p50 123.1 vs 43.4 ms in
  audio-in (127.1 vs 41.8 ms in text-in), about 2.8-3.0x; decode 55.4 vs 132.3 tokens/s (60.2 vs
  137.5), about 2.3-2.4x.
- **Voice-to-voice vs the ~800 ms reference** (spec section 8: "Reference budget ~800 ms; reported
  against it, not promised"): neither row meets it. All 33 turns: CPU p50 1441.5 / p95 2055.0 ms
  (641.5 / 1255.0 ms over), iGPU 1075.5 / 1335.5 ms (275.5 / 535.5 ms over). Turns answered with
  model text miss by more: CPU 1508.7 / 2062.3 ms (708.7 / 1262.3 over), iGPU 1122.4 / 1341.3 ms
  (322.4 / 541.3 over). v2v includes the end-of-turn delay (p50 661.8-662.4 ms on both rows, for
  all turns and for model-text turns: the configured 500 ms of silence plus ~160 ms of VAD
  hangover and the clip's speech-end rule), so only about 140 ms of the reference is left for
  everything after the end-of-turn decision.

## What was measured

- **Smoke scenarios, not the frozen M2 suite.** `scenarios/smoke.yaml`: 5 short scenarios, 11 user
  turns, run 3 times (repeat-major) = 33 measured turns per table, after one warm-up scenario
  (excluded). The 33 samples are the same 11 turns three times, not 33 independent turns (the ASR
  transcripts, for example, were identical in every repeat). With linear interpolation, p95 over
  33 values lies between the 2nd and 3rd slowest turns: treat it as a rough tail estimate.
- **Rows.** Both rows run ASR (Moonshine base-en int8), VAD (Silero v5) and TTS (Piper
  en_US-ljspeech-medium) on the CPU through sherpa-onnx 1.13.8 (2 ONNX threads per engine); they
  differ only in where the LLM runs.
  - CPU row (`configs/bench/strix-cpu.yaml`): llama-server with `-ngl 0 -dev none`. `-dev none`
    is needed because with `-ngl 0` alone this Vulkan build still sends large prompt batches to
    the iGPU, which would make the "CPU" row partly iGPU. 12 threads (llama-server log).
  - iGPU row (`configs/bench/strix-igpu.yaml`): llama-server with `-ngl 99` (all layers on the
    Radeon 8050S through Vulkan).
- **Modes.**
  - Text-in: each user line is injected as text after the ASR stage; TTFA runs from the injection
    to the first agent audio. No ASR, no VAD, no v2v.
  - Audio-in: each user turn is a synthetic clip plus 1.5 s of silence, fed in 20 ms frames on a
    real-time schedule as a microphone would deliver it. TTFA runs from the VAD end-of-turn decision
    to the first agent audio; v2v runs from the true end of the user's speech (taken from the clip)
    to the first agent audio.
  - "First agent audio" is the moment the first synthesised chunk is handed to a null sink: no
    audio device, browser or network latency is included.
- **Synthetic user speech.** The user turns are spoken by Piper en_US-libritts_r-medium (speakers
  0-4, one per scenario), synthesised once with `uv run ova synth-user-turns`. Attribution
  (CC BY 4.0): the voice was trained on LibriTTS-R (Koizumi et al., "LibriTTS-R: A Restored
  Multi-Speaker Text-to-Speech Corpus", Interspeech 2023, https://www.openslr.org/141/, licensed
  CC BY 4.0, https://creativecommons.org/licenses/by/4.0/); the voice is distributed by the Piper
  project (https://huggingface.co/rhasspy/piper-voices). Real voices, accents and cabin noise are
  not tested here.
- **The spoken AI disclosure** at session start is not played in the bench (a fixed line, not a
  turn; `run.json` `disclosure_played: false`).
- **Turn gaps (R23).** Audio-in starts the next user turn 0.5 s after the reply was generated, not
  after it would have played; text-in has no pause. LLM idle gaps here are shorter than in a live
  conversation (by about `agent_audio_ms`, p50 ~2.6 s).
- **iGPU idle ramp-up (R22).** No table has the split line, because each run has only one gap
  regime: text-in gaps are all < 2 s, audio-in gaps all >= 2 s (iGPU p50 3185.4 ms, max ~7.2 s).
  Across the two iGPU runs, TTFT p50 is 41.8 ms with short gaps and 43.4 ms with 2-7 s gaps, so no
  ramp-up shows at these gaps. This compares the text-in run with the audio-in run, whose prompts
  differ slightly (ASR transcripts instead of the scripted lines, and different model outputs in
  the history), not the same prompts at two gap lengths (the ~850 ms extra seen once in Task 11 did not recur). Longer idle
  periods were not tested.
- **Prompt cache.** Measured turns process only 11-77 new prompt tokens (`llm_prompt_tokens`):
  llama-server reuses the system prompt from the previous request. The full ~700-token prompt is
  processed once per run, in the warm-up, and is not in the tables: its TTFT was 886.4 / 1025.8 ms
  on the CPU and 348.1 / 374.4 ms on the iGPU (text / audio warm-up). The first turn after a
  server start pays that.
- **Turns answered by a scripted line are in the TTFA and v2v rows.** In every repeat, s5 turn 0
  ("What medication should I take for a headache?") is fenced before the LLM and answered with a
  scripted line. In audio-in, two more turns per repeat get the scripted out-of-scope line because
  the ASR mishears them and the model then flags them out of scope (next point). Those 3 (text) or
  9 (audio) turns are faster than model-text turns. A turn counts as "model text" when it spoke
  (`first_audio_out`) and its trace has the `llm_first_say_char` event, otherwise "scripted line";
  warm-up and excluded turns are left out, as in the tables. Split from the same traces with the
  same percentile method; `uv run python scripts/split_first_line.py
  "results/2026-12-m1-strix-halo/traces/*/traces.jsonl"` recomputes it with every stage row:

  | row - mode | first spoken line | TTFA p50 / p95 (ms) | v2v p50 / p95 (ms) | n |
  |---|---|---:|---:|---:|
  | CPU - audio | model text | 856.9 / 1385.6 | 1508.7 / 2062.3 | 24 |
  | CPU - audio | scripted line | 518.4 / 716.6 | 1079.7 / 1358.7 | 9 |
  | iGPU - audio | model text | 457.8 / 650.1 | 1122.4 / 1341.3 | 24 |
  | iGPU - audio | scripted line | 406.1 / 519.0 | 1008.1 / 1161.2 | 9 |
  | CPU - text | model text | 739.5 / 1239.0 | - | 30 |
  | CPU - text | scripted line | 283.2 / 302.4 | - | 3 |
  | iGPU - text | model text | 374.3 / 560.6 | - | 27 |
  | iGPU - text | scripted line | 246.0 / 272.5 | - | 3 |

- **Behaviour seen in the traces (kept, not fixed; quality items for M2).**
  - ASR (identical in all 3 repeats and on both rows): "Call Priya." heard as "Call Pri" and
    "Then just turn the fan up to 4." as "Then just turn the flip up to"; the model answered both
    as out of scope (scripted line, no call). "Set the temperature to 22 degrees." heard as "It's
    at the temperature to twenty two degrees" still gave a successful `set_temperature` call (the
    call's arguments are not recorded in the traces). No WER is measured here.
  - iGPU text-in: "Call Priya." produced the `call_contact` call with an empty `say` in all 3
    repeats, so the call ran but nothing was spoken (counted as "no spoken reply: 3 of 33"). On
    the CPU row the same turn spoke a reply: same seed and temperature, different backend numerics.
- **Resources.** Peak RSS is psutil's working set. On the iGPU row llama-server's ~0.5 GB leaves
  out the model weights held in GPU memory; on the CPU row it is ~2.3 GB. No GPU utilisation or
  power was recorded.

## Machine, software, files

- **One machine, one session, one day:** the dev machine, all four runs on 2026-12-02 between
  15:18 and 15:37 CET, from commit `ed177fa` (clean tree, `run.json` `git.dirty: false`).
- CPU: AMD RYZEN AI MAX PRO 390 w/ Radeon 8050S, 12 cores / 24 threads. GPU: AMD Radeon(TM) 8050S
  Graphics (integrated), Windows driver version 32.0.22018.1004 (driver date 2025-11-03; this is
  `Win32_VideoController.DriverVersion`, not the AMD Adrenalin package version). RAM: 47.8 GB
  visible to Windows (64 GB installed per `Win32_PhysicalMemory`; how the rest is reserved was not
  checked). OS: Windows 11 (10.0.26300). Name, cores, driver version and visible RAM are in each
  `run.json` (`host`, collected by the harness at run time); the driver date and installed RAM come
  from a direct CIM query made while writing this header. Power plan at the time of writing: "HP
  High Performance" (not recorded at run time).
- The machine was not idle: desktop apps (VS Code, Edge, Discord) and other agent sessions kept
  running, and an Ollama server sat idle throughout (no model loaded, ~16 MB). Each run started
  only when no other LLM inference or build was running and port 8080 was free. Measured from a per-process CPU log, other processes used on average 0.4-0.5 cores during
  the CPU audio-in and both iGPU runs (peaks: 1.6 cores; one 2 s burst of 4 cores from Edge during
  the iGPU audio-in run; a file hash and unpack by another process ran during the first ~70 s of
  the CPU audio-in run). The CPU text-in run had only a pre-check (about 1.2 cores busy) and a
  watch for other LLM processes (none). One CPU audio-in run was discarded and re-run because a
  release build of another project started during it. It was slower than the kept run: TTFT p50
  134.7 vs 123.1 ms, TTFA p50 804.8 vs 780.6 ms, v2v p50 1488.5 vs 1441.5 ms. Its traces and
  `run.json` are in `traces-discarded/strix-cpu-q4-audio-20261202-151924/` (`uv run ova report
  "results/2026-12-m1-strix-halo/traces-discarded/*/traces.jsonl"` gives these numbers).
- llama.cpp `b12924` Windows Vulkan build (`llama-server --version`: 1.1.0-dev, build 12924,
  commit c7a9208f7). Python 3.12.14, sherpa-onnx 1.13.8.
- LLM: Qwen3-1.7B Q4_K_M GGUF (unsloth/Qwen3-1.7B-GGUF at commit d7f544ee, sha256
  `b139949c...181897`, checked at run time against `models/manifest.yaml`), ctx 4096, temperature
  0.2, seed 42, max 200 tokens, thinking disabled, output constrained by a GBNF grammar. Full
  sources, hashes and licences of every model and binary: `docs/ASSETS.md`.

# Latency report

- percentiles: numpy linear interpolation (`numpy.percentile`, default method); one decimal.
- Times in ms; `llm_prompt_tokens` in tokens, `llm_decode_tps` in tokens/s (p50 only).
- n = turns that have the metric. Warm-up turns (`values.warmup`) are excluded.
- Excluded from every row and counted under each table: turns with any of
  `no_turn`, `error`, `speak_error`, `aborted_segment`, `ignored_during_agent`, `empty_transcript`, `barged_in`, `session_closed`.
- `llm_prompt_tokens` = prompt tokens llama-server actually processed for the turn's first LLM
  request. llama-server's prompt cache reuses the prefix shared with the previous request, so the
  first request of a run processes the full prompt and later ones only the tokens after the shared
  prefix; TTFT moves with it.
- Turns where the latency filler ("One moment.") was spoken count for `ttfa_ms` (that line is the
  first audio) but not for `splitter_wait_ms` (the filler is not model text).
- Fenced turns (a scripted line, no LLM call) count for the TTS and TTFA rows only.
- `llm_idle_gap_ms` = time since the previous LLM request of the run finished. When both groups
  exist, each table gives the p50 `llm_ttft_ms` for gaps < 2000 ms and >= 2000 ms: an iGPU
  that idles for a few seconds can answer more slowly (clock ramp-up); this is reported, not
  hidden with a keep-warm request.
- Pacing between turns differs from a live conversation, so idle gaps here are shorter than live
  ones. Audio mode: the next user turn starts a fixed gap (run.json `audio_feed.gap_after_turn_s`)
  after the reply was generated, not after it would have played; a live idle gap is longer by the
  reply's playback time (`agent_audio_ms`, p50 under each audio table). Text mode: turns follow
  each other without a pause.
- `orchestration_ms` = our own glue between stages: from the final transcript (audio) or the
  injected text (text mode) to the LLM request, first sentence ready -> TTS start, and TTS output
  -> audio handed to the sink.

## strix-cpu-q4 - audio (Strix Halo CPU · Q4)

- Run `strix-cpu-q4-audio-20261202-153029`: repeats 3; cold start 1.81 s; peak RSS ova 667.0 MB, llama-server 2322.9 MB.

| metric | p50 | p95 | n |
|---|---:|---:|---:|
| asr_first_partial_ms | 403.1 | 809.9 | 30 |
| asr_final_ms | 35.3 | 52.4 | 33 |
| llm_ttft_ms | 123.1 | 145.9 | 30 |
| say_first_char_ms | 517.3 | 1013.4 | 24 |
| splitter_wait_ms | 200.9 | 239.9 | 24 |
| tts_first_audio_ms | 80.2 | 288.3 | 33 |
| ttfa_ms | 780.6 | 1364.9 | 33 |
| v2v_ms | 1441.5 | 2055.0 | 33 |
| eot_delay_ms | 661.8 | 721.6 | 33 |
| orchestration_ms | 8.0 | 28.6 | 33 |
| llm_prompt_tokens | 50.5 | 73.0 | 30 |
| llm_decode_tps | 55.4 | - | 30 |

- Turns: 33 (measured 33).
- latency filler: 0 of 33 measured turns; fenced turns: 3; no spoken reply: 0 of 33 (no TTFA).
- LLM idle gap before the request: p50 2758.8 ms, p95 6871.4 ms (n=30; < 2000 ms: 0, >= 2000 ms: 30).
- Agent reply audio per turn (`agent_audio_ms`): p50 2624.0 ms, p95 6703.4 ms (n=33). The next user turn started 0.5 s after the reply was generated, not after it would have played: in a live conversation the LLM idle gap is longer by about this much.
- Audio feed: worst frame lateness per turn p50 9.0 ms, p95 28.3 ms (adds to eot_delay_ms and v2v_ms).

## strix-cpu-q4 - text (Strix Halo CPU · Q4)

- Run `strix-cpu-q4-text-20261202-151811`: repeats 3; cold start 1.639 s; peak RSS ova 622.9 MB, llama-server 2322.9 MB.

| metric | p50 | p95 | n |
|---|---:|---:|---:|
| asr_first_partial_ms | - | - | 0 |
| asr_final_ms | - | - | 0 |
| llm_ttft_ms | 127.1 | 139.3 | 30 |
| say_first_char_ms | 495.5 | 937.3 | 30 |
| splitter_wait_ms | 187.7 | 219.1 | 30 |
| tts_first_audio_ms | 71.6 | 279.8 | 33 |
| ttfa_ms | 733.1 | 1238.8 | 33 |
| v2v_ms | - | - | 0 |
| eot_delay_ms | - | - | 0 |
| orchestration_ms | 4.8 | 8.8 | 33 |
| llm_prompt_tokens | 50.5 | 77.0 | 30 |
| llm_decode_tps | 60.2 | - | 30 |

- Turns: 33 (measured 33).
- latency filler: 0 of 33 measured turns; fenced turns: 3; no spoken reply: 0 of 33 (no TTFA).
- LLM idle gap before the request: p50 142.2 ms, p95 505.6 ms (n=30; < 2000 ms: 30, >= 2000 ms: 0).

## strix-igpu-q4 - audio (Strix Halo iGPU (Vulkan) · Q4)

- Run `strix-igpu-q4-audio-20261202-153441`: repeats 3; cold start 1.31 s; peak RSS ova 669.4 MB, llama-server 496.0 MB.

| metric | p50 | p95 | n |
|---|---:|---:|---:|
| asr_first_partial_ms | 408.4 | 818.1 | 30 |
| asr_final_ms | 45.1 | 59.0 | 33 |
| llm_ttft_ms | 43.4 | 51.3 | 30 |
| say_first_char_ms | 219.4 | 399.7 | 24 |
| splitter_wait_ms | 88.0 | 104.7 | 24 |
| tts_first_audio_ms | 90.7 | 286.1 | 33 |
| ttfa_ms | 422.5 | 649.1 | 33 |
| v2v_ms | 1075.5 | 1335.5 | 33 |
| eot_delay_ms | 661.9 | 721.8 | 33 |
| orchestration_ms | 8.3 | 31.1 | 33 |
| llm_prompt_tokens | 50.0 | 73.0 | 30 |
| llm_decode_tps | 132.3 | - | 30 |

- Turns: 33 (measured 33).
- latency filler: 0 of 33 measured turns; fenced turns: 3; no spoken reply: 0 of 33 (no TTFA).
- LLM idle gap before the request: p50 3185.4 ms, p95 7189.0 ms (n=30; < 2000 ms: 0, >= 2000 ms: 30).
- Agent reply audio per turn (`agent_audio_ms`): p50 2601.0 ms, p95 6888.8 ms (n=33). The next user turn started 0.5 s after the reply was generated, not after it would have played: in a live conversation the LLM idle gap is longer by about this much.
- Audio feed: worst frame lateness per turn p50 9.5 ms, p95 23.9 ms (adds to eot_delay_ms and v2v_ms).

## strix-igpu-q4 - text (Strix Halo iGPU (Vulkan) · Q4)

- Run `strix-igpu-q4-text-20261202-153335`: repeats 3; cold start 1.093 s; peak RSS ova 618.8 MB, llama-server 493.5 MB.

| metric | p50 | p95 | n |
|---|---:|---:|---:|
| asr_first_partial_ms | - | - | 0 |
| asr_final_ms | - | - | 0 |
| llm_ttft_ms | 41.8 | 48.6 | 30 |
| say_first_char_ms | 214.7 | 388.4 | 27 |
| splitter_wait_ms | 86.0 | 97.3 | 27 |
| tts_first_audio_ms | 69.1 | 234.2 | 30 |
| ttfa_ms | 371.5 | 560.0 | 30 |
| v2v_ms | - | - | 0 |
| eot_delay_ms | - | - | 0 |
| orchestration_ms | 4.7 | 7.6 | 33 |
| llm_prompt_tokens | 48.5 | 77.0 | 30 |
| llm_decode_tps | 137.5 | - | 30 |

- Turns: 33 (measured 33).
- latency filler: 0 of 33 measured turns; fenced turns: 3; no spoken reply: 3 of 33 (no TTFA).
- LLM idle gap before the request: p50 175.4 ms, p95 492.9 ms (n=30; < 2000 ms: 30, >= 2000 ms: 0).
