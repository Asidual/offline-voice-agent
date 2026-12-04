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
- Turn classes (confirmation, spec 2026-12-03): `answer` = a recognised yes / no to a proposed
  climate or call action (no LLM call, a scripted line); `proposal` = the turn that asked for the
  confirmation (its first audio is the scripted question); `model_text` = the first spoken line
  is the model's text; `scripted` = any other scripted first line (fences, tool error, filler).
  The main table mixes all classes; the class table splits ttfa / v2v by class.
- `request-to-action (system time)` = proposal ttfa + the answer's v2v (its ttfa in text mode),
  per confirmed action: it excludes the driver hearing the question and reacting.
- Runs with confirmation turns are not comparable with the M1 smoke numbers or the M2 dev check of
  2026-12-03 (climate and call actions then ran in one turn).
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

| class | ttfa p50 | ttfa p95 | v2v p50 | v2v p95 | n |
|---|---:|---:|---:|---:|---:|
| model_text | 856.9 | 1385.6 | 1508.7 | 2062.3 | 24 |
| scripted | 518.4 | 716.6 | 1079.7 | 1358.7 | 9 |

- request-to-action (system time): n=0; excludes the driver hearing the question and reacting.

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

| class | ttfa p50 | ttfa p95 | v2v p50 | v2v p95 | n |
|---|---:|---:|---:|---:|---:|
| model_text | 739.5 | 1239.0 | - | - | 30 |
| scripted | 283.2 | 302.4 | - | - | 3 |

- request-to-action (system time): n=0; excludes the driver hearing the question and reacting.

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

| class | ttfa p50 | ttfa p95 | v2v p50 | v2v p95 | n |
|---|---:|---:|---:|---:|---:|
| model_text | 457.8 | 650.1 | 1122.4 | 1341.3 | 24 |
| scripted | 406.1 | 519.0 | 1008.1 | 1161.2 | 9 |

- request-to-action (system time): n=0; excludes the driver hearing the question and reacting.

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

| class | ttfa p50 | ttfa p95 | v2v p50 | v2v p95 | n |
|---|---:|---:|---:|---:|---:|
| model_text | 374.3 | 560.6 | - | - | 27 |
| scripted | 246.0 | 272.5 | - | - | 6 |

- request-to-action (system time): n=0; excludes the driver hearing the question and reacting.

- Turns: 33 (measured 33).
- latency filler: 0 of 33 measured turns; fenced turns: 3; no spoken reply: 3 of 33 (no TTFA).
- LLM idle gap before the request: p50 175.4 ms, p95 492.9 ms (n=30; < 2000 ms: 30, >= 2000 ms: 0).
