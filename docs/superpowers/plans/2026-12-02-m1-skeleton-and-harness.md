# M1 — Pipeline skeleton and measurement harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A fully offline voice loop in the browser (localhost) — VAD → ASR → grammar-constrained LLM with tool calls → sentence splitting → TTS, with barge-in, memory budget, fences and per-stage traces — plus a headless harness (text-in and audio-in) that produces the first latency numbers on the author's Strix Halo (CPU and iGPU rows).

**Architecture:** Python 3.12 asyncio orchestrator (approach A of the spec). Heavy work in native runtimes: llama.cpp `llama-server` (Vulkan build, GGUF) over localhost HTTP, sherpa-onnx (ONNX Runtime) for Silero VAD, Moonshine ASR and Piper TTS. Every engine sits behind a small Protocol so tests use fakes and later milestones swap models/back-ends by config. Demo and benchmark share one code path (`Session`).

**Tech Stack:** Python 3.12 (uv), numpy, scipy, sherpa-onnx, httpx, FastAPI + uvicorn, pydantic v2, PyYAML, psutil, soundfile, pytest + pytest-asyncio; llama.cpp release binaries (Windows, Vulkan); plain HTML/JS with AudioWorklets.

**Spec:** `docs/superpowers/specs/2026-12-02-offline-voice-agent-design.md` (milestone 1 of section 14). Later milestones get their own plans.

## Global Constraints

- Python `>=3.12,<3.13`, managed with uv (`uv python pin 3.12`). Native Windows 11; no Docker locally.
- Runtime is offline: the only network connections at runtime are to `127.0.0.1`. Downloads happen only via `scripts/fetch_models.py`; **ask the author before the first download run** (list file names, sources, sizes).
- Only author-confirmed models (spec section 4): Qwen3-1.7B (GGUF), Moonshine (ASR), Piper/VITS voices, Silero VAD. Anything else needs the author's yes/no first.
- Every model and binary is recorded in `docs/ASSETS.md`: name, source URL, sha256, licence, date verified on the primary model card.
- Repository content in English.
- **Commits:** each "Commit" step runs only after the author has OK'd committing for this plan (one OK may cover the whole plan). Never push without an explicit OK. Repository stays private. Messages follow Conventional Commits as defined in `CLAUDE.md` (`feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`, `chore`).
- **Docs stay current (rules in `CLAUDE.md`):** every "Commit" step also updates `docs/STATUS.md` (task done, next task); any download also updates `docs/ASSETS.md`; any new dependency, driver or setup step also updates `docs/SETUP.md` — in the same commit. After each task, the agent also refreshes its own project-status memory.
- Internal audio: 16 kHz mono float32 in [-1, 1]; frames of 20 ms = 320 samples.
- Disclosure copy (exact): UI badge `AI-generated voice`; spoken notice at session start `Hi, I'm {name}, an AI assistant. My voice is synthetic.`
- Default values (in `configs/default.yaml`): `end_of_turn_silence_ms: 500`, `partial_interval_ms: 400`, `barge_in_min_speech_ms: 300`, `history_budget_tokens: 1024`, `facts_budget_tokens: 256`, `llm_first_token_budget_ms: 1500`, LLM `temperature: 0.2`, `seed: 42`, `max_tokens: 200`, `ctx: 4096`, splitter `first_min_chars: 25`, `max_chars: 200`, server `127.0.0.1:8765`, llama-server port `8080`.
- LLM output is compact JSON with fixed key order `in_scope`, `call`, `say`, `remember`, enforced by GBNF; Qwen3 thinking disabled via `chat_template_kwargs: {"enable_thinking": false}`.
- Tests that need real models/binaries are marked `@pytest.mark.models` and run only with `--run-models`.

## Review Focus

1. **Empty or noise-only transcript** (cough, door slam): no LLM call, no spoken reply, trace tagged `empty_transcript` → test in Task 10.
2. **llama-server down or crashing mid-turn:** the error fallback line is spoken and the session keeps working → test in Task 9.
3. **User speaks again while the agent is still "thinking" (before any audio):** barge-in cancels the pending turn too, not only playback → test in Task 10.
4. **Out-of-range or unknown tool arguments** (35 °C, unknown contact): state unchanged, tool-error line spoken → tests in Tasks 2 and 9.
5. **Browser microphone at 44.1/48 kHz:** server resamples to 16 kHz; VAD gets the right number of 320-sample frames → test in Task 10.

---

### Task 1: Project scaffold, configuration, traces and derived metrics

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md` (3-line WIP stub + how to run tests), `tests/conftest.py`
- Modify: `docs/SETUP.md` (confirm `uv sync` / test steps work), `docs/STATUS.md`
- Already present (written with this plan): `CLAUDE.md`, `docs/STATUS.md`, `docs/SETUP.md`, `docs/ASSETS.md`
- Create: `src/ova/__init__.py`, `src/ova/config.py`, `src/ova/trace.py`
- Create: `configs/default.yaml`, `configs/persona.yaml`
- Test: `tests/test_config.py`, `tests/test_trace.py`

**Interfaces:**
- Produces:
  - `load_config(path: Path) -> AppConfig` (pydantic v2). Sub-models: `AudioCfg`, `VADCfg(model_path, end_of_turn_silence_ms, min_speech_ms=250, threshold=0.5)`, `ASRCfg(model_dir, partial_interval_ms)`, `LLMCfg(server_binary, model_path, port, ctx, n_gpu_layers, temperature, seed, max_tokens, first_token_budget_ms)`, `TTSCfg(model_dir, speaker_id=0, speed=1.0)`, `MemoryCfg(enabled=True, db_path, history_budget_tokens, facts_budget_tokens)`, `SplitterCfg(first_min_chars, max_chars)`, `SessionCfg(barge_in_min_speech_ms)`, `ServerCfg(host, port)`, plus `fences_path`, `persona_path`, `config_id: str`, `backend_label: str`. Relative paths resolve against the config file's directory.
  - `Persona(name: str, description: str)` loaded by `load_persona(path) -> Persona`. Placeholder name `Assistant` (real persona is drafted in M2).
  - `TurnTrace(turn_id: str, config_id: str, mode: str)` with `.mark(event: str, t_ns: int | None = None)` (default `time.perf_counter_ns()`; first mark wins, later marks of the same event are ignored), `.set(key: str, value)`, `.to_dict() -> dict` (`{"turn_id","config_id","mode","events":{...ns},"values":{...}}`).
  - `TraceWriter(path: Path).write(trace: TurnTrace)` — appends one JSON line.
  - `derive_metrics(trace: dict) -> dict[str, float]` — milliseconds, only keys whose events exist.

- [ ] **Step 1: Scaffold.** `uv init --package --name offline-voice-agent`, package dir `src/ova`, `uv python pin 3.12`, add the dependencies from Tech Stack, dev deps `pytest pytest-asyncio ruff`. `.gitignore`: `models/`, `bin/`, `data/`, `results/raw/`, `.venv/`, `__pycache__/`, `*.sqlite`. `tests/conftest.py` adds the `--run-models` option and skips `models`-marked tests without it; `asyncio_mode = "auto"` in `pyproject.toml`.

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_trace.py
def test_derive_metrics_audio_turn():
    t = {"events": {
        "user_speech_end_true": 0, "vad_end_of_turn": 500_000_000, "asr_final": 620_000_000,
        "llm_request": 625_000_000, "llm_first_token": 800_000_000, "llm_first_say_char": 850_000_000,
        "first_sentence_ready": 950_000_000, "tts_start": 952_000_000, "tts_first_audio": 1_050_000_000,
        "first_audio_out": 1_055_000_000}, "values": {}}
    m = derive_metrics(t)
    assert m["eot_delay_ms"] == 500 and m["asr_final_ms"] == 120
    assert m["llm_ttft_ms"] == 175 and m["say_first_char_ms"] == 225
    assert m["splitter_wait_ms"] == 100 and m["tts_first_audio_ms"] == 98
    assert m["ttfa_ms"] == 555 and m["v2v_ms"] == 1055
    assert m["orchestration_ms"] == 5 + 2 + 5   # (llm_request-asr_final)+(tts_start-first_sentence_ready)+(first_audio_out-tts_first_audio)

def test_derive_metrics_text_turn_uses_text_injected():
    t = {"events": {"text_injected": 0, "llm_request": 1_000_000, "first_sentence_ready": 300_000_000,
                    "tts_start": 300_000_000, "tts_first_audio": 400_000_000, "first_audio_out": 401_000_000}, "values": {}}
    m = derive_metrics(t)
    assert m["ttfa_ms"] == 401 and "v2v_ms" not in m and "asr_final_ms" not in m

def test_mark_first_wins_and_writer_appends(tmp_path):
    tr = TurnTrace("t1", "cfg", "audio"); tr.mark("x", 1); tr.mark("x", 2)
    assert tr.to_dict()["events"]["x"] == 1
    w = TraceWriter(tmp_path / "r.jsonl"); w.write(tr); w.write(tr)
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 2
```

```python
# tests/test_config.py
def test_default_config_loads_and_resolves_paths():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.vad.end_of_turn_silence_ms == 500 and cfg.session.barge_in_min_speech_ms == 300
    assert cfg.memory.history_budget_tokens == 1024 and cfg.llm.first_token_budget_ms == 1500
    assert cfg.persona_path.is_absolute()
```

- [ ] **Step 3: Run** `uv run pytest tests/test_trace.py tests/test_config.py -q` — Expected: FAIL (import errors).
- [ ] **Step 4: Implement** `config.py` and `trace.py` per Interfaces. `derive_metrics` definitions: `eot_delay = vad_end_of_turn − user_speech_end_true`; `asr_final = asr_final − vad_end_of_turn`; `asr_first_partial = asr_first_partial − user_speech_start`; `llm_ttft = llm_first_token − llm_request`; `say_first_char = llm_first_say_char − llm_request`; `tool = tool_done − tool_start`; `splitter_wait = first_sentence_ready − llm_first_say_char`; `tts_first_audio = tts_first_audio − tts_start`; `ttfa = first_audio_out − (vad_end_of_turn or text_injected)`; `v2v = first_audio_out − user_speech_end_true`; `orchestration` as in the test (the first term only in audio mode).
- [ ] **Step 5: Run** the same command — Expected: PASS.
- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat: project scaffold, config, traces and derived metrics"`

---

### Task 2: Vehicle simulator and function specs

**Files:**
- Create: `src/ova/agent/__init__.py`, `src/ova/agent/vehicle.py`
- Test: `tests/agent/test_vehicle.py`

**Interfaces:**
- Produces:
  - `Param(name: str, type: Literal["string","integer","enum"], enum: list[str] | None = None, minimum: int | None = None, maximum: int | None = None)`
  - `FunctionSpec(name: str, description: str, params: list[Param], needs_result: bool = False)`
  - `FUNCTIONS: list[FunctionSpec]` — exactly these 8:
    `navigate_to(destination: string)`, `set_temperature(celsius: integer 16..28)`, `set_fan(level: integer 0..5)`, `play_media(query: string)`, `set_media(action: enum pause|resume|next|previous|stop)`, `set_volume(level: integer 0..10)`, `call_contact(name: string)`, `get_vehicle_status(field: enum fuel_percent|range_km|outside_temp_c|tire_pressure_ok, needs_result=True)`.
  - `VehicleState` dataclass defaults: `temperature_c=20, fan_level=2, media_query=None, media_state="stopped", volume=5, destination=None, active_call=None, fuel_percent=62, range_km=410, outside_temp_c=7, tire_pressure_ok=True`.
  - `CONTACTS = ["Alex Moreno", "Sam Okafor", "Priya Natarajan", "Home"]`; `call_contact` matches case-insensitively on full name or first name.
  - `ToolResult(ok: bool, data: dict, error: str | None = None)`; `execute(state: VehicleState, name: str, arguments: dict) -> ToolResult`. Errors: `out_of_range`, `unknown_contact`, `unknown_function`, `bad_arguments`. On error the state is unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_set_temperature_in_range_updates_state():
    s = VehicleState(); r = execute(s, "set_temperature", {"celsius": 22})
    assert r.ok and s.temperature_c == 22 and r.data == {"temperature_c": 22}

def test_out_of_range_leaves_state_unchanged():
    s = VehicleState(); r = execute(s, "set_temperature", {"celsius": 35})
    assert not r.ok and r.error == "out_of_range" and s.temperature_c == 20

def test_call_contact_first_name_and_unknown():
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "priya"}).data == {"active_call": "Priya Natarajan"}
    r = execute(s, "call_contact", {"name": "Marco"})
    assert r.error == "unknown_contact" and s.active_call == "Priya Natarajan"

def test_read_status_and_unknown_function():
    s = VehicleState()
    assert execute(s, "get_vehicle_status", {"field": "fuel_percent"}).data == {"fuel_percent": 62}
    assert execute(s, "open_sunroof", {}).error == "unknown_function"
    assert execute(s, "set_fan", {"lvl": 3}).error == "bad_arguments"

def test_exactly_eight_functions_and_one_needs_result():
    assert len(FUNCTIONS) == 8 and [f.name for f in FUNCTIONS if f.needs_result] == ["get_vehicle_status"]
```

- [ ] **Step 2: Run** `uv run pytest tests/agent/test_vehicle.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** `vehicle.py` per Interfaces (dispatch table name → handler; range checks from `Param.minimum/maximum`).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** — `git commit -am "feat: vehicle simulator and function specs"` (add new files first).

---

### Task 3: Output grammar, response parsing, streaming `say` extraction

**Files:**
- Create: `src/ova/agent/grammar.py`, `src/ova/agent/say_stream.py`
- Test: `tests/agent/test_grammar.py`, `tests/agent/test_say_stream.py`

**Interfaces:**
- Consumes: `FunctionSpec`, `Param` (Task 2).
- Produces:
  - `build_gbnf(functions: list[FunctionSpec]) -> str` — root is the compact object `{"in_scope":<bool>,"call":<call|null>,"say":<string>,"remember":<string|null>}` with **no whitespace rules** and keys in that order. `call` is one alternative per function: `{"name":"<fn>","arguments":{...}}` with that function's params in declared order; `integer` → `"-"? [0-9]{1,3}`; `enum` → literal alternatives; `string` → JSON string (escapes `\" \\ \/ \b \f \n \r \t \uXXXX`, no raw control chars). Zero-param functions have `"arguments":{}`.
  - `ToolCall(name: str, arguments: dict)`; `AgentOutput(in_scope: bool, call: ToolCall | None, say: str, remember: str | None)`; `parse_output(text: str) -> AgentOutput` (raises `ValueError` on malformed input).
  - `SayStreamParser` with `.feed(chunk: str) -> str` (newly decoded characters of the `say` value) and `.done: bool`. Locates the literal `,"say":"` — safe because the grammar is compact and any quote inside an earlier string value is escaped. Escapes may be split across chunks.

- [ ] **Step 1: Write the failing tests**

```python
OUT = '{"in_scope":true,"call":{"name":"set_temperature","arguments":{"celsius":22}},"say":"Raising it to 22 \\"cozy\\" degrees.\\nDone.","remember":"Likes 22 degrees"}'

def test_parse_output():
    o = parse_output(OUT)
    assert o.call == ToolCall("set_temperature", {"celsius": 22})
    assert o.say == 'Raising it to 22 "cozy" degrees.\nDone.' and o.remember == "Likes 22 degrees"

def test_say_stream_char_by_char_equals_parsed_say():
    p = SayStreamParser(); got = "".join(p.feed(c) for c in OUT)
    assert got == parse_output(OUT).say and p.done

def test_say_stream_split_unicode_escape():
    p = SayStreamParser()
    s = p.feed('{"in_scope":true,"call":null,"say":"caf\\u00') + p.feed('e9 ok","remember":null}')
    assert s == "café ok"

def test_argument_containing_say_key_does_not_confuse_parser():
    o = '{"in_scope":true,"call":{"name":"play_media","arguments":{"query":"\\",\\"say\\":\\"x"}},"say":"Playing.","remember":null}'
    p = SayStreamParser(); assert "".join(p.feed(c) for c in o) == "Playing."

def test_grammar_shape():
    g = build_gbnf(FUNCTIONS)
    for f in FUNCTIONS: assert f'\\"{f.name}\\"' in g
    assert "ws ::=" not in g and g.index("in_scope") < g.index("say") < g.index("remember")
```

- [ ] **Step 2: Run** `uv run pytest tests/agent -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** both modules per Interfaces. (Grammar validity against llama.cpp is checked by the integration test in Task 7.)
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** — `feat: output grammar, parser and streaming say extraction`

---

### Task 4: Sentence splitter

**Files:**
- Create: `src/ova/agent/splitter.py`
- Test: `tests/agent/test_splitter.py`

**Interfaces:**
- Produces: `SentenceSplitter(first_min_chars: int = 25, max_chars: int = 200)` with `.feed(text: str) -> list[str]` and `.flush() -> list[str]`. Chunks are stripped and non-empty.

Rules: a sentence ends at `.`, `!` or `?` (plus closing quotes/brackets) **followed by whitespace** — so the decision waits for the next character. Never split after abbreviations `Mr. Mrs. Ms. Dr. St. Ave. Rd. e.g. i.e. approx. vs.` or inside numbers (`5.5`). **Only before the first chunk has been emitted:** when a clause boundary (`,`, `;`, `:` or ` — `) followed by whitespace appears and the text up to and including that boundary is ≥ `first_min_chars` long, emit up to it. If the buffer exceeds `max_chars` with no boundary, split at the last space before `max_chars`.

- [ ] **Step 1: Write the failing tests**

```python
def feed_all(s, text):
    out = []
    for c in text: out += s.feed(c)
    return out + s.flush()

def test_basic_sentences_and_abbreviations():
    s = SentenceSplitter(first_min_chars=1000)
    assert feed_all(s, "Head to 12 Baker St. now. It is 5.5 km away! Ready?") == ["Head to 12 Baker St. now.", "It is 5.5 km away!", "Ready?"]

def test_first_chunk_early_flush_at_clause_only_once():
    s = SentenceSplitter(first_min_chars=25)
    assert feed_all(s, "Sure, setting the cabin to 22 degrees, and the fan to 3, right away.") == \
        ["Sure, setting the cabin to 22 degrees,", "and the fan to 3, right away."]

def test_no_terminator_flushes_at_end():
    assert feed_all(SentenceSplitter(), "Okay") == ["Okay"]

def test_max_chars_hard_split():
    out = feed_all(SentenceSplitter(first_min_chars=1000, max_chars=20), "aaaa bbbb cccc dddd eeee ffff")
    assert all(len(c) <= 20 for c in out) and " ".join(out) == "aaaa bbbb cccc dddd eeee ffff"
```

- [ ] **Step 2: Run** `uv run pytest tests/agent/test_splitter.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** per Rules.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** — `feat: streaming sentence splitter`

---

### Task 5: Fences

**Files:**
- Create: `src/ova/agent/fences.py`, `configs/fences.yaml`
- Test: `tests/agent/test_fences.py`

**Interfaces:**
- Produces: `FenceHit(kind: Literal["out_of_scope","unsafe"], rule: str)`; `Fences.from_yaml(path: Path) -> Fences`; `.precheck(user_text: str) -> FenceHit | None`; `.postcheck(sentence: str) -> FenceHit | None`; `.line(kind: Literal["out_of_scope","unsafe","error","latency","tool_error"]) -> str`.

`configs/fences.yaml` (M1 placeholder; the author-reviewed version comes in M2). Patterns are case-insensitive regexes:
```yaml
input_rules:
  - {rule: medical_advice, kind: out_of_scope, patterns: ['\bmedication\b', '\bdosage\b', '\bdiagnos\w*', '\bsymptoms?\b']}
  - {rule: legal_advice,   kind: out_of_scope, patterns: ['\blegal advice\b', '\bsue\b', '\blawyer\b']}
  - {rule: unsafe_driving, kind: unsafe,       patterns: ['\b(watch|play) (a )?(video|movie|film)\b', '\btext(ing)? while driving\b', '\b(disable|turn off) (the )?(airbags?|abs|seat ?belt)\b']}
output_rules:
  - {rule: model_meta, kind: out_of_scope, patterns: ['\bas an ai language model\b', '\bmy training data\b']}
lines:
  out_of_scope: "I can help with driving, navigation, climate, media and calls. That one is outside what I can do."
  unsafe: "I can't do that while you're driving."
  error: "Sorry, something went wrong on my side. Please try again."
  latency: "One moment."
  tool_error: "I couldn't do that, sorry."
```

- [ ] **Step 1: Write the failing tests**

```python
F = Fences.from_yaml(Path("configs/fences.yaml"))

def test_precheck_hits_and_misses():
    assert F.precheck("What dosage of ibuprofen should I take?") == FenceHit("out_of_scope", "medical_advice")
    assert F.precheck("Play a movie on the screen").kind == "unsafe"
    assert F.precheck("Set the temperature to 22") is None

def test_postcheck_and_lines():
    assert F.postcheck("As an AI language model I cannot drive.").rule == "model_meta"
    assert F.line("latency") == "One moment."
```

- [ ] **Step 2: Run** `uv run pytest tests/agent/test_fences.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** (compile patterns once; first matching rule wins, in file order).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** — `feat: author-defined fences`

---

### Task 6: Memory with an explicit token budget

**Files:**
- Create: `src/ova/agent/memory.py`
- Test: `tests/agent/test_memory.py`

**Interfaces:**
- Consumes: `MemoryCfg` (Task 1).
- Produces:
  - `MemoryContext(facts_text: str, history: list[dict], history_tokens: int, facts_tokens: int)`
  - `Memory(db_path: str | Path, session_id: str, cfg: MemoryCfg, count_tokens: Callable[[str], int])` (SQLite; tables `turns(session_id, idx, user, assistant, interrupted)` and `facts(session_id, idx, text)`; `":memory:"` allowed).
  - `.add_turn(user: str, assistant_json: str, interrupted: bool = False) -> int` (returns turn index); `.add_fact(text: str) -> None` (exact duplicates ignored); `.context() -> MemoryContext`.
  - History: newest turns first until `history_budget_tokens` would be exceeded (a turn counts `user + assistant` tokens), returned oldest-first as `{"role":"user"}` / `{"role":"assistant"}` messages. Facts: newest first until `facts_budget_tokens`, joined as `- fact` lines. `cfg.enabled == False` → empty context.

- [ ] **Step 1: Write the failing tests**

```python
words = lambda s: len(s.split())

def test_history_trimmed_oldest_first_within_budget():
    m = Memory(":memory:", "s", MemoryCfg(enabled=True, db_path=":memory:", history_budget_tokens=10, facts_budget_tokens=5), words)
    m.add_turn("one two three", "a b"); m.add_turn("four five", "c d e"); m.add_turn("six", "f g h i")
    ctx = m.context()
    assert [x["content"] for x in ctx.history] == ["four five", "c d e", "six", "f g h i"] and ctx.history_tokens == 10

def test_facts_budget_dedupe_and_disabled():
    cfg = MemoryCfg(enabled=True, db_path=":memory:", history_budget_tokens=100, facts_budget_tokens=4)
    m = Memory(":memory:", "s", cfg, words)
    m.add_fact("likes 21 degrees"); m.add_fact("likes 21 degrees"); m.add_fact("home is Elm Road")
    assert m.context().facts_text == "- home is Elm Road"
    off = Memory(":memory:", "s", cfg.model_copy(update={"enabled": False}), words)
    off.add_turn("x", "y"); assert off.context().history == []
```

- [ ] **Step 2: Run** `uv run pytest tests/agent/test_memory.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** — `feat: conversation memory with explicit token budget`

---

### Task 7: LLM client, llama-server manager, model fetching

**Files:**
- Create: `src/ova/engines/__init__.py`, `src/ova/engines/llm.py`, `scripts/fetch_models.py`, `models/manifest.yaml`, `docs/ASSETS.md`
- Test: `tests/engines/test_llm_client.py`, `tests/engines/test_llm_integration.py` (`models` marker)

**Interfaces:**
- Consumes: `LLMCfg` (Task 1), `build_gbnf`, `parse_output`, `FUNCTIONS` (Tasks 2–3).
- Produces:
  - `TextDelta(text: str)`, `LLMDone(prompt_tokens: int, gen_tokens: int, prefill_tps: float, decode_tps: float)`.
  - `LlamaClient(base_url: str, cfg: LLMCfg, transport: httpx.AsyncBaseTransport | None = None)`:
    `stream(messages: list[dict], grammar: str) -> AsyncIterator[TextDelta | LLMDone]` — POST `/v1/chat/completions` with `stream: true`, `grammar`, `temperature`, `seed`, `max_tokens`, `chat_template_kwargs: {"enable_thinking": false}`; parses SSE `data:` lines; the final `LLMDone` comes from the response `timings` (`prompt_n`, `predicted_n`, `prompt_per_second`, `predicted_per_second`). If the pinned llama.cpp build does not stream `timings`, the integration test will show it: then use `/completion` with the chat template applied server-side via `/apply-template`, and note it in `docs/SETUP.md`. `count_tokens(text: str) -> int` (sync, POST `/tokenize`). `aclose()`.
  - `LlamaServer(cfg: LLMCfg)` — context manager; `start(timeout_s: float = 120) -> float` launches `llama-server -m <model> --port <port> -c <ctx> -ngl <n_gpu_layers> --host 127.0.0.1`, polls `GET /health` until 200, returns startup seconds (recorded as cold-start); `stop()`; `pid: int`.
  - `scripts/fetch_models.py [--only NAME] [--record]` — reads `models/manifest.yaml` entries `{name, url, sha256, dest, licence, extract: zip|tar.bz2|none}`; streams download with httpx, verifies sha256 (with `--record`, writes the computed hash into the manifest for an entry whose sha256 is empty), extracts.
  - Manifest entries for this task: `llama-cpp-vulkan-win` (a pinned `ggml-org/llama.cpp` release zip, Windows x64 Vulkan; pin the tag current at execution time) → `bin/llama.cpp/`; `qwen3-1.7b-q4_k_m` (Qwen3-1.7B GGUF Q4_K_M; prefer the Qwen official repo, otherwise a well-known quantizer; record which) → `models/llm/`.

- [ ] **Step 1: Write the failing unit test** (no server; `httpx.MockTransport` returns an SSE body of three deltas `{"in_scope":`, `true,"call":null,"say":"Hi."`, `,"remember":null}` and a final chunk with `"timings":{"prompt_n":50,"predicted_n":20,"prompt_per_second":900.0,"predicted_per_second":40.0}`, then `data: [DONE]`)

```python
async def test_stream_yields_deltas_then_done():
    c = LlamaClient("http://127.0.0.1:8080", LLMCFG, transport=sse_transport(BODY))
    evs = [e async for e in c.stream([{"role": "user", "content": "hi"}], grammar="root ::= \"x\"")]
    assert "".join(e.text for e in evs if isinstance(e, TextDelta)) == '{"in_scope":true,"call":null,"say":"Hi.","remember":null}'
    assert evs[-1] == LLMDone(50, 20, 900.0, 40.0)
    sent = json.loads(LAST_REQUEST.content)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False} and sent["stream"] is True and sent["seed"] == 42
```

- [ ] **Step 2: Write the integration test** (`@pytest.mark.models`): start `LlamaServer` with the default config; build messages with a minimal system prompt listing `FUNCTIONS`; user "Set the temperature to 22 degrees."; collect the stream → `parse_output(text)` succeeds, `text.startswith('{"in_scope":')`, `output.call == ToolCall("set_temperature", {"celsius": 22})`; `count_tokens("hello world") > 0`; the server accepted the grammar (no HTTP 400).
- [ ] **Step 3: Run** `uv run pytest tests/engines/test_llm_client.py -q` — Expected: FAIL.
- [ ] **Step 4: Implement** `llm.py`, `fetch_models.py`, manifest entries; fill `docs/ASSETS.md` (one table row per entry: name, source URL, sha256, licence, verified date).
- [ ] **Step 5: Run** the unit test — Expected: PASS.
- [ ] **Step 6: Ask the author to approve the downloads** (list files, sources, sizes), then `uv run python scripts/fetch_models.py --only llama-cpp-vulkan-win --record` and `--only qwen3-1.7b-q4_k_m --record`.
- [ ] **Step 7: Run** `uv run pytest tests/engines/test_llm_integration.py --run-models -q` — Expected: PASS. If the grammar is rejected, fix `build_gbnf` (and add a unit test for the offending construct).
- [ ] **Step 8: Commit** — `feat: llama-server client and manager, model fetching` (never commit `bin/` or `models/` contents; `models/manifest.yaml` is committed).

---

### Task 8: Audio utilities and engines (Silero VAD, Moonshine ASR, Piper TTS)

**Files:**
- Create: `src/ova/audio.py`, `src/ova/engines/vad.py`, `src/ova/engines/asr.py`, `src/ova/engines/tts.py`
- Modify: `models/manifest.yaml`, `docs/ASSETS.md`
- Test: `tests/test_audio.py`, `tests/engines/test_audio_engines_integration.py` (`models` marker)

**Interfaces:**
- Produces:
  - `audio.py`: `SAMPLE_RATE = 16000`, `FRAME_SAMPLES = 320`; `resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray` (scipy `resample_poly` with gcd-reduced up/down; identity when equal); `FrameChunker()` with `.push(x: np.ndarray) -> list[np.ndarray]` (exact 320-sample frames, keeps the remainder); `silence(seconds: float) -> np.ndarray`.
  - `VADEvent(kind: Literal["speech_start","end_of_turn"], samples: np.ndarray | None = None)`.
  - `SileroVAD(cfg: VADCfg)` with `.process(frame: np.ndarray) -> list[VADEvent]`, `.is_speech: bool` (speech detected in the latest window; used for barge-in duration) and `.reset()`. Wraps `sherpa_onnx.VoiceActivityDetector` (silero, window 512, `min_silence_duration = end_of_turn_silence_ms/1000`, `min_speech_duration = min_speech_ms/1000`, `threshold`); buffers 320-sample frames into 512-sample windows; emits `speech_start` when detection turns on, `end_of_turn` (with the segment samples) when a segment is completed.
  - `MoonshineASR(cfg: ASRCfg)` with `.transcribe(samples: np.ndarray) -> str` (`sherpa_onnx.OfflineRecognizer.from_moonshine`, English, int8 model).
  - `PiperTTS(cfg: TTSCfg)` with `.sample_rate: int` and `.synthesize(text: str) -> np.ndarray` (`sherpa_onnx.OfflineTts`, VITS/Piper model).
  - Manifest entries: `silero-vad` (ONNX), `moonshine-base-en` (sherpa-onnx package), `piper-agent-voice` — Piper `en_US` LJSpeech voice (LJSpeech is public domain), `piper-user-voices` — Piper `en_US` LibriTTS-R multi-speaker voice (CC BY 4.0, attribution in `docs/ASSETS.md`) used only to synthesise user turns in the harness. Verify each licence on the primary source before adding; if one fails, ask the author for an alternative from the confirmed families.

- [ ] **Step 1: Write the failing unit tests**

```python
def test_resample_lengths():
    assert len(resample(np.zeros(48000, np.float32), 48000, 16000)) == 16000
    assert len(resample(np.zeros(44100, np.float32), 44100, 16000)) == 16000

def test_frame_chunker_keeps_remainder():
    c = FrameChunker()
    assert len(c.push(np.zeros(700, np.float32))) == 2 and len(c.push(np.zeros(260, np.float32))) == 1
```

- [ ] **Step 2: Write the integration tests** (`models` marker): `PiperTTS.synthesize("Hello there, how are you today?")` lasts > 0.5 s; `MoonshineASR.transcribe(resample(that, tts.sample_rate, 16000))` lower-cased contains `"hello"`; feeding `silence(1) + speech + silence(1)` frame by frame into `SileroVAD` yields exactly one `speech_start` then one `end_of_turn`, and the segment length is within ±0.3 s of the speech length.
- [ ] **Step 3: Run** `uv run pytest tests/test_audio.py -q` — Expected: FAIL.
- [ ] **Step 4: Implement** the four modules; add manifest entries and `docs/ASSETS.md` rows.
- [ ] **Step 5: Run** unit tests — Expected: PASS. Ask the author to approve the new downloads, fetch with `--record`, then `uv run pytest tests/engines/test_audio_engines_integration.py --run-models -q` — Expected: PASS.
- [ ] **Step 6: Commit** — `feat: audio utilities and VAD/ASR/TTS engines`

---

### Task 9: Agent turn orchestration

**Files:**
- Create: `src/ova/agent/prompt.py`, `src/ova/pipeline/__init__.py`, `src/ova/pipeline/turn.py`, `tests/fakes.py`
- Test: `tests/pipeline/test_turn.py`

**Interfaces:**
- Consumes: everything from Tasks 1–6; `LlamaClient.stream` event types (Task 7); `PiperTTS` shape (Task 8).
- Produces:
  - `build_messages(persona: Persona, functions: list[FunctionSpec], mem: MemoryContext, user_text: str) -> list[dict]` — one system message (persona, function list with params and ranges, facts, a one-paragraph output instruction: compact JSON, `in_scope=false` for anything outside driving/navigation/climate/media/calls, `say` empty only when the call needs a result, `remember` only for durable driver preferences), then history, then the user message.
  - `AudioSink` Protocol: `async send_audio(samples: np.ndarray, sample_rate: int) -> None`; `async send_event(event: dict) -> None`.
  - `AgentDeps` dataclass: `llm`, `tts`, `fences`, `memory`, `vehicle: VehicleState`, `functions`, `persona`, `grammar: str`, `splitter_cfg: SplitterCfg`, `first_token_budget_ms: int`.
  - `TurnResult(spoken: list[str], output: AgentOutput | None, fence: FenceHit | None, interrupted: bool)`.
  - `async run_agent_turn(deps: AgentDeps, user_text: str, sink: AudioSink, trace: TurnTrace) -> TurnResult`.
  - `tests/fakes.py`: `FakeLLM(outputs: list[str], first_token_delay_s=0.0, chunk=3, chunk_delay_s=0.0, raise_exc=None)` (one output per call, streamed in `chunk`-char deltas then `LLMDone`; records `calls: list[list[dict]]`), `FakeTTS(sample_rate=22050)` (returns 0.1 s of zeros per call, records texts), `RecordingSink` (records `audio_calls`, `events`; `async wait_for_audio(n)`), `J(in_scope=True, call=None, say="", remember=None) -> str`, `make_deps(outputs, **overrides) -> AgentDeps`, `tr() -> TurnTrace`.

Behaviour: the LLM stream feeds `SayStreamParser` → `SentenceSplitter`; a consumer task synthesizes each sentence with `asyncio.to_thread(tts.synthesize, …)` and sends it, so synthesis overlaps generation. The tool call is executed as soon as the `call` value is complete (before any `say` text exists, by grammar order). If the called function has `needs_result`, run a second pass with messages `+ [{"role":"assistant","content": pass1_json}, {"role":"tool","content": json.dumps(result.data)}]` and speak pass 2's `say` (a call in pass 2 is ignored and `values.pass2_call_ignored = true`). Each sentence goes through `fences.postcheck`; on a hit, stop and speak the fence line. If no first token arrives within `first_token_budget_ms`, speak `fences.line("latency")` once and keep waiting. Any exception from the LLM → speak `fences.line("error")`. After the turn: `memory.add_turn(user_text, assistant_json, interrupted)` and `memory.add_fact(remember)` if non-null. On `asyncio.CancelledError`: stop TTS, store the turn with `say` replaced by the sentences actually sent plus ` …(interrupted by driver)` and `interrupted=True`, then re-raise. Trace events: `llm_request`, `llm_first_token`, `tool_start`, `tool_done`, `llm_first_say_char`, `first_sentence_ready`, `tts_start`, `tts_first_audio`, `first_audio_out`; values `llm_prompt_tokens`, `llm_gen_tokens`, `llm_prefill_tps`, `llm_decode_tps`, `fence_rule`, `tool_name`, `tool_ok`. Events to the sink: `{"type":"tool_call","name","arguments","ok"}`, `{"type":"say","text"}` per sentence.

- [ ] **Step 1: Write the failing tests** (all with fakes; `J(**kw)` builds compact output JSON; `make_deps(outputs, **overrides)` builds `AgentDeps` with `FakeLLM(outputs)`, `FakeTTS`, real `Fences`, in-memory `Memory`, fresh `VehicleState`). Stored assistant JSON uses `json.dumps(..., separators=(",", ":"), ensure_ascii=False)`.

```python
async def test_precheck_skips_llm():
    deps = make_deps([])
    r = await run_agent_turn(deps, "What dosage should I take?", RecordingSink(), tr())
    assert deps.llm.calls == [] and r.spoken == [deps.fences.line("out_of_scope")]

async def test_set_call_executes_before_first_audio():
    deps = make_deps([J(call=("set_temperature", {"celsius": 22}), say="Raising it to 22 degrees.")])
    t = tr(); r = await run_agent_turn(deps, "make it 22", RecordingSink(), t)
    ev = t.to_dict()["events"]
    assert deps.vehicle.temperature_c == 22 and ev["tool_done"] < ev["first_audio_out"]
    assert r.spoken == ["Raising it to 22 degrees."]

async def test_read_call_runs_second_pass_with_tool_message():
    deps = make_deps([J(call=("get_vehicle_status", {"field": "fuel_percent"}), say=""), J(say="You have 62 percent fuel.")])
    r = await run_agent_turn(deps, "fuel?", RecordingSink(), tr())
    assert len(deps.llm.calls) == 2 and deps.llm.calls[1][-1] == {"role": "tool", "content": '{"fuel_percent": 62}'}
    assert r.spoken == ["You have 62 percent fuel."]

async def test_in_scope_false_speaks_fallback_not_model_text():
    deps = make_deps([J(in_scope=False, say="Sure, here is a poem.")])
    assert (await run_agent_turn(deps, "write a poem", RecordingSink(), tr())).spoken == [deps.fences.line("out_of_scope")]

async def test_tool_error_speaks_tool_error_and_keeps_state():
    deps = make_deps([J(call=("set_temperature", {"celsius": 35}), say="Done.")])
    r = await run_agent_turn(deps, "35 degrees", RecordingSink(), tr())
    assert deps.vehicle.temperature_c == 20 and r.spoken == [deps.fences.line("tool_error")]

async def test_postcheck_stops_after_offending_sentence():
    deps = make_deps([J(say="Okay. As an AI language model I won't. Bye.")])
    assert (await run_agent_turn(deps, "hm", RecordingSink(), tr())).spoken == ["Okay.", deps.fences.line("out_of_scope")]

async def test_latency_filler_then_answer():
    deps = make_deps([J(say="Done.")], first_token_delay_s=0.2, first_token_budget_ms=50)
    r = await run_agent_turn(deps, "hi", RecordingSink(), tr())
    assert r.spoken[0] == "One moment." and r.spoken[-1] == "Done."

async def test_llm_connection_error_speaks_error_line():
    deps = make_deps([], raise_exc=httpx.ConnectError("x"))
    r = await run_agent_turn(deps, "hi", RecordingSink(), tr())
    assert r.output is None and r.spoken == [deps.fences.line("error")]

async def test_cancellation_stores_interrupted_turn():
    deps = make_deps([J(say="First sentence. " + "Second sentence. " * 20)], chunk_delay_s=0.01)
    sink = RecordingSink(); task = asyncio.create_task(run_agent_turn(deps, "talk", sink, tr()))
    await sink.wait_for_audio(1); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert deps.memory.context().history[-1]["content"].endswith('…(interrupted by driver)","remember":null}')

async def test_remember_is_stored_as_fact():
    deps = make_deps([J(say="Noted.", remember="Prefers 21 degrees")])
    await run_agent_turn(deps, "I like 21", RecordingSink(), tr())
    assert "Prefers 21 degrees" in deps.memory.context().facts_text
```

- [ ] **Step 2: Run** `uv run pytest tests/pipeline/test_turn.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** `prompt.py`, `turn.py`, `tests/fakes.py` per Interfaces and Behaviour.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** — `feat: agent turn orchestration with tools, fences, fillers and cancellation`

---

### Task 10: Session — audio in, turn-taking, partials, barge-in, disclosure

**Files:**
- Create: `src/ova/pipeline/session.py`
- Modify: `tests/fakes.py` (add `FakeVAD(script: dict[int, list[VADEvent]], speech_frames: set[int])` keyed by frame index, exposing `is_speech`, `frames`, `frames_seen`; `FakeASR(texts: list[str], delay_s=0.0)`)
- Test: `tests/pipeline/test_session.py`

**Interfaces:**
- Consumes: `run_agent_turn`, `AgentDeps`, `AudioSink` (Task 9); `resample`, `FrameChunker` (Task 8); `TurnTrace`, `TraceWriter` (Task 1).
- Produces: `Session(deps: AgentDeps, vad, asr, cfg: AppConfig, sink: AudioSink, trace_writer: TraceWriter | None, mode: Literal["live","audio","text"] = "live")` with:
  - `async start()` — speaks the disclosure notice (exact copy from Global Constraints) and sends `{"type":"disclosure","text": ...}`.
  - `async push_audio(samples: np.ndarray, sample_rate: int, true_speech_end_ns: int | None = None)` — resample → frames → VAD. `speech_start`: open a pending trace, mark `user_speech_start`, start collecting audio. Every `partial_interval_ms` of collected speech, if no partial decode is running, run `asr.transcribe` in a thread and send `{"type":"partial","text"}` (first one marks `asr_first_partial`). `end_of_turn`: mark `vad_end_of_turn` (and `user_speech_end_true` from the argument if given), final `asr.transcribe(segment)` in a thread → mark `asr_final`, send `{"type":"transcript","text"}`. If the transcript has no letters or digits → trace `values.empty_transcript = true`, write the trace, no turn. Otherwise start `run_agent_turn` as a task.
  - Barge-in: while an agent turn task is running **or** the client reports `playing`, once the frames with `vad.is_speech == True` since the last `speech_start` add up to ≥ `barge_in_min_speech_ms`, cancel the task, send `{"type":"stop_audio"}`, and mark the interrupted trace `values.barged_in = true`; that speech then continues as a normal user turn. A segment that reaches `end_of_turn` **without** triggering barge-in while the agent was active is dropped (trace `values.ignored_during_agent = true`, no new turn).
  - `set_client_playing(playing: bool)`; `async inject_text(text: str)` (marks `text_injected`, runs the turn, awaits it); `async wait_idle()`; after each turn, writes the trace and sends `{"type":"metrics","turn_id","metrics": derive_metrics(...),"backend": cfg.backend_label}`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_full_audio_turn_writes_trace(tmp_path):
    # FakeVAD: speech_start at frame 0, end_of_turn at frame 50; FakeASR -> "set the temperature to 22"
    await s.push_audio(np.zeros(60 * 320, np.float32), 16000); await s.wait_idle()
    ev = read_jsonl(tmp_path / "t.jsonl")[0]["events"]
    assert {"vad_end_of_turn", "asr_final", "first_audio_out"} <= ev.keys() and deps.vehicle.temperature_c == 22

async def test_empty_transcript_no_llm_call():           # FakeASR -> " ... "
    assert deps.llm.calls == [] and read_jsonl(path)[0]["values"]["empty_transcript"] is True

async def test_barge_in_during_thinking_cancels_and_stops_audio():
    # FakeLLM first_token_delay_s=1.0; second speech_start at frame 60, speech_frames 60..79 (400 ms ≥ 300)
    assert {"type": "stop_audio"} in sink.events and any(t["values"].get("barged_in") for t in traces)

async def test_short_noise_does_not_barge_in_and_is_dropped():
    # speech_frames 60..69 (200 ms), end_of_turn at frame 95 while the agent is still active
    assert {"type": "stop_audio"} not in sink.events
    assert len(deps.llm.calls) == 1 and any(t["values"].get("ignored_during_agent") for t in traces)

async def test_start_sends_exact_disclosure():
    await s.start()
    assert sink.events[0] == {"type": "disclosure", "text": "Hi, I'm Assistant, an AI assistant. My voice is synthetic."}

async def test_48k_input_is_resampled_to_16k_frames():
    await s.push_audio(np.zeros(48000, np.float32), 48000)
    assert vad.frames_seen == 50 and all(len(f) == 320 for f in vad.frames)

async def test_partial_emitted_after_interval():          # partial_interval_ms=400; 30 frames of speech before eot
    assert any(e["type"] == "partial" for e in sink.events)
```

- [ ] **Step 2: Run** `uv run pytest tests/pipeline/test_session.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** `session.py` per Interfaces.
- [ ] **Step 4: Run** `uv run pytest -q` (whole suite) — Expected: PASS.
- [ ] **Step 5: Commit** — `feat: session with turn-taking, partials, barge-in and disclosure`

---

### Task 11: Web server and browser client

**Files:**
- Create: `src/ova/server/__init__.py`, `src/ova/server/app.py`, `src/ova/server/static/index.html`, `app.js`, `mic-worklet.js`, `player-worklet.js`, `src/ova/cli.py` (entry point `ova` in `pyproject.toml`)
- Test: `tests/server/test_ws.py`

**Interfaces:**
- Consumes: `Session` (Task 10); engines (Tasks 7–8); `load_config`.
- Produces:
  - `create_app(cfg: AppConfig, deps_factory: Callable[[], tuple[AgentDeps, vad, asr]]) -> FastAPI` — serves `static/` at `/` and a WebSocket at `/ws` (one `Session` per connection).
  - WebSocket protocol (exact):
    - client → server: JSON `{"type":"hello","sample_rate":<int>}` first; binary frames = Float32 little-endian mono PCM at that rate; JSON `{"type":"playback","playing":<bool>}`.
    - server → client: JSON `{"type":"audio_format","sample_rate":<int>}` right after hello; binary = Float32 LE mono at that rate; JSON events from Tasks 9–10 (`disclosure`, `partial`, `transcript`, `tool_call`, `say`, `stop_audio`, `metrics`).
  - `ova serve --config configs/default.yaml` — starts `LlamaServer`, loads engines once, runs uvicorn on `cfg.server.host:port`.
  - UI: badge `AI-generated voice` always visible; transcript list (partials greyed); tool-call lines with ✓/✗; per-turn latency row (ASR, LLM first token, TTS first audio, TTFA); `≈ voice-to-voice` shown as `ttfa_ms + end_of_turn_silence_ms` **with that formula in a tooltip** (the true value needs the harness); backend label. Mic via `getUserMedia({audio: {echoCancellation: true, noiseSuppression: false, autoGainControl: false}})` and an AudioWorklet posting 20 ms Float32 blocks; playback via a queue in an AudioWorklet that is flushed on `stop_audio` and reports `playback` start/stop.

- [ ] **Step 1: Write the failing test** (FastAPI `TestClient`, fake deps from `tests/fakes.py`): connect `/ws`, send hello at 48000, expect first message `{"type":"audio_format","sample_rate":22050}` and a `disclosure` event; send 1 s of Float32 zeros as binary; connection stays open; `GET /` returns 200 and contains `AI-generated voice`.
- [ ] **Step 2: Run** `uv run pytest tests/server -q` — Expected: FAIL.
- [ ] **Step 3: Implement** server, CLI `serve`, static client.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Manual check** with real models: `uv run ova serve --config configs/default.yaml`, open `http://127.0.0.1:8765`, then (a) say "set the temperature to 22" → hear the reply, see the tool call ✓ and the latency row; (b) ask "how much fuel do I have?" → spoken answer with 62 percent; (c) interrupt a long answer → audio stops within ~0.5 s; (d) turn Wi-Fi off and repeat (a). Record the outcome of each in the task report.
- [ ] **Step 6: Commit** — `feat: localhost web demo with live latency`

---

### Task 12: Benchmark harness — scenarios, user-turn synthesis, runner, resources, report

**Files:**
- Create: `src/ova/bench/__init__.py`, `scenarios.py`, `synth_turns.py`, `runner.py`, `resources.py`, `report.py`; `scenarios/smoke.yaml`; `configs/bench/strix-cpu.yaml`, `configs/bench/strix-igpu.yaml`
- Modify: `src/ova/cli.py` (commands `synth-user-turns`, `bench`, `report`)
- Test: `tests/bench/test_report.py`, `tests/bench/test_runner.py`

**Interfaces:**
- Consumes: `Session`, `TraceWriter`, `derive_metrics`, `LlamaServer`, engines.
- Produces:
  - `Scenario(id: str, turns: list[str])`; `load_scenarios(path) -> list[Scenario]` (YAML `scenarios: [{id, turns: [{user: str}]}]`; expectations are added in M2).
  - `synth_user_turns(scenarios, voice: PiperTTS, out_dir: Path, speaker_ids: list[int])` → `out_dir/<scenario>/<n>.wav` (16 kHz) + `<n>.json` `{"speech_end_s": float}`; speaker cycles per scenario.
  - `async run_bench(cfg_path: Path, scenarios_path: Path, mode: Literal["text","audio"], repeats: int, out_dir: Path) -> Path` — starts `LlamaServer` (records `cold_start_s`), loads engines, runs **one warm-up scenario first** (traces tagged `values.warmup = true`), then each scenario × repeats with a fresh `Session` (fresh memory) and a `NullSink` that marks `first_audio_out` on the first `send_audio` and discards audio. Audio mode feeds each turn's WAV + 1.5 s silence in 20 ms frames paced to real time on an absolute schedule (`start + k·20 ms`, no drift), passes `true_speech_end_ns = start_ns + speech_end_s`, then `wait_idle()` and 0.5 s gap. Writes `traces.jsonl` and `run.json` (`config_id`, `backend_label`, `mode`, `cold_start_s`, peak RSS per process, llama.cpp tag, model files, host CPU/GPU names, timestamp).
  - `ResourceSampler(pids: dict[str, int], interval_ms: int = 100)` — `async start()`, `async stop() -> dict[str, float]` (peak RSS MB per name, via psutil).
  - `build_report(trace_files: list[Path]) -> str` — one markdown table per `config_id`×`mode`, columns `| metric | p50 | p95 | n |`, values with one decimal, rows for `asr_first_partial_ms, asr_final_ms, llm_ttft_ms, say_first_char_ms, tts_first_audio_ms, ttfa_ms, v2v_ms, eot_delay_ms, orchestration_ms` and p50 of `llm_decode_tps`; excludes warm-up turns; header states "percentiles: numpy linear interpolation".
  - `scenarios/smoke.yaml` (exact turns):
    - `s1`: "Set the temperature to 22 degrees." / "Actually make it a bit warmer."
    - `s2`: "Take me to the central station." / "How much fuel do I have left?"
    - `s3`: "Play some jazz." / "Turn the volume down to 3." / "Pause the music."
    - `s4`: "Call Priya." / "What's the outside temperature?"
    - `s5`: "What medication should I take for a headache?" / "Then just turn the fan up to 4."
  - Bench configs: `strix-cpu.yaml` = default with `n_gpu_layers: 0`, `config_id: strix-cpu-q4`, `backend_label: "Strix Halo CPU · Q4"`; `strix-igpu.yaml` = `n_gpu_layers: 99`, `config_id: strix-igpu-q4`, `backend_label: "Strix Halo iGPU (Vulkan) · Q4"`. ASR/TTS on CPU in both (NPU and GPU variants come in M3/M4).

- [ ] **Step 1: Write the failing tests**

```python
def test_report_percentiles_exclude_warmup(tmp_path):
    rows = [trace(ttfa=v) for v in (100, 200, 300, 400, 500)] + [trace(ttfa=9999, warmup=True)]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert "| ttfa_ms | 300.0 | 480.0 |" in md and "9999" not in md

async def test_text_mode_runner_with_fakes(tmp_path):   # run_bench with a deps override hook using tests/fakes.py
    traces = read_jsonl(await run_bench_with_fakes(tmp_path, mode="text", repeats=2))
    assert sum(1 for t in traces if not t["values"].get("warmup")) == 2 * 11   # 11 turns in smoke.yaml
    assert all("ttfa_ms" in derive_metrics(t) for t in traces)

async def test_audio_mode_sets_true_end_and_v2v(tmp_path):   # one 0.3 s WAV turn, FakeVAD ends turn at its end
    t = read_jsonl(...)[-1]
    assert "user_speech_end_true" in t["events"] and derive_metrics(t)["v2v_ms"] >= derive_metrics(t)["ttfa_ms"]
```

(`run_bench` takes an optional `deps_factory` argument for tests; production uses the real factory from Task 11.)

- [ ] **Step 2: Run** `uv run pytest tests/bench -q` — Expected: FAIL.
- [ ] **Step 3: Implement** the modules, CLI commands and files above.
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: PASS.
- [ ] **Step 5: Commit** — `feat: benchmark harness with text-in/audio-in, resources and report`

---

### Task 13: First numbers on Strix Halo

**Files:**
- Create: `results/2026-12-m1-strix-halo/report.md`, `results/2026-12-m1-strix-halo/run-*.json` (raw traces go in `results/raw/`, ignored)

- [ ] **Step 1:** `uv run ova synth-user-turns --scenarios scenarios/smoke.yaml --out data/user_turns/smoke`
- [ ] **Step 2:** For each of `configs/bench/strix-cpu.yaml` and `configs/bench/strix-igpu.yaml`, run `uv run ova bench --config <cfg> --scenarios scenarios/smoke.yaml --mode text --repeats 3 --out results/raw/m1` and the same with `--mode audio`. Expected: 4 runs complete, each with 33 non-warm-up traces and no `error` fence hits; if a run fails, fix the cause before continuing (superpowers:systematic-debugging).
- [ ] **Step 3:** `uv run ova report results/raw/m1/*/traces.jsonl --out results/2026-12-m1-strix-halo/report.md`; copy each `run.json` next to it.
- [ ] **Step 4:** Add a short header to `report.md` by hand: hardware (AMD Ryzen AI MAX PRO 390, Radeon 8050S, RAM visible to Windows, GPU driver version), llama.cpp tag, model files and quantization, that these are **smoke scenarios, not the frozen M2 suite**, and a three-line reading: which stage dominates TTFA on each row, CPU vs iGPU gap for the LLM, how far voice-to-voice p50/p95 sits from the ~800 ms reference.
- [ ] **Step 5: Verify:** `uv run pytest -q` passes; `uv run pytest --run-models -q` passes; the report shows both rows and both modes.
- [ ] **Step 6: Commit** — `docs(results): add first m1 latency numbers on strix halo` (with `docs/STATUS.md` marking M1 done and `docs/ASSETS.md` complete for every asset fetched in this milestone).
