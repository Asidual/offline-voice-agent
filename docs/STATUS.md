# Project status

_Last updated: 2026-12-02_

## Done

- Employer clearance confirmed by the author (2026-12-02).
- Design spec approved: `docs/superpowers/specs/2026-12-02-offline-voice-agent-design.md`.
- Model front-runners confirmed against the employer veto (spec section 4).
- Milestone 1 plan written and approved: `docs/superpowers/plans/2026-12-02-m1-skeleton-and-harness.md`.
- M1 Task 1 done: project scaffold (uv, `src/ova`, pytest/ruff), `ova.config` (typed YAML config), `ova.trace` (turn traces + derived latency metrics), `configs/default.yaml`, `configs/persona.yaml`.
- M1 Task 2 done: `ova.agent.vehicle` — 8 `FUNCTIONS` specs, `VehicleState`, `CONTACTS`, `execute()` simulator (errors `out_of_range`, `unknown_contact`, `unknown_function`, `bad_arguments`; state unchanged on error).
- M1 Task 3 done: `ova.agent.grammar` (`build_gbnf` GBNF output grammar, `parse_output` -> `AgentOutput`/`ToolCall`), `ova.agent.say_stream` (`SayStreamParser`, streaming extraction of the `say` value). Grammar validity against the real llama-server is checked in Task 7.
- M1 Task 4 done: `ova.agent.splitter` (`SentenceSplitter`: streaming sentence/clause/max-length chunking for the TTS; abbreviation- and number-aware; early clause flush only before the first chunk).
- M1 Task 5 done: `ova.agent.fences` (`Fences.from_yaml`, `precheck`/`postcheck` -> `FenceHit`, `line(kind)`; validates rule kinds and required lines at load) + placeholder `configs/fences.yaml` (author-reviewed version in M2).
- M1 Task 6 done: `ova.agent.memory` (`Memory`, `MemoryContext`) - per-session SQLite turns and facts; `context()` trims history (newest turns first, whole turns only, returned oldest-first) and facts (newest first) to their token budgets; `close()` / context manager.

## In progress

- Milestone 1, executing the plan task by task on branch `m1-skeleton`.

## Next

- M1 Task 7 (next task in the plan); then the rest of M1: pipeline skeleton + benchmark harness + first numbers on Strix Halo.
- Then plans for M2 (frozen test sets) … M7 (video, README, write-up), one at a time.

## Commands that work now

- `uv sync` — install dependencies.
- `uv run pytest -q` — unit tests (config, traces, vehicle simulator, grammar, say-stream parser, splitter, fences, memory); `--run-models` is accepted and enables `models`-marked tests (none yet).
- `uv run ruff check .` — lint.

## Downloaded assets

None yet — see `docs/ASSETS.md`.

## Open questions

- Before going public: the spec names the author's employer (sections 4 and 3); decide whether to keep or neutralise that wording.
