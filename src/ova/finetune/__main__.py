"""Fine-tune data commands: `uv run python -m ova.finetune <generate|judge|build> ...`.

generate: start the writer (and a CPU llama-server with the agent's base model, for exact token counts),
          plan N dialogues, write and replay them into <out>/dialogues.jsonl (resumable).
judge:    start the judge and mark every usable, non-duplicate dialogue into <out>/verdicts.jsonl (resumable).
replay:   carry the dialogues an earlier run's judge kept into <out>, replayed with the current prompt
          (their verdicts carried; changed ones dropped) (resumable).
build:    write <out>/dataset/train.jsonl, val.jsonl and stats.json.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from ova.config import AppConfig, LLMCfg, load_config
from ova.engines.llm import LlamaClient
from ova.finetune.build import build, read_jsonl
from ova.finetune.dedup import NearDuplicates, reference_lines
from ova.finetune.generate import ExtraArgsServer, generate, server_cfg
from ova.finetune.judge import judge_all
from ova.finetune.plan import NEW_FEATURES, plan_cells
from ova.finetune.replay import replay_records
from ova.finetune.writer import ChatClient

WRITER_MODEL = Path("models/llm/writer/Qwen3.5-35B-A3B-Q4_K_M.gguf")
JUDGE_MODEL = Path("models/llm/judge/granite-4.0-h-small-Q4_K_M.gguf")
WRITER_PORT, TOKENIZER_PORT, JUDGE_PORT = 8090, 8091, 8092
# Every scenario turn, dev and test, and the live sessions: training dialogues must not be near-copies of any.
SCENARIO_FILES = [*sorted(Path("scenarios").glob("suite-*.yaml")), Path("scenarios/live-dev.yaml")]


def _dups() -> NearDuplicates:
    return NearDuplicates(reference_lines(SCENARIO_FILES))


def judge_cmd(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    dups = _dups()
    records = [
        r for r in read_jsonl(args.out / "dialogues.jsonl")
        if not r["problems"] and not any(dups.match(t["driver"]) for t in r["turns"])
    ]  # fmt: skip
    srv = ExtraArgsServer(
        server_cfg(args.judge_model, JUDGE_PORT, args.slot_ctx * args.concurrency, cfg.llm.server_binary),
        ["-np", str(args.concurrency)],
    )
    with srv:
        client = ChatClient(f"http://127.0.0.1:{JUDGE_PORT}")

        async def run() -> dict[str, int]:
            try:
                return await judge_all(
                    records, cfg, client, args.out / "verdicts.jsonl", args.concurrency, recheck=args.recheck
                )
            finally:
                await client.aclose()

        print(asyncio.run(run()))
    return 0


def build_cmd(args: argparse.Namespace) -> int:
    stats = build(
        read_jsonl(args.out / "dialogues.jsonl"), read_jsonl(args.out / "verdicts.jsonl"), _dups(),
        args.out / "dataset", seed=args.seed,
    )  # fmt: skip
    print({k: v for k, v in stats.items() if k != "near_duplicates"})
    return 0


def parse_weights(spec: str | None) -> dict[str, int] | None:
    """`new=3` (every v2 feature weighs 3) or `name=k,name=k`; None or empty: no weights."""
    if not spec:
        return None
    out: dict[str, int] = {}
    for part in spec.split(","):
        name, _, k = part.partition("=")
        names = NEW_FEATURES if name.strip() == "new" else (name.strip(),)
        out.update(dict.fromkeys(names, int(k)))
    return out


def _tokenizer_server(cfg: AppConfig) -> tuple[ExtraArgsServer, LLMCfg]:
    """A CPU llama-server with the agent's base model, for exact token counts (the history budget)."""
    tok_cfg = server_cfg(cfg.llm.model_path, TOKENIZER_PORT, 2048, cfg.llm.server_binary, n_gpu_layers=0)
    return ExtraArgsServer(tok_cfg, ["-dev", "none"]), tok_cfg


def replay_cmd(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    records = read_jsonl(args.source / "dialogues.jsonl")
    verdicts = read_jsonl(args.source / "verdicts.jsonl")
    tok_srv, tok_cfg = _tokenizer_server(cfg)
    with tok_srv:
        tokenizer = LlamaClient(f"http://127.0.0.1:{TOKENIZER_PORT}", tok_cfg)

        async def run() -> dict[str, int]:
            try:
                return await replay_records(records, verdicts, cfg, tokenizer.count_tokens, args.out)
            finally:
                await tokenizer.aclose()

        print(asyncio.run(run()))
    return 0


def generate_cmd(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    cells = plan_cells(args.n, args.seed, weights=parse_weights(args.weights))[args.start :]
    binary = cfg.llm.server_binary
    writer_srv = ExtraArgsServer(
        server_cfg(args.writer_model, WRITER_PORT, args.slot_ctx * args.concurrency, binary),
        ["-np", str(args.concurrency)],
    )
    tok_srv, tok_cfg = _tokenizer_server(cfg)
    with tok_srv, writer_srv:
        tokenizer = LlamaClient(f"http://127.0.0.1:{TOKENIZER_PORT}", tok_cfg)
        writer = ChatClient(f"http://127.0.0.1:{WRITER_PORT}")

        async def run() -> dict[str, int]:
            try:
                return await generate(
                    cells, cfg, writer, tokenizer.count_tokens, args.out / "dialogues.jsonl", args.concurrency
                )
            finally:
                await writer.aclose()
                await tokenizer.aclose()

        counts = asyncio.run(run())
    print(counts)
    return 0


def keep_awake() -> None:
    """Ask Windows not to sleep on idle while this process runs (reverted when it exits; no setting changes).
    A standby froze an earlier run for hours. Closing the lid still suspends the machine."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    keep_awake()
    parser = argparse.ArgumentParser(prog="python -m ova.finetune")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("generate", help="write and replay training dialogues")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--n", type=int, required=True, help="dialogues in the plan")
    p.add_argument("--start", type=int, default=0, help="skip the first cells of the plan")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--slot-ctx", type=int, default=6144)
    p.add_argument("--writer-model", type=Path, default=WRITER_MODEL)
    p.add_argument("--weights", help="feature weights: new=3 (the v2 features) or name=k,name=k")
    p = sub.add_parser("judge", help="judge the replayed dialogues")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--slot-ctx", type=int, default=8192)
    p.add_argument("--judge-model", type=Path, default=JUDGE_MODEL)
    p.add_argument("--recheck", action="store_true", help="judge the rejected dialogues once more")
    p = sub.add_parser("replay", help="carry an earlier run's kept dialogues, with the current prompt")
    p.add_argument("--from", dest="source", type=Path, required=True, help="the earlier run's directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p = sub.add_parser("build", help="assemble train.jsonl / val.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "generate":
        return generate_cmd(args)
    if args.command == "judge":
        return judge_cmd(args)
    if args.command == "replay":
        return replay_cmd(args)
    if args.command == "build":
        return build_cmd(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
