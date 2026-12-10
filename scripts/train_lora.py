"""LoRA fine-tune of Qwen3-1.7B on the replayed dialogues, then merge and export to GGUF Q4_K_M.

Runs in the training environment (docs/SETUP.md), not the project's uv environment:

    bin/venv-train/Scripts/python.exe -I scripts/train_lora.py --data data/finetune/v1/dataset --out models/llm/ft/v1

Each example's prompt is rendered with the model's own chat template and enable_thinking=False, exactly as
llama-server renders it at runtime (`scripts/train_lora.py --check-template` compares the two); the loss is on
the target tokens only. After training: greedy decoding on the validation examples (exact JSON match and call
match), merge of the adapter, `convert_hf_to_gguf.py` -> f16 GGUF -> `llama-quantize` Q4_K_M.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ["USE_HUB_KERNELS"] = "NO"  # otherwise transformers downloads kernels from the Hub on its own
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", str(REPO / "bin" / "hf-home"))

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = REPO / "models" / "llm" / "qwen3-1.7b-hf"
CONVERT = REPO / "bin" / "llama.cpp-src" / "llama.cpp-b12924" / "convert_hf_to_gguf.py"
QUANTIZE = REPO / "bin" / "llama.cpp" / "llama-quantize.exe"
IMATRIX = REPO / "bin" / "llama.cpp" / "llama-imatrix.exe"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def keep_awake() -> None:
    """Ask Windows not to sleep on idle while this process runs (reverted when it exits; no setting changes).
    A standby froze an earlier run for hours. Closing the lid still suspends the machine."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_text(tok, messages: list[dict]) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tok, row: dict) -> tuple[list[int], list[int]]:
    p_ids = tok(prompt_text(tok, row["messages"]), add_special_tokens=False)["input_ids"]
    t_ids = tok(row["target"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    return p_ids + t_ids, [-100] * len(p_ids) + t_ids


def target_loss(model, ids, mask, labels):
    """Mean cross-entropy over the target tokens. The vocabulary projection runs on the target positions only:
    full-sequence logits (152k vocabulary, fp32) took most of the memory, and on this iGPU an allocation past
    the shared-memory limit failed silently (frozen loss, garbage weights) instead of raising."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = inner.model(input_ids=ids, attention_mask=mask).last_hidden_state
    keep = labels[:, 1:] != -100
    logits = inner.lm_head(hidden[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, labels[:, 1:][keep])


def batches(rows: list[tuple[list[int], list[int]]], max_tokens: int, rng: random.Random) -> list[list[int]]:
    """Indices grouped by length so that a batch holds at most `max_tokens` (padded) tokens; shuffled."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    out, cur, width = [], [], 0
    for i in order:
        w = max(width, len(rows[i][0]))
        if cur and w * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, w = [], len(rows[i][0])
        cur.append(i)
        width = w
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def collate(rows, idx, pad_id, dev):
    width = max(len(rows[i][0]) for i in idx)
    ids = torch.full((len(idx), width), pad_id)
    labels = torch.full((len(idx), width), -100)
    mask = torch.zeros((len(idx), width), dtype=torch.long)
    for b, i in enumerate(idx):
        x, y = rows[i]
        ids[b, : len(x)] = torch.tensor(x)
        labels[b, : len(y)] = torch.tensor(y)
        mask[b, : len(x)] = 1
    return ids.to(dev), labels.to(dev), mask.to(dev)


@torch.no_grad()
def val_loss(model, rows, max_tokens, pad_id, dev, dtype) -> float:
    model.eval()
    total, n = 0.0, 0
    for idx in batches(rows, max_tokens, random.Random(0)):
        ids, labels, mask = collate(rows, idx, pad_id, dev)
        with torch.autocast("cuda", dtype=dtype):
            loss = target_loss(model, ids, mask, labels)
        k = int((labels[:, 1:] != -100).sum())
        total, n = total + loss.item() * k, n + k
    model.train()
    return total / max(n, 1)


@torch.no_grad()
def val_decode(model, tok, val: list[dict], dev, dtype, limit: int) -> dict:
    """Greedy decoding of validation targets: exact JSON match and call match (no grammar here)."""
    model.eval()
    exact = call_ok = parsed = 0
    rows = val[:limit]
    misses = []
    for row in rows:
        enc = tok(prompt_text(tok, row["messages"]), return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.autocast("cuda", dtype=dtype):
            out = model.generate(**enc, max_new_tokens=160, do_sample=False)
        text = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        exact += text == row["target"]
        try:
            got, want = json.loads(text), json.loads(row["target"])
            parsed += 1
            same = got.get("call") == want["call"] and got.get("in_scope") == want["in_scope"]
            call_ok += same
            if not same and len(misses) < 15:
                misses.append({"id": row["id"], "want": want, "got": got})
        except (json.JSONDecodeError, AttributeError):
            pass
    model.train()
    n = len(rows)
    return {"n": n, "exact": exact / n, "parsed": parsed / n, "call_and_scope": call_ok / n, "misses": misses}


def export_gguf(merged: Path, gguf_out: Path, calib: list[str] | None = None) -> None:
    """HF model dir -> f16 GGUF -> Q4_K_M; with `calib`, the quantisation uses an importance matrix computed
    by llama-imatrix on those texts (training prompts and targets, never scenario text)."""
    f16 = gguf_out.with_name(gguf_out.stem + "-f16.gguf")
    # convert_hf_to_gguf.py imports its sibling modules, so it runs without -I (pinned llama.cpp source, b12924)
    subprocess.run([sys.executable, str(CONVERT), str(merged), "--outtype", "f16", "--outfile", str(f16)], check=True)
    cmd = [str(QUANTIZE)]
    if calib:
        text = gguf_out.with_name(gguf_out.stem + "-calib.txt")
        text.write_text("\n\n".join(calib), encoding="utf-8")
        imatrix = gguf_out.with_name(gguf_out.stem + "-imatrix.gguf")
        subprocess.run([str(IMATRIX), "-m", str(f16), "-f", str(text), "-o", str(imatrix), "-ngl", "99", "-c", "2048"],
                       check=True)  # fmt: skip
        cmd += ["--imatrix", str(imatrix)]
    subprocess.run([*cmd, str(f16), str(gguf_out), "Q4_K_M"], check=True)
    f16.unlink()


CHECKPOINT = "checkpoint.pt"
FINGERPRINT_ARGS = ("data", "epochs", "lr", "rank", "alpha", "dropout", "batch_tokens", "dtype", "seed", "max_steps")


def fingerprint(args) -> dict:
    """What a checkpoint must match to be resumed: the dataset files' sha256 and the training arguments."""
    files = {n: hashlib.sha256((args.data / n).read_bytes()).hexdigest() for n in ("train.jsonl", "val.jsonl")}
    return {"files": files, "args": {k: str(getattr(args, k)) for k in FINGERPRINT_ARGS}}


def save_checkpoint(path: Path, model, state: dict) -> None:
    """Trainable (LoRA) weights + optimizer/scheduler/scaler + RNG + loop state, written atomically."""
    state = dict(state)
    state["lora"] = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    state["rng"] = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    with open(tmp, "r+b") as f:  # Windows fsync needs a handle open for writing
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_checkpoint(path: Path, fp: dict) -> dict:
    """Read on the CPU and check before the GPU is touched (see `__main__`: exits after GPU use can hang)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["fingerprint"] != fp:
        raise SystemExit(f"{path} was saved for other data or arguments; move it away (or pass --fresh) to restart")
    return state


def restore_checkpoint(state: dict, model) -> None:
    params = dict(model.named_parameters())
    missing = [n for n in state["lora"] if n not in params] + [
        n for n, p in params.items() if p.requires_grad and n not in state["lora"]
    ]
    if missing:
        raise SystemExit(f"checkpoint: LoRA weights do not match the model ({missing[:3]} ...)")
    with torch.no_grad():
        for n, t in state["lora"].items():
            params[n].copy_(t.to(params[n].device))
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state(state["rng"]["cuda"])


def calibration(tok, rows: list[dict], n: int) -> list[str]:
    return [prompt_text(tok, r["messages"]) + r["target"] for r in rows[:n]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="directory with train.jsonl and val.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="run directory (adapter, merged model, report)")
    ap.add_argument("--gguf", type=Path, default=None, help="Q4_K_M output (default <out>/model-q4_k_m.gguf)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch-tokens", type=int, default=12000, help="padded tokens per optimizer step")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--decode-limit", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke runs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--imatrix", type=int, default=0, help="quantise with an importance matrix from N training rows")
    ap.add_argument("--export-only", action="store_true",
                    help="skip training: export the base model to --gguf through the fine-tune's own save path")  # fmt: skip
    ap.add_argument("--checkpoint-every", type=int, default=25,
                    help="steps between checkpoints (<out>/checkpoint.pt); a rerun resumes from it")  # fmt: skip
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start again")
    ap.add_argument("--no-export", action="store_true", help="stop after the adapter and report (smoke runs)")
    args = ap.parse_args()
    keep_awake()
    if args.export_only:
        # Load and save_pretrained like the merged fine-tune: the base checkpoint also stores a tied lm_head,
        # which the converter would write as a separate output tensor (token_embd then drops to Q4_K).
        tok = AutoTokenizer.from_pretrained(BASE)
        base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
        base.save_pretrained(args.out / "merged", safe_serialization=True)
        tok.save_pretrained(args.out / "merged")
        del base
        rows = read_jsonl(args.data / "train.jsonl")
        export_gguf(args.out / "merged", args.gguf, calibration(tok, rows, args.imatrix) if args.imatrix else None)
        print(f"exported {args.gguf}")
        return 0

    ckpt, fp = args.out / CHECKPOINT, fingerprint(args)
    resume = read_checkpoint(ckpt, fp) if ckpt.exists() and not args.fresh else None
    if not torch.cuda.is_available():
        print("no GPU visible to torch")
        return 1
    dev, dtype = torch.device("cuda"), getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {"args": {k: str(v) for k, v in vars(args).items()}, "torch": torch.__version__,
                    "device": torch.cuda.get_device_name(0)}  # fmt: skip

    tok = AutoTokenizer.from_pretrained(BASE)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_rows, val_rows = read_jsonl(args.data / "train.jsonl"), read_jsonl(args.data / "val.jsonl")
    train = [encode(tok, r) for r in train_rows]
    val = [encode(tok, r) for r in val_rows]
    lengths = sorted(len(x) for x, _ in train)
    report["data"] = {
        "train_examples": len(train), "val_examples": len(val),
        "train_tokens": sum(lengths), "target_tokens": sum(sum(t != -100 for t in y) for _, y in train),
        "len_p50": lengths[len(lengths) // 2], "len_max": lengths[-1],
    }  # fmt: skip
    print(json.dumps(report["data"]), flush=True)

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type="CAUSAL_LM",
                      target_modules=list(TARGETS))  # fmt: skip
    model = get_peft_model(model, lcfg)
    report["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rng = random.Random(args.seed)
    steps_per_epoch = len(batches(train, args.batch_tokens, random.Random(0)))
    total = math.ceil(steps_per_epoch * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(1, total // 30)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    report.update(steps=total, steps_per_epoch=steps_per_epoch)
    print(f"{total} steps ({steps_per_epoch}/epoch), {report['trainable_params']:,} trainable", flush=True)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    log, step, tokens, t0 = [], 0, 0, time.perf_counter()
    losses: list[float] = []
    queue: list[list[int]] = []
    if resume is not None:
        state, resume = resume, None
        restore_checkpoint(state, model)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        rng.setstate(state["py_rng"])
        log, step, tokens, losses, queue = state["log"], state["step"], state["tokens"], state["losses"], state["queue"]
        t0 = time.perf_counter() - state["elapsed_s"]
        report["resumed_at_steps"] = [*state.get("resumed_at_steps", []), step]
        print(f"resumed from {ckpt} at step {step}/{total}", flush=True)

    while step < total:
        if not queue:
            queue = batches(train, args.batch_tokens, rng)
        idx = queue.pop()
        ids, labels, mask = collate(train, idx, pad_id, dev)
        with torch.autocast("cuda", dtype=dtype):
            loss = target_loss(model, ids, mask, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        tokens += int(mask.sum())
        # Guard against the silent-failure mode seen on this GPU: a loss that never changes or exploding weights.
        losses.append(loss.item())
        if not math.isfinite(losses[-1]) or (len(losses) >= 4 and len(set(losses[-4:])) == 1):
            raise RuntimeError(f"training is not progressing (losses {losses[-4:]}); see the docstring of target_loss")
        if step == 1 or step % 50 == 0:
            biggest = max(float(p.detach().abs().max()) for p in model.parameters() if p.requires_grad)
            if not biggest < 100:
                raise RuntimeError(f"LoRA weights out of range at step {step}: max |w| = {biggest}")
        entry = {"step": step, "loss": round(loss.item(), 4), "lr": sched.get_last_lr()[0]}
        if step % args.eval_every == 0 or step == total:
            entry["val_loss"] = round(val_loss(model, val, args.batch_tokens, pad_id, dev, dtype), 4)
        elapsed = time.perf_counter() - t0
        entry["tok_s"] = round(tokens / elapsed)
        log.append(entry)
        if step % 10 == 0 or "val_loss" in entry:
            eta = elapsed / step * (total - step)
            print(json.dumps(entry), f"eta {eta / 60:.0f} min", flush=True)
        if step % args.checkpoint_every == 0 or step == total:
            save_checkpoint(ckpt, model, {
                "fingerprint": fp, "step": step, "tokens": tokens, "losses": losses[-4:], "log": log, "queue": queue,
                "elapsed_s": time.perf_counter() - t0, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "py_rng": rng.getstate(),
                "resumed_at_steps": report.get("resumed_at_steps", []),
            })  # fmt: skip
            print(f"checkpoint step {step}", flush=True)
    report.update(train_s=round(time.perf_counter() - t0), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                  log=log)  # fmt: skip
    model.save_pretrained(args.out / "adapter")
    report["val_decode"] = val_decode(model, tok, val_rows, dev, dtype, args.decode_limit)
    print(json.dumps({k: v for k, v in report["val_decode"].items() if k != "misses"}), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.no_export:
        return 0

    del model, opt
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, args.out / "adapter").merge_and_unload()
    merged.save_pretrained(args.out / "merged", safe_serialization=True)
    tok.save_pretrained(args.out / "merged")
    gguf = args.gguf or args.out / "model-q4_k_m.gguf"
    export_gguf(args.out / "merged", gguf, calibration(tok, train_rows, args.imatrix) if args.imatrix else None)
    print(f"exported {gguf}", flush=True)
    return 0


if __name__ == "__main__":
    # A process that raises after using the GPU can hang on exit (ROCm on Windows, seen 2026-12-09); a runner
    # waiting on it (scripts/finetune_run.ps1) would wait forever, so every failure ends the process outright.
    try:
        code = main()
    except BaseException as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1)
    sys.exit(code)
