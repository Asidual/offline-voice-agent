"""Check that training prompts equal llama-server's: the HF chat template vs a running server's /apply-template.

Runs in the training environment, against llama-server instances already started on 127.0.0.1:

    bin/venv-train/Scripts/python.exe -I scripts/check_chat_template.py --data <dataset dir> --port 8093 [--port 8094]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import AutoTokenizer  # noqa: E402


def server_prompt(port: int, messages: list[dict]) -> str:
    body = json.dumps({"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/apply-template", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - localhost only
        return json.load(resp)["prompt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--port", type=int, action="append", required=True)
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(REPO / "models" / "llm" / "qwen3-1.7b-hf")
    rows = [json.loads(x) for x in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines()][: args.n]
    bad = 0
    for port in args.port:
        diff = 0
        for r in rows:
            hf = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            srv = server_prompt(port, r["messages"])
            if hf != srv:
                diff += 1
                if diff == 1:
                    i = next(k for k in range(min(len(hf), len(srv))) if hf[k] != srv[k]) if hf[:len(srv)] != srv[:len(hf)] else min(len(hf), len(srv))
                    print(f"port {port}: first difference in {r['id']} at char {i}:\n  hf : {hf[i-80:i+120]!r}\n  srv: {srv[i-80:i+120]!r}")
        print(f"port {port}: {len(rows) - diff}/{len(rows)} prompts identical")
        bad += diff
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
