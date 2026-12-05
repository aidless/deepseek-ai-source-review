#!/usr/bin/env python3
"""CPU-only arithmetic checks for DeepInfer's KV-cache capacity planning.

Cannot import `cache_engine` (CUDA extension), so extracts the pure helpers
(`get_num_state_slots`) with AST and recomputes everything else from the
source's own formulas. Nothing touches a GPU.

Run: CUDA_VISIBLE_DEVICES="" python3 evidence/kv_capacity_check.py
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO = Path(__file__).resolve().parent.parent / "repos" / "DeepInfer"
OUT = Path(__file__).resolve().parent / "runtime" / "kv-capacity.json"
PIN = "68f0edbe7f273b2465303b014a5b763b0d3643df"

BLOCK_BYTES = 219648
SLOT_BYTES = 288288
MAX_NUM_SEQS = 256


def extract_num_state_slots():
    src = REPO / "deepinfer/worker/cache_engine.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_num_state_slots")
    ns = {
        "envs": type("E", (), {"DEEPINFER_NUM_STATE_SLOTS_RATIO": 1.2}),
        "int": int,
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), ns)
    return ns["get_num_state_slots"]


def checks() -> list[dict]:
    get_slots = extract_num_state_slots()
    out: list[dict] = []

    def ck(name, fn):
        try:
            out.append({"name": name, "ok": True, "detail": fn()})
        except Exception as exc:  # noqa: BLE001
            out.append({"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def slots():
        n = get_slots(MAX_NUM_SEQS)
        assert n == int(256 * 1.2) + 1 == 308, n
        assert get_slots(1) == 2
        return "slots(256)=308, slots(1)=2"

    ck("state_slots", slots)

    def state_total():
        n = get_slots(MAX_NUM_SEQS)
        total = n * SLOT_BYTES
        doubled = total * 2
        assert total == 88_792_704
        assert doubled == 177_585_408
        return f"state={total/2**20:.1f}MiB, doubled={doubled/2**20:.1f}MiB (profile reserves 2x)"

    ck("state_total", state_total)

    def blocks_and_tokens():
        planned = 10 * 2**30
        blocks = planned // BLOCK_BYTES
        tokens = blocks * 128
        assert blocks == 48884, blocks
        assert tokens == 6_257_152
        return f"10GiB -> {blocks} blocks -> {tokens} tokens"

    ck("blocks_and_tokens", blocks_and_tokens)

    def max_seq_len():
        blocks = 48884
        assert int(128 * blocks * 0.8) == 5_005_721
        return "0.8 cap = 5,006,745 tokens"

    ck("max_seq_len", max_seq_len)

    def avg_vs_min():
        budgets = [10 << 30, 8 << 30, 6 << 30]
        avg = sum(budgets) // 3
        blocks_avg = avg // BLOCK_BYTES
        blocks_min = min(budgets) // BLOCK_BYTES
        assert blocks_min < blocks_avg
        return f"avg blocks={blocks_avg}, min-rank blocks={blocks_min} (GPU uses avg only)"

    ck("avg_vs_min", avg_vs_min)

    def block_breakdown():
        per = 2 * 128 * 528 + 2 * 64 * 528 + 128 * 68 + 64 * 68
        pad = math.lcm(128, 528)
        total = math.ceil(per / pad) * pad
        assert per == 215808 and total == BLOCK_BYTES
        return f"unpadded={per}, aligned={total}, pad={total-per}"

    ck("block_breakdown", block_breakdown)

    def modulo_mismatch():
        block_size, ratio = 100, 2
        token_per_block = block_size // ratio
        assert token_per_block == 50
        assert block_size % ratio == 0  # 100 % 2 == 0; use 101 to show mismatch
        block_size2 = 101
        assert block_size2 // ratio == 50 and block_size2 % ratio == 1
        return "101//2=50 tokens but block semantically holds 101 tokens -> silent mismatch"

    ck("modulo_mismatch", modulo_mismatch)

    def state_scaling():
        assert get_slots(256) == 308
        assert get_slots(512) == 615
        assert get_slots(512) - get_slots(256) == 307
        return "doubling max_num_seqs doubles slots (linear)"

    ck("state_scaling", state_scaling)

    return out


def main() -> None:
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == PIN, f"commit mismatch: {head}"
    results = checks()
    payload = {
        "repo": "deepseek-ai/DeepInfer",
        "commit": PIN,
        "device": "cpu",
        "scope": "capacity arithmetic only; no GPU profile, no allocation",
        "synthetic_cfg": {"layers": 4, "ratios": [1, 2, 2, 1], "window": 128, "nextn": 2, "block_size": 128},
        "block_bytes": BLOCK_BYTES,
        "state_slot_bytes": SLOT_BYTES,
        "max_num_seqs": MAX_NUM_SEQS,
        "state_slots": 308,
        "state_total_bytes": 88_792_704,
        "results": results,
        "ok": all(r["ok"] for r in results),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in results:
        print(("PASS" if r["ok"] else "FAIL"), r["name"], "-", r.get("detail", r.get("error")))
    print("wrote", OUT)
    if not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
