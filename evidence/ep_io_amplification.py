#!/usr/bin/env python3
"""Recompute DeepInfer's redundant-expert I/O amplification from the real functions.

The two functions under test are extracted from the pinned DeepInfer source with
`ast` (only their function definitions are executed, so no package import side
effects). Output is a small JSON table.

DeepInfer loads each local expert exactly once per rank (`_local_expert_ids`),
so total expert-tensor reads across an EP group equal the physical expert count,
while the checkpoint stores only the logical experts.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "repos" / "DeepInfer"
SRC = REPO / "deepinfer/model_executor/eplb/__init__.py"
OUT = ROOT / "evidence" / "runtime" / "ep-io-amplification.json"


def load_functions():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    wanted = {"resolve_num_extra_experts", "get_initial_global_physical_to_logical_map"}
    ns: dict = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(SRC), "exec"), ns)
    assert set(ns) >= wanted, f"missing functions: {wanted - set(ns)}"
    return ns


def main() -> None:
    ns = load_functions()
    resolve = ns["resolve_num_extra_experts"]
    mapping = ns["get_initial_global_physical_to_logical_map"]
    rows = []
    for logical in (64, 128, 256):
        for min_extra in (0, 8, 16, 32):
            for ep_size in (8, 32, 64, 128):
                extra = resolve(logical, min_extra, ep_size)
                physical = logical + extra
                assert physical % ep_size == 0
                m = mapping(logical, extra)
                assert len(m) == physical
                per_rank = physical // ep_size
                duplicated = physical - len(set(m))
                rows.append(
                    {
                        "logical_experts": logical,
                        "min_extra_experts": min_extra,
                        "ep_size": ep_size,
                        "extra_experts": extra,
                        "physical_experts": physical,
                        "local_experts_per_rank": per_rank,
                        "duplicated_reads": duplicated,
                        "io_amplification": round(physical / logical, 6),
                        "per_rank_share": round(per_rank / logical, 6),
                    }
                )
    payload = {
        "repo": "deepseek-ai/DeepInfer",
        "commit": "68f0edbe7f273b2465303b014a5b763b0d3643df",
        "source": "deepinfer/model_executor/eplb/__init__.py:24-42",
        "assumption": "default min_num_extra_experts=0 (EnvVar.int() default 0, deepinfer/environ.py:117/69); table also sweeps 8/16/32",
        "formula": "extra = min_extra + (-(logical + min_extra) % ep_size); io_amplification = physical / logical",
        "note": "every local expert is read once per rank, so group-wide reads = physical; per_rank_share falls as EP grows",
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in rows:
        if r["logical_experts"] == 256 and r["ep_size"] in (8, 64):
            print(
                f"logical={r['logical_experts']:4d} min={r['min_extra_experts']:3d} ep={r['ep_size']:3d} "
                f"extra={r['extra_experts']:4d} local/rank={r['local_experts_per_rank']:4d} amp={r['io_amplification']:.4f}"
            )
    print("rows", len(rows), "wrote", OUT)


if __name__ == "__main__":
    main()
