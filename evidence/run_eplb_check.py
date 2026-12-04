#!/usr/bin/env python3
"""Runtime check for EPLB at a pinned commit. CPU-only; no repo modifications."""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1] / "repos" / "EPLB"
sys.path.insert(0, str(ROOT))
import eplb  # noqa: E402

torch.set_num_threads(1)


def check_one(weight, replicas, groups, nodes, gpus):
    layers, logical = weight.shape
    phy2log, log2phy, logcnt = eplb.rebalance_experts(
        weight, replicas, groups, nodes, gpus
    )
    assert tuple(phy2log.shape) == (layers, replicas)
    assert tuple(log2phy.shape) == (layers, logical, int(logcnt.max()))
    assert tuple(logcnt.shape) == (layers, logical)
    assert int(logcnt.sum()) == layers * replicas
    assert bool((logcnt >= 1).all())
    assert bool((phy2log >= 0).all()) and bool((phy2log < logical).all())
    for layer in range(layers):
        for expert in range(logical):
            slots = log2phy[layer, expert]
            valid = slots[slots >= 0].tolist()
            assert len(valid) == int(logcnt[layer, expert])
            assert len(set(valid)) == len(valid)
            for slot in valid:
                assert int(phy2log[layer, slot]) == expert
    return phy2log, log2phy, logcnt


def main():
    started = time.time()
    weight = torch.tensor(
        [[90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86],
         [20, 107, 104, 64, 19, 197, 187, 157, 172, 86, 16, 27]]
    )
    expected = torch.tensor(
        [[5, 6, 5, 7, 8, 4, 3, 4, 10, 9, 10, 2, 0, 1, 11, 1],
         [7, 10, 6, 8, 6, 11, 8, 9, 2, 4, 5, 1, 5, 0, 3, 1]]
    )
    phy2log, log2phy, logcnt = check_one(weight, 16, 4, 2, 8)
    readme_match = torch.equal(phy2log, expected)

    cases = 0
    for layers in (1, 2, 3):
        for logical, groups, nodes, gpus in [
            (8, 1, 1, 2), (8, 2, 1, 2), (12, 4, 2, 8),
            (16, 4, 2, 8), (16, 2, 1, 4), (24, 4, 2, 8),
        ]:
            for extra in (0, 2, 4):
                replicas = logical + extra
                if replicas % gpus:
                    continue
                g = torch.Generator().manual_seed(layers * 1000 + logical * 10 + extra)
                w = torch.randint(0, 300, (layers, logical), generator=g).float()
                check_one(w, replicas, groups, nodes, gpus)
                cases += 1

    zeros = torch.zeros(2, 12)
    ties = torch.ones(2, 12)
    check_one(zeros, 16, 4, 2, 8)
    check_one(ties, 16, 4, 2, 8)

    first = eplb.rebalance_experts(weight, 16, 4, 2, 8)[0]
    second = eplb.rebalance_experts(weight, 16, 4, 2, 8)[0]
    deterministic = torch.equal(first, second)

    out = {
        "repo": "EPLB",
        "commit": (ROOT.parents[1] / "evidence" / "EPLB.commit").read_text().strip()
        if (ROOT.parents[1] / "evidence" / "EPLB.commit").exists() else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": "cpu",
        "checks": {
            "readme_example_match": readme_match,
            "random_and_edge_cases": cases + 2,
            "deterministic": deterministic,
            "shape_and_roundtrip": True,
        },
        "seconds": round(time.time() - started, 3),
        "ok": bool(readme_match and deterministic),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
