#!/usr/bin/env python3
"""CPU-only execution checks for DeepInfer's real HF weight-loading helpers.

This deliberately does NOT call `load_hf_checkpoint`: that entry point allocates
CUDA tensors and needs DeepGEMM/DeepEP. What *is* executable on this machine is
the byte reader, the E8M0 codec, the expert packed-scale copy and the Engram
row-shard loader. Every helper below is imported from the pinned checkout.

Run: CUDA_VISIBLE_DEVICES="" python3 evidence/weight_cpu_smoke.py
"""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import traceback
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "repos" / "DeepInfer"
sys.path.insert(0, str(REPO))

from deepinfer.attrdict import AttrDict  # noqa: E402
from deepinfer.hugging_face import weights as weight_mod  # noqa: E402
from deepinfer.platform import get_platform  # noqa: E402
from deepinfer.hugging_face.loading import prepare_hf_coverage  # noqa: E402
from deepinfer.hugging_face.weights import (  # noqa: E402
    _TensorReader,
    _load_engram_tables,
    _load_expert_params,
    _ue8m0_to_fp32,
)
def _pack_ue8m0_to_int():
    """Extract the real function from engram.py without importing tile_kernels."""
    src = REPO / "deepinfer/model_executor/models/v4_modules/engram.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_pack_ue8m0_to_int")
    ns: dict = {"torch": torch, "PLATFORM": get_platform()}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(src), "exec"), ns)
    return ns["_pack_ue8m0_to_int"]

OUT = ROOT / "evidence" / "runtime" / "weight-cpu-smoke.json"
CFG = AttrDict(num_hidden_layers=2, moe=AttrDict(n_routed_experts=4))
results: list[dict] = []


def record(name: str, fn) -> None:
    start = time.perf_counter()
    try:
        detail = fn()
        results.append({"name": name, "ok": True, "detail": detail, "seconds": round(time.perf_counter() - start, 4)})
        print(f"PASS {name}: {detail}")
    except Exception as exc:  # noqa: BLE001
        results.append({"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc().splitlines()[-6:]})
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")


def make_expert_tensors() -> dict[str, torch.Tensor]:
    """k=128 (linear1 output), n=16 (input): runtime linear1 is (16, 128//2=64)."""
    tensors: dict[str, torch.Tensor] = {}
    for e in range(4):
        for which in ("w1", "w3"):
            name = f"model.layers.0.ffn.experts.{e}.{which}.weight"
            tensors[name] = torch.full((8, 64), e + 1, dtype=torch.int8)
            tensors[name.removesuffix(".weight") + ".scale"] = torch.full((8, 4), 127 + e, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        name = f"model.layers.0.ffn.experts.{e}.w2.weight"
        tensors[name] = torch.full((16, 64), e + 2, dtype=torch.int8)
        tensors[name.removesuffix(".weight") + ".scale"] = torch.full((16, 4), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return tensors


def write_hf(root: Path, tensors: dict[str, torch.Tensor]) -> None:
    shards: dict[str, dict[str, torch.Tensor]] = {}
    index: dict[str, str] = {}
    for name, tensor in tensors.items():
        shard = "experts.safetensors" if "experts" in name else "plain.safetensors"
        shards.setdefault(shard, {})[name] = tensor
        index[name] = shard
    for shard, items in shards.items():
        save_file(items, str(root / shard))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        hf = Path(tmp) / "hf"
        hf.mkdir()
        engram_weight = torch.arange(32, dtype=torch.float32).to(torch.float8_e4m3fn).reshape(8, 4)
        plain = {
            "model.layers.0.attn.wo_b.weight": torch.arange(256, dtype=torch.float32).to(torch.float8_e4m3fn).reshape(8, 32),
            "model.layers.0.attn.wo_b.scale": torch.full((8, 1), 126, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            "model.layers.0.engram.embed.weight": engram_weight,
            "model.layers.0.engram.embed.scale": torch.full((8, 1), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        }
        write_hf(hf, {**make_expert_tensors(), **plain})

        def test_reader() -> str:
            with _TensorReader(hf, {name: ("experts.safetensors" if "experts" in name else "plain.safetensors") for name in {*make_expert_tensors(), *plain}}) as reader:
                w = reader.read("model.layers.0.attn.wo_b.weight", torch.device("cpu"))
                assert w.shape == (8, 32) and w.dtype == torch.float8_e4m3fn
                both = reader.read_concat(
                    ("model.layers.0.ffn.experts.2.w1.weight", "model.layers.0.ffn.experts.2.w3.weight"),
                    torch.device("cpu"),
                )
                assert both.shape == (16, 64)
                assert torch.equal(both, torch.full((16, 64), 3, dtype=torch.int8))
            return "shard byte reads + dim0 concat match source tensors"

        record("tensor_reader", test_reader)

        def test_e8m0_roundtrip() -> str:
            exponents = torch.tensor([124, 125, 126, 127, 128, 129, 130], dtype=torch.uint8)
            restored = _ue8m0_to_fp32(exponents.view(torch.float8_e8m0fnu))
            assert torch.equal(restored, torch.tensor([0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]))
            packed = _pack_ue8m0_to_int()(torch.tensor([0.125, 0.25, 0.5, 1.0], dtype=torch.float32)).view(torch.uint8)
            assert packed.tolist() == [124, 125, 126, 127], packed.tolist()
            return "E8M0 -> FP32 exact; FP32 -> packed bytes bit-exact"

        record("e8m0_roundtrip", test_e8m0_roundtrip)

        def test_coverage() -> str:
            coverage = prepare_hf_coverage(CFG, hf_dir=hf)
            assert len(coverage.expert_tensors) == 2
            assert len(coverage.expert_tensors["module.module.1.experts.linear1.weight"]) == 4
            assert len(coverage.engram_tables) == 1
            assert "module.module.1.self_attn.out_proj.weight" in coverage.tensors
            return "4 experts -> linear1/linear2, plus plain + Engram coverage"

        record("coverage", test_coverage)

        def test_expert_packed_copy() -> str:
            coverage = prepare_hf_coverage(CFG, hf_dir=hf)
            w = torch.zeros((4, 16, 64), dtype=torch.int8)
            sf = torch.zeros((4, 16, 1), dtype=torch.int32)
            w2 = torch.zeros((4, 16, 64), dtype=torch.int8)
            sf2 = torch.zeros((4, 16, 1), dtype=torch.int32)
            param = torch.nn.Parameter(w, requires_grad=False)
            param.sf = sf
            param2 = torch.nn.Parameter(w2, requires_grad=False)
            param2.sf = sf2
            params = {"module.module.1.experts.linear1.weight": param, "module.module.1.experts.linear2.weight": param2}
            original = weight_mod._local_expert_ids
            weight_mod._local_expert_ids = lambda model, params: {name: (0, 1, 2, 3) for name in params}
            try:
                stats = _load_expert_params(None, params, coverage, hf)
            finally:
                weight_mod._local_expert_ids = original
            assert stats == {"expert_params": 2, "experts": 8, "expert_skipped": 0}
            for e in range(4):
                assert torch.equal(w[e], torch.full((16, 64), e + 1, dtype=torch.int8))
                assert torch.equal(sf[e].view(torch.uint8), torch.full((16, 4), 127 + e, dtype=torch.uint8))
            assert param.mxfp4 is True and param2.mxfp4 is True
            return "per-expert w1/w3 concat + UE8M0 bytes copied without requant"

        record("expert_packed_copy", test_expert_packed_copy)

        def test_engram_rows() -> str:
            coverage = prepare_hf_coverage(CFG, hf_dir=hf)
            data = torch.zeros((6, 4), dtype=torch.float8_e4m3fn)
            sf = torch.zeros((6, 1), dtype=torch.float32)
            param = torch.nn.Parameter(data, requires_grad=False)
            param.sf = sf
            param.is_engram = True
            param.row_start = 2
            name = next(iter(coverage.engram_tables))
            stats = _load_engram_tables({name: param}, coverage, hf)
            assert stats == {"engram_tables": 1, "engram_rows": 6}
            assert torch.equal(data.view(torch.uint8), engram_weight[2:].view(torch.uint8))
            assert torch.equal(sf, torch.full((6, 1), 0.25))
            return "rows [2:8] copied; F8_E8M0 scales restored to exact FP32"

        record("engram_rows", test_engram_rows)

        def test_missing_shard() -> str:
            (hf / "plain.safetensors").unlink()
            try:
                prepare_hf_coverage(CFG, hf_dir=hf)
            except FileNotFoundError as exc:
                assert "missing shards" in str(exc), str(exc)
                return "deleted shard rejected before any tensor read"
            raise AssertionError("missing shard was not rejected")

        record("missing_shard_gate", test_missing_shard)

    payload = {
        "repo": "deepseek-ai/DeepInfer",
        "commit": "68f0edbe7f273b2465303b014a5b763b0d3643df",
        "device": "cpu",
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "scope": "real helper execution only; no model materialization, no CUDA, no GEMM",
        "results": results,
        "ok": all(r["ok"] for r in results),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)
    if not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
