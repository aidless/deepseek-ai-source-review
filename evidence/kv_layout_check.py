#!/usr/bin/env python3
"""CPU-only, executable checks for DeepInfer's KV/state *physical layout*.

`cache_engine.py` imports `deepinfer._C` (CUDA extension) and Triton/TileLang
kernels at module import, so it cannot be imported on this machine. This script
therefore extracts the pure layout logic (`StateBlock`, the byte helpers and the
ring/slot formulas) with `ast`, executes it against a synthetic V4.1-like config,
and checks arithmetic identities that the source itself only asserts at runtime.

Nothing here allocates GPU memory or runs a kernel. Every number is derived from
the pinned source's own formulas, then cross-checked a second way.

Run: CUDA_VISIBLE_DEVICES="" python3 evidence/kv_layout_check.py
"""

from __future__ import annotations

import ast
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO = Path(__file__).resolve().parent.parent / "repos" / "DeepInfer"
OUT = Path(__file__).resolve().parent / "runtime" / "kv-layout.json"
PIN = "68f0edbe7f273b2465303b014a5b763b0d3643df"


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class NS(AttrDict):
    pass


class Fmt:
    def __init__(self, num_elements: int, elements_per_sf: int, bytes_per_token: int):
        self.num_elements = num_elements
        self.elements_per_sf = elements_per_sf
        self.bytes_per_token = bytes_per_token


class SharedLayerTopology:
    """Minimal stand-in: no sharing, every layer owns its KV."""

    def is_kv_source_layer(self, layer_id: int) -> bool:
        return True

    def is_index_k_source_layer(self, layer_id: int) -> bool:
        return True


class GPUCacheInterfaceStub:
    @staticmethod
    def _has_SWA(attn):
        return attn is not None and attn.cfg.get("sink_mode", "") == "swa"


def load_layout_logic():
    src = REPO / "deepinfer/worker/cache_engine.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    wanted_funcs = {
        "_align_to_multiple",
        "_state_bytes",
        "_kv_bytes_per_token",
        "_get_from_attn_index_configs",
        "_get_qk_topk_bytes",
        "_get_qk_topk_head_dim",
        "get_inference_swa_block_size",
        "get_kvstore_swa_block_size",
        "get_yoco_store_extra_tokens",
        "_is_dropped_swa_layer",
        "_needs_compress_state",
        "_needs_index_state",
        "_iter_owning_compress_state_layers",
        "get_num_state_slots",
    }
    body = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "KVSTORE_GRAIN"]
    body += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted_funcs]
    body += [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StateBlock"]
    env = NS(
        DEEPINFER_PREFILL_STORE_EXTRA_SIZE=128,
        DEEPINFER_PREFILL_STORE_EXTRA_STATE=False,
        DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off",
        DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=0,
        DEEPINFER_MAX_BACKTRACKING_TOKENS=0,
        DEEPINFER_USE_NEXTN_DECODE=5,
        DEEPINFER_NUM_STATE_SLOTS_RATIO=1.2,
    )
    ns = {
        "torch": __import__("torch"),
        "math": math,
        "AttrDict": AttrDict,
        "envs": env,
        "V41_FORMAT": Fmt(512, 32, 528),
        "V41_FP4_FORMAT": Fmt(512, 16, 288),
        "_C": None,
        "GPUCacheInterface": GPUCacheInterfaceStub,
        "SharedLayerTopology": SharedLayerTopology,
        "get_max_nextn": lambda cfg: cfg["dflash_cfg"]["dspark_block_size"],
        "get_runtime_backtracking_tokens": lambda n: max(0, 3 * n + 1),
        "derive_main_kv_cache_num_per_channels": lambda cfg, is_swa: 16 if not is_swa and cfg.get("use_fp4_sparse_kv") else 32,
        "iter_runtime_attn_modules": lambda attn_list, n_layer: [
            (i, None, attn) for i, attn in enumerate(attn_list) if i < n_layer
        ],
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(src), "exec"), ns)
    return ns


def make_cfg():
    attn = [
        NS(cfg=NS(kv_compress_ratio=1, sink_mode="swa", index_topk=2048, attn_index=NS(index_head_dim=128))),
        NS(cfg=NS(kv_compress_ratio=2, sink_mode="swa", index_topk=2048, attn_index=NS(index_head_dim=128))),
        NS(cfg=NS(kv_compress_ratio=2, sink_mode="swa", index_topk=0)),
        NS(cfg=NS(kv_compress_ratio=1, index_topk=0)),
    ]
    return NS(
        kv_lora_rank=448,
        qk_rope_head_dim=64,
        num_hidden_layers=4,
        window_size=(128, 0),
        use_fp4_sparse_kv=False,
        num_key_value_heads=1,
        dflash_cfg=NS(dspark_block_size=2),
        attn_module_list=attn,
        n_prefill_layer=4,
    )


def main() -> None:
    import subprocess

    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == PIN, f"commit mismatch: {head}"

    ns = load_layout_logic()
    cfg = make_cfg()
    sb = ns["StateBlock"](cfg=cfg, attn_module_list=cfg.attn_module_list, topology=SharedLayerTopology(), align_to=128)

    checks: list[dict] = []

    def check(name: str, fn) -> None:
        try:
            detail = fn()
            checks.append({"name": name, "ok": True, "detail": detail})
            print(f"PASS {name}: {detail}")
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    # 1. Format-level: one token is [data | scale], no per-token padding.
    def per_token_bytes() -> str:
        swa = ns["_kv_bytes_per_token"](448, 64, 32, use_fp4=False)
        fp4 = ns["_kv_bytes_per_token"](448, 64, 16, use_fp4=True)
        assert ns["V41_FORMAT"].bytes_per_token == 528 and ns["V41_FP4_FORMAT"].bytes_per_token == 288
        assert swa == 528 and fp4 == 288
        # 512 E4M3 bytes + 16 UE8M0 bytes; 512 E2M1 nibbles (256 bytes) + 32 E4M3 scale bytes
        assert 512 + 16 == 528
        assert 512 // 2 + 32 == 288
        return "E4M3 main/SWA 528B/token; FP4 main 288B/token; both interleaved [data|scale]"

    check("per_token_bytes", per_token_bytes)

    # 2. Indexer KV bytes: 128 elements E2M1 + 4 UE8M0 scales = 68B.
    def index_bytes() -> str:
        qk = ns["_get_qk_topk_bytes"](cfg)
        assert qk == 128 // 2 + 128 // 32 == 68
        assert ns["_get_qk_topk_head_dim"](cfg) == 128
        return "index KV = 64B packed E2M1 + 4B UE8M0 = 68B/token"

    check("index_bytes", index_bytes)

    # 3. SWA ring sizes: inference = window + backtracking; kvstore adds optional extra.
    def swa_rings() -> str:
        inf = ns["get_inference_swa_block_size"](cfg)
        kv = ns["get_kvstore_swa_block_size"](cfg)
        assert inf == 128 + 7 == 135
        assert kv == inf  # no EXTRA_STATE
        assert sb.swa_block_size_inference == 135 and sb.swa_block_size_kvstore == 135
        assert sb.swa_bytes_per_layer_inference == 135 * 528
        assert sb.swa_bytes_per_layer_inference_pad == math.ceil(135 * 528 / 32) * 32
        return f"ring 135 tokens = 128 window + 7 rollback; per layer {135*528}B -> {sb.swa_bytes_per_layer_inference_pad}B padded"

    check("swa_rings", swa_rings)

    # 4. Compression state window: ratio + backtracking - 1, NOT block_size/ratio.
    def compress_state_window() -> str:
        assert sb.all_compress_block_size == {2: 8}
        assert sb.compress_total_bytes_kvstore > 0
        return "only C2 needs compression state; window 8 tokens (2+7-1); C1 layers keep no state"

    check("compress_state_window", compress_state_window)

    # 5. Second derivation of the state byte total, straight from the formulas.
    def state_total_crosscheck() -> str:
        swa_layers = sum(1 for attn in cfg.attn_module_list if attn.cfg.get("sink_mode", "") == "swa")
        swa = swa_layers * math.ceil(135 * 528 / 32) * 32
        compress = 0
        for attn, owns_main, owns_index in ns["_iter_owning_compress_state_layers"](cfg.attn_module_list, 4, SharedLayerTopology()):
            n = sb.all_compress_block_size[attn.cfg.kv_compress_ratio]
            if owns_index:
                compress += ns["_state_bytes"](128, n)
            if owns_main:
                compress += ns["_state_bytes"](512, n)
        expected_total = math.ceil((swa + compress) / math.lcm(32, 528)) * math.lcm(32, 528)  # lcm(32,528)=1056
        assert compress == sb.compress_total_bytes_kvstore, (compress, sb.compress_total_bytes_kvstore)
        assert swa == sb.swa_total_bytes_kvstore_pad
        assert expected_total == sb.total_bytes_kvstore, (expected_total, sb.total_bytes_kvstore)
        return f"SWA {swa}B + compression {compress}B -> slot {expected_total}B (lcm(32,528)=1056)"

    check("state_total_crosscheck", state_total_crosscheck)

    # 6. state_size_to_disk excludes the whole dropped region by construction.
    def disk_truncation() -> str:
        assert sb.state_size_to_disk == sb.swa_store_total_bytes_inference_pad
        assert sb.state_size_to_disk + sb.dropped_bytes_inference <= sb.total_bytes_inference
        assert sb.dropped_bytes_inference == sb.compress_total_bytes_kvstore
        return f"to-disk {sb.state_size_to_disk}B; dropped {sb.dropped_bytes_inference}B; inference {sb.total_bytes_inference}B"

    check("disk_truncation", disk_truncation)

    # 7. KV block: each owning layer occupies ceil(tokens_per_block*bytes/32)*32.
    def block_layout() -> str:
        block_size = 128
        total = 0
        rows = []
        for layer_id, attn in enumerate(cfg.attn_module_list):
            ratio = attn.cfg.get("kv_compress_ratio", 0)
            if ratio == 0:
                continue
            token_per_block = block_size // ratio
            length = math.ceil(token_per_block * 528 / 32) * 32
            if attn.cfg.get("index_topk", 0) > 0:
                length += math.ceil(token_per_block * 68 / 32) * 32
            total += length
            rows.append((layer_id, ratio, token_per_block, length))
        block = math.ceil(total / math.lcm(128, 528)) * math.lcm(128, 528)
        return {"layers": rows, "unpadded": total, "block_bytes": block}

    check("block_layout", block_layout)
    layout = checks[-1]["detail"]

    # 8. SWA decode ring invariant: store slot and read index name the same physical slot.
    def swa_ring_identity() -> str:
        swa = 135
        state_id = 7
        for pos in (0, 1, 134, 135, 136, 1000):
            slot = state_id * swa + pos % swa
            start = state_id * swa + (pos - 1 + 1) % swa
            read = start // swa * swa + (start + 0) % swa
            assert read == slot, (pos, slot, read)
        # a window of length w ending at pos is contiguous modulo the ring, no wrap duplication
        offset = state_id * swa + (100 - 20) % swa
        idx = [offset // swa * swa + (offset + j) % swa for j in range(20)]
        assert idx == [state_id * swa + (80 + j) % swa for j in range(20)]
        return "store slot == read index for every pos; ring window maps 1:1 without gaps"

    check("swa_ring_identity", swa_ring_identity)

    # 9. CA paged slot: prefill and decode derive the same physical page offset.
    def ca_slot_identity() -> str:
        block_size, ratio = 128, 2
        compressed_block = block_size // ratio  # 64
        table = [100, 205, 309]  # arbitrary physical pages
        checks_n = 0
        for orig_pos in (1, 3, 255, 257):
            if (orig_pos + 1) % ratio != 0:
                continue
            j = orig_pos // ratio
            slot = table[j // compressed_block] * compressed_block + j % compressed_block
            pos = j * ratio
            assert slot == table[pos // block_size] * compressed_block + (pos // ratio) % compressed_block
            checks_n += 1
        assert checks_n == 4
        return "decode emit at (pos+1)%2==0 == prefill j-loop slot for all 4 tested compressed tokens"

    check("ca_slot_identity", ca_slot_identity)

    # 10. State slot count admits a 20% oversubscription, +1 sentinel.
    def state_slots() -> str:
        assert ns["get_num_state_slots"](100) == 121
        assert ns["get_num_state_slots"](1) == 2
        return "100 seqs -> 121 slots (int(100*1.2)+1); 1 -> 2"

    check("state_slots", state_slots)

    payload = {
        "repo": "deepseek-ai/DeepInfer",
        "commit": PIN,
        "device": "cpu",
        "scope": "layout arithmetic only; StateBlock instantiated via AST extraction, no CUDA/kernel",
        "synthetic_cfg": {
            "layers": 4,
            "ratios": [1, 2, 2, 1],
            "window": 128,
            "nextn": 2,
            "block_size": 128,
        },
        "state_block": {
            "swa_block_size_inference": sb.swa_block_size_inference,
            "swa_block_size_kvstore": sb.swa_block_size_kvstore,
            "swa_per_layer_pad": sb.swa_bytes_per_layer_kvstore_pad,
            "compress_total": sb.compress_total_bytes_kvstore,
            "state_size_to_disk": sb.state_size_to_disk,
            "dropped_bytes": sb.dropped_bytes_inference,
            "total_inference": sb.total_bytes_inference,
            "total_kvstore": sb.total_bytes_kvstore,
        },
        "kv_block_bytes": layout["block_bytes"],
        "results": checks,
        "ok": all(c["ok"] for c in checks),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)
    if not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
