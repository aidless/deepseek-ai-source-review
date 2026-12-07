#!/usr/bin/env python3
"""CPU reference checks for DeepInfer YOCO truncation.

The production layout is C++; this script independently recomputes the source formulas
and asserts the corresponding source guards/call sites. It does not execute CUDA/TileLang.
"""
from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "repos" / "DeepInfer"
OUT = Path(__file__).resolve().parent / "runtime" / "yoco-layout.json"
PIN = "68f0edbe7f273b2465303b014a5b763b0d3643df"
CPP = REPO / "csrc/engine/input_metadata/prepare_tensor_input_v4.cpp"
MODEL = REPO / "deepinfer/model_executor/models/deepseek.py"


def visibility(pos: int, q_start: int, j: int, window: int, rect_lo: int, valid_start: int = 0) -> tuple[int, int, int, int]:
    """Python reference of yoco_swa_visibility at prepare_tensor_input_v4.cpp:161-180."""
    abs_lo = min(max(pos - window + 1, rect_lo, valid_start, 0), pos + 1)
    sec1_lo_abs = min(abs_lo, q_start)
    start_slot = sec1_lo_abs - (q_start - window)
    k_lo = max(abs_lo - q_start, 0)
    new_len = j - k_lo + 1
    assert 0 <= start_slot <= window and new_len >= 0
    return start_slot, window - start_slot, k_lo, new_len


def clip_prefix(data_len: int, keep_tokens: int, q_start: int, q_len: int) -> int:
    """Python reference of prepare_tensor_input_v4.cpp:249-256."""
    return min(max(data_len - keep_tokens - q_start, 0), q_len - 1)


def main() -> None:
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == PIN, head
    results = []

    def ck(name, fn):
        try:
            results.append({"name": name, "ok": True, "detail": fn()})
        except Exception as exc:
            results.append({"name": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def defaults():
        env = (REPO / "deepinfer/environ.py").read_text(encoding="utf-8")
        assert 'DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = EnvVar.choice(default="off", choices=("off", "mask", "compact"))' in env
        assert 'DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = EnvVar.int()' in env and '默认 0' in env
        return "mode=off, keep_tokens=0"

    ck("defaults", defaults)

    def mask_layout():
        rows = [visibility(pos, 0, pos, 4, 10) for pos in range(16)]
        assert all(r[1] == 0 and r[3] == 0 for r in rows[:10])
        assert rows[10][3] == 1 and rows[15][3] == 4
        return "K=16,W=4,keep=6 -> positions 0..9 empty; tail positions see 1..4 keys"

    ck("mask_layout", mask_layout)

    def compact_full():
        clip = clip_prefix(16, 5, 0, 16)
        assert clip == 11
        assert list(range(clip, 16)) == [11, 12, 13, 14, 15]
        return "K=16,keep=5 -> tail [11,12,13,14,15]"

    ck("compact_full", compact_full)

    def chunk_guard():
        assert clip_prefix(40, 5, 24, 16) == 11  # tail chunk keeps five
        assert clip_prefix(40, 5, 16, 4) == 3   # entirely old chunk still keeps one
        return "last chunk keeps 5; an entirely old 4-token chunk keeps 1 placeholder"

    ck("chunk_guard", chunk_guard)

    def compact_cp_scalars():
        q_len, keep, cp = 16, 5, 2
        clip = clip_prefix(16, keep, 0, q_len)
        keep_len = q_len - clip
        cp_mirror_len = 2 * ((keep_len + 2 * cp - 1) // (2 * cp))
        ps = (q_len + 2 * cp - 1) // (2 * cp)
        kept = []
        for r in range(cp):
            total = 0
            for b in (r, 2 * cp - 1 - r):
                total += max(min((b + 1) * ps, q_len) - max(b * ps, clip, 0), 0)
            kept.append(total)
        assert (clip, keep_len, cp_mirror_len, kept) == (11, 5, 4, [4, 1])
        return "cp=2: compact=5, padded mirror=4/rank, owners=[4,1] -> all-gather"

    ck("compact_cp_scalars", compact_cp_scalars)

    def boundary_layer():
        src = (REPO / "deepinfer/hugging_face/config.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_n_prefill_layer")
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(REPO), "exec"), ns)
        assert ns["_n_prefill_layer"]({"compress_ratios": [0, 2, 1, 0]}) == 2
        return "first ratio==1 is the first consumer layer"

    ck("boundary_layer", boundary_layer)

    def guardrails_and_full_kv():
        cpp = CPP.read_text(encoding="utf-8")
        for text in (
            'TORCH_CHECK_GT(keep_tokens, 0)',
            'TORCH_CHECK_GE(keep_tokens, args.window_size + args.max_backtracking_tokens)',
            'std::clamp(data_len - keep_tokens - q_start, 0, q_len - 1)',
        ):
            assert text in cpp
        attn = (REPO / "deepinfer/model_executor/models/v4_modules/attn.py").read_text(encoding="utf-8")
        assert "self._store_yoco_full_kv(cross_layer_runtime, kv_cache)" in attn
        assert "store_kv=not yoco_full_kv_stored" in attn
        assert "projected_kv = self.shared_hidden_kv_proj(full_hidden)" in attn
        return "guards present; full hidden writes main/index KV; compact path skips second store"

    ck("guardrails_and_full_kv", guardrails_and_full_kv)

    def compatibility():
        model = MODEL.read_text(encoding="utf-8")
        assert "yoco consumer compaction does not support Engram in consumer layers yet." in model
        assert "yoco consumer compaction requires DFlash target layers on the same side" in model
        layer = (REPO / "deepinfer/model_executor/models/decoder_layer.py").read_text(encoding="utf-8")
        assert 'assert self.engram is None, "yoco 层不能是 engram 层"' in layer
        return "DFlash targets same side; Engram only on producer side"

    ck("compatibility", compatibility)

    payload = {
        "repo": "deepseek-ai/DeepInfer", "commit": PIN, "device": "cpu",
        "scope": "independent reference arithmetic + source assertions; C++/CUDA not executed",
        "results": results, "ok": all(r["ok"] for r in results),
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
