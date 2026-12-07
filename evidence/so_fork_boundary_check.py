#!/usr/bin/env python3
"""CPU-only probe for XGrammarMatcher.copy_without_status().

This is a behavioral probe, not a pass/fail gate for the product: it checks
whether a forked matcher preserves the parent's grammar/trigger/bound state.
Run from the repository root with:
    PYTHONPATH=. python3 ../deepseek-ai-deep/evidence/so_fork_boundary_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repos" / "DeepInfer"
sys.path.insert(0, str(REPO))

import torch
from xgrammar import Grammar, GrammarCompiler, TokenizerInfo

from deepinfer.structure_output.matcher import XGrammarMatcher

VOCAB = [b"a", b"b", b"c", b"</s>"]
EOS = 3


def compiled(ebnf: str):
    info = TokenizerInfo(VOCAB, vocab_size=len(VOCAB))
    grammar = Grammar.from_ebnf(ebnf)
    return GrammarCompiler(info).compile_grammar(grammar)


def allowed(m: XGrammarMatcher) -> list[int]:
    mask = torch.zeros(1, (len(VOCAB) + 31) // 32, dtype=torch.int32)
    assert m.fill_vocab_mask(mask, 0)
    return [t for t in range(len(VOCAB)) if (int(mask[0, t // 32]) >> (t % 32)) & 1]


def main() -> int:
    checks: list[dict] = []

    def check(name: str, ok: bool, **detail) -> None:
        checks.append({"name": name, "ok": bool(ok), **detail})

    # 1. No trigger: parent in grammar middle; fork restarts grammar at 0.
    parent = XGrammarMatcher.from_compiled(compiled('root ::= "a" "b"'), len(VOCAB), EOS, [])
    assert parent.accept_token(0) is True
    child = parent.copy_without_status()
    check(
        "fork resets inner grammar progress",
        parent.tokens_in_matcher == 1 and child.tokens_in_matcher == 0,
        parent_tokens_in_matcher=parent.tokens_in_matcher,
        child_tokens_in_matcher=child.tokens_in_matcher,
    )
    check(
        "fork mask diverges after one grammar token",
        allowed(parent) == [1] and allowed(child) == [0],
        parent_allowed=allowed(parent),
        child_allowed=allowed(child),
    )

    # 2. Trigger already completed in parent; fork loses trigger progress.
    parent = XGrammarMatcher.from_compiled(compiled('root ::= "b"'), len(VOCAB), EOS, [0])
    assert parent.accept_token(2) is True  # free text before trigger
    assert parent.accept_token(0) is True  # trigger completes
    child = parent.copy_without_status()
    check(
        "fork resets completed trigger",
        parent.trigger_progress == 1 and child.trigger_progress == 0,
        parent_trigger_progress=parent.trigger_progress,
        child_trigger_progress=child.trigger_progress,
    )
    check(
        "fork loses constrained flag after trigger",
        parent.constrained() is True and child.constrained() is False,
        parent_constrained=parent.constrained(),
        child_constrained=child.constrained(),
    )

    # 3. Bound already fired and trigger partially consumed; fork loses bound.
    parent = XGrammarMatcher.from_compiled(compiled('root ::= "c"'), len(VOCAB), EOS, [0, 1], bound_token_id=2)
    assert parent.accept_token(0) is True
    assert parent.accept_token(2) is True  # bound fires; trigger pending at 1
    child = parent.copy_without_status()
    check(
        "fork resets bound and trigger progress",
        parent.tokens_after_bound == 0 and child.tokens_after_bound == -1,
        parent_tokens_after_bound=parent.tokens_after_bound,
        child_tokens_after_bound=child.tokens_after_bound,
    )
    check(
        "fork loses bound-only trigger mask",
        allowed(parent) == [0] and allowed(child) != [0],
        parent_allowed=allowed(parent),
        child_allowed=allowed(child),
    )

    # 4. Trigger history is reset, not replayed.
    parent = XGrammarMatcher.from_compiled(compiled('root ::= "b"'), len(VOCAB), EOS, [0, 1])
    assert parent.accept_token(2) is True
    child = parent.copy_without_status()
    check(
        "fork resets trigger history",
        len(parent._progress_history) == 1 and len(child._progress_history) == 0,
        parent_history_len=len(parent._progress_history),
        child_history_len=len(child._progress_history),
    )

    # 5. aborted state is copied, grammar is not: the method only carries status-like metadata.
    parent.set_aborted("parent-aborted")
    child = parent.copy_without_status()
    check(
        "fork copies aborted message but no grammar state",
        child.is_aborted() and child.tokens_in_matcher == 0,
        child_aborted=child.is_aborted(),
        child_tokens_in_matcher=child.tokens_in_matcher,
    )

    print(json.dumps({"ok": all(c["ok"] for c in checks), "checks": checks}, ensure_ascii=False, indent=2))
    print("PASS" if all(c["ok"] for c in checks) else "FAIL", f"{sum(c['ok'] for c in checks)}/{len(checks)}")
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
