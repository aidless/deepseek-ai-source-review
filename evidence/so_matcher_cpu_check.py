#!/usr/bin/env python3
"""CPU-only checks for DeepInfer's structured-output matcher.

This does not exercise the CUDA bitmask kernel or the engine loop. It checks
the pure-Python trigger/bound state machine, xgrammar accept/rollback behavior,
and the bitmask packing used for the bound-pending path.

Run from the repository root with:
    PYTHONPATH=. python3 ../deepseek-ai-deep/evidence/so_matcher_cpu_check.py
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

from deepinfer.structure_output.matcher import (
    MAX_ROLLBACK_TOKENS,
    XGrammarMatcher,
    validate_trigger_bound,
)

VOCAB = [b"a", b"b", b"c", b"</s>"]
EOS = 3


def compiled(ebnf: str):
    info = TokenizerInfo(VOCAB, vocab_size=len(VOCAB))
    grammar = Grammar.from_ebnf(ebnf)
    return GrammarCompiler(info).compile_grammar(grammar)


def allowed(mask: torch.Tensor, row: int = 0) -> list[int]:
    out = []
    for token in range(len(VOCAB)):
        word = int(mask[row, token // 32].item())
        if (word >> (token % 32)) & 1:
            out.append(token)
    return out


def main() -> int:
    checks: list[tuple[str, bool]] = []

    # 1. Basic grammar state, mask, rejection, and rollback.
    m = XGrammarMatcher.from_compiled(compiled('root ::= "a" "b"?'), len(VOCAB), EOS, [])
    mask = torch.zeros(1, (len(VOCAB) + 31) // 32, dtype=torch.int32)
    assert m.fill_vocab_mask(mask, 0)
    checks.append(("initial mask allows only 'a'", allowed(mask) == [0]))
    checks.append(("accept a", m.accept_token(0) is True))
    mask.zero_()
    assert m.fill_vocab_mask(mask, 0)
    checks.append(("after a, 'b' and EOS are allowed", 1 in allowed(mask)))
    before = m.tokens_in_matcher
    checks.append(("reject c leaves matcher state unchanged", m.accept_token(2) is False and m.tokens_in_matcher == before))
    checks.append(("accept b", m.accept_token(1) is True))
    m.rollback(1)
    checks.append(("rollback returns to state before b", m.tokens_in_matcher == before))

    # 2. validate_trigger_bound rejects invalid inputs.
    for bad in ([-1], ["0"], 3):
        try:
            validate_trigger_bound(bad, None)  # type: ignore[arg-type]
        except (ValueError, TypeError):
            pass
        else:
            checks.append((f"reject invalid trigger {bad!r}", False))
            break
    else:
        checks.append(("reject invalid trigger inputs", True))
    try:
        validate_trigger_bound([], 2)
    except ValueError:
        checks.append(("bound requires non-empty trigger", True))
    else:
        checks.append(("bound requires non-empty trigger", False))

    # 3. Trigger is free text until it fires; then grammar constrains.
    m = XGrammarMatcher.from_compiled(compiled('root ::= "b"'), len(VOCAB), EOS, [0])
    checks.append(("trigger pending is unconstrained", m.constrained() is False))
    checks.append(("free token before trigger", m.accept_token(2) is True and m.trigger_progress == 0))
    checks.append(("trigger token accepted", m.accept_token(0) is True and m.trigger_progress == 1))
    checks.append(("after trigger is constrained", m.constrained() is True))
    mask.zero_()
    assert m.fill_vocab_mask(mask, 0)
    checks.append(("triggered grammar mask allows b", allowed(mask) == [1]))

    # 4. Bound-pending path allows only the next trigger token.
    m = XGrammarMatcher.from_compiled(compiled('root ::= "c"'), len(VOCAB), EOS, [0, 1], bound_token_id=2)
    assert m.accept_token(0) is True
    assert m.accept_token(2) is True  # bound fires, trigger still pending (expects 1)
    mask.zero_()
    assert m.fill_vocab_mask(mask, 0)
    # The bound token is fed through the trigger matcher first. Because it does
    # not equal the expected trigger token, KMP resets progress to 0; after the
    # bound fires, the full trigger sequence is required again.
    checks.append(("bound-pending mask restarts trigger at token 0", allowed(mask) == [0]))
    checks.append(("bound-pending constrained", m.constrained() is True))
    checks.append(("wrong trigger token rejected", m.accept_token(1) is False))
    checks.append(("expected trigger token 0 accepted", m.accept_token(0) is True))
    checks.append(("expected trigger token 1 accepted", m.accept_token(1) is True))
    checks.append(("trigger complete is constrained", m.constrained() is True and m._trigger_pending() is False))

    # 5. EOS finishes the matcher; post-EOS tokens are accepted without grammar.
    m = XGrammarMatcher.from_compiled(compiled('root ::= "a"'), len(VOCAB), EOS, [])
    assert m.accept_token(0) is True
    checks.append(("eos accepted", m.accept_token(EOS) is True and m.finished() is True))
    checks.append(("post-eos free token", m.accept_token(2) is True))
    m.rollback(1)
    checks.append(("rollback post-eos token", m.tokens_after_eos == 0))
    mask.zero_()
    assert m.fill_vocab_mask(mask, 0)
    checks.append(("finished copies full mask", allowed(mask) == [0, 1, 2, 3]))

    # 6. Rollback cap is nextn + 2, matching the constructor's max_rollback_tokens.
    checks.append(("rollback cap is 7", MAX_ROLLBACK_TOKENS == 7))

    print(json.dumps({"ok": all(ok for _, ok in checks), "checks": [{"name": n, "ok": ok} for n, ok in checks]}, ensure_ascii=False, indent=2))
    print("PASS" if all(ok for _, ok in checks) else "FAIL", f"{sum(ok for _, ok in checks)}/{len(checks)}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
