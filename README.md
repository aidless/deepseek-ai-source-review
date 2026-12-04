# DeepSeek-AI: 47 Repositories, Source-Level Review

A static, self-contained research site covering all **47 public repositories** of
[`deepseek-ai`](https://github.com/deepseek-ai) as of **2026-12-04**.

**Live site:** https://aidless.github.io/deepseek-ai-source-review/

This is an independent source-level review. It is not affiliated with DeepSeek.

## What is here

- **Overview** — organization profile, timeline, five technical lines, and the full 47-repository table.
- **Repository picker** — filter/search by category, license, source availability, and runtime requirement.
- **47 repository cards** — fixed commit, entry points, execution path, test/build reality, README-vs-source gaps, and `path:line` evidence.
- **Inference stack end-to-end** — DeepInfer from `generate` to DeepEP / DeepGEMM / FlashMLA / DeepSelect, with prefill/decode branches.
- **DSA reference audit** — why DeepSeek-V3.2-Exp's demo is semantically sparse but computationally dense, and where the real kernels live.
- **Cross-project patterns** — 12 reusable engineering patterns and 5 anti-patterns.
- **Harness due diligence** — why the developer preview is not recommended as a production dependency.
- **Paper lineage** — 22 papers and 53 internal citation edges.
- **Four-organization comparison** — DeepSeek, Qwen, Z.ai, and Moonshot.
- **Machine-readable evidence** — audit JSON, line counts, runtime checks, and OpenAlex metadata.

Start at [`index.html`](./index.html), or open the
[repository picker](./dashboard.html).

## Method and evidence

- Every repository was cloned at a fixed commit (shallow, no LFS payloads); commits are recorded in the cards and coverage matrix.
- Findings are anchored to source files with `path:line`; README claims are checked against code where possible.
- Source and test line counts exclude vendored code, generated files, and build output.
- Runtime checks are limited to two CPU-only probes: EPLB's official example and DeepJIT's executor test.
- All other repository findings are **static reading**, not builds, installs, weight downloads, or performance reproductions.

## Data snapshot

- 47 public repositories; 790,165 stars; 102,949 forks.
- 1,370,781 non-test, non-generated source lines; 1,220,281 test lines.
- 39 of 47 repositories have no release tag.
- No public V4 repository; V4/V4.1 appears only in supported-model lists of DeepInfer, recipe, and DeepSelect.

## Licensing

Original text and figures: **CC BY 4.0**. Upstream code snippets and repository
metadata remain under their original licenses. See [`LICENSE`](./LICENSE).
