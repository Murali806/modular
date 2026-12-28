# QKV section 6: linked call tree and expanded A100 dispatch

Date: 2026-12-28. Repository base: `b1c66e657a` on `main`.
Source-catalog revision metadata: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model: Llama 2 7B dimensions only; no checkpoint loaded.
Execution: CPU / Node / headless Chromium; no NVIDIA kernel was run.

## Changes

- Section 6 is a single connected Python/Mojo call tree. Complete definitions,
  code-fold controls and inline source-loading/copy/retry paths were removed
  from this section. Section 5 keeps its complete-file reader.
- All 66 calls/checks link to the local source explorer or the complete-file
  reader, in a new tab at the relevant source line. Tree initialization and
  its watch notes load zero full-source payloads.
- The A100 branch expands the Tensor Core guard, tuning-table miss, candidate
  scoring, compile-time/runtime configuration handoff, split-K check, launch
  geometry, per-block shared-memory calculation and enqueue call.
- 43 watch/diagram cells remain attached to their calls and start collapsed.
- Original MAX, Mojo, compiler and runtime files were not modified. Existing
  architecture and heads/RoPE documentation changes were left outside this commit.

## SOURCE: checked A100 arithmetic

Inputs: M=512, N=12288, K=4096; BF16 A/B/C; transpose_b=True;
static N/K; use_tensor_core=True; vendor override off; no output callbacks.

The checked Ampere table is empty. The dispatcher's first eligible key is
`16_12288_4096`; its zero-stage sentinel triggers the exception outside the
entire Ms loop and falls through to generic selection.

| Candidate BM×BN×BK / stages | Shared bytes | Output blocks | Base waves |
|---|---:|---:|---:|
| 128×128×32 / 4 | 65536 | 384 | 4 |
| 64×256×32 / 4 | 81920 | 384 | 4 |
| 128×256×64 / 3 | 147456 | 192 | 2 |

Candidate A/p=1, B/p=1 and C/p=2 all score 268435456 with four waves.
Equal score and equal waves retain the first candidate, A. C/p=1 is skipped;
C/p=3 and p=4 exceed its wave limit; p=5 ends its partition loop.
The resulting launch calculations give grid=(96,4,1), block=(128,1,1),
384 output blocks and 65536 shared bytes per block. These are source-derived
estimates, not measured dispatch, timing or occupancy.

Source anchors are resolved at build time against the checked files:
`linalg/matmul/gpu/__init__.mojo`, `linalg/utils_gpu.mojo`, and
`linalg/matmul/gpu/sm80/dispatch.mojo`, all under `max/kernels/src/`.

## CPU-RUN: commands and results

Run from the repository root:

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs --static-only
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_projection.cjs
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_steps.cjs
git diff --name-only -- max Mojo GraphCompiler AsyncRT
```

All passed. The last command returned no paths.

- Complete-file fidelity: 44 files, 65042 lines, 85 reading stops; raw and
  browser payloads match original files byte for byte and by SHA-256.
- Call tree: 66 linked calls/checks with verified parent relationships and
  exact source anchors; no inline definitions or separate source pane.
- Source popups: verified dispatcher, scoring and enqueue links; opening
  source preserves the original tree and selects the right source line.
- Watches: 43 cells and 512 numeric states; independent call-site state,
  keyboard operation and hide-notes control passed.
- Section 5: full files, definitions, copy, search, line navigation and
  cache/retry/race behavior passed.
- Reloadable links, old-link redirects, file:// operation, no-JavaScript file
  index and tree operation with every source payload blocked passed.
- Dark/light/Codex themes at five widths: 30 reader/theme/viewport combinations
  passed. Dispatcher, selector and launcher screenshots were visually inspected.
- Existing main animation: 393216 independent prefix checks, 904 pipeline
  states and 1856 browser numeric/coordinate states passed.
- Existing step animations: 513 MMA states, 580 source/highlight states,
  41 verbatim excerpts and nine animations passed.

Screenshots remain local under `/local/mnt/workspace/.codex-tmp-qkv-animation/`.
