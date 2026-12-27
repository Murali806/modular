# 04a.00 · nine source-linked animations · December 27, 2026

Baseline: e877be21dd680d8b1f4698d90d0630e59638cbc9.
Page: link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-math-overview.
New direct anchors: q-step-1 through q-step-9.

SOURCE · Nine independent players follow the existing 04a.1–04a.9 sequence:
grid/block derivation, output ownership, shared input staging, MMA accumulation,
the 7.5 scalar example, BF16 staging/stores, bounds/decode, optional K partitions,
and the handoff to RoPE/attention/KV cache. Each player has forward/back, replay,
pause, seek and speed controls, live watches, exact source excerpts, line numbers,
source links and synchronized highlighting. Step 4 can jump to any K chunk or
finish all 128 chunks. Step 6 exposes rounding; steps 7 and 8 offer shape/schedule
choices. Only one player runs at a time; hiding or collapsing it pauses playback.

SOURCE · The A100 / SM80 teaching configuration remains M=512, N=12288, K=4096,
BM=BN=128, BK=32, WM=WN=64, four input stages, four warps, 128 threads/block,
grid (96,4,1), BF16 inputs/output and FP32 accumulation. Logical coordinates
follow block remapping. Step 8 explicitly selects alternative schedules;
warp partitioning uses two K groups of four spatial warps each. Grid split-K
uses four workspace slabs. Its BF16/FP32 choices follow the actual
SPLITK_REDUCTION_SCHEME expression, including the default define of 2.

The frames separate overlapping work for explanation. Scalar-product frames
in step 5 are a mathematical expansion of the collective MMA source, not a
claim that the GPU executes one scalar iteration per animation frame. The
host/GPU handoff identifies Python tracing separately from compiled execution.
Source snippets are extracted from the repository; no kernel source is rewritten.

CPU-RUN · No model loaded (model ID: none). Device: CPU host running Node
v22.11.0 and headless Playwright Chromium. The two numerical fixtures are
synthetic BF16 values. This is browser validation, with no measured GPU timing,
kernel build or claim about a live MAX dispatch.

## Results

- PASS: all 513 MMA teaching states against independently accumulated scalar
  products, including 128 complete K chunks and the final FP32 value 15,300.
- PASS: 0 → 0.5 → 2.5 → −0.5 → 7.5; BF16 stores of 7.5 and 15,296; output
  remains pending before the final store frame.
- PASS: M=512 / 513 / 1 row bounds, ordinary / two-group warp / four-way grid
  K schedules, both workspace dtypes, shared-slot reuse and handoff dependencies.
- PASS: 580 browser source/highlight states and 41 displayed excerpts checked
  verbatim (apart from common indentation) against their repository source lines.
  MMA calls themselves are highlighted during the calculation frames.
- PASS: moving packets in all nine players, cancellation on Reset, pause/replay,
  Escape, source browsing, keyboard seek, collapse/offscreen pause and direct links.
- PASS: dark, light and Codex themes at widths 1440, 1280, 768, 390 and 320;
  no page/player horizontal overflow. Desktop and mobile screenshots inspected.
- PASS: reduced motion, offline file URLs, source fallback without JavaScript,
  unique IDs and local links. No external dependency requests or browser errors.
- PASS: existing overview regression suite — 393,216 scalar-prefix checks,
  904 pipeline states, every block/warp/fixture, 1,856 browser numeric/coordinate
  states, transfer/store/reset behavior and the unchanged detailed-topic DOM.
- PASS: authoring/generated assets match. Original MAX/Mojo/compiler/runtime
  files are unchanged; unrelated pending architecture/heads/RoPE edits are retained.

## Commands

From the repository root:

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/qkv_step_model.js
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/qkv_step_players.js
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_steps.cjs
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_projection.cjs
git diff --check
git status --short -- max Mojo GraphCompiler MLRT
```

Generated HTML: 189,257 bytes. The build limit increases from 100 to 200 KiB
to include nine players and their readable source excerpts without JavaScript.
Screenshot files remain session-local and are not included in the commit.
