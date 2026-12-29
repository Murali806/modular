# MiniMax M2.7 walkthrough evidence

- Date: 2026-12-30 (Asia/Colombo).
- MAX source revision: `b9c711f7e345f3c7d6dd62d61feab1c0366cbfe3`.
- Model: `MiniMaxAI/MiniMax-M2.7`.
- Model-config revision: `0a6536713b0b03f3be97494e5cf8d22f668a3164`.
- Implementation example: FP8, 8×B200, data-parallel attention + expert-parallel MoE, one node. Optional EPLB/FP4 fusion branches are excluded from the principal trace.
- Execution device for validation: host Python and headless Chromium. No GPU inference, model compile, CUDA profiling or timing was performed.
- Data fetched: model metadata/config only. No weights downloaded.

## SOURCE

`research.json` records web references and the pinned config URL. `minimax_m2_7_config.json` is the small original config. `source_manifest.json` records 31 source paths, exact SHA256 hashes and revision. `source_links.json` records each resolved source substring and line number.

Important distinctions verified against local implementation:

- Partial **RoPE** uses 64 of 128 head dimensions. QK RMSNorm spans each full Q/K projection.
- Router selects by sigmoid score plus correction bias; mixture weights use unbiased scores.
- Main MoE branch: router → multi-device FP8 dispatch → local grouped gate/up → row-bounded SwiGLU/FP8 → local grouped down → multi-device weighted combine.
- EP host grouped-GEMM metadata is a configured bound/slot count. GPU offsets carry actual row counts.
- SM100 persistent grouped GEMM uses a B200 target-record grid and 224-thread blocks. Warp 4 is a reserved role slot; this grouped entry uses the direct `TileScheduler`, without a dedicated `is_scheduler()` worker branch.
- Shared-memory stages are budgeted by the MiniMax path's launcher; Llama's four-stage A100 example is not reused.
- Original `max/` and `Mojo/` files have no pending modifications.

## CPU-RUN

Commands, from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/build.py
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate.py
node --check murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/lesson.js
node --check murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/sources.js
node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_browser.cjs
git diff --check
git status --short max Mojo
```

Browser runner accepts `PLAYWRIGHT_MODULE` to select a local Playwright installation. This run used `/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright`.

Results:

- Five HTML pages including the source viewer; all local assets and internal/cross-lesson anchors resolve.
- All 31 source snapshots match the original source bytes; all 146 source references resolve to the expected source substring.
- Model dimensions, expert parameter counts, weight payload sizes, chunk counts and the weighted example are checked by Python.
- `file://` pages load without a server; source links open a separate source-viewer tab and highlight the expected line.
- Dark, light and Codex themes work. Desktop 1440px and mobile 390px layouts have no page-level horizontal overflow; wide diagrams/tables scroll internally.
- Interactive example shows all 256 experts, exactly eight selected experts, normalized weights, correction-bias selection changes, stepping/reset/play/pause and the expected final weighted output.
- Default numerical example: `Y[5,10] = 35.45454545454545` (synthetic expert values).
- Browser reports zero page errors/request failures.
- Visual inspection performed on the light lesson and dark interactive combine view.

## GPU-LAB

Outstanding for a hardware-backed follow-up: compile this pinned model/config, capture the emitted graph/fusion plan and actual launch trace on the selected devices, then measure communication/GEMM occupancy and latency. The lesson makes no claims that these measurements have already been performed.
