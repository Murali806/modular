# QKV complete source readers · sections 05 and 06

Date: 2026-12-28.
Checkout before this change: `b22d280aa2ffc75ce2600627f801a445813e9007`.
Source catalog revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model geometry: Llama 2 7B, BF16, 512 tokens, X[512,4096], stored Wstack[12288,4096].
Model ID: none loaded. Device: CPU host for generation, JavaScript arithmetic and Chromium checks.
GPU configuration: illustrative A100 generic route, BM=BN=128, BK=32, warp tile 64×64, four stages, split-K=1. No GPU execution or measured dispatch.

## SOURCE

- Section 05 displays 44 complete source files, including licenses, imports, comments, definitions and branches: 65,042 lines in total.
- Section 06 has 85 reading stops in a connected tree. Each stop opens a complete function/class; repeated functions can have different call-site notes. Phase labels distinguish Python tracing, compiler transformations, host submission and device work.
- Raw text and browser payloads match the original repository files byte for byte. Every payload carries the same SHA256 as its catalog entry. Original MAX, Mojo, GraphCompiler and MLRT sources were not edited.
- All local source-explorer targets match the complete-file hashes and line counts. These entries also match the already committed explorer manifest, independently of other pending documentation edits.
- All 11 pinned GitHub source targets match the specified revision exactly.
- The A100 tuning-table source currently returns an empty dictionary. Notes state this explicitly; the illustrated configuration is not presented as an observed selection.
- The MMA tree follows `TensorCore.mma → max.gpu.compute.mma → _mma_nvidia`. The full source retains other paths.

## CPU-RUN

Commands run from the repository root:

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only

PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs

PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_projection.cjs

PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_steps.cjs
```

All commands passed.

- New readers: verified every displayed file/definition line and consecutive line number; 512 numerical watch states; previous/next, tree expansion, comment buttons, source links, clipboard text, search, file/line deep links and cross-view navigation.
- Shared `barrier()` source retains separate notes for input readiness and output staging when revisited or opened through its comment button.
- Dense fixture: FP32 total 15,300 → BF16 15,296. Sparse fixture: 7.5 → 7.5. Coordinate indices remain ungrouped, including K=4080…4095.
- Both readers passed dark, light and Codex themes at 1440, 1280, 768, 390 and 320 px. Source panes scroll internally; watch tables and controls stay inside the viewport. Screenshots inspected outside the repository.
- File-URL operation required no HTTP requests. Both sections reuse the same lazily loaded file payloads. The complete-file index works without JavaScript. Deliberate load failure/retry and overlapping requests were checked through a temporary localhost server.
- Existing main animation: 393,216 independent prefix checks, 904 pipeline states, all 384 blocks × four warps × two fixtures; 1,856 browser numeric/coordinate states and existing interaction checks passed.
- Existing nine step animations: all 513 MMA states, 580 source/highlight states and 41 exact source excerpts passed, along with playback, keyboard, themes, bounds, rounding, split-K, offline and no-JavaScript checks.

Generated HTML: 197,201 bytes, under the existing 200 KiB limit. Complete source files load separately on demand. Screenshots are in `/local/mnt/workspace/.codex-tmp-qkv-animation/qkv-source-*.png` and are not committed.
