# QKV sections 07 and 08: chunks, warps and the enqueued kernel

- Date: 2026-12-28.
- Baseline revision: `c32334a7ff3f19a6881a9330b6438b8e0a81f5a5`.
- Pinned source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model example: Llama 2 7B QKV, BF16, `M=512`, `N=12288`, `K=4096`.
- Device: CPU-hosted Chromium reading the local `file://` page; no model or GPU execution.
- Page: `link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html`.
- Section 07: `#q-chunks-warps`, with six linked questions combining the
  requested chunk and warp explanations using the same full QKV dimensions.
- Section 08: `#q-enqueued-kernel`, retaining the requested enqueue Q&A,
  host/device call tree, tables and all twelve text diagrams.
- New source references resolve from repository anchors to Section 05 in a
  separate tab, preserving offline access and the current reading position.

## Commands

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-chunks-warps node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright node /tmp/qkv_qa_review.cjs
git diff --check
git diff --name-only -- max Mojo
```

The focused review script and screenshots are local inspection artifacts, not
committed files. The maintained validator is the second command above.

## Results

- CPU-RUN: build passed. Generated HTML is 228,490 bytes. The static-page
  budget is now 256 KiB to accommodate both requested Q&As; full source files
  continue loading on demand.
- CPU-RUN: all eight earlier section bodies are byte-for-byte unchanged.
  Section 06 remains the same connected source-linked call tree.
- CPU-RUN: maintained validator passed: 44 complete files, 65,042 source lines,
  66 linked algorithm calls/checks, 43 watch notes, 512 watch states, source
  popups, selection arithmetic, clipboard/search, deep links, offline/no-JS
  fallback, retry/race checks and 30 theme/viewport combinations.
- CPU-RUN: focused review passed: two new sections, six Section 07 topics,
  default collapsed state, top navigation, keyboard toggling, fresh deep links,
  24 source links and 16 distinct source tabs at their exact lines.
- CPU-RUN: both sections work offline; their native disclosure content remains
  readable with JavaScript disabled. No external requests or browser errors.
- CPU-RUN: dark, light and Codex themes passed at widths 1440, 768, 390 and
  320 pixels without page overflow. Wide text diagrams and tables scroll
  within their containers. Desktop screenshots in all three themes, the
  Section 08 call tree and a mobile view were visually inspected.
- SOURCE: content preserves the chosen 128×128×32 block tile, 64×64 warp
  tile, 128 K chunks, grid `(96,4,1)`, 128 threads/block and one direct-output
  GEMM launch. These are not measured GPU scheduling or timing results.
- `git diff --check` passed. Original `max/` and `Mojo/` sources have no changes.
- Existing architecture and heads/RoPE edits remain outside this update.
