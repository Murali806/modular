# QKV Section 06-C mapped to Sections 07 and 08

- Date: 2026-12-28.
- Baseline revision: `9e83044048f866c0ccee8ead1ec2450253fbff5a`.
- Model example: Llama 2 7B QKV, BF16, `M=512`, `N=12288`, `K=4096`.
- Device: CPU-hosted Chromium opening the local `file://` page; no model or GPU execution.
- Page: `link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html`.
- Target: Section 06-C, `#q-source-6-phase-algorithm-gpu`.

## Change

The connected GPU call tree now follows the first output tile and `C[5,10]`,
matching the examples in Sections 07 and 08. It distinguishes calls, inline
setup and loop work: block/warp assignment, shared slots, accumulator fragments,
initial prefetch, copy completion, all 128 K chunks, collective MMA updates,
BF16 output staging and final stores. Source links open separately.

Seven Section 08 anchors link back to relevant calls. GPU call notes link to
the matching Section 08 stage and Section 07 concept. Sixteen watch panels use
the same output coordinate; Section 05 retains its existing `C[5,130]` example.
Numeric watches explicitly use synthetic teaching operands.

## Commands

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-section6-gpu node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright node /tmp/qkv_gpu_tree_review.cjs
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/qkv_source_walkthrough.js
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/link_htmls/llama_2_7b/kernels/qkv_source_catalog.js
git diff --check
git diff --name-only -- max Mojo
```

The focused review script and screenshots are local inspection artifacts.
The maintained validator is the second command above.

## Results

- CPU-RUN: page-only generation and JavaScript syntax checks passed.
- CPU-RUN: maintained validator passed: 44 complete source files, 65,042 lines,
  85 source stops, 76 linked algorithm calls/checks, 36 call-site watch notes,
  512 numerical watch states, source popups, A100 selection arithmetic,
  clipboard/search, deep links, offline/no-JS fallback, retry/race checks and
  30 theme/viewport combinations.
- CPU-RUN: focused review passed: 29 GPU nodes, 36 lesson links, seven Section 08
  destinations, 15 backlinks and 16 GPU watch panels using row 5 / column 10.
  Section 06-C has no stale `C[5,130]` text or inline full-source bodies.
- CPU-RUN: dark, light and Codex themes passed at 1440, 768, 390 and 320 pixels
  with no page overflow. No browser errors or external network requests.
  Entry, warp diagram and MMA screenshots were visually checked; the warp
  diagram's box alignment was corrected, regenerated and checked again.
- SOURCE: the chosen configuration is `BM=BN=128`, `BK=32`, `WM=WN=64`, four
  pipeline stages, one K partition, grid `(96,4,1)` and 128 threads/block.
  These explain this kernel path; no measured launch or occupancy is claimed.
- SOURCE: each warp retains 4096 logical sums across 128 K chunks. The tree
  follows `C[5,10]` from its accumulator in Warp 0 lane 21 through shared output
  staging to the eight-value store by Warp 0 lane 9.
- `git diff --check` passed. Original `max/` and `Mojo/` sources have no changes.
- Pending architecture and heads/RoPE work remains outside this update.
