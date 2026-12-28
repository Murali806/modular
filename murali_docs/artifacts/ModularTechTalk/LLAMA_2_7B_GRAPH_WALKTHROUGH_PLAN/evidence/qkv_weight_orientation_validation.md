# QKV weight-map orientation · December 28, 2026

Baseline: `1c3b495c2e405c64af6d881d6987eafef1868d4e`.
Page: `link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-math-overview`.

SOURCE · `max/python/max/nn/linear.py:625` records
`ops.matmul(x, weight.T, out_dtype=out_dtype)`.
The animation now displays the multiplication operand `Wstack.T[4096,12288]`:
4096 input-feature rows and 12288 output-feature columns, with WQᵀ, WKᵀ and
WVᵀ running left to right. The note distinguishes stored
`Wstack[12288,4096]`, whose projection matrices run down its rows.
`Wstack.T[k,n] = Wstack[n,k]`; this display change does not imply allocating
a full transposed copy.

The default highlighted operand tile is 32 × 128:
`Wstack.T[0:32,128:256] = Wstack[128:256,0:32].T`.
Changing the K chunk moves the highlight down. Changing the output column
tile moves it across, aligned with C. The displayed stored slice updates
with the same selection. Static labels and accessible descriptions agree.

CPU-RUN · PASS on the CPU host using Node and Playwright Chromium.
Lesson model: Llama 2 7B; arithmetic uses the existing dense and sparse
synthetic fixtures, with no trained model loaded or GPU run.

- 393,216 independent prefix checks and all 904 pipeline states.
- All 384 blocks × four warps × two fixtures retain their numerical results.
- 1,856 browser arithmetic/coordinate states pass. For all 904 states in
  both fixtures, the transposed weight tile matches X's K range and C's
  output columns; the stored slice label matches the diagram. Boundary
  column tiles in Q, K and V pass with every warp.
- Three horizontal projection bands, each covering 4096 output features.
- Moving copies, store completion, cancellation, playback, keyboard,
  source links, no-JavaScript fallback and existing detailed topics pass.
- Dark, light and Codex themes pass at widths 1440, 1366, 1280, 768, 390
  and 320, with no horizontal page overflow or clipped numeric cells.
  Desktop screenshots were visually reviewed in all three themes.
- The nine step players also pass: 580 source/highlight states and 41
  verbatim source excerpts, including their controls and responsive checks.
- Generated HTML is 189,979 bytes, within the 200 KiB page budget.
- `git diff --check` passes. Original MAX, Mojo, GraphCompiler and MLRT
  source directories have no pending changes. Unrelated documentation
  edits are outside this commit.

Commands from the repository root:

```sh
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_projection.cjs
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_steps.cjs
git diff --check
git status --short -- max Mojo GraphCompiler MLRT
```

Screenshots and browser result JSON remain session-local under
`/local/mnt/workspace/.codex-tmp-qkv-animation/`.
