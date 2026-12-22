# Architecture file-list audit after RMSNorm

- Date: 2026-12-22.
- Documentation parent: `33751944cb`.
- MAX source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: existing Llama 2 7B architecture table, compatible dtype route.
- Validation: CPU host, Python and headless Chromium; no model execution.

## SOURCE

Reviewed all stages after pre-attention RMSNorm against their graph callers,
registered adapters, dispatchers and numerical bodies. The table now has 264
ordered source links across its 23 rows; the existing six columns are unchanged.

Corrections and additions:

- Q/K/V, O, gate/up, down and head: actual GPU dispatcher; Hopper dispatch,
  launch, kernel and persistent extension; Blackwell dispatch, launch and kernel;
  generic multistage GEMM and small-row/decode GEMV alternatives.
- RoPE/KV: frequency builder, typed paged-cache construction, ragged request
  coordinates, rotary channel pairing and traversal/target dispatch.
- Attention scores/softmax/weighted values: Hopper tile/mask helpers, SM100
  launch and kernel, tile loads, correction and split-K combination; generic
  online-softmax helper alternative.
- Residuals and SwiGLU: compiler fusion and SIMD operation traits; graph split
  plus standalone split adapter/copy alternative; shared traversal dispatcher.
- Gate/up: removed the unrelated `StackedLinear` entry. The Llama builder chooses
  `StackedMLP` or `MLP`; the latter joins gate/up weights in `nn/linear.py`.
  Both MLP routes are labelled in the FFN rows.
- Last-row gather: traversal dispatcher. LM head: weight construction, GPU
  selection and standalone cast traversal alternatives.
- Sampling: packed top-k/top-p/min-p implementation, cooperative row helper,
  optional penalties, sampler execution and sampled-token copy/request feedback.

Hardware-specific files and standalone/fused alternatives remain labelled;
the list is a source-reading map, not a claim that every alternative executes.
The important-file links use compact native hrefs. The shared reader restores
their source-card metadata using the existing embedding-link mechanism, keeping
the complete architecture HTML below the per-file limit.

Three added source files are available offline and match the pinned revision:
graph `split.py`, Hopper `sm90/matmul.mojo`, and the Hopper persistent extension.
They use four source chunks. Existing source aliases cover the other additions.

## CPU-RUN

Commands from the repository root:

```bash
python3 /local/mnt/workspace/.codex-tmp-architecture-audit/render.py
TMPDIR=/local/mnt/workspace/.codex-tmp-architecture-audit NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-architecture-audit/browser.cjs
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
git diff --check
```

Focused Python checks passed: all source needles resolve against the shipped
snapshots; each row has unique source files; rendered overview matches its
authoring source; every page link/fragment/source line resolves; all three new
files and their hashes match the pinned revision.

Chromium checks passed: 23 rows, seven columns, 264 hydrated source links,
required file coverage for all reviewed operation families, requested embedding
order retained, existing six columns unchanged, persistent Hopper source opens,
and viewport widths 1440/1024/390 fit with table-local scrolling. Screenshots
inspected. A separate check confirmed existing embedding source-link metadata
still initializes; no browser errors.

Final sizes: `architecture.html` 101,584 bytes, working source manifest 98,329,
`reader.js` 15,629. All are below 102,400 bytes.

The full-workspace verifier still stops at the unrelated working edit to
`reg_gather_scatter`; the documentation uses its unchanged shipped snapshot.
Unrelated gather/RMSNorm changes were preserved. Only the three new source
records are staged from the shared manifest.
