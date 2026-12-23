# Q projection guides and RMSNorm table links

Date: 2026-12-23.

## Scope and provenance

- **SOURCE**: ordinary, single-device, unquantized Llama 2 7B geometry: hidden width 4096, 32 query heads, 32 KV heads, head width 128. BF16 is the compatible teaching route already used by the architecture table; no checkpoint was served for these checks.
- Catalog source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`. Documentation checkout before this change: `57b5bf1b8e`.
- Source excerpts and links use the checked local source and the existing offline explorer. Validation compares the 19 linked source files against their manifest SHA-256 values, reconstructs the offline chunks, and compares them with local files when present.
- **CPU-RUN**: Python HTML generation and headless Chromium validation on this Linux host. No GPU execution, dispatch capture, benchmark or occupancy claim.

## Changes

- Architecture rows `norm1`, `norm2`, and `finalnorm` now link their Kernel implementation cells to `kernels/rmsnorm_algo_py_mojo.html`.
- Row `q` links Kernel implementation to `kernels/q_projection_algo_py_mojo.html` and Call stack tree to `kernels/q_projection.html`.
- Q guides explain the joined Q/K/V projection, graph construction, registered Mojo adapter, conditional dispatch, one generic tiled implementation, argument examples, a complete synthetic dot product, and the RoPE/cache boundary.
- The five retired RMSNorm guides remain absent. The remaining RMSNorm call-stack and companion links use the combined guide.

## Exact commands

Run from the repository root. The targeted builder does not regenerate unrelated pages or the source explorer.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection.py

NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules TMPDIR=/local/mnt/workspace/.codex-tmp-rmsnorm-python node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_q_projection.cjs

rg -n 'rmsnorm_mojo_(reductions|gpu|math|rowwise|normalization)\.html' murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/link_htmls

git diff --check
```

`NODE_PATH` points to this host's installed Playwright. On another host, provide Playwright and its Chromium browser in the local Node environment.

## Results

**CPU-RUN · PASS**:

- 611 local links/assets/fragments across the architecture page and two new guides.
- 9 exact contiguous source excerpts; 19 offline source files consistent with their manifest and local source.
- Correct architecture column destinations and clickable navigation to both Q guides.
- Correct Q and joined-QKV MAC counts for 512-token prefill and single-token decode; synthetic dot product equals 7.5.
- Unique IDs, no unresolved authoring markers, both new pages below the 100 KiB reader limit.
- Expand/collapse, Enter/Space disclosure operation, initial fragment navigation, and reopening the same fragment after collapse.
- Source popup loads and highlights the requested line.
- No whole-page horizontal overflow at 390px or 1440px. Wide source and diagram blocks scroll internally.
- Native disclosure content remains readable with JavaScript disabled; JavaScript-only controls stay hidden.
- No browser page errors. No retired RMSNorm files or links. No whitespace errors.

Desktop source/comments and call-tree screenshots, plus a mobile worked-example screenshot, were inspected in the temporary validation directory. Backend selection remains conditional source evidence; decode is not asserted to always use GEMV.
