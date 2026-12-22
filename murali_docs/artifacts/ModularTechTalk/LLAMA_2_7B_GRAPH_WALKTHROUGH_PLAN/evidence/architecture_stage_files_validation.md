# Important files in the architecture ledger

- Date: 2026-12-22.
- MAX source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: the existing Llama 2 7B architecture walkthrough.
- Validation device: CPU host, Python and headless Chromium. No model execution.

## SOURCE

Added the final “Important files · top → bottom” column to the first table in
`link_htmls/llama_2_7b/architecture.html`. All 23 semantic stages have ordered
lists, totaling 136 links. Full repository paths link to the exact file/symbol
in the offline source reader. The six existing columns retain their contents.
Both decoder-stack separator rows now span seven columns.

Embedding follows the requested six-file order:

1. `max/python/max/nn/embedding.py`
2. `max/python/max/graph/ops/gather.py`
3. `max/python/max/_interpreter_ops/gather_gc.py`
4. `max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo`
5. `max/kernels/src/nn/gather_scatter.mojo`
6. `max/mojo/max/algorithm/backend/gpu/elementwise.mojo`

The interpreter graph cache is labelled as an alternate route. The explanation
below the table distinguishes source-reading order from a claim that every file
executes in one call chain. Joined projections and fused attention/store stages
share source lists; SM100-specific entries are labelled as backend examples.

The four newly cataloged Python sources (gather interpreter, graph matmul,
graph elementwise and graph cast) match the pinned revision byte-for-byte.
Five small offline source chunks supply their contents. All other linked files
reuse existing source aliases and snapshots.

## CPU-RUN

Commands from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
TMPDIR=/local/mnt/workspace/.codex-tmp-architecture-files NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-architecture-files/browser.cjs
git diff --check
```

The temporary browser harness passed:

- Exactly seven columns and 23 stage rows, each with at least four important files.
- 136 file links; embedding paths match the requested list exactly.
- The existing six columns' HTML matches the parent page for every stage.
- Table scrolling and path wrapping work at widths 1440, 1024 and 390.
- The newly added interpreter file opens in the offline source viewer.
- No browser page errors. Desktop/mobile screenshots inspected.

Focused Python validation passed: the generated overview matches the authoring
source, every architecture link/fragment/source line resolves, and each added
source's hash matches the pinned file. Output sizes are 86,296 bytes for
`architecture.html`, 25,943 for `architecture.css`, and 97,464 for the working
source manifest, all below 102,400 bytes.

The full-workspace verifier stops at unrelated source drift in the working
`reg_gather_scatter` file. Using its unchanged shipped snapshot allows the
verifier to progress to an unrelated in-progress RMSNorm page, whose existing
verifier expects `kernel-trace`/`kernel-data`. Neither unrelated change was
modified or staged. Only this task's additions to the shared catalog and
manifest are included in the commit.

## Follow-up · normalization helpers

Added `max/kernels/src/nn/normalization.mojo` to all three RMSNorm stage lists,
linking its `_rms_norm_gpu_block_subkernel` at line 755. The entry is labelled as
an alternate specialized/fused-residual helper, since ordinary decoder RMSNorm
uses `rowwise_normalization.mojo`. The fused residual implementation imports
and calls this subkernel from `state_space/rms_norm_fused_residual.mojo`.

Focused Python verification confirmed all three entries and exact source lines;
headless Chromium confirmed the links open the offline source viewer. There
are now 139 file links, and `architecture.html` is 87,307 bytes. This correction
reuses the existing source alias and does not change the source manifest.
