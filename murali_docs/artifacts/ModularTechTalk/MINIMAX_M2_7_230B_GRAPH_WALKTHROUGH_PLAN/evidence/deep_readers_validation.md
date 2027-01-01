# MiniMax M2.7 full lifecycle and GPU mathematics readers

Date: 31 December 2026.

SOURCE revision: `937a3889bfa254acec4c9f163278d4803815e5b8`.
Model: `MiniMaxAI/MiniMax-M2.7`, checkpoint revision
`0a6536713b0b03f3be97494e5cf8d22f668a3164`; dimensions are retained in
`minimax_m2_7_config.json`.

The selected SOURCE path is the repository's eight-B200 recipe:
`max/python/max/pipelines/architectures/minimax_m2/recipes/minimax_m2_8x_b200.yaml`.
It uses DP attention and EP MoE with FP8 weights. The numerical example has
eight requests, each with 64 prefill tokens, and follows layer 7 / local token 5.
BF16 activation and cache examples are explicitly labelled in the readers.

## Artifacts

- `full_call_stack.html`: one connected tree, 526 entries, 42 expandable comments;
  startup objects and checkpoint buffers → graph trace → compiler stages →
  initialization → host/device execution → sampling and host return.
- `kernel_math_py_mojo.html`: 23 sections covering every decoder block and the
  output path, source excerpts, watch variables and six interactive steppers.
- `deep_sources/`: 77 offline full-file snapshots. The 295 source links resolve
  to exact source lines. SHA-256 hashes and paths are in
  `deep_source_manifest.json`; individual anchors are in `deep_source_links.json`.
- Architecture navigation links to both readers. `deep_build.py` inserts these
  links idempotently after an architecture rebuild.

## CPU-RUN verification

Run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/deep_build.py
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_deep_math.py
TMPDIR=/local/mnt/workspace/minimax_deep_docs \
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules \
node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_deep_readers.cjs
git diff --check
```

Results:

- Pinned dimensions and byte counts pass, including the 8192-wide joined QKV
  projection, 25008-row vocabulary shards and grouped-GEMM chunk sizes.
- Partial RoPE preserves each rotated pair's norm and the unrotated suffix.
- Online softmax agrees with direct softmax; routing distinguishes biased
  selection from unbiased mixture weights; EP metadata restores origin rows.
- All 77 captured source hashes match the original files; the tree has a single
  root and valid parent links; generated markup has no unresolved placeholders.
- Chromium checks pass at widths 1440, 820 and 390: unique IDs, local links,
  themes, jump/find controls, comment controls and no page-wide overflow.
- All six steppers support next/previous; play/pause toggles correctly.
- Architecture entry links, exact source anchors and the offline source viewer
  pass. No JavaScript exceptions were observed.

The browser screenshots were inspected on this CPU host. They are scratch
artifacts, not committed binary evidence.

## Source-review decisions

- Q/K normalization reduces the full 6144/1024 projections. Partial RoPE rotates
  the first 64 channels in each 128-channel head, using pairs `(j, j+32)`.
- `n_groups == 1` selects the single-group router: one warp per token, four
  token warps per block. The general group-limited kernel is a different path.
- The selected FP8 expert strategy expresses SiLU×up through graph operations
  feeding the quantizer. It does not call the similarly named shmem SiLU kernel.
- Dense QKV FP8 and grouped expert FP8 select different SM100 configurations.
  Graph-level fusion does not guarantee one GPU launch.
- The grouped launcher reserves a scheduler warp, while active role loops use
  their own `TileScheduler.fetch_next_work()` iteration. The reader does not
  invent a separate active work-stealing protocol.
- Compile-time capacity metadata is distinguished from live device routing
  counts. A CPU metadata conversion is not described as a measured D2H transfer.

## GPU-LAB boundary

No model weights were downloaded, no MAX graph was compiled for this task, and
no GPU inference, profiler or occupancy measurement was run. Source-derived
launch branches are conditional on their guards. The illustrated ring uses
three slots to teach reuse; actual shared-memory stage count comes from the
selected source calculation.

Original implementation files were read and copied into the documentation's
offline viewer; they were not modified. Unrelated pending documentation edits
were preserved and excluded from this task's commit.

## Stage 02 RMSNorm rewrite

SOURCE revision: `c8490ef773c4306fe2a94f4e54eb44b40215520a`.
Model: `MiniMaxAI/MiniMax-M2.7`, pinned checkpoint above. Launch geometry
is derived for standalone BF16 RMSNorm on the B200 target. Verification
ran on the CPU host; no model execution, GPU launch or occupancy was measured.

```bash
minimax_docs=murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN
python3 "$minimax_docs/src/validate_deep_math.py"
TMPDIR=/local/mnt/workspace/minimax_expansion \
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules \
node /tmp/validate-minimax-stage02.cjs "$(realpath "$minimax_docs/link_htmls/minimax_m2_7/kernel_math_py_mojo.html")"
git diff --check
```

CPU-RUN: channel coverage, eight warp sums, the full row sum and the BF16
watch values matched the direct calculations. All 102 offline source hashes
matched. The temporary Chromium check passed for collapsed and nested cells,
offline source tabs, capture highlights, all seven animation frames and page
widths 1440/820/390. Only Stage 02 changed in the published math page.
