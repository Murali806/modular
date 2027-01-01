# Stage 03 FP8 rewrite · 1 January 2027

SOURCE revision inspected: `f307894a6012bfb17a781b7a13390cf70ee75260`.
Model: the pinned MiniMax M2.7 configuration already stored in this lesson's
`evidence/minimax_m2_7_config.json`. Worked deployment: eight configured B200
GPUs, DP attention and EP MoE, eight requests of 64 tokens each. The main path
quantizes the local pre-attention RMSNorm output `[64,3072]` to E4M3FN values
and FP32 activation scales, with group size 128.

Checkpoint: local tag `minimax-stage03-before-rewrite`, pointing to the revision
above. The task modifies Stage 03 and its renderer, watch, source inventory and
validation artifacts. The unrelated architecture/Llama edits remain untouched.

## Questions gathered from Stages 01 and 02

The supplied conversation has no timestamps for individual questions. This
inventory uses that conversation without assigning questions to guessed dates.

| Earlier question / requirement | Stage 03 answer |
|---|---|
| Why eight GPUs; which dimensions come from the model and deployment? | 03.1 |
| Local row versus packed row; which GPU owns this data? | 03.1 / watch context |
| Which `self` owns the weights, scales and kernel state? | 03.1.1 / 03.3.1 |
| Follow values from Python to the actual enqueue | 03.3 lifecycle tree |
| Explain `{var input}` and how the callback reads an unpassed variable | 03.3.1 |
| Explain `_lambda_load`, generated fused readers and view copies | 03.3.1 |
| Where are gather's indices/output callbacks in this stage? | 03.0 / 03.3.1: absent here; coordinates and direct stores |
| Who creates the output argument when Python only returns a tensor? | 03.3.2: two result types → two destinations |
| Is `output_param_decls` the allocator? | 03.3.2: this helper uses `ops.custom` result types |
| Distinguish device backing buffers, views, private state and shared memory | 03.3.2 / 03.7 |
| Exact enqueued callable and GPU entry, with source links | 03.3 / 03.5.2 |
| Derive grid/block/warp/thread/SIMD sizes from source | 03.4 / 03.5.1 |
| Grid cap, tuning constants, NUM_WAVES and the source rationale | 03.4.1–03.4.2 |
| What does each thread load, reduce, convert and store? | 03.5 + 14-step watch |
| Where do private values combine; do outputs get added together? | 03.6: subgroup max; disjoint output stores |
| Which threads wait; shared memory/barriers versus shuffles/PDL | 03.6–03.7 |
| Two arrays, scale coordinates, padding and dtype conventions | 03.1–03.3.2 |
| Checkable full-sized example and the final scaled dot product | 03.2.1 / 03.8 |
| Zero, tiny values, rounding and saturation | 03.2.2 / watch variants |
| Compiler fusion and the specific conditions for this example | 03.9 |
| Compact diagrams, default-collapsed cells, highlighted operands | Throughout Stage 03 |
| Preserve other stages and keep a reversible checkpoint | Targeted renderer + independent Git comparison |

## Implementation details that required explicit verification

- The main activation-scale layout is `[24,64]`, addressed as `[group,row]`.
  FP32 scale rows are padded to multiples of four for the 16-byte alignment
  requirement; padding entries are not additional valid tokens.
- The default groupwise path selects SIMD16, eight lanes per group, four groups
  per warp and four warps per block. Hence the main grid is `(4,24,1)`, block is
  `(128,1,1)`, with 96 blocks and 12,288 logical threads.
- Several identical helper strings also occur in the per-tensor quantizer.
  The launch excerpts/links are anchored specifically at lines 443, 494 and 528
  of `fp8_quantization.mojo`, so the reader sees the correct groupwise branch.
- Only the eight-lane subgroup leader writes its scale. Every participating
  thread writes sixteen values. XOR offsets 4, 2 and 1 keep each row's reduction
  inside its own eight-lane subgroup.
- This branch uses register shuffles without a block shared scratch allocation
  or an explicit block barrier. The wider-group `block.max` path is separate.
- The row-bounded expert path uses a different optional cap, with a software
  target of 12 blocks per SM for this branch. It is not gather's NUM_WAVES=32
  and not measured resident occupancy.
- The RMSNorm/FP8 compiler pattern shown in `Fusion.cpp` requires tokenwise
  scaling and `multiply_before_cast=True`. It does not match the main 128-wide
  group example. The explicit groupwise fused API is described separately.

## Verification

Run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/render_quant_section.py
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_quant_math.py
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_deep_math.py
TMPDIR=/local/mnt/workspace/minimax_expansion NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_quant_walkthrough.cjs
node --check murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/quant_watch.js
git diff --check
```

- SOURCE: all 112 source references generated for this section/watch resolve to
  the exact offline snapshots. All 106 source snapshot hashes in the reader
  still match the source checkout.
- CPU-RUN: launch address coverage is unique and complete for row counts
  1, 3, 16, 17, 61, 64 and 65. Every valid row/group gets exactly one scale store;
  padding rows receive none.
- CPU-RUN: an independent analytic E4M3 reference checks nearest-even ties,
  zeros, reciprocal overflow for tiny groups and scale-cap saturation.
- CPU-RUN: the 3,072-term teaching dot product gives original `−1339.625` and
  reconstructed-FP8 `−1340.5`; applying one group's scale globally fails, as
  expected. This checks that scales remain inside the group sum.
- CPU-RUN: row-bounded grid-stride coverage is correct for live counts
  0, 37, 2369 and 4096 in the illustrative expert capacity example.
- CPU-RUN (Chromium): all 128 selected-block threads display the expected
  coordinates, values, scales, stores and three shuffle rounds. Tests also
  cover zero/tiny/clipped values, partial rows and scale padding.
- CPU-RUN (Chromium): 14 steps, collapsed defaults, unique IDs, operand
  highlights, source tabs, playback/pause/restart and no page errors pass.
  Changing a numeric control updates the watch immediately; a duplicate blur
  event does not replace a source link while it is being clicked.
- CPU-RUN (Chromium): no horizontal document overflow at widths 1440, 820 and
  390. The compact two-column watch was inspected visually. Screenshots are
  temporary artifacts and are not committed.
- CPU-RUN: independent comparison against the checkpoint proves all Markdown
  and HTML outside Stage 03 remain byte-for-byte identical. The renderer also
  asserts preservation on every invocation.
- GPU-LAB: no model compilation, GPU kernel execution or occupancy measurement
  was performed. The launch is source-derived for the stated ordinary defaults.
