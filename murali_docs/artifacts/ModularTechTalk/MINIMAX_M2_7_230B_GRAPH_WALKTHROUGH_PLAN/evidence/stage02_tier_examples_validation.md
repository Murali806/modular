# Stage 02.3 rowwise tier descriptions and nested examples

Date: 2027-01-02.
Source revision: `665f4e7dd7fd4f0541fc43cb197e98a950c0bfa5`.
Model context: MiniMax M2.7; the main standalone BF16 RMSNorm example remains
`[64,3072]` on the checked-in B200 target record (148 SMs).
Execution: CPU arithmetic and headless Chromium; no model or GPU execution.

## Changes

- Added the requested highlighted descriptions beside the pointwise split-K,
  warp and block tier checks in SOURCE C.
- Highlighted the two failing pointwise conditions, its skip decision, and
  the warp skip decision in red. The style is scoped to `norm-call-path`.
- Inserted three default-collapsed nested comments at those exact locations,
  each containing a code cell with source links, launch geometry, thread
  ownership, reduction steps, numerical watches and final stores.
- Pointwise example `[1,131072]`: two launches, each with 128 blocks of 128
  threads. Partial sums cross the launch boundary through device scratch;
  every block combines them in the second launch.
- Warp example `[64,1024]`: one launch of 16 blocks, 128 threads/block, four
  separate rows per block. Block example `[64,3072]`: one launch of 64 blocks,
  256 threads/block, eight warps cooperating on each row.
- Added the offline `rowwise_types.mojo` snapshot for the scratch slot size
  and addressing links.

## Commands and results

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/render_norm_section.py
TMPDIR=/local/mnt/workspace/minimax_expansion NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_norm_walkthrough.cjs
git diff --check
```

SOURCE: The renderer checked 215 references and their offline snapshots.
Stylesheet source and published copy match. Stages 00, 01 and 03–22 retain
their previous bytes. Existing reuse/capture/destination cells and the two
previously highlighted phase sentences are preserved.

CPU-RUN: The existing Stage 02 browser validator passed all checks, including
12 watch steps, all 256 illustrated threads / 3,072 channels, synchronization,
site switches, playback, source tabs and responsive layout.

CPU-RUN: Focused Chromium inspection checked inline cell placement, default
collapsed state, embedded code, four red failure marks, source popups,
dark/light/codex theme contrast and viewport widths 1,440 / 820 / 390 pixels.
It reported no browser errors or document overflow. Gate and example
screenshots were inspected visually.

CPU-RUN: Independent enumeration verified complete, unique channel coverage
for all three examples. Pointwise partials are 64 values of 1,024 and 64 of
4,096, totalling 327,680; BF16 outputs are 0.6328125 and 1.265625. The warp
example obtains 2,560 per teaching row. The block example's eight warp sums
total 46,592. These are calculated teaching values, not accelerator results.
