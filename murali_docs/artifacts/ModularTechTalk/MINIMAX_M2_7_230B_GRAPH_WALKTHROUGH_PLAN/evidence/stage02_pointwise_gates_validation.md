# Stage 02.3 pointwise split-K gates, block budgets and launch diagrams

Date: 2027-01-02.
Source revision: `91dbcd0dee6f987077b6253af9e702b9589f47b6`.
Model context: MiniMax M2.7. The dispatcher example uses BF16 `[1,131072]`
and the checked-in B200 record with 148 SMs; the main `[64,3072]` example
is unchanged. These are source-derived examples, not measured GPU launches.

## Changes

- Added three default-collapsed code/comment cells inside `norm-tier-pointwise`,
  directly beside the gate checks, split-count formula and launch explanation.
- Explained the phase/dtype opt-in, the two row-count gates, the per-row byte
  threshold, the one-partial-per-thread limit and the two total-block budgets.
- Attributed the 16-row, 224 KiB and 1024-block choices to source tuning comments,
  including their B200 softmax context. Distinguished `_SM_OVERPROVISION=32`
  from physical occupancy and stated that its value is not derived by the formula.
- Added diagrams for splitting one row, gathering partial sums and the one-grid
  versus two-grid execution. Explained the one extra RMSNorm kernel launch,
  shared-stream ordering and scratch-memory handoff.

## Commands and results

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/render_norm_section.py
TMPDIR=/local/mnt/workspace/minimax_expansion NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_norm_walkthrough.cjs
git diff --check
```

SOURCE: Renderer verified 235 source references and retained stages 00, 01
and 03–22 byte-for-byte. New references open the local source snapshots.

CPU-RUN: Existing Stage 02 browser validator passed, including all 12 watch
steps, 256 illustrated threads / 3072 channels, synchronization, source tabs,
playback and responsive layout.

CPU-RUN: Focused Chromium inspection passed for all three new cells: nested
placement, collapsed defaults, highlighted code, working source tabs and no
document overflow at 1440, 820 or 390 pixels. No browser errors. Screenshots
of each cell were visually inspected; a final one-space box adjustment was
published with the Stage 02 renderer.

CPU-RUN: Arithmetic checked against the source constants. For 1 / 8 / 16 rows,
the formula selects 128 / 128 / 64 splits and 128 / 1024 / 1024 total blocks.
The 256 KiB row passes the 224 KiB gate. The 32-row comparison passes the SM
count check and fails the additional 16-row gate. No accelerator execution.
