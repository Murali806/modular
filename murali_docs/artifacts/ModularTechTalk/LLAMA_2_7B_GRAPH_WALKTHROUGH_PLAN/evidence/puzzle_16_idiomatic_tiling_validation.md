# Puzzle 16 idiomatic tile loading · 2026-12-27

Baseline repository revision: `2f48f32a3738ecaa4968b46eb44814141788fe1b`.

New page: `link_htmls/driver_hardware/nvidia/puzzle_16_idiomatic_tiling.html`.
The existing manual animation links to it as **idiomatic loading**; the new
page links back. Authoring files live in `src/driver_hardware/nvidia/`.

## Source and scope

SOURCE · Puzzle code comes from `modular/mojo-gpu-puzzles`, revision
`fe0d6ab9055eed734644792794418f6b2fb0a9a9`, `solutions/p16/p16.mojo`.
The displayed lines 202–236 match the existing offline snapshot exactly.
Snapshot SHA256:
`8878b247da9b5d07325c4148cc7ee07551d90b4f9c5b4633ad53072b64d2e9d2`.

SOURCE · Copy ownership follows this checkout's
`max/kernels/src/layout/tile_io.mojo` (flat block worker index and
`worker_idx >= thread_layout.size()` guard) and
`max/kernels/src/layout/tile_tensor.mojo` (distribution coordinates and strides).
The relevant snippets are generated into
`link_htmls/driver_hardware/nvidia/puzzle_16_sources/idiomatic_copy_helper.txt`.

For `thread_layout=(1,3)` and `num_threads=9`, T0–T2 each copy one column
across three rows. T3–T8 skip the copying helper. All nine threads calculate
one output cell each. Both matrices preserve their row/column orientation.

CPU-RUN · This is a browser teaching model with float32 source inputs
`A[r,c]=9*r+c`, `B[r,c]=2*A[r,c]`, and 9×9 output. No LLM model or GPU
execution was used. Copy rows are shown in an illustrative issue sequence;
the animation does not measure completion order, timing or transactions.
Dashed shared cells represent issued copies, followed by per-thread waits
and the block barrier. Existing shared values are labelled old while slots
are reused. The original Mojo solution and library sources are unchanged.

The page includes full A/B/C matrices, shared buffers, separate private
accumulators, adjacent byte offsets, loader roles, selected-thread watches,
moving source comments, all three tile pairs, and final-store animations.
Block/thread selection, individual stepping, all-block playback, themes,
reduced motion and keyboard controls work offline with the local assets.

## Validation

CPU-RUN · PASS, Node v22.11.0, Chromium 156.0.8078.4:

- All 342 block/state combinations match independent closed-form arithmetic.
  All 81 final answers are correct. Thread 0 of block 0 retains
  `90 → 990 → 3672`; block 8/thread 8 finishes with `61272`.
- All 3,078 block/state/selected-thread combinations agree on watches,
  loader versus computing roles, selected operands, copy coordinates and
  carried sums. Comments name the loader that supplied each math operand.
- All 486 animated copy paths have the correct source, destination, loader,
  value and adjacent 4-byte offsets. Only three loader cards are active.
- Actual browser animations move comments and copy/store values. Stores
  complete via animation-finished callbacks. Replay, interrupted stores
  and motion cancellation leave no stale flights or pending output cells.
- All-block playback fills all 81 C cells and stops. Output remains
  unwritten until each block's store stage.
- All three themes fit at 1440×900, 1366×768 and 1280×720 through every
  phase of blocks 0 and 8. No cell/card overflow. Widths 1101, 768, 390
  and 320 pass responsive checks. Mobile controls remain sticky.
- Dark/light desktop and mobile screenshots were reviewed. A separate
  mobile viewport check confirms that the source and moving comment remain
  visible when the code panel is scrolled into view.
- Keyboard selection, reduced motion, theme persistence, no-JavaScript
  content, unique IDs, local links and exact source equality pass. No
  browser errors. The manual page's new link preserves its compact layout.
- The existing manual numerical model still passes all 630 states.
- `git diff --check` passes; original MAX/Mojo sources have no changes.

Commands run from the repository root:

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_idiomatic_tiling.py
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_manual_tiling.py
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_idiomatic_tiling.js
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_idiomatic_tiling_model.js
TMPDIR=/local/mnt/workspace/.codex-tmp-puzzle16 PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright PUZZLE16_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-puzzle16/idiomatic-screenshots node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/validate_puzzle_16_idiomatic_tiling.cjs
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/validate_puzzle_16_manual_tiling.cjs --math-only
git diff --check
git status --short -- max Mojo KGEN
```

Generated HTML: 37,437 bytes. The missing animation `SKILL.md` referenced
by `murali_docs/AGENTS.md` was searched for; the implementation follows
the existing page's model/controller, theme palette and diagram catalog.
Unrelated pending architecture/heads/RoPE documentation changes are preserved.
