# Puzzle 16 manual-tiling animation validation

Date: 2026-12-26. Repository baseline: `e52ba33150d4d2863d9d8d2707f7899ae77ef033`.

Artifact: `link_htmls/driver_hardware/nvidia/puzzle_16_manual_tiling.html`.
Linked from the QKV math overview and the A100 configuration-selection guide.
Only documentation files are included in this change.

## SOURCE

- Upstream: `modular/mojo-gpu-puzzles`, `stable` revision
  `fe0d6ab9055eed734644792794418f6b2fb0a9a9`.
- File: `solutions/p16/p16.mojo`; `matmul_tiled` is lines 108–161.
- SHA-256:
  `8878b247da9b5d07325c4148cc7ee07551d90b4f9c5b4633ad53072b64d2e9d2`.
- The full source and its Apache-2.0 WITH LLVM-exception license are saved
  unchanged in both authoring and generated `puzzle_16_sources/` directories.
- Inputs: `A[r,c] = 9*r+c`, `B[r,c] = 2*A[r,c]`, with both matrices 9×9.
  These match the user's supplied matrices and the upstream tiled example.
- Source configuration: FP32, `TPB=3`, grid `(3,3,1)`, block `(3,3,1)`.

## CPU-RUN

Environment: Linux x86_64, Python 3.10.12, Node v22.11.0,
headless Chromium 156.0.8078.4. No model weights or GPU execution are involved.

Commands below run from the repository root. The Playwright module and
screenshots use an existing temporary environment outside the repository.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py

TMPDIR=/local/mnt/workspace/.codex-tmp-puzzle16 \
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright \
PUZZLE16_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-puzzle16/screenshots \
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/validate_puzzle_16_manual_tiling.cjs
```

Result: PASS. The builder produced the 69,510-byte HTML page and its assets.

- All 630 teaching states and 81 output values were checked. The independent
  oracle uses the closed form of
  `sum((9*r+k)*(18*k+2*c), k=0..n-1)` for every partial sum.
- `C[0,0] = 90 + 900 + 2682 = 3672`; `C[8,8] = 61272`.
- Accumulators change only on addition steps and survive tile changes.
  Shared slots retain their old values until overwritten. Output cells remain
  unwritten until their store step. Three contribution boards sum to the
  current accumulator values.
- Algorithmic read/store counts match: 486 global scalar input reads and
  81 output stores across nine blocks. The direct per-output comparison has
  1,458 global scalar reads; both calculations have 729 multiply-adds.
- Browser playback completed one block and then all nine blocks through
  step 630. Previous/Next, pause, restart, seek, selected output cells,
  complete-result display, keyboard navigation and floating controls passed.
- All three themes passed at 1440-, 390- and 320-pixel widths without page
  overflow. Dark/light/Codex and mobile screenshots were visually reviewed.
- Reduced-motion defaults, offscreen playback pause, no-JavaScript content,
  direct source-section links, unique IDs and local asset/fragment links passed.
- Rendered manual-solution text exactly matches the pinned source lines.
  No browser errors were reported. Generated CSS/JS/source snapshots match
  their authoring copies byte for byte; the source hash matches provenance.
- `git diff --check` passed for task files. All pending paths at review time
  were under `murali_docs/`; original MAX/Mojo implementations were untouched.

For numerical checks without a browser installation:

```bash
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/validate_puzzle_16_manual_tiling.cjs --math-only
```

## Interpretation limits

The animation order, separated read/multiply/add steps and playback durations
are teaching choices. They do not specify GPU scheduling, instruction
selection or timings. Shared-memory figures describe scalar payloads; actual
allocation also follows alignment rules. Register payload is not measured
register allocation. No Mojo compilation, GPU run or performance measurement
was performed for this documentation change.

## Step 12 banner clarification · 2026-12-26

Baseline: `03772f0cd2`. SOURCE · the READ banner now displays the exact
accumulation expression from upstream line 155 and explains that each of the
block's nine threads runs it with its own coordinates and private accumulator.
The text distinguishes the current operand-read step from the following
multiply and add steps. The same explanation follows subsequent READ steps.

CPU-RUN · build and JavaScript syntax checks passed:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_manual_tiling.py
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_manual_tiling.js
```

An inline Playwright check ran with `TMPDIR=/local/mnt/workspace/.codex-tmp-puzzle16 node`
and the same Playwright module recorded above (Chromium 156.0.8078.4).
It verified displayed step `12 / 70` is READ, the formula and per-thread
explanation are visible, selected-thread coordinates update, and Next/Previous
remove and restore exactly one formula. All three themes passed at 1440, 390
and 320 pixels with no page overflow or browser errors. The mobile banner
screenshot was visually reviewed. `git diff --check` passed for the task files.
