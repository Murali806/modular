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

## Compact shared tiles and per-thread loop · 2026-12-26

Baseline: `e187bf3269`. The shared A/B tiles and private-sum matrix are now
compact. Nine selectable thread boxes show each thread's fixed row/column,
shared-memory operand addresses, numeric pair and private running sum. The
selected-thread panel shows its full A row, B column, three k iterations and
the tile's complete dot-product formula. A future tile result is explicitly
labelled "will add"; the running accumulator changes only on ADD frames.

SOURCE · row and column are fixed per thread; only k advances through each
shared-tile pair. The current formula uses the same pinned upstream source.
The original Mojo source snapshot and numerical teaching model are unchanged.

CPU-RUN · exact commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_manual_tiling.py
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_manual_tiling.js
TMPDIR=/local/mnt/workspace/.codex-tmp-puzzle16 PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright PUZZLE16_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-puzzle16/screenshots node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/validate_puzzle_16_manual_tiling.cjs
```

Result: PASS. Generated HTML: 75,509 bytes. Chromium 156.0.8078.4.

- For both the first and last output blocks, all nine displayed operand pairs
  and accumulator values match independent arithmetic at every READ,
  MULTIPLY and ADD position across all three input tiles.
- Thread `(1,1)` in the first block uses `9×2 + 10×20 + 11×38 = 636`.
  Its partial sums are 18, 218 and 636. The next input tile starts with the
  carried sum 636 and reads the pair `12×56`.
- Selecting a thread updates the global output selection, shared row/column
  highlights, vectors, three-step table and full tile formula. Arrow-key
  navigation preserves the animation position. Step-12 and k-jump buttons
  select the intended READ frame.
- All 630 numerical states, all 81 answers, complete browser playback,
  pause/seek controls, three themes, 320/390-pixel layouts, reduced motion,
  no-JavaScript content, source equality and local links still pass.
- Desktop theme and mobile screenshots were reviewed. No page overflow or
  browser errors were reported. No GPU execution was performed.

## Partial sum versus tile contribution and stored C · 2026-12-26

Baseline: `446bffe159`. The reported 18-versus-90 discrepancy was reproduced
for thread `(0,0)` in the first output block. Independent arithmetic from the
supplied inputs confirms that the numbers are correct:

```text
k=0: 0×0 = 0   -> acc = 0
k=1: 1×18 = 18 -> acc = 18
k=2: 2×36 = 72 -> acc = 90

Complete input-tile contributions: 90, 900, 2682
Full C[0,0]: 90 + 900 + 2682 = 3672
```

The presentation now identifies the selected panel as a private running sum,
labels the current product and accumulator explicitly, shows pending/stored
status for C, and labels a complete tile contribution as a preview until its
three terms have been added. The full three-tile reference is shown separately.
During the store sequence, selecting a thread that has not stored its value
yet shows a ready accumulator rather than an apparent assignment to C.

CPU-RUN · displayed steps 17–19 have acc=18 and C unwritten; step 20 has acc=90
and C unwritten; step 62 stores C[0,0]=3672. Screenshots of these states were
reviewed. Model arithmetic and the pinned source snapshot are unchanged.

Commands, run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_manual_tiling.py
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/puzzle_16_manual_tiling.js
TMPDIR=/local/mnt/workspace/.codex-tmp-puzzle16 PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright PUZZLE16_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-puzzle16/screenshots node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/driver_hardware/nvidia/validate_puzzle_16_manual_tiling.cjs
```

Result: PASS. Generated HTML: 75,818 bytes. Chromium 156.0.8078.4. Regression
checks cover partial 18, tile contribution 90, the final 3672 reference and
per-thread pending/stored transitions. All 630 numerical states, 81 answers,
complete browser playback, existing controls, all three themes, mobile
layouts, source equality, no-JavaScript content and links still pass.
No browser errors or page overflow. `git diff --check` passed for task files.
No GPU execution was performed.
