# MiniMax embedding gather: Q&A review and GPU walkthrough

- Date: 1 January 2027.
- Inspected checkout: `c93b1bf29a639c06a9e547dd6fe41c22575b29a2`.
- Model context: MiniMax M2.7 guide; no model was loaded.
- SOURCE example: eight B200 targets, 512 total prefill tokens, BF16 embedding
  values, 3,072 channels, standard elementwise GPU backend, default launch
  defines and `USE_CLC_WORK_STEALING=False`.
- GPU-LAB: actual launch, generated GPU instructions, fusion and occupancy were
  not measured.

## Reviewed answers

- The eight vocabulary intervals cover IDs 0–200,063 exactly once. The last
  exclusive endpoint is 200,064. Code ranks are 0–7; display GPU numbers are 1–8.
- Each GPU gathers all 512 token rows. Allreduce precedes the DP split into
  the example's eight 64-row local batches.
- `_gather_impl` is host orchestration in this path. The enqueue at GPU
  `elementwise.mojo:561` submits `k`, a `_GridStrideKernel` instance. Its
  `__call__` invokes the gather callback inside each GPU thread.
- Corrected the adapter anchor from the ambiguous `struct Gather` substring
  to `struct Gather:`, line 2039. The former resolved to `GatherND` at line 1999.
- Replaced channels 100–107 with the aligned group 96–103 for block 15,
  thread 12. The source row is 3 for token ID 25,011 on rank 1.

## CPU-RUN checks

Commands ran from the repository root. Python validation was supplied to
`python3 -` and browser validation to
`TMPDIR=/local/mnt/workspace/minimax_expansion NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node`.

- Python AST parsing passed for the two changed renderer modules.
- Source-derived arithmetic gives SIMD width 8, block `(128,1,1)` and grid
  `(1536,1,1)`. The source grid cap is 75,776 blocks and does not limit this case.
- Enumerated all 196,608 callback groups: 1,572,864 output values covered;
  every group lies inside one row. Verified the three-blocks-per-row mapping,
  the watched thread's `(5,96)` coordinates and its unrolled loop bounds.
- Verified all 45 source links in section 01 against the source manifest.
- Playwright/Chromium: 23 main sections remain collapsed by default; six new
  topic cells render; all eight watch frames, Previous/Next and Play/Pause work.
- At 1440×1000 and 390×844, document scroll width equals viewport width.
  Diagrams scroll inside their own containers. No JavaScript page errors.
- Opened offline source tabs at `Gather:2039`, GPU enqueue line 561,
  `B200:596` and `simd_width_of:1727`; each selected the intended source line.
- `git diff --check` passed.
- `git diff --name-only -- max Mojo GraphCompiler` returned no paths.

## Preservation

Only section 01 of `kernel_math_py_mojo.html` was regenerated. The content
before and after it retained these SHA-256 hashes:

```text
prefix 91053661f25fe1f437a59edfc5c1f8219e78d8e0a2e3fbda57346a824fd7a671
suffix d400a8d780d696c9add42c6e7977a8a0fbbdc4927bf6d64a516f8f048bb28d78
```

Existing offline source snapshots were checked against the original files and
left unchanged. Four additional source snapshots and their manifest/link
entries make the new explanations available in the offline source explorer.
Unrelated architecture and Llama changes were excluded from this update.

## Follow-up: functions for section 01.1

SOURCE · checkout `e81c42994d`. Added a function map for model/embedding
construction, ID broadcast, per-rank range/mask/gather, allreduce and the
subsequent DP split. The existing section content was preserved byte for byte
after removing the newly inserted map. Added offline snapshots for the Python
broadcast, gather and Allreduce helpers; existing snapshots were unchanged.

CPU-RUN · the same Playwright/Chromium command above opened all nine function
links and verified that each target selects a function definition. An actual
click opened the source viewer in a new tab. All 23 main cells remain collapsed
by default; 1440- and 390-pixel viewports have no page overflow or JavaScript
errors. This validates the reader and its links, without running the model.
