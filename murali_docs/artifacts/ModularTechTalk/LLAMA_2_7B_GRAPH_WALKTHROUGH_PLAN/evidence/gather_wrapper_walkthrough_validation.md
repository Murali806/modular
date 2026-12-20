# Gather coordinate-worker opening walkthrough

Date: 2026-12-20. Base revision: `9dd6ef4b29`.
Model context: Llama 2 7B embedding, `E[32000,4096]` and 512-token example.
Device: CPU host running headless Chromium; no model or GPU kernel executed.

## Change

One collapsed comment cell sits beside the declaration of
`gather_elementwise_fn_wrapper` in `gather_mojo_basics.html`. Its walkthrough
follows `coords=[1,2]` through `IDs[1]=0` to `E[0,2]=12` and `H[1,2]=12`,
then shows the corresponding Llama dimensions and an illustrative SIMD width.
Source-order steps cover the signature, rank assertions, ID coordinate,
ID load, input coordinate, bounds handling, optional prefetch and load/store.
Source links and pink/green emphasis are retained.

## Verification

- SOURCE: compared against `max/kernels/src/nn/gather_scatter.mojo`, including
  its caller and registered callbacks. Kernel source is unchanged.
- CPU-RUN: `python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py`
  and `verify.py` passed in the working tree: 324 complete sources, 866 files,
  8,812 local links. Updated local HTML: 101,381 bytes.
- CPU-RUN: offline Chromium checks exercised every comment control, repeated
  expand/collapse, keyboard activation, fragment links, no-JavaScript reading,
  dark/light/codex themes and widths 1440/768/390. No browser errors or page
  overflow. Collapsing restores the original height with no added blank space.
- CPU-RUN: source line numbers/text and all other comment cells/IDs and
  listings compare unchanged to the pre-edit snapshot. Local wrapper cells
  go from eight to one; total controls go from 57 to 50.
- CPU-RUN: the isolated commit excludes pre-existing pending documentation
  work. Re-rendering the original HEAD reader first reproduced its HTML
  exactly; applying only this change produces 102,365 bytes, below 100 KiB.
  The same browser checks passed on that snapshot: wrapper cells five to one,
  total controls 46 to 42, all other cells/source preserved.

Browser command: `NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-wrapper-walkthrough/check.cjs after`.
Temporary browser reports and screenshots remain outside Git under
`/tmp/gather-wrapper-walkthrough/`; no binary artifacts are committed.
