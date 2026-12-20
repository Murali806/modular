# Gather GPU visual companion

Date: 2026-12-20. Base revision: `e055efb00b`.
Reader source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model context: ordinary dense Llama 2 7B embedding, BF16/FP16 values, int64 IDs,
axis=0. Device: CPU documentation host. No model loaded or GPU kernel executed.

Added `kernels/gather_gpu_walkthrough.html` with nine sections, ten figure
containers, additional buffer/object/text diagrams and a seven-event replay.
The replay supports H100/B200 and prefill, decode or a capped packed batch.
Source links explain launch sizing, k's fields, captured accessors, enqueue,
thread coordinates, grid strides, tails, CLC alternatives and dispatch failure.
Three links were added to the existing combined call tree; every original line
and all other existing cells/listings remain intact.

SOURCE: launch/traversal code in
`max/mojo/max/algorithm/backend/gpu/elementwise.mojo`, dispatch in
`max/mojo/max/algorithm/functional.mojo`, callable enqueue in
`max/mojo/max/gpu/host/_legacy/device_context.mojo`, gather callbacks in
`max/kernels/src/nn/gather_scatter.mojo` and registered accessors in
`max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo`.
Target records and SIMD/error helpers link to the repository's CUDA target
file and `Mojo/stdlib/std/sys/info.mojo`.

The animation uses a pure arithmetic/state module and a separate browser
controller, following the existing reader's step/back/reset/play controls,
offscreen/visibility pause, offline assets and reduced-motion behavior.
It visualizes logical state, not a GPU timing trace or physical object layout.
e0 through e7 label the same eight unknown trained values through load/store.

CPU-RUN commands:

```bash
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/gather_gpu_model_test.cjs
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-gpu-visual/check.cjs
python3 /tmp/gather-gpu-visual/prepare_commit.py
```

Results: arithmetic tests passed for default/capped grids, CLC alternatives,
empty output, tails, shape index widths, exact callback coordinates and reset
state. Independent coverage checks found each group exactly once, including
multiple outer loop iterations. A small CPU gather comparison matched direct
row selection. No performance numbers were measured.

Browser checks passed offline in Chromium: six scenarios × seven events,
three themes, widths 1440/1024/768/390/320, keyboard, seek, play/pause, offscreen
pause, reduced motion, no-JavaScript transcript and source highlighting.
No page overflow, browser errors or remote resource requests. All 49 existing
reader controls and all original content survived; all three new links resolve.
Visually inspected overview, replay, object diagram and mobile screenshots.

Verifier passed: 324 complete sources, 870 generated files, 8,901 local links;
every file is below 102,400 bytes. New HTML is 40,997 bytes; its CSS and two JS
assets total 21,037 bytes. Main existing reader HTML is unchanged by this task.
HEAD rendering helpers reproduce the new artifacts. An isolated staged-reader
check followed the new link and verified B200's capped output slice.
Unrelated pending work is excluded from this commit. Temporary browser
snapshots/reports and the isolated patch are in `/tmp/gather-gpu-visual/`.
