# Gather launch sizing and callable kernel walkthrough

Date: 2026-12-20. Base revision: `4aaffc4ac6`.
Model context: Llama 2 7B embedding; no model loaded. Device: CPU documentation
host. All GPU examples are SOURCE-derived calculations, not GPU measurements.

Expanded the existing combined caller comment with H100/B200 target fields,
block/grid formulas, BF16/FP16 prefill and decode examples, and the conditional
CLC route. Added a concrete `_GridStrideKernel` object sketch, closure captures,
launch-argument explanation, per-thread coordinate walkthrough, and capped-grid
example. Preserved every existing call-tree line and the entire folder section.

SOURCE:

- `max/mojo/max/algorithm/backend/gpu/elementwise.mojo`: target sizing,
  `_GridStrideKernel` fields/constructor/loop, launch helpers and CLC selection.
- `max/mojo/max/_plugin/cuda/targets.mojo`: H100/B200 and family records.
- `Mojo/stdlib/std/sys/info.mojo`: target SIMD width calculation.
- `max/mojo/max/gpu/host/_legacy/device_context.mojo`: default target metadata
  and callable-struct enqueue overload passing `host_args=(func,)`.
- `max/kernels/src/nn/gather_scatter.mojo`: closure capture list and gather math.
- `max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo`: tensor
  accessor closures for registered gather.

Example assumptions: ordinary dense GPU embedding, 16-bit E, int64 IDs,
axis=0, output `[512,4096]`, W=8, default launch defines and CLC disabled unless
explicitly enabled in the alternative example. Source object sketches describe
logical fields/captures; they are not measured binary layouts or executable code.

CPU-RUN commands:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
WALKTHROUGH_SAVE=/tmp/gather-launch-sizing NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-launch-sizing/check.cjs after
python3 /tmp/gather-launch-sizing/prepare_commit.py
```

Results: 324 complete sources, 866 generated files, 8,848 local links; largest
file 102,331 bytes, below the 102,400-byte limit. Main working reader remains
100,903 bytes. Caller HTML/JS are 33,540/33,576 bytes. CPU arithmetic verified
H100 grid/block=1024/256 and B200=2048/128, decode grids 2/4, caps 33,792/75,776,
CLC alternatives, `(block=10,thread=16)` mapping to `[5,128]`, and capped-batch
stride 8,650,752 mapping to `[16896,0]`. A Python traversal simulation checked
exactly-once group coverage for both prefill grids, a capped grid and partial work.

Offline Chromium checks passed at 1440/768/390 widths in dark/light/codex themes,
including keyboard, anchors, repeated collapse and no-JavaScript fallback.
All 49 controls, other comment cells and source listings are preserved. No
browser errors or page overflow. Visually inspected the kernel-object section.

HEAD rendering was reproduced before preparing the isolated four-file content
patch. Main HTML is unchanged by this task; updated explanations load through
the existing caller assets. The isolated staged reader also passed offline
load, content, single-cell and collapse/reopen checks. Unrelated pending work
is excluded. Temporary browser reports and arithmetic results are under
`/tmp/gather-launch-sizing/`. No Mojo code was changed or GPU kernel executed.
