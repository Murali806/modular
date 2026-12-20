# Annotated gather GPU walkthrough replacement

- Date: 2026-12-20.
- Starting documentation revision: `8e86a7bcb2`.
- Source-catalog baseline: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`;
  the builder resolves the local repository sources and verifies literal anchors.
- Model context: Llama 2 7B embedding; E `[32000,4096]`, IDs `[512]`,
  H `[512,4096]`, BF16/FP16, H100 example B=256, G=1024, W=8.
- Device execution: none. These are source-derived diagrams and CPU arithmetic,
  not a GPU benchmark, occupancy result or PDL timing measurement.

## Replacement

Replaced the old nine-section replay with three static blocks: the conversation's
complete annotated `_GridStrideKernel.__call__`, why the NVIDIA default unroll
factor is four, and PDL dependency ordering, configuration, signaling and waits.
The builder checks that the annotated method's executable tokens match the
repository method. Inline comments, whitespace and diagrams survive highlighting.
Updated the three incoming links in the standalone and inline call tree; moved
the PDL link beside the discussion of dependencies. Other call-tree text remains.

PDL claims were checked against `grid_controls.mojo`, the launch attributes and
context enqueue code, plus these primary documents:

- https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
- https://max.modular.com/api/mojo/max/gpu/primitives/grid_controls/PDL/
- https://docs.nvidia.com/cutlass/latest/media/docs/cpp/dependent_kernel_launch.html

The gather-to-RMSNorm illustration is explicitly an unfused producer/consumer
example, not a captured Llama launch trace. Early scheduling and completed,
visible writes are distinguished; the scalar tail after the signal is covered.

## Checks

Run from the repository root, with `BASE` denoting
`murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN`:

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, 'murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b')
from catalog import load_sources, OUT
from gather_gpu_walkthrough import build_page
build_page(load_sources(), OUT)
PY
python3 "$BASE/src/llama_2_7b/verify.py"
node --check "$BASE/src/llama_2_7b/gather_gpu_walkthrough.js"
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules \
  node /tmp/gather-inline-replacement/check.cjs
git diff --check
```

- **SOURCE:** exact executable-token match for the entire annotated method;
  resolved source links and exact snippets for the unroll policy, enqueue and PDL.
- **CPU-RUN:** U=1/4/8 cover the same 40 groups once; the selected thread visits
  `[1,9,17,25,33]`. H100 thread 2576 executes one valid group at `[5,128]`.
  Shape `[2,9]` exercises the illustrated row crossing and two scalar tails.
- **CPU-RUN:** supplement verifier passed: 324 complete sources, 870 files,
  8,890 local links, 33 optional reading links. New external links are explicitly
  allowlisted navigation; styles, scripts and source-reader resources stay local.
- **CPU-RUN:** offline Chromium passed dark/light/terminal themes at
  1440/768/390/320 px, without page overflow or JavaScript errors. All three
  incoming links work; no-JavaScript rendering preserves the full explanation.
  Displayed annotated code matches its authoring text exactly. Screenshots of
  all three blocks were inspected; temporary evidence is under
  `/tmp/gather-inline-replacement/`.
- Generated HTML: 40,178 bytes; CSS: 3,758 bytes; JS: 478 bytes.
  Each remains below 102,400 bytes, with no embedded image or new dependency.

Pre-existing unrelated modifications were retained. Only this replacement,
its source/builder/assets, the incoming-link edits and the validator's narrow
external-reference allowance belong to this change.
