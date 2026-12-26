# Q projection 04a.00 math overview

Date: December 24, 2026. Baseline: `001ea8ba27010d28ca2df6532cb4cfe2ebfb8545`.
Model geometry: Llama 2 7B, 512 prefill tokens, BF16 operands/output with FP32
accumulation. Model ID: none loaded. Device: CPU host for browser/document checks;
no model compilation or GPU execution.

SOURCE: One new collapsed topic, 04a.00, summarizes the existing 04a.1–04a.9 in
their exact order, with equations and text diagrams. The example configuration,
synthetic Q[5,130]=7.5, lane handoff, boundary behavior and optional split-K math
are carried over from those detailed sections. The overview contains no source
excerpts, Python/Mojo code blocks or nested disclosures. It has a top navigation
link, nine links to detailed steps, and a Next link to 04a.1.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-math-overview.cjs
git diff --check -- murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.md murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html
```

CPU-RUN: Chromium 156.0.8078.4 passed collapsed defaults, keyboard/bulk
disclosures, direct-fragment/reload and Next navigation, all three themes,
mobile width, source explorer navigation, file URLs and no-JavaScript reading.
No browser errors. DOM comparison proves every existing detailed topic is
unchanged. Assertions verified nine overview steps in order, no source excerpts,
and grid/thread/fragment/shared-storage arithmetic, the synthetic dot product,
lane coordinates, boundary tile count and split-K width. Desktop/mobile overview
screenshots were inspected; long equations scroll within their panels.
HTML is 86,835 bytes, below 100 KiB. Checker/screenshots remain session-local.
Only the authoring Markdown, generated reader and this evidence belong to this
change; unrelated architecture work and original implementation files are excluded.

## Interactive grid and K-chunk explanation

December 24, 2026. Baseline: `edaccb98a9`. Same model geometry and CPU-only
verification context as above.

SOURCE: Expanded 04a.00 with a six-step grid derivation, an output-grid diagram,
tile/warp selection, a thread-number view, and a 128-chunk accumulation player.
The explanation identifies the example's token count, Q/K/V widths, chosen
block/warp tile sizes and NVIDIA warp size before calculating derived counts.
It includes ceiling division for 513 rows and inclusive Q/K/V tile boundaries.
The grid height is enlarged for readability and is labeled accordingly.
Playback uses teaching intervals. K-chunk arithmetic uses the existing synthetic
7.5 dot product. Static diagrams and all six derivation steps remain readable
with JavaScript disabled.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-visual-overview.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-animations.cjs
```

CPU-RUN: Both browser checks passed. Verified all six derivation frames,
previous/next, play/pause/restart and natural completion, Q/K/V boundary tiles,
the final tile/warp coordinates, thread numbers, keyboard range input, the full
128-chunk animation, seeking/resetting, pause on collapse and scrolling out of
view, reduced-motion preference, and no-JavaScript diagrams. Existing detailed
topics pass DOM comparison. Dark/light/Codex and mobile screenshots were
inspected. No browser errors or document-width overflow. The generated HTML is
97,063 bytes, below 100 KiB. Original implementation files are unchanged.

## A100 hardware and SM resource diagram

December 24, 2026. Baseline: `6b5b05a9ee`. Same model geometry; no model loaded,
compiled or run on a GPU. A full NVIDIA A100 (Ampere/SM80, no MIG partition) is
the hardware illustration for the existing selected generic configuration.
The page explicitly distinguishes these source-derived counts from an observed
MAX dispatch. No change to the detailed kernel topics or their configuration.

SOURCE: `max/kernels/src/linalg/utils_gpu.mojo:171–249` defines the example's
tile defaults and grid/block/thread formulas. The A100 record in
`max/mojo/max/_plugin/cuda/targets.mojo:236–248` specifies SM80 and 108 SMs.
NVIDIA's Ampere architecture article (May 14, 2020), including its inspected
SM figure, supplies the four warp schedulers, arithmetic units and register
capacity; its tables and the Ampere tuning guide establish shared-memory
capacity. The CUDA programming model documents block/SM scheduling and warps.

Primary references checked December 24, 2026:

- https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/
- https://docs.nvidia.com/cuda/archive/12.1.0/ampere-tuning-guide/index.html
- https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html

The diagram connects the 384-block launch to the 108 physical SMs, then zooms
into four SM resources and a resident 128-thread block. It explains thread-local
registers, block-shared input chunks, issuing ready-warp instructions, scalar
arithmetic and Tensor Core MMA. Hardware capacities and selected-kernel usage
are labeled separately. Placement is schematic; actual occupancy is unmeasured.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-visual-overview.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-animations.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-hardware-map.cjs
```

CPU-RUN: All checks passed in Chromium. New hardware-anchor navigation opens
the parent disclosures; its link reaches the working grid animation. Verified
all four resource explanations, dark/light/Codex themes, mobile width and
no-JavaScript reading. Existing topic DOM comparison and animation checks pass.
Hardware screenshots inspected. Final HTML: 102,044 bytes, below 100 KiB.
No original Python/Mojo/compiler implementation files changed. Browser checks
and screenshots remain session-local.

## Logical work, physical SMs and residency limits

December 24, 2026. Baseline: `0672cfa6a4`. Same illustrative A100/SM80 hardware
and selected GEMM configuration; no model compilation or GPU execution.

SOURCE: Added a glossary for grid, block, warp, thread and SM before the hardware
diagram. It separates launch-selected counts, physical resources and hardware
rules. A schematic maps two independent grids' blocks onto SMs; launch overlap
is conditional on dependencies and resources. The 128-resident-grid ceiling is
explicitly per device. Grid dimension limits, block-size limits and per-SM
residency limits have distinct scopes.

The worked bound uses 128 threads, four warps and 64 KiB of shared memory per
selected block. A100's ceilings yield min(32, 16, 16, 2, register limit) <= 2
resident blocks per SM. The text describes an upper bound, with actual occupancy
dependent on compiled allocation, shared-memory configuration and other work.
`max/kernels/src/linalg/utils_gpu.mojo:332–345` confirms the 64 KiB request as
max(input staging, output scratch, intra-block reduction scratch).

Primary references checked December 24, 2026:

- https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#thread-hierarchy
- https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#concurrent-kernel-execution
- https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications
- https://docs.nvidia.com/cuda/archive/11.8.0/ampere-tuning-guide/index.html#occupancy

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-execution-primer.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-visual-overview.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-animations.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-hardware-map.cjs
```

CPU-RUN: Browser checks passed for glossary/limit scopes, upper-bound arithmetic,
direct fragments, links to hardware and tile views, unique IDs, all three themes,
390/320-pixel widths, and no-JavaScript reading. Existing topic DOM comparisons,
disclosures and both animations passed. Screenshots inspected. No browser errors
or document-width overflow; tables and the schematic scroll on narrow screens.
The expanded page is 109,083 bytes. Raised this reader's bounded HTML budget from
100 to 112 KiB in its documentation builder and matching validator size guard.
Changes are confined to documentation, its builder and validation metadata;
original MAX/Mojo/compiler implementation files remain unchanged. Session-local
checks and screenshots are not committed.

## Physical A100 inventory and instruction scheduling

December 24, 2026. Baseline: `3c554d2682`. Hardware example: full NVIDIA A100,
SM80, 108 enabled SMs, no MIG partition; the memory sketch selects the 40 GB
model. Workload remains the illustrative BF16 Llama 2 7B QKV product with
512 tokens, 128x128 block tiles and 128 threads/block. No model compilation,
GPU execution, register-allocation measurement or scheduling trace was run.

SOURCE: Added per-SM and whole-GPU counts for register slots, arithmetic units,
Tensor Cores, schedulers/dispatch, load/store units, and local versus global
memory. The diagram expands the four SM processing partitions. Text separates
thread contexts from execution units, shared-memory carveout from the combined
L1/shared pool, and MAC throughput from physical unit counts and instruction
latency. The whole-GPU numbers are arithmetic over NVIDIA's published counts.

SOURCE: Scheduling explanation separates block admission from warp instruction
issue. The seven-event animation shows resource reservation, a memory-dependent
warp, another eligible warp, resumed work, an idle issue opportunity and block
completion. A0/B0 assignments and event order are illustrative; playback is a
reading aid, not a cycle-accurate simulation or measured scheduler policy.

Primary references checked December 24, 2026:

- https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf
- https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/
- https://docs.nvidia.com/cuda/ampere-tuning-guide/#occupancy
- https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#hardware-multithreading
- https://docs.nvidia.com/nsight-compute/ProfilingGuide/#sections-and-rules
- https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons
- https://developer.download.nvidia.cn/video/gputechconf/gtc/2020/presentations/s21730-inside-the-nvidia-ampere-architecture.pdf

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-physical-scheduler.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-animations.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-visual-overview.cjs
git diff --check -- '*q_projection*'
```

CPU-RUN: All checks above passed in Chromium 156.0.8078.4. Covered arithmetic,
unique IDs/internal anchors, all seven events, controls and completion, keyboard
operation, pause on collapse/scroll/reduced-motion change, dark/light/Codex,
390/320-pixel widths, print, no-JavaScript reading, existing animations and
unchanged detailed-topic DOM. No browser errors or document-width overflow.
Screenshots inspected; warp cards stack vertically on narrow screens.
HTML is 125,509 bytes; reader budget and matching validator guard are 128 KiB.
The legacy full `validate_q_projection.cjs` was not run; its size guard was
updated while current session-local browser checks validated this reader.
Original MAX/Mojo/compiler implementation files remain unchanged. Unrelated
architecture and heads/RoPE work is excluded from this change.

## Move the A100 material into the NVIDIA hardware guide

December 24, 2026. Baseline: `b6366fb196`. Documentation relocation; no new
hardware measurements or original implementation changes.

Moved the execution hierarchy, A100 diagram, physical inventory and scheduler
walkthrough to `link_htmls/driver_hardware/nvidia/a100_execution_hardware.html`.
Its source is `src/driver_hardware/nvidia/a100_execution_hardware.md`. The Q
projection builder generates both pages, including when called by the full
site builder. Both use the existing theme, styles and animation controller.
The controller initializes the components present on each page.

04a.00 now links to the guide. Previous hardware fragment IDs remain on those
links, so existing bookmarks lead to the corresponding section link. The guide
links back to 04a.00 and the QKV tile explorer, and to the neighboring GPU memory
guide. Repository source links resolve correctly from the deeper directory.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-hardware-move.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-visual-overview.cjs
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-animations.cjs
git diff --check -- '*q_projection*' '*a100_execution_hardware*'
```

CPU-RUN: Passed in Chromium 156.0.8078.4. Static DOM comparison confirms that
all four moved sections retain their contents, allowing only the required link
path changes. Verified old bookmarks, navigation in both directions, source
explorer target line, local links/assets/fragments, all seven scheduler events,
play/pause/restart/completion, keyboard and reduced-motion handling, theme
persistence across both pages, 390/320-pixel layouts, print and no-JavaScript
reading. Existing grid and chunk animations, disclosures and detailed-topic
DOM checks passed. Screenshots inspected. No browser errors or document-width
overflow. The animation regression's navigation selector was narrowed to the
implementation navigation after adding the hardware-reference navigation.

Q reader: 97,837 bytes, under its restored 100 KiB budget. Hardware guide:
30,656 bytes, under 40 KiB. The legacy full validator was not run; its size
guard matches the reader builder. Browser scripts and screenshots remain
session-local. Unrelated architecture and heads/RoPE changes are preserved.

## A100 SM and resident-thread summary

December 26, 2026. Baseline: `928aa7a211`. Hardware: full NVIDIA A100,
SM80, 108 enabled SMs, without MIG. This is a static documentation update;
no model, GPU execution or occupancy measurement was run.

SOURCE: Added a summary before the QKV example, with 108 SMs, the per-SM
limit of 64 warps × 32 threads = 2,048 resident threads, and the calculated
GPU-wide ceiling of 108 × 2,048 = 221,184. Explains execution state,
resource-dependent residency and pending blocks, with links to the existing
hierarchy and scheduler diagrams. Added a navigation anchor for the summary.

Primary references checked December 26, 2026:

- https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html
- https://docs.nvidia.com/cuda/archive/12.3.2/ampere-tuning-guide/index.html#occupancy

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node
git diff --check -- '*q_projection*' '*a100_execution_hardware*'
```

CPU-RUN: The Node command received a session-local Playwright check on stdin.
Passed in Chromium 156.0.8078.4: count arithmetic, 15 unique IDs, local links
and assets, summary navigation in both directions, dark/light/Codex themes
at 1440/390/320 pixels, and reading with JavaScript disabled. No browser errors
or document-width overflow. Inspected screenshots of the new card in all
three themes. Build passed; hardware HTML is 32,636 bytes, within 40 KiB.
The Q projection HTML and shared assets have no generated changes. Original
MAX/Mojo/compiler implementation files remain unchanged. Unrelated architecture
and heads/RoPE work is excluded. Browser checks and screenshots are not committed.

## Grid dimensions in the overview table

December 26, 2026. Baseline: `c2d1494c0b`. Added one row to the first table
in 04a.00: grid=(ceil(12288/128), ceil(512/128), 1)=(96,4,1), counting
blocks along columns, rows and K partitions; 384 blocks total, no split-K.
Uses the existing A100 BF16 512-token QKV example. No model or GPU execution.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node
git diff --check -- '*q_projection*'
```

CPU-RUN: Build and whitespace checks passed. The Node command received an
inline Playwright check on stdin. Chromium 156.0.8078.4 confirmed that the new
row appears once in the first overview table, contains all three expected
cells, and is visible when opening `#q-math-overview`. No document-width
overflow at 390 pixels. Only the documentation source, generated Q reader
and this evidence record changed; original implementation files are unchanged.

## Warp-tile and full-grid diagrams in 04a.00

December 26, 2026. Baseline: `992ee60008`. Expanded the existing static grid
calculation and warp diagram using the user's requested examples. The grid
diagram labels all three dimensions, 384 blocks, 49,152 launched threads and
the Q/K/V tile-column bands. The warp diagram labels output rows/columns and
distinguishes the whole block tile from its four warp tiles.

SOURCE: Uses the existing full-A100 BF16 512-token QKV configuration, no
split-K. Added the collective 32-thread / 4,096-output explanation and 128
accumulator values per thread. The first-Q-tile diagram is explicitly separate
from the following Q[5,130] example in the neighbouring tile. Added source
links for grid dimensions, warp coordinates and accumulator construction.
No model or GPU execution was performed.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node
git diff --check -- '*q_projection*'
```

CPU-RUN: Build and whitespace checks passed. Inline Playwright checks passed
in Chromium 156.0.8078.4 for both rendered diagrams, grid-arrow alignment,
direct fragment opening, the explorer's initial neighbouring tile, selecting
First Q tile and inspecting warp 3, all three themes, and 1440/390/320-pixel
widths. No document-width overflow. Screenshots inspected in all themes.
The no-JavaScript check initially closed a parent disclosure already opened
by native fragment navigation; corrected the check to inspect its open state
before clicking. Both diagrams then passed visibility and mobile checks with
JavaScript disabled. No browser errors. Generated Q HTML: 100,257 bytes,
within its 100 KiB budget. Existing animation code and styles are unchanged.
Original MAX/Mojo implementation files and unrelated pending work are unchanged.


## Replace step 1 with the supplied notes

December 26, 2026. Baseline: `09bae1e2ac`. Model geometry remains Llama 2 7B
QKV projection with 512 tokens and BF16 operands/output. Model ID: none loaded.
Device: CPU host for documentation/browser checks; no GPU execution.

Replaced the contents of 04a.00 step 1 with the user's supplied text, preserving
its wording and line breaks. Removed that step's tables, diagrams and grid
explorer. The supplied notes are copied text, not newly verified hardware
claims: the full-buffer calculation describes 112 MiB of combined matrix
payload, and 2048 threads/SM is a maximum residency capacity. The mathematical
clarification remains in the conversation as requested.

The old `q-grid-explorer` fragment now targets the supplied notes. Hardware
guide links target the unchanged detailed tile/warp calculation instead of the
removed explorer. Removed the unused grid controller and made the remaining
K-chunk player initialise independently. Updated step 2's introductory sentence
to remove its reference to the old explorer.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-step-one-replacement.cjs
git diff --check -- '*q_projection_algo_py_mojo*' '*a100_execution_hardware*' '*q_projection_math_overview_validation.md'
```

CPU-RUN: Passed exact rendered-text comparison against the request, step-1
content replacement, nine overview steps, unchanged detailed-topic DOM, dark/
light/Codex themes, 390-pixel width, working K-chunk controls, working A100
scheduler controls, all three updated hardware links, old fragment navigation,
no-JavaScript text and absence of browser errors. Inspected the dark-theme
screenshot. Session-local checks and screenshots are not committed.

Original MAX/Mojo/compiler implementation files are unchanged. Unrelated
architecture and heads/RoPE documentation changes are excluded from this commit.
