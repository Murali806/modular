# QKV projection animation · December 27, 2026

Baseline repository revision: 6411bb9c73f4418cb699dc0c9316a9691f367786.

Updated page: link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html,
section q-math-overview (04a.00), animation anchor qkv-animation.

## Scope and evidence

SOURCE · The existing illustrative A100 / SM80 generic multistage configuration
is retained: M=512, N=12288, K=4096, block tile 128×128×32, warp tile 64×64,
four shared stages, 128 threads/block, grid (96,4,1), one warp K partition,
no grid split-K, BF16 operands/output and FP32 accumulation. No claim is made
that an observed MAX dispatch selected this configuration.

SOURCE · utils_gpu.mojo supplies grid, block and shared-memory formulas.
_multistage_gemm_gpu.mojo supplies initial three-chunk prefetch, async waits
and barriers, circular shared storage, operand fragments, collective MMA,
BF16 output staging and stores. tensor_core.mojo supplies MMA/fragment shapes.
The sequence expands dependencies for teaching: actual copies, operand loads
and MMA overlap. Logical block coordinates are after any block remapping.
The selected lane-21 accumulator and lane-8 store handoff use the same mapping
and eight-value store width as the existing detailed sections.

Inspected source files at the baseline:

- max/kernels/src/linalg/utils_gpu.mojo · SHA256 9b411f8d248e069c3b32cec44e42178327322e4d158c62a0c1d32b21f81b191d
- max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo · SHA256 90c18042b7a896c3d2008c16b3186aa1423bb2331dc1271ba8095787a56c89f1
- max/kernels/src/layout/tensor_core.mojo · SHA256 7363e4b1b30770d07388341c2d1fdde9f4d13b787d97273bdf44c10d357c277e

Primary NVIDIA cross-checks:

- https://docs.nvidia.com/cuda/ampere-tuning-guide/
- https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wmma_programming.html

CPU-RUN · Browser teaching arithmetic; no model was loaded, no Mojo kernel
was compiled and no GPU execution was measured. Two explicit synthetic
fixtures are available: every chunk contributes, or the existing page's
7.5 example. The first fixture has exactly representable BF16 inputs and
exact FP32 sums for the shown values. Q[5,130] accumulates 15300 and rounds
to BF16 15296. The second fixture remains 7.5 after its first four products.
All matrix views identify logical tile extents; sample rows and feature
indices identify the displayed scalar values. Full arrays are not rendered.

The reader can choose block row, Q/K/V projection, column tile, warp, input
chunk and fixture. The controls offer forward/back, replay, seek, speed,
reduced motion and a clearly labelled mathematical jump to the completed
K reduction. The current C tile remains unwritten until its store stage.
A separate completion view fills all 384 distinct output tiles; blocks do
not add their outputs together. Existing detailed topics, the user's literal
step-one notes, themes, and the 7.5 worked example remain intact. The global
112 MiB and per-block 64 KiB shared-memory quantities are explicitly separated.

The old chunk counter is replaced by this connected animation. Its old
anchor links to the new player. A --page-only builder option avoids touching
related guides when regenerating this page. Generated JS/CSS match authoring
files byte for byte. Original MAX/Mojo/compiler sources and unrelated pending
architecture/heads/RoPE documentation changes are preserved.

The animation SKILL.md referenced by murali_docs/AGENTS.md is absent (searched
in the repository, parent skill tree and available skill roots). The existing
Puzzle 16 pure model/controller pattern and visual diagram catalog were used.

## Validation

CPU-RUN · PASS, Node 22.11.0 and Playwright Chromium on this CPU host:

- 393,216 independent scalar-prefix checks against FP32 dot products;
  BF16 input representability and round-to-nearest/ties-to-even cases.
- All 904 animation states: ready-before-read, no overwrite of live shared
  operands, two 16-feature updates per chunk, persistent sums, no early stores.
- All 384 blocks × four warps × two fixtures: coordinates, projection offsets,
  lane/fragment ownership and final BF16 values.
- 1,856 browser arithmetic/coordinate states, including all 904 states of
  both fixtures and boundary Q/K/V tiles with every warp.
- Real moving copy packets; output stores complete with their animation.
  Reset cancels stale stores. Hiding the current store settles that state.
  Replay, natural completion, collapse pause and whole-grid reset work.
- Dark, light and Codex themes at 1440×900, 1366×768, 1280×720, 768×900,
  390×844 and 320×720. No page-width overflow or clipped numeric cells.
  The main panels fit through the workspace at 1440×900; shorter screens
  scroll with sticky controls. Desktop screenshots were visually reviewed.
- Keyboard, reduced motion, default collapsed sections, direct anchors,
  source/local links, unique IDs, static no-JavaScript reading and zero
  browser errors. Detailed topic DOM comparison against the baseline passes.
- Shared script still loads in both A100 hardware/config guides.
- git diff --check passes; original source directories have no changes.

Commands from the repository root:

    python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
    node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/qkv_projection_animation.js
    node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/qkv_projection_model.js
    PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_projection.cjs
    git diff --check
    git status --short -- max Mojo GraphCompiler MLRT

Generated HTML: 101,999 bytes, below its existing 100 KiB budget.
Screenshots and machine-readable browser results are session-local.
