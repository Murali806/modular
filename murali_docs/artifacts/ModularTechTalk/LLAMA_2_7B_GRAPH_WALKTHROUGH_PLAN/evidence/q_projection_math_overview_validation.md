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
