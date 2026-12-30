# RoPE launch geometry Q&A

Date: December 30, 2026. Base revision: `8ad2f734d5`.
Model example: Llama 2 7B, QKV `[512,12288]`, illustrative W=8,
block `(256,1,1)` and grid `(3072,1,1)`. These are explanatory
source-level numbers, not a measured GPU launch.

SOURCE: Copied the complete requested answer into both guide sources at
`heads-grid-block-answer`, beside the GPU enqueue path. Wording, formulas
and diagrams are identical in both pages. Source references use the offline
explorer; the three diagrams use the existing Mojo syntax highlighter.
The added grid-count anchor resolves to the actual clamp calculation.

CPU-RUN: Focused generation rebuilt only `heads_rope.html` and
`heads_rope_algo_py_mojo.html`. Sizes: 74,267 and 85,502 bytes.
Headless Chromium passed 677 link/asset/fragment checks, 91 source checks
and 16 exact source-excerpt comparisons. Verified identical rendered answer
text, three highlighted diagrams per answer, placement outside the tree's
`pre` elements, deep-link opening/reload, dark/light/Codex themes and layouts
at widths 1600, 900 and 390. Visually inspected the highlighted launch note.

The existing local `validate_heads_rope.cjs` was run with in-memory additions
for the ninth main-guide note and the new content/link/layout assertions.
Its pending file was preserved. The resulting validator snapshot is at
`/local/mnt/workspace/.codex-tmp-q-compile/validate-heads-launch.cjs`.
It uses the original validator filename when compiled to retain its
repository-relative source paths. Browser screenshots are under
`/local/mnt/workspace/.codex-tmp-q-compile/heads-rope-fJkI54`.

Focused build, from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import sys
sys.path.insert(0, 'murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b')
from build import md
from catalog import OUT, load_sources
from heads_rope import build_pages
build_pages(OUT / 'kernels', load_sources(), md)
PY
git diff --check
git diff --name-only -- max Mojo GraphCompiler
```

SHA-256 comparison confirmed all pre-existing pending files were untouched.
Original implementation files in `max`, `Mojo` and `GraphCompiler` remain
unchanged. Only this answer, its generated pages, its source anchor and this
evidence record belong to the change.

## A100 default clarification

December 30, 2026; base revision `9d8006c4e1`. SOURCE: Both launch notes now
derive A100's default block size from its target record: `65,536 // 255 = 257`,
then `257 - (257 % 32) = 256`, giving eight warps. They identify 255 as the
backend's fixed sizing constant, rather than measured callback register use,
and explain the `MOJO_ELEMENTWISE_BLOCK_SIZE` override. The detailed thread
watch links back to this derivation. Added one offline source export,
`heads_cuda_targets`, for the A100 and Ampere-family records.

CPU-RUN: `heads_rope.py` rebuilt the two guides and the source explorer.
The extended validator passed 686 link/asset/fragment checks, 92 source checks
and 16 exact excerpts, plus both rendered answers, highlighted derivation,
deep links, themes and desktop/mobile layouts. Independent arithmetic checked
the source constants and the rounding to 256. Guide sizes are 77,524 and
88,960 bytes. The validator snapshot is
`/local/mnt/workspace/.codex-tmp-q-compile/validate-heads-a100.cjs`; screenshots
are in `/local/mnt/workspace/.codex-tmp-q-compile/heads-rope-HrMhAS`.
SHA-256 comparison again confirmed all pre-existing pending files unchanged.
No original implementation files changed; no GPU execution was performed.
