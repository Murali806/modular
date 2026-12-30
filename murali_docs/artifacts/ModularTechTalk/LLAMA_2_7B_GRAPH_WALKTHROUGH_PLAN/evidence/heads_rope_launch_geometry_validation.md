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
