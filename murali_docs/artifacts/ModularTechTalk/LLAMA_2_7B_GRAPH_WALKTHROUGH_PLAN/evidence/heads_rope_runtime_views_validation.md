# RoPE runtime views, callbacks and request indices

Date: December 30, 2026. Base revision: `4dfaf7ef0a`.
Model example: Llama 2 7B, BF16, 32 Q/KV heads, 128 channels per head.
Validation device: CPU host, headless Chromium; no model or GPU execution.

SOURCE: Section 00, phases E/F now explain the retained pool, typed collection,
K/V selector and layer views, page strides, elementwise callback, grid-stride
kernel submission, and packed/local/cache indices. Diagrams include an
illustrative packed pool with page size 16 and layer 7. The optional callback
example uses W=8; this is not a measured hardware configuration.

Corrected the existing `_get_cache` source reference to select the definition
inside `PagedKVCacheCollection`, rather than the earlier continuous-cache
collection. The new notes include exact excerpts for the K/V methods,
elementwise call and `_GridStrideKernel` construction/enqueue.

CPU-RUN: PASS. The local guide validator checked 612 links/assets/fragments,
85 source files and 16 exact excerpts. All seven inline note anchors open
their parent section and survive reload. Verified all three themes, native
disclosures, no-JavaScript reading, and layouts at 1600/900/390 px. Additional
focused checks compare diagram text with authoring Markdown, check the packed
pool/view address equivalence, callback coordinate arithmetic and `bi/ti`
examples, and verify responsive K/V cards. No document overflow or browser
errors. The enqueue text/background contrast is 9.81:1 (dark), 8.18:1 (light),
and 10.09:1 (Codex). Screenshots of views, launch and mobile cards were inspected.

Focused build from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import sys
sys.path.insert(0, 'murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b')
from build import md
from catalog import OUT, load_sources
from heads_rope import build_pages
build_pages(OUT / 'kernels', load_sources(), md)
PY
TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_heads_rope.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler
```

The validator belongs to the pre-existing pending guide work; it also checks
the pending architecture page. Those unrelated files are excluded from this
commit. Original implementation files have no modifications.
