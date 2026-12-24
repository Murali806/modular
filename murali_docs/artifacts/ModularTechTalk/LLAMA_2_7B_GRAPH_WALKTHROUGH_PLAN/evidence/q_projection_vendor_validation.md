# Q projection vendor BLAS route

December 24, 2026. Baseline: `0e36455a35`.
Model context: Llama 2 7B, BF16 QKV example; X[T,4096], Wstack[12288,4096].
Device: local CPU documentation checks; GPU/model execution was not performed.

SOURCE: Phase F now follows `_vendor_dispatch` through `vendor/matmul.mojo`
and `vendor/blas.mojo`. It explains compile-time selection, dtype/backend
resolution, existing device pointers, cuBLAS handle/stream, row-major adaptation,
and separate Mojo output passes. Vendor GPU internals are labeled BOUNDARY.
Both vendor files are exported into the offline source explorer.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection.py --call-stack-only
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import sys, importlib
sys.path.insert(0, 'murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b')
from catalog import HERE, load_sources
from build import build_sources, build_source_explorer
for filename in sorted(HERE.glob('chapters_*.py')):
    importlib.import_module(filename.stem)
build_source_explorer(build_sources(load_sources()))
PY
TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-q-compile/check-weight-flow.cjs
git diff --check
```

CPU-RUN: PASS, 346 links/assets/fragments and 62 offline source files verified.
Navigation, source popups, keyboard/disclosures, mobile and no-JavaScript checks
passed without browser errors. Sections 01–05 are unchanged. Page size is
134,920 bytes, below 144 KiB. Additional browser inspection confirmed that the
new wrapper, cuBLAS call and compute callback links open their exact source lines;
the phase F screenshot was inspected for connected indentation and legibility.
Browser checker/screenshots remain session-local. Original implementation files
were not modified.
