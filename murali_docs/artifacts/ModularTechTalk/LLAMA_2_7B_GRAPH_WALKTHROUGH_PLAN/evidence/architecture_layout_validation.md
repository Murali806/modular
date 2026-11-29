# Math animation width validation

**CPU-RUN · PASS · 2026-11-29**

- Checkout before this change: `40e256b21c44f793a7eb0fa1884f1be34ced9439`.
- Model illustrated: `meta-llama/Llama-2-7b-hf`; pinned model source:
  `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Device: host Chromium; no model or GPU execution.
- Browser: Chromium 156.0.8078.4, Playwright 1.64.1, Node v22.11.0.
- Scope: page width, diagram fit/enlargement and matrix-panel wrapping.

The previous 1500px page cap left the animation only 1385px wide on a
1920px screen. At a 1024px viewport, the 1040px-minimum diagram overflowed
its 927px container. The math page now uses the available window width,
and its complete SVG fits by default. The native **Enlarge diagram**
checkbox enables a 1380px minimum for readers who want larger labels and
local scrolling. Printing always restores fit.

| Viewport, CSS px | Animation width, CSS px (rounded) |
| ---: | ---: |
| 2560 | 2520 |
| 1920 | 1882 |
| 1440 | 1411 |
| 1024 | 1004 |
| 768 | 752 |
| 390 | 374 |
| 320 | 304 |

The browser suite checked 14 widths: 320, 390, 550, 650, 768, 851, 900,
1000, 1001, 1024, 1280, 1440, 1920 and 2560px. It checks internal
diagram and matrix containers as well as the document. Embedding, Q,
down, QK, PV and LM-head probes used their last row/column coordinates.
The 320px embedding matrix now fits its 263px container with all values
visible. Screenshots were reviewed at 1920, 1024, 768, 390 and 320px.

Enlargement, keyboard toggle, block selection, return to fit, fullscreen,
printing, reduced motion and JavaScript-disabled reading passed. The
existing 245 numerical frames across three passes and all 23 model-stage
links passed. Offline execution produced no page errors or network requests.

Commands run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/tmp/max-os-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_architecture_browser.cjs
git diff --check
```

Static validation: 26 lessons, 76 complete sources, 1910 local links and
230 generated files passed. Generated output totals 5,216,747 bytes;
`architecture_math.html` remains the largest file at 41,824 bytes, below
the 100 KiB per-file limit. Browser reports and screenshots stayed in
`/tmp`; no image assets or binaries were added.
