# RMSNorm Python and Mojo relationship map

SOURCE · MAX revision `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`. Model context: `meta-llama/Llama-2-7b-hf`, one device. The standalone and single-norm residual-add routes use different registrations in `reductions.mojo`; the latter calls the helper in `nn/normalization.mojo` from the fused GPU kernel.

CPU-RUN · December 23, 2026 · working tree based on `452977ce4a`. Host Python and headless Chromium; no inference or GPU execution.

```bash
python3 /local/mnt/workspace/.codex-tmp-rmsnorm-algo/build_page.py
TMPDIR=/local/mnt/workspace/.codex-tmp-rmsnorm-algo NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-rmsnorm-algo/minimal_browser.cjs
```

Passed. Verified the page initially shows only the requested title in one collapsed panel. Navigation, supporting notes, source table, and footer are removed. Keyboard and pointer controls expand and collapse the panel; a fresh page load starts collapsed. The full diagram's HTML matches the previous revision. The inbound link and a diagram source link work; no browser page errors occurred. The expanded diagram fits the desktop view, and the page fits widths of 1440, 900, and 390 pixels without scrolling the full viewport sideways. The generated page is below 100 KiB.
