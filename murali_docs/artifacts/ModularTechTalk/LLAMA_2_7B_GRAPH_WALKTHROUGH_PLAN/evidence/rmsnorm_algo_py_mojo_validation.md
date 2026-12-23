# RMSNorm Python and Mojo relationship map

SOURCE · MAX revision `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`. Model context: `meta-llama/Llama-2-7b-hf`, one device. The standalone and single-norm residual-add routes use different registrations in `reductions.mojo`; the latter calls the helper in `nn/normalization.mojo` from the fused GPU kernel.

CPU-RUN · December 23, 2026 · working tree based on `09ce07a226`. Host Python and headless Chromium; no inference or GPU execution.

```bash
python3 /local/mnt/workspace/.codex-tmp-rmsnorm-algo/build_page.py
TMPDIR=/local/mnt/workspace/.codex-tmp-rmsnorm-algo NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-rmsnorm-algo/theme_browser.cjs
```

Passed. Verified VS Code dark, Light, and Codex CLI prompt shell palettes, using the gather page's shared CSS and theme initialization. Switching themes preserves the diagram and its open state. The saved selection survives reloads and is shared with `gather_mojo_basics.html`. A fresh page load still starts with the diagram collapsed; navigation, supporting notes, source table, and footer remain removed. The source link works, and the diagram can expand without JavaScript. No browser page errors occurred. Desktop (1440 px) and mobile (390 px) layouts fit without viewport overflow or the picker overlapping the panel. Screenshots of all three expanded themes were visually inspected. The generated page is below 100 KiB.
