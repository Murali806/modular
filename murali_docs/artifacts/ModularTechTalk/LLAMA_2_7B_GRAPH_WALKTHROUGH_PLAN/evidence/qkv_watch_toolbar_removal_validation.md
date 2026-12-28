# QKV call tree: remove the floating watch toolbar

Date: 2026-12-28. Repository base: `78eb8b0d1c` on `main`.
Page: `link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html`, section 6.
Model: Llama 2 7B teaching page; no checkpoint loaded.
Device: CPU / Node / headless Chromium; no GPU execution.

Removed the floating “Hide watch notes” button and call counter, together with
their styles and event handler. Watch notes still open and close through their
individual headings. Call-tree anchors no longer reserve space for the toolbar.

CPU-RUN · Commands from the repository root:

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs
git diff --name-only -- max Mojo GraphCompiler AsyncRT
git diff --check
```

PASS: no watch/count toolbar; 66 linked calls/checks; all 43 watch cells;
512 numeric watch states; source tabs; source-reader navigation/copy/search;
reloadable links; offline/no-JavaScript fallback; retry/race handling;
30 theme/viewport combinations. All 44 full source files still match originals
byte for byte. The dispatcher screenshot was visually checked after removal.

The existing browser check now closes each note through its heading and waits
for legacy source navigation to finish before checking the selected line.
Original source files have no changes. Unrelated pending documentation remains
outside this commit.
