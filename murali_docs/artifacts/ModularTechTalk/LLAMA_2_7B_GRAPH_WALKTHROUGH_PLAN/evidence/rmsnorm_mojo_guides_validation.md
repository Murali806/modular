# RMSNorm section 00 and Mojo file guides

Date: 2026-12-21. Documentation baseline: `f4587fd91a`.
Pinned implementation revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model scope: Llama 2 7B geometry through the shared Llama implementation,
single device, ordinary floating RMSNorm and eligible residual-add fusion.
Validation device: host CPU / headless Chromium. No model or GPU kernel was run.

## SOURCE — delivered pages

- Extended the existing section 00 in `kernels/rmsnorm.html`; kept sections 01–05.
- Added seven `rmsnorm_mojo_*.html` guides: registered reductions, arithmetic,
  shared Row/cache, GPU row scheduler, CPU row scheduler, fused residual,
  and the fused path's block-normalization helper.
- Each guide links back to section 00 and to complete offline source files.
- Added the missing fused-residual source to the offline catalog. All other
  sources reuse existing catalog entries.
- Generated pages come from `src/llama_2_7b/rmsnorm_mojo.py` and matching Markdown.
  `kernel_pages.build_pages` includes them in normal regeneration.

## CPU-RUN — verification

From the repository root:

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
git diff --check
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/rmsnorm-guides-browser.cjs
```

The browser command used a session-local validation script. It inspected the
main guide and all seven companions at 1440, 1024 and 390 pixels, followed
local links/anchors, opened source popups, collapsed/reopened section 00,
checked syntax-highlighting spans, and followed a guide link with JavaScript
disabled. Results: eight pages, 236 source links, 13 source excerpts, no page
errors or page-level horizontal overflow; all five previous steps retained.
Long source/ASCII lines scroll inside their panels.

A separate HTMLParser check extracted each highlighted `pre[data-excerpt]`
back to text and compared it to the exact source range resolved by
`rmsnorm_mojo.excerpt`. All 13 excerpts matched. No executable Mojo was added.

The full course verifier passed: 328 complete sources, 9484 local links,
888 generated files. Largest asset: 96373 bytes; RMSNorm main page: 94830
bytes, within the 102400-byte limit. Source provenance checks passed against
the pinned revision and the existing saved compiler snapshot.

Scoped generation wrote to a temporary directory and copied only RMSNorm
pages/styles plus the new source chunks and source manifest. Existing
embedding, tokenizer and gather pages were retained. Desktop and mobile
screenshots were visually inspected; screenshots remain session-local in
`/tmp/rmsnorm-*.png`.

## SOURCE — interpretation limits

Launch dimensions are arithmetic derived from the stated target/dtype/shape
and source guards. They are not measured GPU occupancy or timings. Fusion is
shown as an eligible compiler path, not proof that every norm site emits the
fused kernel. Ordinary standalone and fused-residual scheduling are explained
separately because their launch policies and data staging differ.
