# Embedding gather call tree validation

- Date: 2026-12-13.
- Documentation base: `6a386aa838`.
- Source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, single-device geometry,
  embedding `[32000,4096]`, IDs `[N]`, result `[N,4096]`.
- Device: CPU host for documentation generation and headless Chromium checks.
  CUDA and BF16 in the lesson are source-based illustrations, not a served run.
- Evidence: `SOURCE` for implementation paths; `CPU-RUN` for documentation
  verification. Repository compiler tests supply syntax examples and were
  inspected, not executed. No Llama compiler dump or GPU measurement was made.

## Commands

Run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/verify-gather-pipeline.cjs
git diff --check
```

The browser command used a temporary task-specific check script. Screenshots,
the print PDF and its JSON report remain temporary inspection artifacts.

## Results

- Documentation verification passed: 295 complete source files, including 294
  pinned Git sources and one saved snapshot; 7,387 local links; 2,524 rendered
  source links. Existing lesson and kernel coverage checks passed.
- Browser verification passed: the section 02 entry link reaches the deep tree;
  all 60 distinct source targets open offline at the expected highlighted line.
- All four rendered code blocks preserve the authored text, including the
  tree connectors; no unresolved source markers remain.
- Desktop/mobile widths 1440, 768, 390 and 320 px have no document overflow.
  Wide code blocks and tables scroll within their containers.
- Offline and JavaScript-disabled reading passed. Print output was generated.
  No page exceptions or failed resource requests were observed.
- The deep-tree and insertion-point screenshots were visually inspected.
- Companion HTML: 49,636 bytes. Embedding HTML: 96,866 bytes.
  Largest generated file: 97,433 bytes; all 782 generated files remain under
  the 100 KiB per-file limit.
- `git diff --check` passed.

## Scope of the explanation

The tree distinguishes Python graph construction from P1 implementation
packages, then connects the graph to the registered closure-based gather
overload. It includes RMO/MO, MAP, MOGG, MGP, generated Mojo, LIT/KGEN,
LLVM/PTX/cubin, MEF initialization, and the source ancestry of the AsyncRT/CUDA
execution path. Stage syntax is explicitly schematic; specialization, fusion,
inlining and launch geometry require a concrete compilation to observe.

## Nested cell update — 2026-12-13

Documentation base: `999b93f3e5`. The model context and pinned implementation
revision above are unchanged. `CPU-RUN`: local documentation generation and
offline headless Chromium; no model execution.

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/verify-embedded-gather.cjs
git diff --check
```

- Added the expandable `02.1` cell as the final content of `02 · Emit gather`,
  after its existing source excerpt. The rendered article is identical to the
  standalone guide and appears directly in the embedding document.
- The generated local script shares the article without a network fetch or
  iframe. The standalone link remains usable with JavaScript disabled.
- Offline browser checks passed for all 60 source targets, unique DOM IDs,
  open/close interaction, nested fragment navigation, and the standalone
  fallback. The original five-step animation and decode switch passed.
- No page overflow at 1440, 768, 390 or 320 px; no page exceptions or failed
  resource requests. Print PDF generated; nested-cell screenshot inspected.
- Full documentation verification passed: 295 complete sources, 7,388 local
  links, 783 generated files, all below 100 KiB.
- `embedding.html`: 97,238 bytes; unchanged standalone guide: 49,636 bytes;
  shared content script: 44,907 bytes.
- The browser check script, screenshot, PDF and JSON report are temporary
  inspection artifacts in `/tmp`.
