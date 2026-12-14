# Embedding 0.0 parent links and bold blue styling

- Date: 2026-12-14.
- Documentation base: `661aed31e3`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, ordinary safetensors embedding.
- Device: CPU host; offline Chromium 156.0.8078.4 for reader verification.
- Evidence: `SOURCE` / `TEST` for linked code and repository examples;
  `CPU-RUN` for generation, browser checks and visual inspection.
  No model compilation or GPU execution was performed.

## Change

Section 0.0 now links all 362 branch nodes: 192 parents plus the existing
170 leaves. Parent links cover constructors, model/graph methods, compiler
pipeline calls, initialization, runtime primitives and device-driver calls.
Exact parent labels map to source anchors alongside the leaf mappings, and
generation fails on missing coverage or source drift.

Links use blue `#0645ad` and font weight `700`, including hover, visited and
focus states. The styles apply to the embedded and standalone combined tree.
Numbered section links retain their descriptive tooltips through compact
per-article metadata. Shared styling and compact link markup keep each
generated file below 100 KiB. Every original tree character is preserved.

## Verification

Commands run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
```

- PASS: exact ordered source targets for all 362 nodes, 7,839 local links,
  pinned source provenance and the full generated artifact inventory.
- PASS: clicked all 362 links; each opened the expected file and highlighted
  the exact line. Source tooltips match file paths and line numbers.
- PASS: explicit parent target checks for `TextGenerationPipeline.__init__`,
  `Graph.add_weight`, Mojo JIT compilation, `Model::setup` and the
  capturing-kernel `DeviceContext.enqueue_function` overload.
- PASS: computed bold blue styles on every tree link and on a hovered parent.
- PASS: matching embedded/standalone content, 15 section destinations, mobile
  widths, print, JavaScript-disabled native links and bold blue styling.
- PASS: no browser errors or network requests; desktop screenshot inspected.
- Sizes: embedding.html 92,780 bytes; standalone tree 100,657 bytes; shared
  article script 97,960 bytes. All 786 generated files remain below 100 KiB.
