# Gather folder rationale

Date: 2026-12-20. Base revision: `c2b8d8df44`.
Model context: Llama 2 7B embedding. Device: CPU documentation host;
no GPU/model execution.

Added eleven inline WHY notes to the existing folder tree. They explain the
Python/model layer, operation libraries, compiler adapters, shared Mojo APIs,
package exports, common dispatch, CPU/GPU backends, host device control and
plugin hooks. Added the meaning of repeated `max` names and a source-linked
build-package example. All original folder lines and the complete call tree
below section 2 remain unchanged.

SOURCE: checked algorithm package documentation/exports,
`builtin_kernels/BUILD.bazel`, the gather implementation and MAX plugin hooks.
The explanations describe the separation provided by the current source layout.

CPU-RUN commands:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-folder-reasons/check.cjs after
```

Results: 324 complete sources, 866 generated files, 8,833 local links; all files
under 102,400 bytes. Browser checks passed offline in dark/light/codex themes
at 1440/768/390 widths, including keyboard, anchors, repeated collapse and
no-JavaScript fallback. No browser errors or page overflow. All 49 controls,
source listings and unrelated cells are preserved; one caller cell remains.

Reproduced HEAD rendering before preparing the isolated four-file content
patch. The main reader is byte-for-byte unchanged; updated explanations live
in the existing small caller HTML/JS assets. Staged-reader browser checks also
passed. Unrelated pending documentation is excluded from the commit.
Temporary snapshots/reports/screenshots: `/tmp/gather-folder-reasons/`.
