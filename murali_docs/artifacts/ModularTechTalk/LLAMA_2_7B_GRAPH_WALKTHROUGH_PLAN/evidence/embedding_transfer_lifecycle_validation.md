# Embedding transfer lifecycle in the combined call tree

- Date: 2026-12-14; documentation base: `e457c66c77`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, ordinary single-GPU embedding;
  the 250 MiB calculation assumes an unsharded FP16/BF16 table.
- Evidence: `SOURCE` for the compiler/runtime explanation; `CPU-RUN` for
  document generation and offline Chromium 156.0.8078.4 validation.
- No model compilation or GPU execution was performed.

Section 0.0 now expands the existing `emitMojo builds the runtime copy call`
line with three source-linked phases: MGP buffer/copy/lifetime lowering,
runtime-call code emission, and later initialization/driver copy submission.
Inputs, outputs, source lifetime, copy completion, full-table size and reuse
are described in the tree. The runtime branch is explicitly a preview of
section D, not a set of calls executed by the compiler. INIT placement remains
conditional on the compiler's immutable-setup eligibility checks.

Commands run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
```

Results:

- PASS: 302 complete sources with pinned provenance; 7,900 local links.
- PASS: all 385 tree source links (200 parents and 185 leaves) open the
  expected source line; bold blue styling and all 15 section targets work.
- PASS: embedded/standalone equality, mobile widths, print and two-part
  JavaScript-disabled fallback; no browser errors or network requests.
- PASS: all 795 generated files remain below 100 KiB; largest 99,645 bytes.
  The changed static compiler page is 73,804 bytes and its shared content
  script is 67,306 bytes.
- Preserved unrelated untracked `codex_repair.sh`.
