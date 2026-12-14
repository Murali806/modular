# Embedding 0.0 source links at every leaf

- Date: 2026-12-14.
- Documentation base: `12112d47a1ba98f38af39b32d94c06965060d3bb`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, ordinary safetensors embedding.
- Device: CPU host; offline Chromium 156.0.8078.4 for browser checks.
- Evidence: `SOURCE` / `TEST` for linked implementations and repository tests;
  `CPU-RUN` for documentation verification. No GPU execution was performed.

## Change

Every one of the combined call tree's 170 structural leaves links to an exact
source line. There are 125 distinct source locations across 49 files, covering
build packages, weight storage and adaptation, graph capture, compiler passes,
initialization, execution, driver calls and resource lifetime. Schematic IR,
assembly and arithmetic rows link to their source basis and retain their
existing illustrative labels.

Exact leaf labels map to literal source anchors in
`src/llama_2_7b/embedding_call_stack_sources.py`. Generation resolves the
anchors and fails if a leaf is unmapped or a source anchor is missing.
The Markdown tree is unchanged character for character.

Compact ordinary links keep the standalone page below 100 KiB. The shared
reader adds path/line tooltips and enables its existing source card for these
links. Numbered explanation links remain separate from source links.

## Verification

Commands run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
```

- PASS: static coverage and ordered source targets for all 170 leaves; full
  source provenance, 7,647 local links and all 786 generated artifacts.
- PASS: clicked all 170 links in offline file mode; each opened the expected
  file and highlighted its exact line. Path/line tooltips match the targets.
- PASS: embedded and standalone articles match; all 15 section links,
  mobile widths, print and JavaScript-disabled fallback work.
- PASS: no browser errors or network requests; desktop screenshot inspected.
- Sizes: embedding.html 92,780 bytes; standalone tree 95,684 bytes; shared
  article script 90,472 bytes. Largest generated artifact: 97,433 bytes.
