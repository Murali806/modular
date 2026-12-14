# Embedding 0.0 SafeTensor handle lookup

- Date: 2026-12-14.
- Documentation base: `1e314af334238218d3682a0512ab73a1aa2dff17`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, ordinary safetensors embedding.
- Device: CPU host; offline Chromium 156.0.8078.4 for rendering checks.
- Evidence: `SOURCE` for loader behavior; `CPU-RUN` for documentation checks.
  No model compilation or GPU inference was performed.

Added the requested object lookup tree immediately after `safe_open()` in
section 0.0. It follows tensor name to shard index, filepath, retained SafeTensor
handle, concrete host Buffer, and the cached Buffer. Notes clarify that the
buffer cache starts empty, is populated by the adapter's tensor reads, and
precedes GPU initialization. Links open sections 01.3 and 01.8.

The insertion adds 19 lines. Removing only that inserted block reproduces the
previous Markdown exactly. The standalone page and shared article used by
`embedding.html` are regenerated from this source.

Commands run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
```

- PASS: generation and static checks, including 7,477 local links and all
  786 generated files below 100 KiB (largest: 97,433 bytes).
- PASS: embedded and standalone trees match; all 15 section destinations,
  source/deep links, mobile widths, print, and JavaScript-disabled fallback.
- PASS: no browser errors or network requests.
- Sizes: embedding.html 92,780 bytes; standalone tree 85,105 bytes; shared
  article script 79,380 bytes.
