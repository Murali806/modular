# Embedding combined call stack validation

- Date: 2026-12-13.
- Documentation base: `7f338cc6ca`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, single-device geometry, safetensors,
  ordinary unquantized E `[32000,4096]`; CUDA and BF16 are source illustrations.
- Device used: CPU host for generation and offline headless Chromium.
- Evidence: `SOURCE` for the reused explanations; `CPU-RUN` for documentation
  and browser verification. No model compilation or GPU inference was run.

## Change and explanation coverage

The embedding page now begins its implementation section with the expandable
`0.0 · Full combined call stack` cell. The original source animation, controls,
animation payload and animation controller are absent from this page. Other
kernel readers retain their animations.

The complete combined article is shared as a local script to preserve the
100 KiB per-file limit. A standalone HTML fallback supports reading without
JavaScript. Both forms render the same 479-line tree. The numbered links open
the corresponding section and all enclosing details cells in the embedding page.

| Original section | Explanations retained inside the combined tree |
|---|---|
| 01.1 | Tokenizer vocabulary versus E, declarations versus values, IDs selecting rows, dimensions and element count. |
| 01.2 | Local/cache/download paths, checkpoint formats and shards, header/offsets and binary payload. |
| 01.3 | Argument evaluation, reader and adapter callers, mapped handles, `_load_tensor`, sub-buffers, host pages and conversion. |
| 01.4 | Embedding argument resolution, `Weight` construction, all listed constructor fields and declaration-only behavior. |
| 01.5 | Module registries, child attachment, full-name traversal, validation, concrete buffer retention and dictionary interfaces. |
| 01.6 | Symbolic contents and dimensions, tracing override, KV reconstruction, graph inputs, registration/reuse, transfers, gather insertion and examples. |
| 01.7 | Pass responsibilities, external constants, folding exclusions, memory planning, INIT/EXECUTE split and alias restrictions. |
| 01.8 | Registry ownership, runtime initialization, allocation, exact CUDA copy path, source lifetime and completion ordering. |
| 01.9 | Reused model/E, per-invocation buffers, host-release option, addresses, analytical sizes and encoded/fused alternatives. |
| 02 / 02.1 | P1 packages, graph versus kernel inputs, native compile path, stage syntax through MEF and AsyncRT/CUDA execution. |
| 03–05 | Registered wrapper/closures, numerical overload and indexed reads/writes, optional dequantization branch. |

The recent explanation of the constant-only `gather.py` docstring example is
also included beside the actual graph insertion. A textual inventory found
all 85 call identifiers from the weight Q&A's fenced blocks and all 71 from
the gather guide's fenced blocks in the combined text; this supplements the
manual explanation review.

## Commands

Run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
```

## Results

- Full documentation verification passed: 295 complete sources, 7,475 local
  links, 2,524 rendered source links, and existing lesson/kernel coverage.
- Embedding checks passed: animation absent, all 15 section targets reveal
  their enclosing cells, exact authored tree preserved, no duplicate DOM IDs,
  nested gather/source navigation and direct fragments work offline.
- Widths 1440, 768, 390 and 320 px have no document overflow. Print visibility
  and JavaScript-disabled fallback passed. The desktop screenshot was inspected.
- Full browser regression passed: 260 animated source states across the other
  operation pages, 28 source readers, all 69 math-to-kernel destinations,
  tokenizer examples, playback/hover/legend controls and portable navigation.
- No browser page exceptions or external HTTP requests occurred.
- Final text additions were followed by a rebuild, full static verification
  and the focused embedding browser check.
- `embedding.html`: 92,780 bytes; combined standalone HTML: 57,829 bytes;
  shared combined article script: 51,869 bytes.
- All 786 generated files are below 100 KiB; largest file is 97,433 bytes.
- Screenshots and focused browser JSON report remain temporary artifacts in
  `/tmp`; no binary inspection artifacts are committed.
