# RMSNorm combined call stack

- Date: December 15, 2026; documentation base: `d17a3c3841`.
- Source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf` geometry through the shared
  `Llama3` implementation, one device, safetensors, ordinary floating-point
  RMSNorm and `LAST_TOKEN` logits. Other output modes are identified separately.
- Evidence: `SOURCE` for implementation relationships; `CPU-RUN` for
  documentation tooling, independent arithmetic and browser validation.
- No MAX model run, Mojo compilation, GPU execution or performance measurement.
  Signatures, IR and the synthetic 4096-channel numerical example are explanatory,
  not captured compiler output or new standalone Mojo programs.

`kernels/rmsnorm.html` now has an open-by-default **0.0 · Full combined call
stack · RMSNorm** cell immediately before step 01, following embedding's
combined-tree style. Seven phase links navigate packages, startup/weights,
graph recording, compilation/INIT, runtime execution, Mojo/math and lifetimes.
The complete article is static HTML and remains available without JavaScript.

The tree covers:

- The 65 separate gamma declarations, checkpoint-name adaptation, mapped Buffer
  views, state-dict association and initialization registry.
- Actual transformer callers, final selected-row normalization, graph weight
  registration, gamma cast/placement and `mo.reduce.rms_norm` emission.
- The conditional residual-add fusion, including both normalized output and
  the carried residual, plus MAP fusion and explicit buffer planning.
- Host/device setup, AsyncRT readiness, implementation entry points and the
  distinction between host submission and device completion.
- Static width, fused reader/writer interfaces, CPU/GPU launch selection,
  accumulation precision, participant strips, reduction joining, inverse RMS,
  gamma indexing and Llama's explicit cast-before-multiply behavior.
- Operation-local row caching versus the KV cache, residual buffer lifetimes,
  trained-weight reuse and two-byte logical payload examples.

Function parents and leaves have 144 bold blue source links, exact-line
tooltips and the existing source cards. Links to steps 01–05 open the matching
details cells. The existing five-step animation and connected readers are
preserved. The generator resolves every source marker and rejects unlinked
structural tree nodes or missing phase/section markers.

Three complete pinned source files were added to the offline catalog:
`max/python/max/graph/ops/rms_norm.py`,
`GraphCompiler/lib/MODialect/Patterns/Fusion.cpp` and
`Mojo/stdlib/std/utils/numerics.mojo`. They use 11 small source chunks.

Commands run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/llama-rmsnorm-review/check.cjs
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/llama-rmsnorm-review/screenshots.cjs
git diff --check
```

Results:

- PASS: 309 complete sources with pinned provenance (308 Git blobs, one saved
  snapshot); 8,639 local links and nine existing optional reading links.
- PASS: all 144 new source links clicked in offline Chromium 156.0.8078.4;
  displayed target lines checked against complete source text. Tooltips and
  bold blue styling checked on every new source link.
- PASS: section position, open default, keyboard Enter, seven phase links,
  all five numbered step links and fragment navigation.
- PASS: all ten animation states (five each for prefill/decode), actual X/Y
  dimensions, unchanged gamma dimensions, Back/Reset and Play/Pause controls.
- PASS: 1440-, 768-, 390- and 320-pixel viewports without document overflow;
  long diagrams scroll inside their code block.
- PASS: the complete tree with JavaScript disabled; print expands a collapsed
  cell and wraps the diagram. No browser errors or HTTP(S) resource requests.
- PASS: 11 independent integer/geometry checks and three real-arithmetic
  checks for payloads, final-row selection, the 4096-element synthetic row and
  complete/nonoverlapping coverage of the illustrative participant mapping.
  These checks do not execute the Mojo implementation.
- PASS: `rmsnorm.html` is 90,046 bytes (about 88 KiB). All 818 generated files
  remain below 100 KiB; the largest is the source manifest at 102,057 bytes.
- Fresh desktop/mobile screenshots were visually inspected from
  `/tmp/llama-rmsnorm-review/`; no screenshots or other binaries are committed.
- Preserved unrelated untracked `codex_repair.sh`.

Temporary browser, arithmetic and full-validator reports are in
`/tmp/llama-rmsnorm-review/`.
