# Embedding fusion and subsequent compiler stages

- Date: 2026-12-14.
- Documentation base: `bbdce6fe29`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, single-device, ordinary unquantized
  embedding; BF16 is an illustrative compatible resolved dtype.
- Device: CPU host; offline Chromium 156.0.8078.4.
- Evidence: `SOURCE` for implementation/legality; `TEST` labels explicitly
  describe checked-in compiler test expectations, not tests executed here.
  `CPU-RUN` covers documentation generation, browser checks and arithmetic.
- No model compilation or GPU execution was performed; `mo-opt` was not on
  PATH. Exact model fusion, allocations and GPU launch counts remain unmeasured.

## Source review and teaching changes

Section 0.0 now describes fusion status, inputs, outputs and storage through
MAP, MOGG, MGP, specialization, machine-code generation, MEF, INIT and EXECUTE.

- `FuseKernels.cpp`: ordered fusion rounds and iterator-count stop condition.
- `PrologueFuser.cpp` and `prologue_fusion.mlir`: sole-use elementwise input
  fusion, including `gather(A+B, IDs)` and a negative multi-use fixture.
- `OutputFusion.cpp`, `EpilogueFuser.cpp` and `epilogue_fusion.mlir`: output
  legality and projection-plus-add mechanics. The gather-plus-scale example
  is conditional and explicitly changes the usual multiplier from 1 to 2.
- Transformer call sites: ordinary X feeds both normalization/attention and
  the residual, constraining removal of its storage.
- `ConformCallOperands.cpp`: an advertised plain overload is selected only
  for pass-through outputs; useful epilogue arithmetic must remain.
- `SequenceFusion.cpp` and `RegionFusion.cpp`: compatible host routine
  grouping, dependency preservation and outward results. Fewer routine
  boundaries do not establish fewer device launches.
- The tree distinguishes outlining, memory reuse, identical-function merging
  and code inlining from graph arithmetic fusion.

The ordinary embedding geometry remains E[32000,4096], IDs[N], X[N,4096].
Worked examples use N=512 or N=1, with only small coordinate slices printed.
Illustrative values and hypothetical extra operations are clearly identified.

## Small files and complete reader behavior

Store the startup and compiler halves separately, appending the compiler
lines synchronously into the same code block before source-link hydration.
Both `embedding.html` and the standalone combined page show the entire tree.
JavaScript-disabled readers follow a static continuation link; concatenating
the two static trees exactly reproduces the authoring text.

- Standalone startup/full-reader page: 57,145 bytes.
- Static compiler continuation: 67,289 bytes.
- Shared startup script: 53,342 bytes.
- Shared compiler script: 60,707 bytes.
- All 795 generated files stay below 100 KiB; largest is 99,645 bytes.

## Verification

Commands run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
python3 - <<'PY'
a = [.25, -.5, 1.5]
b = [.75, .5, -.5]
assert [x+y for x,y in zip(a,b)] == [1,0,1]
assert [2*x for x in a] == [.5,-1,3]
assert 5 + (-1) == 4
assert 512*4096*2 == 4*1024**2
assert 1*4096*2 == 8*1024
assert 32000*4096*2 == 250*1024**2
print('PASS: illustrative fusion values and full-dimension BF16 buffer arithmetic.')
PY
```

- PASS: 302 complete source files with pinned provenance and 7,884 local links.
- PASS: all 371 tree source links (192 parents, 179 leaves) open the exact
  source line; links remain bold blue and numbered section destinations work.
- PASS: embedded/standalone text equality, mobile widths, print, full static
  fallback text and links, and no browser errors or network requests.
- PASS: example arithmetic and logical memory-size calculations.
- Preserved unrelated untracked `codex_repair.sh`.
