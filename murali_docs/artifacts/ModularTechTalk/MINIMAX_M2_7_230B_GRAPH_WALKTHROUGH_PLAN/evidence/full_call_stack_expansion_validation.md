# MiniMax full call tree: source-depth expansion

Date: 1 January 2027.

SOURCE revision: `6effe9dbc502b0d4d83b214c72fe2ed549c1a2d7`.
Model: `MiniMaxAI/MiniMax-M2.7`.
Checkpoint revision: `0a6536713b0b03f3be97494e5cf8d22f668a3164`.
Recipe: `max/python/max/pipelines/architectures/minimax_m2/recipes/minimax_m2_8x_b200.yaml`.
The example follows eight B200 ranks, DP attention, EP experts and FP8 weights;
its global 512-token prefill comprises eight requests with 64 tokens each.

## What changed

The reader remains one connected lifecycle tree. Detailed teaching branches
and selected source routines expand beneath their owning lifecycle nodes.
Source links open the complete file at the relevant line; comments retain
watch values, object/buffer diagrams and arithmetic examples beside the calls.

| Artifact | Previous reader | Expanded reader |
| --- | ---: | ---: |
| `full_call_stack.html` bytes | 171,169 | 2,042,416 |
| Connected entries | 526 | 5,605 |
| Expandable comment cells | 42 | 203 |
| Deliberately expanded source routines | — | 145 |
| Source links in the full tree | — | 4,639 |

The Llama reference is 1,883,600 bytes. File size is a coverage sanity check,
not proof of quality: the MiniMax entries include individual assignments,
guards, loops and calls, so their count is not directly comparable with the
Llama reader's differently authored nodes. This expansion uses substantive
source steps and examples, not repeated whole-file blobs or padding.

The two deep readers together have 4,768 exact source anchors and 79 offline
source snapshots. The mathematical reader remains linked and functional.

## Coverage within the same tree

| Phase | Expanded content | Descendant entries |
| --- | --- | ---: |
| Startup | Tokenizer/configuration; mapped checkpoint Buffers and name adaptation; every norm, projection, router and expert weight family; Module ownership; DP/EP/vocabulary sharding; KV and EP resources | 592 |
| Graph trace | GraphSpec and inputs; external weight identity/placement; embedding; complete decoder residual paths; QKV/scales; whole-projection Q/K norms; partial RoPE; GQA; routing, dispatch, experts, combine; final norm/head | 967 |
| Compile | RMO/MO legalization and SSA replacement; MAP accessors/fusion; MOGG ABI; MGP storage, lifetime and invariant motion; generated Mojo/JIT; MEF/AsyncValue boundaries | 234 |
| Initialization | Concrete registry binding, device preparation and reusable resources | 74 |
| Request/host | Tokenization, request packing, exact input flattening and compiled invocation | 111 |
| Device | Gather/index callbacks, GPU traversal and collective launches; row reductions; QKV scratch/epilogue; K-cache norm and RoPE callbacks; SM100 attention roles; top-eight router; peer dispatch/publication; grouped FP8 descriptors, shared/TMEM pipelines, chunks, quantization and weighted combine; output head | 3,437 |
| Sampling/return | Separate sampler graph, selected-ID readback, incremental detokenization and next-token cache state | 144 |

`expanded_routine_inventory.json` records each selected routine's original
file, definition line and extracted statement count. Source guards remain
visible; the page does not claim that all alternative branches run together.
Imports, docstrings and unrelated source-file bodies are not pasted into the
tree. The complete definitions remain available through the source viewer.

## Source-review corrections

- Safetensor lookup uses the original checkpoint key. The adapter subsequently
  stores WeightData under the MAX key; Module loading unwraps its Buffer for
  `_weight_values`, and GraphSpec receives the concrete registry.
- Loader `data → _load_tensor` and compiled `execute → inputs.buffers` expansions
  sit beneath their actual callers. Pipeline methods are explained separately
  from construction; their execution is not attributed to `__init__`.
- Attention's staged exponentials are distinguished from final normalized
  probabilities. Tile-local normalization followed by addition would be wrong;
  running maxima, denominators and numerator corrections preserve the result.
- The SM100 role diagram distinguishes initial setup roles from steady-state
  load/MMA/softmax/correction roles. One-Q/two-Q and partition guards remain
  explicit; the diagram is not a measured dispatch result.
- Shared-memory diagrams distinguish one CTA allocation, typed pointer offsets,
  reusable input slots and the longer-lived TMEM output accumulators. The
  24,848-byte input-stage term includes two input-pipeline barriers; output
  staging and other bookkeeping have additional storage.
- Dense QKV FP8 and grouped expert FP8 use different dispatchers. A fused graph
  operation can submit more than one device entry.
- The embedding example distinguishes the vocabulary owner from the request's
  DP owner: token ID25011 is supplied by vocabulary rank1, then global row197
  becomes local row5 on DP rank3. The elementwise dispatch and gather callback
  are expanded through their actual GPU entry, with guarded launch choices.

## CPU-RUN verification

Run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/deep_build.py
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_deep_math.py
TMPDIR=/local/mnt/workspace/minimax_expansion \
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules \
node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_deep_readers.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler AsyncRT
```

Results:

- Pinned shapes, byte counts, partial RoPE, online softmax and routing/combine
  arithmetic pass. All 79 captured source hashes equal the original files.
- The 5,605-entry inventory has one root, unique identifiers and valid parents.
  Every one of the 145 routine nodes has source and watch links.
- Chromium passes at 1440, 820 and 390 pixels. Deep comments opened during the
  test remain inside the viewport; wide ASCII diagrams scroll within their own
  cells. Every depth has a distinct visible connector colour in each theme.
- Jump/find/comment controls, theme switching, both architecture entry links,
  all 4,768 source anchors and the offline line viewer pass. No JavaScript
  exceptions were observed. The mathematical reader's steppers still work.
- Desktop and phone screenshots of the expanded GEMM comments, plus the
  attention-role diagram, were visually inspected. Screenshots remain scratch
  evidence and are not committed binaries.
- A second generation produced identical hashes for all 86 checked HTML,
  inventory, source-link and source-snapshot artifacts.
- `git diff --check` passed. No original MAX, Mojo, GraphCompiler or AsyncRT
  implementation files have pending modifications. Unrelated documentation
  edits are preserved and excluded from this expansion's commit.

## GPU-LAB boundary

No weights were downloaded, no MAX model was compiled, and no GPU inference,
occupancy or timing measurement was performed. Configurations and launch
branches are SOURCE evidence; numerical token/routing examples are teaching
examples. The illustrated three-slot ring is explicitly not the selected
kernel's measured stage count.
