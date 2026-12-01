# Llama-specific P1 package and implementation-file validation

Date: December 1, 2026. Documentation base: `d7cdb754d8`.
Technical source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model identity: `meta-llama/Llama-2-7b-hf`.
Execution scope: documentation/source inspection and offline CPU browser checks.
No model download, MAX compilation, package binary generation or GPU execution.

## Delivered reader

`link_htmls/llama_2_7b/build_startup.html#q7` links the focused package-preparation
guide; `q15` links its stage map and backend guide. Existing tree fragments,
animation controls, actor Details links and the original Q&A are preserved.
`startup_packages.html` also links both new companions.

- `startup_llama_kernels.html`: preparation order, package dependency graph,
  11 exact BUILD/source-input tables, full model-stage matrix, implementation
  chains, 6D KV buffers/payload/capacity and AsyncRT/driver boundaries.
  Its file map contains 71 Python, wrapper, numerical and support source files.
- `startup_llama_device_kernels.html`: actual projection M/N/K, prefill/decode
  dispatch gates, CPU/NVIDIA/AMD/Apple implementation files, precision/fusion,
  attention warp roles, workspace combination and encoded-weight alternatives.
  Its file map contains 43 selectable implementation files.
- `startup_llama_kernels.json`: 114 unique source files, exact entries,
  one-line roles, owning package, branch, SHA-256 and 20 literal caller/import
  edges. Eleven `startup_prepared_<package>.json` files list all 527 Mojo source
  inputs of those reusable default package libraries. These are package inputs,
  not a claim that every listed file is active in this Llama graph.

## SOURCE findings and boundaries

The ordinary unquantized Llama path uses `StackedLinear`: separate checkpoint
Q/K/V matrices are concatenated for one `mo.matmul`, followed by the separate
RoPE/split/cache-store operation and cached attention. The plain registered
cache-aware fused-QKV family is explained as a selectable alternative, not
as proof that the current ordinary graph emits it.

The unquantized `MLP` eligibility guard joins gate/up projection weights even
when the checkpoint's `stacked_mlp` flag is false. Decoder RMSNorm delegates to
`builtin_kernels/rowwise_normalization.mojo` and `algorithm.rowwise`; the
separate `nn/normalization.mojo` is identified as a sampling dependency.
Last-row selection precedes final norm/head for ordinary next-token logits.
CPU/GPU sampling is a separate compiled graph; the GPU source reaches
`nn.topk` → `nn.sampling` → `topk_fi` with `from_logits=True`, plus applicable
cooperative row support. Distribution-output cluster alternatives have their
own gate.

For FA4 workspace split-K, the source stores locally normalized output
partials and FP32 log2-LSE values. The displayed combine formula uses
`exp2/log2` in the producer's domain. Warp-role source files are distinguished
from independent launches. Llama's 128-wide heads do not use the deep-head
256/512 carveout. Exact compiled variants, peak memory and traffic require
compiler/runtime evidence beyond this source walkthrough.

The saved FP16 checkpoint acceptance gate remains explicit. Downstream source
chains assume compatible resolved unquantized weights. KV examples use two
bytes per element, 32 layers, 32 K/V heads and head width 128: 0.5 MiB per valid
token, 256 MiB at 512 tokens; page-size-128 request capacity changes from four
to five pages when the 513th token is appended. Capacity is distinguished from
payload and from a fresh allocator call.

## CPU-RUN checks

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/tmp/max-os-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_startup_browser.cjs
NODE_PATH=/tmp/max-os-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_browser.cjs --navigation-only
git diff --check
```

Static verification: 26 lessons, 31 routes, 204 states, 1,019 author anchors,
1,930 rendered source links, 4,353 local links and 270 complete sources.
269 sources match the exact Git revision; the existing LLVM snapshot matches
its tracked saved input. Package input file lists are independently compared
with `git ls-tree` at the pinned revision; every mapped Mojo file belongs to
its real owning library's source input. Twenty actual source caller/import
edges are checked. All 11 original transcript answers remain byte-exact.

Chromium 156.0.8078.4, Node v22.11.0, Playwright 1.64.1; real `file://` browsing
with network disabled:

- All 114 file links open their exact source entries; StackedLinear expands
  to its full unchanged source. The P1 link and companion navigation work.
- Existing 12 tree explanations, both startup routes, actor states, Reset and
  live Play/Pause pass; the FP16 route stops before S1.
- All 26 general package rows and all 548 registered inventory entries render;
  source links from all 23 module guides work.
- Both new guides, internal table scrolling and a source card fit 390px.
  The source chains, ASCII diagrams and file tables remain readable without
  JavaScript and in print. No page errors or external requests were observed.
- Parent InferenceSession navigation, lesson selector, coverage navigation and
  offline source explorer/history/search pass.

Rendered overview, QKV/RoPE chain, wrapper file table and mobile attention
dispatch were visually reviewed; screenshots remain temporary `/tmp` files.

File sizes: startup reader 81,417 bytes; stage/file guide 84,527 bytes; device
guide 44,510 bytes. The generated reader family contains 691 files totaling
13,874,977 bytes; the largest individual file is 89,395 bytes. Every generated
file is below 100 KiB. No weights, PDFs, MEFs or large binary assets were added.
The unrelated untracked `codex_repair.sh` is preserved outside this change.
