# One connected Llama call-stack reader

Date: December 31, 2026. Documentation baseline: `ea6a31f3d4`.

SOURCE: one-device BF16 Llama 2 7B example: T=512, D=4096, 32 query/KV
heads ×128 channels, FFN width11008 and vocabulary32000. The A100 generic
GEMM configuration and FA2 tile sizes are teaching examples, not measured
launches.

The page now contains **one connected tree**, with 995 call nodes and all 23
architecture stage anchors. It has no per-stage chapters or stage grid.
Startup owns decoder trace/compile/INIT. The request owns staging and engine
execution. MEF scheduling and its common host adapter mechanism lead to the
full decoder tensor/dependency order; one `mgp_generic_execute` invocation is
not presented as executing all operations. Sampler setup/execution is shown
as its own compiled graph within the same pipeline lifecycle.

Detailed embedding, RMSNorm, QKV, tokenizer, RoPE and attention source subtrees
are grafted at their actual lifecycle positions. The QKV Sec 06-C / Sec 07–08
GPU pipeline appears beneath its one kernel enqueue. RoPE's callback is
beneath `_GridStrideKernel.__call__`; it expands Q/K pair arithmetic and
paged K/V stores. Later branches explain FFN, residuals, last-row selection,
final norm/head, sampling and tracked host readback. Diagrams and watch
variables are attached native Comment cells; closing them leaves the full
call tree visible.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/full_call_stack.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_full_call_stack.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler MLRT AsyncRT
```

CPU-RUN: PASS. Exactly one tree, one root and valid acyclic parent paths for
all 995 calls. Setup precedes graph preparation, compiler, INIT, request,
decoder stages, sampler and host result. All 23 stage anchors occur in order.
Norm/RoPE/attention/FFN operations sit under the decoder block; the sampler
is a separate execution after decoder output. Existing sky-blue, pink and
red highlights remain, alongside compiler/memory/launch/sync highlights.

CPU-RUN: PASS. The generated HTML is 1,615,812 bytes. All 1,231 local
links/assets/fragments resolve, including source-reader deep links. The 140
referenced source snapshots match their SHA-256 hashes and available
repository source files. Three inline excerpts match their exact line spans.
The architecture's existing header link opens this page.

CPU-RUN: PASS. A second focused regeneration produces identical HTML, CSS,
JavaScript and inventory bytes.

CPU-RUN: PASS. Comment expansion/collapse, nested fragment reveal, theme
persistence and highlight contrast in dark/light/Codex themes. Viewports
1600/1000/390 have no document overflow. Native comments and the entire tree
work without JavaScript. No browser errors. Arithmetic checks cover weight
and output bytes, QKV/FFN grids and warp coordinates, KV page addresses and
dense-versus-online causal attention correction.

CPU-RUN: PASS. Each of the 28 connector levels has a distinct colour in
dark, light and Codex themes. All 11,748 vertical segments and 994 elbows
retain their level's colour, including beside expanded comments. Minimum
connector contrast against the tree background is 5.00:1, 3.34:1 and 5.87:1
respectively. Mobile containment and print contrast also pass. Connector
screenshots are under
`/local/mnt/workspace/.codex-tmp-q-compile/combined-call-stack/coloured-levels`.

Visual review: connected top-level tree, compiler, QKV, object comments and
FFN comments; rails continue beside the expanded content. Session-local
screenshots are under
`/local/mnt/workspace/.codex-tmp-q-compile/full-call-stack-BONxZm` and
`/local/mnt/workspace/.codex-tmp-q-compile/combined-call-stack`.

SOURCE references: GEX PDF pp. 9–24 and 38–55; MAX Framework pp. 6–21 and 48–49;
Token execution across the MAX stack pp. 31–47; Kernel Tech Talk pp. 12–17.
These are source-based teaching diagrams. No inference, GPU benchmark or
captured-IR result is claimed.

Git scope: this update includes only the combined reader HTML/CSS, its
connector generator and this evidence. Unrelated pending documentation stays
outside the commit. Two Minimax files changed independently during validation;
they were left untouched. No original implementation directory changed.
