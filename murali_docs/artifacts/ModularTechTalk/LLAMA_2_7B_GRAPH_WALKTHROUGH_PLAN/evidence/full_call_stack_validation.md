# One connected Llama call-stack reader

Date: December 31, 2026. Documentation baseline: `d2fcd744af`.

SOURCE: one-device BF16 Llama 2 7B example: T=512, D=4096, 32 query/KV
heads × 128 channels, FFN width 11008 and vocabulary 32000. The A100 generic
GEMM configuration and FA2 tile sizes are teaching examples, not measured
launches.

The page now contains **one connected tree**, with 1,232 call nodes and all 23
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

The lifecycle expansion follows the attention output matrix, both block
gamma vectors, gate/up/down matrices, final gamma and untied LM head through
object construction, mapped checkpoint values, named graph resources,
tracing, compiler passes, INIT and device execution. The RoPE helper and
generated coefficient graph are separate from learned weights. The tree
distinguishes the two norms inside each block from the final model norm;
there is no extra third post-FFN norm inside a block.

At each shared compiler boundary, the new branches explain these operations
in MO, MAP, MOGG, MGP, Mojo emission/JIT and MEF. They cover accessor contracts,
possible fusion, retained residuals, buffer sizes/lifetimes, invariant weight
preparation, mutable KV dependencies and output readiness. Runtime adds the
FFN GEMM/chunk/warp pipeline, SiLU/up pairing, down projection, final gather,
final norm, conditional head GEMV path and required BF16-to-FP32 cast.

The additional authoring content is in `full_call_stack_lifecycle.md` and its
grafting helper. Repeated callback source anchors can be scoped to their
owning definition. This keeps RMSNorm callback links inside ReduceRMSNorm and
the head dispatch link inside the intended GEMV dispatcher.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/full_call_stack.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_full_call_stack.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler MLRT AsyncRT
```

CPU-RUN: PASS. Exactly one tree, one root and valid acyclic parent paths for
all 1,232 calls. Setup precedes graph preparation, compiler, INIT, request,
decoder stages, sampler and host result. All 23 stage anchors occur in order.
Norm/RoPE/attention/FFN operations sit under the decoder block; the sampler
is a separate execution after decoder output. Existing sky-blue, pink and
red highlights remain, alongside compiler/memory/launch/sync highlights.

CPU-RUN: PASS. Lifecycle coverage checks find every added construction,
trace, compiler, INIT and runtime branch under its owning call. All eight
previously abbreviated weight-name groups are present in the loading
registry. Weight names, gamma views, compiler passes, enqueue calls and
synchronization/store operations have the expected highlights. Scoped source
links resolve to the intended constructor or kernel callback.

CPU-RUN: PASS. The generated HTML is 1,842,516 bytes. All 1,334 local
links/assets/fragments resolve, including source-reader deep links. The 145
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

CPU-RUN: PASS. Learned-tensor accounting gives 65 gamma declarations and
291 learned tensors for this separate-weight, untied example. Additional
checks cover 86 MiB per FFN matrix, 172 MiB joined gate/up weights, 21.5 MiB
joined activations, 10.75 MiB SiLU/up activations, 8 KiB gamma/last-row buffers,
62.5 KiB BF16 head output and 125 KiB FP32 logits for B=1.

CPU-RUN: PASS. Each of the 28 connector levels has a distinct colour in
dark, light and Codex themes. All 13,426 vertical segments and 1,231 elbows
retain their level's colour, including beside expanded comments. The
previously validated connector CSS is unchanged. The expanded page has
81 attached Comment cells and stays within the 2 MiB HTML limit.

Visual review: MLP and norm constructors, joined FFN trace and watch diagram,
MAP/accessor lowering, INIT resources, post-attention norm and vocabulary head.
Rails continue beside the expanded content. Final session-local screenshots
are under `/local/mnt/workspace/.codex-tmp-q-compile/full-call-stack-b9H9BE`.

SOURCE references: GEX PDF pp. 9–24 and 38–55; MAX Framework pp. 6–21 and 48–49;
Token execution across the MAX stack pp. 31–47; Kernel Tech Talk pp. 12–17.
These are source-based teaching diagrams. No inference, GPU benchmark or
captured-IR result is claimed.

Git scope: this update includes only the combined reader HTML/inventory,
its lifecycle authoring/grafting code, highlight/source-link generator,
plan, validator and this evidence. SHA-256 checks confirm all 34 unrelated
baseline files are unchanged. Other pending documentation remains outside
the commit. No original implementation directory changed.
