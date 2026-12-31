# One connected Llama decoder call tree

## Reading contract

- One static page: `link_htmls/llama_2_7b/full_call_stack.html`, already linked
  in the architecture table's **Explore this stage** header.
- One continuously connected tree. No stage grid, separate stage chapters,
  or repeated full model lifecycles for the architecture rows.
- The tree is visible by default. Native expandable **Comment** cells hold
  diagrams, watch tables and supplementary explanations at the matching call.
- A compact header links the shared setup, graph preparation, compiler,
  runtime and host-result calls. Source links open separately.

## Shared structure

1. Package registration and tokenizer/model startup.
2. Python Llama3 construction: embedding, 32 blocks, attention/MLP/two norms
   per block, final norm and untied vocabulary head. Show each `self` and
   Module dictionary at the appropriate constructor/load call.
3. The same startup owns GraphSpec tracing of the complete decoder.
   Preserve the detailed embedding, norm, QKV and RoPE graph subtrees;
   continue through attention, residuals, FFN and logits.
4. One decoder compilation/INIT path. Graft each retained worked transformation
   under its owning MO/MAP/MOGG/MGP/JIT pass, with strong highlights for IR
   rewrites, accessor contracts, destination storage, chains and code emission.
5. Cache-manager and sampler-model setup: distinct state/compiled graphs owned
   by the same serving pipeline. The sampler uses the already-explained
   trace/compile/INIT boundaries with its own inputs and operations.
6. Request tokenization → staging → worker → decoder engine execution.
   The MEF executor schedules many ready primitives. Show the common
   `mgp_generic_execute` mechanism once, then the complete tensor/dependency
   order across those primitives; do not suggest one host invocation runs all
   decoder adapters synchronously.
7. Host launch → device entry → numerical work → device store at each operation.
   Place the full QKV Sec 06-C / Sec 07–08 GPU pipeline beneath its one enqueue.
   Keep RoPE and K/V stores together, and QK/softmax/PV inside the same selected
   attention kernel. Continue into output projection, residuals, FFN and tail.
8. Sampling graph → generated token buffer → tracked host staging copy →
   safe NumPy read → response detokenization → next execution with retained KV.

## Content reuse

- `full_call_stack_tree.py` parses the existing source-linked ASCII subtrees
  into parent/child nodes, then grafts them into the common lifecycle.
- `full_call_stack_branches.md` expands the later decoder operations and the
  RoPE/cache callees. `full_call_stack.md` supplies attached comment content.
- `full_call_stack_lifecycle.md` and its grafting helper expand the same later
  operations at every lifecycle boundary. They keep the existing stage IDs and
  comments while extending construction, tracing, compiler passes and runtime.
- Source markers can use `declaration >> needle` to link repeated callback
  names inside the intended adapter, rather than another occurrence in the file.
- The QKV GPU subtree and watch diagrams reuse the checked source catalogue
  from the algorithm page. They remain labelled illustrative A100 geometry.
- Keep source links and existing pink/sky-blue/red highlights. Rebase IDs;
  redirect legacy links whose section was merged to their original guide.
- Keep the existing small snapshots of already-pending KV/softmax/gate guides;
  do not modify those original guides or their uncommitted edits.

## Complete parameter and operation coverage

- Startup: all nine learned tensors per block, both independent norm objects,
  attention output projection, gate/down/up constructor order, final norm and
  untied vocabulary head. Show mapped Buffer ownership and the full-name
  registry, including the separate checkpoint-stacking and graph-joining choices.
- Graph preparation: RoPE coefficient construction, WO placement, post-attention
  gamma registration/transfer, joined gate/up matmul and split, SiLU/multiply,
  down projection and retained residual, last-row gather, final norm/head/cast.
- Compilation: attach these operators to each shared MO, MAP, MOGG, MGP,
  emission/JIT and MEF pass. Explain accessor contracts, possible fusion,
  invariant parameter preparation, destination storage, chains and last uses.
- INIT: follow every missing parameter through registry lookup, device
  allocation/copy and retained resources. Distinguish full learned matrices,
  request activations and the per-block shared staging allocation.
- Execution: expand both norms, gate/up GEMM, matching SiLU/up elements, down
  GEMM, residual, gather, final norm, conditional GEMV/head path and FP32 cast.
  Keep the sampler's trace/compile/INIT separate from the decoder's graph.
- Preserve all earlier detailed subtrees and coloured connector levels. Add
  weight-name, compiler-pass, enqueue, synchronization and store highlights.

## Visual and evidence contract

- Pink: symbolic graph operations. Violet: compiler representation changes.
  Amber: ownership/allocation/transfers. Sky blue: kernel enqueue/device entry.
  Mint: dependencies/synchronization. Green: stores/host readback.
- Connector rails continue alongside both closed and expanded comment cells.
- Dark/light/Codex themes; horizontal containment on narrow screens; complete
  call tree and usable native comments without JavaScript.
- GEX pp. 9–24: operation → accessor → typed call → destination buffer.
  GEX pp. 38–55: AsyncValue, MEF readiness and DeviceContext.
- Diagrams describe repository source. No measured launch, captured IR or
  GPU inference claim.

## Validation

- Exactly one tree; one root; all calls have valid, acyclic parent paths.
- All 23 stage anchors occur in decoder/request order within that tree.
- Compilation is owned by setup; runtime is owned by the request; kernel bodies
  follow their host enqueues; sampling is separate from decoder execution.
- Comments stay attached to calls; closing comments leaves the tree visible.
- Resolve local links/PDFs/source lines; verify source snapshots and excerpts.
- Check themes/contrast, deep links, desktop/mobile containment and no-JS use.
- Verify full-size memory arithmetic, tile/warp coordinates, KV addresses and
  online-softmax correction against the dense calculation.
- Hash-check all pre-existing pending files and confirm no original
  implementation directory changes. Commit/push only this correction.
