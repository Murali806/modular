# Combined decoder call-stack page

## Reading contract

- One static HTML page at `link_htmls/llama_2_7b/full_call_stack.html`.
- Link it inside the architecture ledger's **Explore this stage** header.
- Keep the complete existing section-00 text, links and highlights for
  tokenizer, embedding, RMSNorm, QKV, RoPE, KV, attention, softmax and gate product.
- Namespace copied IDs and repair local/source links. Do not rewrite their
  prose or remove repeated phase explanations. Reuse the RMSNorm tree at each
  actual norm site, with a short site-specific weight/shape note.
- Where an older page has no section 00, retain its source-order walkthrough
  and add a full connected tree for that architecture row.
- All 23 rows have their own fragment. Their mathematical numbering does not
  imply 23 independent kernel launches.
- Preserve three already-pending section-00 trees (KV, softmax, gate product)
  in small authoring fragments. This makes regeneration independent of those
  unrelated stage-guide changes being committed.

## Added depth

0. Objects: pipeline wrapper versus Python Llama3 versus compiled Model; the
   full layer hierarchy, self binding at child calls, declaration/value/graph
   dictionaries, GraphSpec, Graph internals, and ownership versus dataflow.
1. Setup and memory: checkpoint mapping → loader views → named registry →
   weight declarations → symbolic external references → INIT device storage.
2. Compilation: RMO → MO → MAP → MOGG → MGP → Mojo/MEF; shapes, accesses,
   fusion constraints, destination passing, buffer reuse, hoisting and chains.
3. Runtime: model execute → MEF operands → AsyncValues → host callable →
   DeviceContext → device entry → completion/readback.
4. RoPE/KV: coefficient/pair coordinates, cache selectors, page addresses,
   exact elementwise entry, SIMD/thread mapping and mutable dependencies.
5. Attention: selected NVIDIA FA2 prefill; QK/online softmax/PV as one tiled
   computation; visible-token examples, row statistics, corrections, waits,
   stores and merge. Keep other-target/decode boundaries explicit.
6. FFN and residuals: gate/up join, SiLU/product, down projection, preserved
   residual, optional compiler fusion; full-size M/N/K examples and dispatch.
7. Tail: last-row gather → separate final gamma → untied head → cast → sampler
   → tracked device-to-host copy → safe NumPy read → response/detokenization.

## PDF teaching references

Use the GEX Overview's operation/access/call/buffer progression (PDF pp. 9–24)
and its AsyncValue/MEF/DeviceContext diagrams (pp. 38–55). Use the Framework
deck's separation of graph values from device buffers and the token-journey
deck's host/device sequence. Source links remain authoritative for this
checkout; diagrams are not captured IR, launch traces or measured GPU results.

## Visual contract

Pink: graph construction. Violet: compiler rewrites and types. Amber: ownership,
allocation and transfers. Sky blue: kernel enqueue/function and device work.
Mint: synchronization/dependencies. Green: stored results and host readback.
Provide labels as well as colours; readable in dark/light/Codex themes.

## Validation

- Exact imported text and original highlight preservation.
- All architecture stages, sections, source anchors, PDFs and assets resolve.
- Deep links open their enclosing native details; offline/no-JS readability.
- Desktop/mobile containment, three themes and screenshot inspection.
- Focused arithmetic checks for RoPE coordinates, KV pages, online attention,
  FFN dimensions and host/device byte counts.
- Preserve unrelated pending files and all original implementation files.
