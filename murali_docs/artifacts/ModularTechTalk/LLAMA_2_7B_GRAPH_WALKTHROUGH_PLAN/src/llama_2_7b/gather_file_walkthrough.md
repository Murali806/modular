**SOURCE · Read the wrapper first, then follow its numerical callee.**
[[file|max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo]]
connects graph operation names to typed Mojo implementations and shape functions.
This walkthrough follows the ordinary unquantized Llama embedding with
`E[32000,4096]`, then maps every other registration in the file.

**New to Mojo? Start with one question: which existing embedding value belongs
in this output position?** Read each branch as **WHAT → WHY → EXAMPLE**.
The dimensions stay at Llama size; the numerical values below are illustrative.

```text
An output position       An ID selects the source row       Copy that channel
      X[1,128]   ───────> IDs[1] = 42 ─────────────────────> E[42,128]
      X[1,128]   <────────────────────────────────────────── value, say 0.5

                 X[t,j] = E[IDs[t],j]
```

Three small companion readers unpack the same steps without assuming Mojo knowledge:
[1 · Syntax, ownership and callbacks](gather_mojo_basics.html) ·
[2 · Follow one value through execution](gather_mojo_execution.html) ·
[3 · Helpers and all 37 operations](gather_mojo_helpers.html).
Each has call trees, examples, source links and a route back here.
[Teaching sources: Modular and independent authors](gather_mojo_helpers.html#reading).

<h3 id="gather-file-a">A · Where this file sits</h3>

[Explain A: packaging, registration and when code runs](gather_mojo_basics.html#lifecycle).

```text
BUILD / GRAPH / EXECUTION — different lifecycle phases
├─ [[build|builtin_kernels package build]]
│  └─ make this registration module available in P1
│     This prepares reusable implementation code; it does not contain the trained E values.
│     WHY: reuse the same gather recipe with different model weights and token IDs.
├─ [[embedding|Embedding.__call__ → ops.gather(weight, indices, axis=0)]]
│  └─ [[graph|Python graph builder → mo.gather]]
│     IN: symbolic E and IDs; OUT: symbolic X with shape [T,4096].
│     WHY: describe the lookup so the compiler can plan it before request data arrives.
└─ compiler resolves [[registration|@extensibility.register("mo.gather")]]
   ├─ [[shape-registration|register_shape_function("mo.gather")]] → shape preparation when required
   │  IN: tensor dimensions + axis; OUT: output dimensions.
   │  WHY: determine output geometry without reading 131,072,000 embedding values.
   └─ [[execute|Gather.execute]] → compiled implementation invoked when the model executes
      IN: E/IDs readers, X writer and device context; OUT: selected embedding values.
      WHY: connect one graph operation name to the typed implementation that does its work.
      Registration and shape preparation are not calls that reread the checkpoint on each token.

          graph name                     this file                     numerical module
       +-------------+             +------------------+             +-------------------+
       |  mo.gather  | ----------> |  Gather.execute  | ----------> | nn.gather_scatter |
       +-------------+             +------------------+             |   gather(...)     |
                                   typed wrappers / callbacks       +-------------------+
                                                                             |
                                                                      elementwise work
```

The file's [[imports|kernel imports]] supply gather/scatter, indexing, view,
concat/split and tile implementations. Its [[contracts|extensibility imports]]
supply the graph-facing tensor contracts. `InputTensor`/`OutputTensor` describe
access to tensors; `MutableInputTensor` permits mutation. The fused variants
carry readers/writers that can include compiler-selected expressions.

<h3 id="gather-file-b">B · Two separate entry points for mo.gather</h3>

[Explain B: read the exact signature](gather_mojo_basics.html#signature) ·
[Callbacks and captures](gather_mojo_basics.html#callbacks) ·
[SIMD, alignment and rebind](gather_mojo_basics.html#lanes).

```text
SHAPE ENTRY — [[shape|gather_shape_fn[output_rank, axis](input, indices)]]
└─ [[shape-body|nn.gather_scatter.gather_shape(...)]]
   ├─ check output_rank = input_rank + indices_rank - 1
   │  WHY: one chosen input axis is replaced by the whole indices shape: 2 + 1 - 1 = 2 axes.
   ├─ normalize axis against input_rank
   └─ OUT: input_shape[:axis] + indices_shape + input_shape[axis+1:]
      Llama: [32000,4096], [T], axis=0 → [T,4096].
      Prefill T=512 → [512,4096]; decode T=1 → [1,4096].
      This computes dimensions from metadata; it does not gather trained E values.
      EXAMPLE: it returns the two dimensions [512,4096], not 2,097,152 output numbers.
      It is registered separately; Gather.execute does not directly call gather_shape_fn.

VALUE ENTRY — [[execute|Gather.execute[target, _trace_name, axis](output, input, indices, ctx)]]
├─ [...] parameters specialize the implementation
│  target: backend selection; axis: selected input dimension (0 for embedding).
│  _trace_name: accepted by the registration interface; this method body does not read it.
│  WHY [...]: types/width/backend can specialize code; token IDs remain runtime data.
├─ (...) arguments carry this invocation's tensor access and context
│  output: FusedOutputTensor → writer for X[T,4096], or an eligible fused output expression.
│  input:  FusedInputTensor[dtype=output.dtype,...] → reader for E[32000,4096].
│  indices: FusedInputTensor → integer IDs[T]; its dtype is passed independently.
│  ctx: DeviceContext → execution context used by the selected backend.
│  dtype and rank come from tensor types; shapes can include runtime dimensions.
│  @staticmethod needs no Gather instance; raises propagates validation/launch failures.
│  WHY dtype=output.dtype: copying E values must preserve their element type.
│  The trailing ... leaves other type parameters open; it does not mean missing code.
├─ [[input|define input_fn[width, element_alignment](coords)]]
│  └─ input._lambda_load(width, element_alignment; coords)
│     IN: source coordinates; OUT: SIMD[output.dtype,width] numerical values.
│     Plain embedding: read contiguous channels from E[row,j...].
│     {var input} captures the tensor wrapper in the callback; it does not clone E's payload.
│     WHY a callback: gather computes WHERE to read; this function supplies HOW to read.
│     EXAMPLE: coords=(42,128), width=4 → E[42,128:132], four adjacent channels.
│     The captured view does not own/extend the allocation; MAX retains the backing buffer.
├─ [[indices|define indices_fn[width](coords)]]
│  └─ indices._fused_load(width; coords)
│     IN: coordinates in IDs; OUT: integer index values.
│     The downstream gather requests width=1 for the selected ID.
│     WHY: one ID chooses the row for all channels in this vector group.
│     EXAMPLE: coords=(1), width=1 → [42]; this is an integer, not an embedding vector.
├─ [[output|define output_fn[width, element_alignment](coords, val)]]
│  └─ output._lambda_store(width, element_alignment; coords, rebind(val))
│     IN: output coordinates + loaded SIMD values; EFFECT: write through the output contract.
│     rebind reconciles the expected SIMD type; it is not numerical dtype conversion.
│     width is a vector lane count; it does not mean vocabulary size or hidden size.
│     WHY a writer callback: the same coordinate algorithm can feed a store or fused expression.
│     EXAMPLE: coords=(1,128), val=[0.5,-1,2,0.25] → X[1,128:132] gets those values.
│     Here width=4 is a teaching choice, not a measured GPU width or thread count.
└─ [[gather-call|gather[output.dtype, indices.dtype, target=target](...)]]
   ├─ [[axis|Axis(axis, input.rank)]] → validate/normalize the selected dimension
   │  Example: Axis(0,2)=0; Axis(-2,2)=0. This is an axis, not a token ID.
   │  WHY: normalize dimension choices once before constructing addresses.
   ├─ input.shape(), indices.shape(), output.shape() → [32000,4096], [T], [T,4096]
   └─ pass input_fn, indices_fn, output_fn and context=ctx to the callback overload
      Defining the three callbacks above prepares accessors; the callee invokes them for work items.
```

<h3 id="gather-file-c">C · Follow the numerical call and one real-sized coordinate</h3>

[Explain C: overloads, guards and dispatch](gather_mojo_execution.html#dispatch) ·
[Trace the coordinate arithmetic](gather_mojo_execution.html#coordinates) ·
[Understand fusion without assuming it happened](gather_mojo_execution.html#fusion).

```text
[[callbacks|nn.gather_scatter.gather(..., input_fn=..., indices_fn=..., output_fn=...)]]
└─ [[impl|_gather_impl(...)]]
   ├─ [[no-prefetch|has_prefetch=False; prefetch_fn=_no_prefetch]]
   │  This is the route selected by the graph wrapper's callback signature.
   ├─ [[guards|gather_guards(axis, input_shape, indices_shape, output_shape)]]
   │  WHY: output [512,4096] fits these inputs; [512,4095] fails the trailing-channel check.
   │  Check the axis and that indices replace exactly the gathered input dimension.
   │  Empty input/indices return without elementwise work after geometry validation.
   ├─ prepare CPU error slot and gather_elementwise_fn callback
   │  WHY: this elementwise callback cannot raise; a CPU slot reports errors after it returns.
   └─ [[elementwise|elementwise(..., Coord(output_shape), context)]]
      DO: choose backend execution over output coordinates.
      Last input axis → scalar width 1; otherwise request target SIMD width.
      Llama axis=0, input_rank=2 → the latter branch; backend/tails determine actual width.
      WHY: adjacent output channels read adjacent E channels; arbitrary last-axis IDs need scalar reads.
      The wrapper does not fix a CUDA block size or prove one launch per graph node.
      └─ [[coordinate|gather_elementwise_fn_wrapper(..., coords)]]
         ├─ form indices_index from the gathered part of output coordinates
         │  Llama output coords=(t,j) → indices_index=(t).
         │  WHY: token position chooses the ID; channel j must not become an index into IDs.
         ├─ [[load-index|data_index = indices_fn[1](indices_index)]]
         │  IN: t; OUT: q=IDs[t], the vocabulary row to read.
         ├─ [[normalize|_unsafe_normalize_neg_index(data_index, input_shape[axis])]]
         │  Generic gather: q<0 → q+32000; otherwise q unchanged.
         │  Example -1 → 31999; ordinary tokenizer IDs are already nonnegative.
         │  WHY: generic gather supports counting from the end; normalization alone is not validation.
         ├─ [[cpu-error|bounds check / CPU error_index_ptr / GPU safe debug assertion]]
         │  CPU records an invalid ID and reports it after elementwise execution.
         │  GPU uses the source's safe debug assertion; do not rely on invalid IDs as usable input.
         ├─ build data_indices by replacing the gathered axis
         │  Llama: output(t,j) → source(q,j). Other channel coordinates are preserved.
         │  WHY: replace the row, retain the channel: (1,128) → (42,128).
         ├─ [[load-value|data = input_fn[simd_width, element_alignment](data_indices)]]
         │  CALLS BACK into this file's input_fn → read selected E channels.
         └─ [[store-value|output_fn[simd_width, element_alignment](coords, data)]]
            CALLS BACK into this file's output_fn → write the matching X channels.
            WHY: return the value to the ORIGINAL output coordinate, not to row 42 in X.

ACTUAL LLAMA GEOMETRY — show one coordinate without shrinking the tensors
  E[32000,4096] retained on GPU       IDs[512]              X[512,4096]
  +--------------------------+     +-----------+        +---------------------+
  | row 42: 4096 channels     | <---| IDs[1]=42  |        | output row 1        |
  | ... E[42,128] ...         | ------ selected value -->| ... X[1,128] ...    |
  +--------------------------+     +-----------+        +---------------------+

  Example: t=1, j=128, IDs[1]=42, contiguous row-major BF16/FP16 buffers.
  source element offset = 42*4096+128 = 172160; byte offset = 344320.
  output element offset =  1*4096+128 =   4224; byte offset =   8448.
  A width-W callback can handle channels j...j+W-1 together where the backend permits.
  Formula: X[t,j] = E[IDs[t],j]. Pure gather performs no multiply-accumulate reduction.

  Prefill: IDs[512] → X[512,4096] = 4 MiB at 2 bytes/value.
  Decode:  IDs[1]   → X[1,4096]   = 8 KiB at 2 bytes/value.
  Retained E = 32000*4096*2 = 250 MiB; gather reads selected rows of this existing table.
```

The [[tensor-overload|separate TileTensor gather overload]] builds its own
callbacks and has a conditional software-prefetch path. The registered
`Gather.execute` shown here directly supplies callbacks and selects
`has_prefetch=False`. Output readers/writers also provide a place for eligible
compiler fusion: a plain writer stores `v`, while a hypothetical fused scale
writer stores `2*v`. That example illustrates the interface, not a claim that
normal Llama embedding performs that scale. See the
[compiler/fusion call tree](embedding.html#embedding-call-stack) and
[earlier embedding host-to-GPU initialization](embedding.html#embedding-gpu).

<h3 id="gather-file-d">D · File-local helpers and view behavior</h3>

[Explain D: shape buffers, compile-time loops and views](gather_mojo_helpers.html#helpers).

```text
HELPERS — callers choose these branches; this is not one sequential execution
├─ [[axis-static|check_axis_in_range[idx,dim_size]()]] / [[axis-runtime|check_axis_in_range[dim_size](idx)]]
│  Check -dim_size <= axis < dim_size; one overload takes a static axis, one a runtime value.
│  Scatter/concat/split use these helpers. Gather uses the imported Axis wrapper instead.
│  WHY two overloads: a graph attribute can be static; an axis supplied as data can vary at runtime.
├─ shape-vector validation
│  └─ [[check-shapes|_check_shape_indices(...)]]
│     └─ [[check-one|_check_shape_index(...)]] → normalize dimension position; assert bounds and uniqueness
│        WHY: two requests to remove the same axis would corrupt output-position bookkeeping.
├─ CPU shape-vector transforms
│  ├─ [[squeeze|_squeeze_shape(...)]] → skip removed positions; copy surviving dimension values
│  ├─ [[unsqueeze|_unsqueeze_shape(...)]] → insert 1 at listed positions; copy other dimensions
│  └─ [[listed|_is_shape_index_listed(...)]] → membership test after negative-position normalization
│     Example input VALUES [1,512,4096], remove=[0] → output VALUES [512,4096].
│     That output shape-vector buffer has shape [2]; it is not a [512,4096] activation.
│     WHY: shape arithmetic edits a tiny list of dimensions rather than the activation payload.
├─ GPU shape-vector transforms
│  ├─ [[squeeze-gpu|squeeze_shape_gpu(...)]] → enqueue [[squeeze-kernel|_squeeze_shape_kernel]]
│  ├─ [[unsqueeze-gpu|unsqueeze_shape_gpu(...)]] → enqueue [[unsqueeze-kernel|_unsqueeze_shape_kernel]]
│  └─ [[count|_count_listed_at_or_below(...)]] → count distinct listed positions for output addressing
│     Each thread scans the short index list; launch block size is 64 for these shape kernels.
│     Their launch geometry belongs to shape-vector helpers, not the embedding gather kernel.
│     WHY a GPU variant: operate where a dynamic shape buffer resides; do not assume CPU storage.
└─ [[view|input_view methods (example: StaticBroadcastTo.input_view)]]
   ├─ describe a pointer plus adjusted shape/strides/alignment
   │  broadcast: zero strides on expanded axes; transpose: reordered strides; slice: offset/step.
   │  WHY: metadata can express repeated/reordered access before allocating any copied payload.
   └─ execute methods can call view_copy_impl to materialize through the resulting view
      Compiler folding/fusion decides whether a separate materialization remains.
      A view description alone and a surviving view-copy operation have different storage effects.
```

<h3 id="gather-file-e">E · Every registered operation in this file</h3>

Each operation name links its registration; each `execute` label links its
method. A **SHAPE** line is included for every shape function registered in this
file. Those callbacks are separate entry points, not implicit calls from every
`execute` method. The body descriptions also flag wrappers whose direct
`execute` deliberately raises because another compiler path is expected.
Each **WHY + worked example** link opens that operation's explanation in the
[beginner operation reader](gather_mojo_helpers.html#operations).

REGISTRY_TREE

Use [[file|the complete pinned source]]
to follow any method beyond this map. The trees show source relationships and
conditional paths, not a captured GPU trace or a claim that all 37 operations
run for one Llama embedding.
