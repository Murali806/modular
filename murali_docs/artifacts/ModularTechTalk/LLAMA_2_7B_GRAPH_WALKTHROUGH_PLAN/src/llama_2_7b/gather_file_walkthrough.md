**SOURCE · Read the wrapper first, then follow its numerical callee.**
[[file|max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo]]
connects graph operation names to typed Mojo implementations and shape functions.
This walkthrough follows the ordinary unquantized Llama embedding with
`E[32000,4096]`, then maps every other registration in the file.

### A · Where this file sits

```text
BUILD / GRAPH / EXECUTION — different lifecycle phases
├─ [[build|builtin_kernels package build]]
│  └─ make this registration module available in P1
│     This prepares reusable implementation code; it does not contain the trained E values.
├─ [[embedding|Embedding.__call__ → ops.gather(weight, indices, axis=0)]]
│  └─ [[graph|Python graph builder → mo.gather]]
│     IN: symbolic E and IDs; OUT: symbolic X with shape [T,4096].
└─ compiler resolves [[registration|@extensibility.register("mo.gather")]]
   ├─ [[shape-registration|register_shape_function("mo.gather")]] → shape preparation when required
   │  IN: tensor dimensions + axis; OUT: output dimensions.
   └─ [[execute|Gather.execute]] → compiled implementation invoked when the model executes
      IN: E/IDs readers, X writer and device context; OUT: selected embedding values.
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

### B · Two separate entry points for mo.gather

```text
SHAPE ENTRY — [[shape|gather_shape_fn[output_rank, axis](input, indices)]]
└─ [[shape-body|nn.gather_scatter.gather_shape(...)]]
   ├─ check output_rank = input_rank + indices_rank - 1
   ├─ normalize axis against input_rank
   └─ OUT: input_shape[:axis] + indices_shape + input_shape[axis+1:]
      Llama: [32000,4096], [T], axis=0 → [T,4096].
      Prefill T=512 → [512,4096]; decode T=1 → [1,4096].
      This computes dimensions from metadata; it does not gather trained E values.
      It is registered separately; Gather.execute does not directly call gather_shape_fn.

VALUE ENTRY — [[execute|Gather.execute[target, _trace_name, axis](output, input, indices, ctx)]]
├─ [...] parameters specialize the implementation
│  target: backend selection; axis: selected input dimension (0 for embedding).
│  _trace_name: accepted by the registration interface; this method body does not read it.
├─ (...) arguments carry this invocation's tensor access and context
│  output: FusedOutputTensor → writer for X[T,4096], or an eligible fused output expression.
│  input:  FusedInputTensor[dtype=output.dtype,...] → reader for E[32000,4096].
│  indices: FusedInputTensor → integer IDs[T]; its dtype is passed independently.
│  ctx: DeviceContext → execution context used by the selected backend.
│  dtype and rank come from tensor types; shapes can include runtime dimensions.
│  @staticmethod needs no Gather instance; raises propagates validation/launch failures.
├─ [[input|define input_fn[width, element_alignment](coords)]]
│  └─ input._lambda_load(width, element_alignment; coords)
│     IN: source coordinates; OUT: SIMD[output.dtype,width] numerical values.
│     Plain embedding: read contiguous channels from E[row,j...].
│     {var input} captures the tensor wrapper in the callback; it does not clone E's payload.
├─ [[indices|define indices_fn[width](coords)]]
│  └─ indices._fused_load(width; coords)
│     IN: coordinates in IDs; OUT: integer index values.
│     The downstream gather requests width=1 for the selected ID.
├─ [[output|define output_fn[width, element_alignment](coords, val)]]
│  └─ output._lambda_store(width, element_alignment; coords, rebind(val))
│     IN: output coordinates + loaded SIMD values; EFFECT: write through the output contract.
│     rebind reconciles the expected SIMD type; it is not numerical dtype conversion.
│     width is a vector lane count; it does not mean vocabulary size or hidden size.
└─ [[gather-call|gather[output.dtype, indices.dtype, target=target](...)]]
   ├─ [[axis|Axis(axis, input.rank)]] → validate/normalize the selected dimension
   │  Example: Axis(0,2)=0; Axis(-2,2)=0. This is an axis, not a token ID.
   ├─ input.shape(), indices.shape(), output.shape() → [32000,4096], [T], [T,4096]
   └─ pass input_fn, indices_fn, output_fn and context=ctx to the callback overload
      Defining the three callbacks above prepares accessors; the callee invokes them for work items.
```

### C · Follow the numerical call and one real-sized coordinate

```text
[[callbacks|nn.gather_scatter.gather(..., input_fn=..., indices_fn=..., output_fn=...)]]
└─ [[impl|_gather_impl(...)]]
   ├─ [[no-prefetch|has_prefetch=False; prefetch_fn=_no_prefetch]]
   │  This is the route selected by the graph wrapper's callback signature.
   ├─ [[guards|gather_guards(axis, input_shape, indices_shape, output_shape)]]
   │  Check the axis and that indices replace exactly the gathered input dimension.
   │  Empty input/indices return without elementwise work after geometry validation.
   ├─ prepare CPU error slot and gather_elementwise_fn callback
   └─ [[elementwise|elementwise(..., Coord(output_shape), context)]]
      DO: choose backend execution over output coordinates.
      Last input axis → scalar width 1; otherwise request target SIMD width.
      Llama axis=0, input_rank=2 → the latter branch; backend/tails determine actual width.
      The wrapper does not fix a CUDA block size or prove one launch per graph node.
      └─ [[coordinate|gather_elementwise_fn_wrapper(..., coords)]]
         ├─ form indices_index from the gathered part of output coordinates
         │  Llama output coords=(t,j) → indices_index=(t).
         ├─ [[load-index|data_index = indices_fn[1](indices_index)]]
         │  IN: t; OUT: q=IDs[t], the vocabulary row to read.
         ├─ [[normalize|_unsafe_normalize_neg_index(data_index, input_shape[axis])]]
         │  Generic gather: q<0 → q+32000; otherwise q unchanged.
         │  Example -1 → 31999; ordinary tokenizer IDs are already nonnegative.
         ├─ [[cpu-error|bounds check / CPU error_index_ptr / GPU safe debug assertion]]
         │  CPU records an invalid ID and reports it after elementwise execution.
         │  GPU uses the source's safe debug assertion; do not rely on invalid IDs as usable input.
         ├─ build data_indices by replacing the gathered axis
         │  Llama: output(t,j) → source(q,j). Other channel coordinates are preserved.
         ├─ [[load-value|data = input_fn[simd_width, element_alignment](data_indices)]]
         │  CALLS BACK into this file's input_fn → read selected E channels.
         └─ [[store-value|output_fn[simd_width, element_alignment](coords, data)]]
            CALLS BACK into this file's output_fn → write the matching X channels.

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

### D · File-local helpers and view behavior

```text
HELPERS — callers choose these branches; this is not one sequential execution
├─ [[axis-static|check_axis_in_range[idx,dim_size]()]] / [[axis-runtime|check_axis_in_range[dim_size](idx)]]
│  Check -dim_size <= axis < dim_size; one overload takes a static axis, one a runtime value.
│  Scatter/concat/split use these helpers. Gather uses the imported Axis wrapper instead.
├─ shape-vector validation
│  └─ [[check-shapes|_check_shape_indices(...)]]
│     └─ [[check-one|_check_shape_index(...)]] → normalize dimension position; assert bounds and uniqueness
├─ CPU shape-vector transforms
│  ├─ [[squeeze|_squeeze_shape(...)]] → skip removed positions; copy surviving dimension values
│  ├─ [[unsqueeze|_unsqueeze_shape(...)]] → insert 1 at listed positions; copy other dimensions
│  └─ [[listed|_is_shape_index_listed(...)]] → membership test after negative-position normalization
│     Example input VALUES [1,512,4096], remove=[0] → output VALUES [512,4096].
│     That output shape-vector buffer has shape [2]; it is not a [512,4096] activation.
├─ GPU shape-vector transforms
│  ├─ [[squeeze-gpu|squeeze_shape_gpu(...)]] → enqueue [[squeeze-kernel|_squeeze_shape_kernel]]
│  ├─ [[unsqueeze-gpu|unsqueeze_shape_gpu(...)]] → enqueue [[unsqueeze-kernel|_unsqueeze_shape_kernel]]
│  └─ [[count|_count_listed_at_or_below(...)]] → count distinct listed positions for output addressing
│     Each thread scans the short index list; launch block size is 64 for these shape kernels.
│     Their launch geometry belongs to shape-vector helpers, not the embedding gather kernel.
└─ [[view|input_view methods (example: StaticBroadcastTo.input_view)]]
   ├─ describe a pointer plus adjusted shape/strides/alignment
   │  broadcast: zero strides on expanded axes; transpose: reordered strides; slice: offset/step.
   └─ execute methods can call view_copy_impl to materialize through the resulting view
      Compiler folding/fusion decides whether a separate materialization remains.
      A view description alone and a surviving view-copy operation have different storage effects.
```

### E · Every registered operation in this file

Each operation name links its registration; each `execute` label links its
method. A **SHAPE** line is included for every shape function registered in this
file. Those callbacks are separate entry points, not implicit calls from every
`execute` method. The body descriptions also flag wrappers whose direct
`execute` deliberately raises because another compiler path is expected.

REGISTRY_TREE

Use [[file|the complete pinned source]]
to follow any method beyond this map. The trees show source relationships and
conditional paths, not a captured GPU trace or a claim that all 37 operations
run for one Llama embedding.
