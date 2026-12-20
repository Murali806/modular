input._lambda_load(coords) -> in_fusion.load(coords)
Can you expand the implementation, explain how the five fusion interfaces
are chosen, and give examples throughout the explanation?

SOURCE · [[execute|Gather.execute]] · [[lambda-load|_lambda_load implementation]]
The source proves the implementation paths. Numerical values, SIMD width,
storage dtype and fused graphs below are illustrative, not a measured Llama
launch or a claim that these particular fusions occurred in the model.

[[green|input._lambda_load]](coords) requests values at some coordinates.
[[green|input.in_fusion.load]](coords) supplies those values, either by reading
memory or by reading memory and performing fused computation.

Start with this embedding lookup:

  Embedding E:  [32000,4096]
  Token IDs:    [512]
  Output H:     [512,4096]
  Gather axis:  0

  Suppose IDs[5] = 42.
  Then H[5,:] = E[42,:].
  The sixth input token is token 42; embedding row 42 becomes output row 5.

Follow four values, assuming FP16 storage and illustrative SIMD width four:

  E[42,128:132] = [1.0,-2.0,3.0,-4.0]
  H[5,128:132]  = [1.0,-2.0,3.0,-4.0]

[[pink|First: the gather algorithm asks its input callback for values.]]
The [[input|registered wrapper]] defines this source excerpt:

  [[pink|def]] [[green|input_fn]][
      width: [[pink|Int]], element_alignment: [[pink|Int]]
  ](coords: [[pink|Coord]]) {[[pink|var]] input} -> [[pink|SIMD]][output.dtype, width]:
      [[pink|return]] [[green|input._lambda_load]][
          width=width, element_alignment=element_alignment
      ](coords)

  input_fn
  ├─ Captured object:
  │    input = wrapper describing access to embedding values
  ├─ Compile-time parameters:
  │    width = 4
  │    element_alignment = alignment information for the access
  ├─ Runtime argument:
  │    coords = [42,128]
  └─ Result:
       SIMD containing [1.0,-2.0,3.0,-4.0]

{var input} captures input so this nested function can use it. Capturing the
wrapper does not copy all 32000 embedding rows or own their allocation.
The surrounding execution must keep the underlying storage alive.

[42,128] is the SOURCE location; [5,128] is the OUTPUT location:

  H[5,128] -- read IDs[5]=42 --> E[42,128]

[[pink|Next: _lambda_load adapts coordinates and calls the attached implementation.]]
The [[lambda-load|two overloads]] accept Coord and IndexList respectively:

  [[green|input._lambda_load]](coords: [[pink|Coord]])
  ├─ Check at compile time: coords.rank == input.rank
  │    E has rank 2.
  │    [42,128] has rank 2 -> accepted.
  │    [42] has rank 1     -> rank check fails.
  ├─ [[green|coord_to_index_list]](coords)
  │    Coord representing (42,128) -> IndexList containing [42,128].
  ├─ [[green|rebind]][IndexList[Self.rank]](...)
  │    Reconcile the compiler-visible type; numbers stay [42,128].
  └─ [[green|_lambda_load]](index: [[pink|IndexList]])
     ├─ Check rank and require an input-fusion callback.
     └─ [[green|self.in_fusion.load]][
            Self.dtype, Self.rank, width, element_alignment
        ](index)

The rank check verifies the number of coordinates. It is not, by itself,
a check that row 42 lies within the embedding table.

  Item               Example       Meaning
  Self.dtype         float16       Type of each returned value
  Self.rank          2             Number of tensor dimensions
  width              4             Values in the returned SIMD
  element_alignment  caller value  Alignment guarantee used by the helper
  index              [42,128]      Location requested by this call

The [...] parameters specialize the implementation; (...) supplies runtime
arguments. Width four means four values, not four token IDs or a warp size.

  One specialization: float16, rank 2, width 4
  Runtime accesses:   load([42,128])
                      load([42,132])
                      load([99,128])
  Same kind of operation; different source locations.

[[pink|Where does in_fusion.load get its implementation?]]
The [[input-contract|InputFusion trait]] declares the interface, not a memory read:

  [[pink|def]] [[green|load]][
      dtype: [[pink|DType]], rank: [[pink|Int]], simd_width: [[pink|Int]],
      element_alignment: [[pink|Int]] = 1,
  ](self, idx: [[pink|IndexList]][rank]) -> [[pink|SIMD]][dtype, simd_width]:
      ...

The ... means a concrete implementation must provide this method.
Two implementations can satisfy the same interface:

  Implementation A: plain embedding access
  load([row,col])
  └─ Read E[row,col:col+width]; return those values.

  Implementation B: fused addition
  load([row,col])
  ├─ Read A[row,col:col+width].
  ├─ Read B[row,col:col+width].
  ├─ Add the two SIMD values.
  └─ Return the sum.

Gather can use either interface implementation; it needs the selected values.
[[emit-prologue|TensorCreatePrologueOp::emitMojo]] uses
[[emit-functor|emitMapFusionFunctor]] to generate the concrete load functor.
A functor is an object containing a method and the information it needs:

  Plain embedding functor              Fused-add functor
  ├─ Pointer to existing E storage     ├─ Pointer/shape/strides for A
  ├─ E shape: [32000,4096]              ├─ Pointer/shape/strides for B
  ├─ E strides: [4096,1]               └─ load(coords)
  └─ load(coords)                         └─ Read A and B; add; return.
     └─ Read E using pointer/layout.

  COMPILER PREPARATION
  ├─ Inspect the input-access region: which loads/computation are required?
  ├─ Generate a concrete PrologueLoadFunctor type and its load method.
  └─ Emit code to construct its captures and bind it to the input wrapper.

  GENERATED PROGRAM
  ├─ Construct the instance using the relevant pointers and layout values.
  ├─ [[bind-input|_bind_to_fused_input(functor)]] attaches it to the wrapper.
  └─ Kernel access: input._lambda_load(coords) -> functor.load(coords).

The compiler generates the method/type. Actual storage addresses need not be
known while compiling; the generated program supplies the relevant pointers.

[[pink|Where are the actual numbers and pointers?]]
In this generated FusedInputTensor path, the compiler binds the callback to
a [[bind-placeholder|slice with a placeholder base pointer]]. The actual source access uses
the functor's captures. Do not assume input._ptr is E's actual data pointer.

  input: [[pink|FusedInputTensor]]
  ├─ Logical dtype/rank/shape
  └─ in_fusion
     ├─ E pointer -----------------------------+
     ├─ E shape                                |
     ├─ E strides                              |
     └─ load(...)                              v
                                 Existing embedding allocation
                                 +----------------------------+
                                 | Row 0                      |
                                 | ...                        |
                                 | Row 42: ...1,-2,3,-4...    |
                                 | ...                        |
                                 | Row 31999                  |
                                 +----------------------------+

For gather(A+B,IDs), the input may be a computed expression:

  input.in_fusion
  ├─ A pointer -> existing A allocation
  ├─ B pointer -> existing B allocation
  └─ load(coords) computes A[coords] + B[coords]

No separate fully materialized A+B table is needed for that fused access.
This is why a fused input is not always one pointer to one stored tensor.

[[pink|How does a plain callback reach the numerical memory load?]]
The [[raw-load|raw-pointer helper]] delegates to the [[load-helper|tensor-view load helper]]:

  [[green|in_fusion.load]]([42,128])
  └─ [[green|simd_load_from_tensor_pointer]](E_pointer, shape, strides, coordinates)
     ├─ Create a temporary InputTensor view over existing storage.
     └─ [[green|simd_load_from_managed_tensor_slice]](...)
        ├─ Calculate element offset.
        ├─ Select access using stride/alignment.
        └─ Contiguous path: pointer.unsafe_load[width=4](offset)

For contiguous E[32000,4096], with strides [4096,1]:

  Element offset = 42*4096 + 128*1 = 172160 elements
  FP16 byte offset = 172160*2 = 344320 bytes
  Read four elements there -> [1.0,-2.0,3.0,-4.0]

A view with last-dimension stride two instead accesses element offsets:
  offset, offset+2, offset+4, offset+6
The helper has strided-load handling. Four logical SIMD values do not promise
one particular hardware instruction.

[[pink|How are _lambda_load and _fused_load different?]]
[[lambda-load|_lambda_load]] requires an attached callback.
[[fused-load|_fused_load]] has a compile-time fallback for ordinary views:

  _lambda_load                  _fused_load
  ├─ Require input callback.    ├─ Callback available in this specialization?
  └─ Call that callback.        │    yes -> invoke in_fusion.load
                               └─ no  -> ordinary tensor-view load helper

Example: _lambda_load on an ordinary unfused input fails its compile-time
assertion. _fused_load can handle that same ordinary input by direct loading.
In this registered gather, indices is declared FusedInputTensor, so its
_fused_load uses the callback path for this specialization.

[[pink|What changes when arithmetic is fused into the input access?]]
[[prologue-fuser|PrologueFuser]] explicitly describes H = gather(A+B,IDs).

  Without this fusion:
  A ----+
        +-- ADD --> temporary T --> GATHER --> H
  B ----+                             ^
                                      |
                                     IDs

  T = A+B; H[5,:] = T[42,:].

  With eligible input fusion:
  GATHER requests [42,128].
  └─ [[green|in_fusion.load]]([42,128])
     ├─ Read A: [1.0,-2.0,3.0,-4.0]
     ├─ Read B: [0.5, 0.5,0.5, 0.5]
     ├─ Add:    [1.5,-1.5,3.5,-3.5]
     └─ Return the SIMD directly to gather.

Addition becomes part of satisfying the gather's access; the intermediate
table T need not be written and read for this fused path. This illustrates
compiler support, not a claim that Llama adds two embedding tables.

[[pink|What do the five fusion fields do?]]
SOURCE · [[input-contract|input contract]] · [[fusion-types|SIMD output contracts]] · [[tile-contracts|tile contracts]]

  Field                 Receives                 Produces/performs
  in_fusion             coordinates              loaded/computed SIMD
  out_fusion            coordinates + SIMD       processing + final store
  compute_fusion        coordinates + SIMD       transformed SIMD
  compute_fusion_tile   tile coords/tile/copier   transformed tile
  output_fusion_tile    tile coords/tile/copiers  processing + tile store

[[green|in_fusion]]: the kernel has not yet obtained its input values.

  Kernel: "Give me input values at [42,128]."
  load:
    A = [1,-2,3,-4]
    B = [0.5,0.5,0.5,0.5]
    return A+B
  Kernel receives [1.5,-1.5,3.5,-3.5].

[[green|out_fusion]]: the kernel already produced values; the callback stores them.
Suppose eligible output processing is ReLU:

  Kernel produces val = [1,-2,3,-4].
  out_fusion.store(output_coords,val)
  ├─ ReLU(val) -> [1,0,3,0]
  └─ Store [1,0,3,0] into output memory.
  The callback owns the final store.

[[green|compute_fusion]]: the callback returns values; the kernel stores them.

  Kernel produces val = [1,-2,3,-4].
  compute_fusion.compute(output_coords,val)
  └─ Return ReLU(val) -> [1,0,3,0].
  Kernel stores the returned [1,0,3,0].

The key distinction is WHO performs the final memory write.

For tile interfaces, display a 2x2 WINDOW of a larger tile for readable math.
This is not a claim about the kernel's actual tile size:

  Produced window       Column bias       After adding bias
  [ 1  -2 ]             [ 10  20 ]         [ 11  18 ]
  [ 3  -4 ]                               [ 13  16 ]

[[green|compute_fusion_tile]]:
  Kernel supplies its tile.
  └─ compute_fusion_tile.compute(...)
     ├─ Access required bias values using the supplied copier.
     ├─ Add bias to the tile.
     └─ Return transformed tile.
        └─ Kernel performs the final store.

[[green|output_fusion_tile]]:
  Kernel supplies its tile.
  └─ output_fusion_tile.store(...)
     ├─ Access required bias values using the supplied copier.
     ├─ Add bias to the tile.
     └─ Write the result using the supplied store copier.
  The callback performs the final store.

The tile-store contract takes separate copiers for auxiliary input access
and the final output store; these are chosen by the calling kernel.

[[pink|How are the five interfaces chosen?]]
First, the kernel author declares supported argument interfaces.
[[kernel-args|KernelDeclAdaptor]] recognizes the argument categories.
Your gather declares:

  output: [[pink|FusedOutputTensor]],
  input: [[pink|FusedInputTensor]][dtype=output.dtype, ...],
  indices: [[pink|FusedInputTensor]],

  input   -> input-load interface
  indices -> input-load interface
  output  -> output-store interface

Adding a ReLU after gather does not automatically turn its output argument
into compute_fusion_tile. If legal, its existing output-store interface can
express "apply ReLU, then store".

Next, the compiler decides which operations belong inside the callbacks.
[[input-prologue|MO-to-MAP input preparation]] and [[output-epilogue|output preparation]] initially create:

  Input prologue:   load E[coords]; return loaded value.
  Output epilogue:  store val at output_coords.

"Prologue" means input processing associated with an access;
"epilogue" means processing associated with the produced output.

  Graph                         Input callback       Output callback
  gather(E,IDs)                 read E               store result
  gather(A+B,IDs), if fused     read A/B; add         store result
  ReLU(gather(E,IDs)), if fused read E               ReLU; store result

These are callback-behavior examples, not observed combinations in the model.
A FusedInputTensor can contain ONLY a load: its name does not prove that
neighboring arithmetic was fused.

Eligibility matters: this [[sole-use|input-fusion pass requires a sole-use producer]].

  T = A+B                        T = A+B
  H = gather(T,IDs)              H = gather(T,IDs)
                                 Z = another_operation(T)

  One consumer of T.            Another consumer also needs T.

The pass's do-not-duplicate rule prevents treating these graphs identically.
Other legality checks still apply; sole use alone is not a fusion guarantee.

[[pink|For a compute-capable output, is returning a value enough?]]
[[epilogue-kind|classifyEpilogueLambdaKind]] chooses compute versus store fallback:

  Processing                         Why it matters
  FP16 -> ReLU -> FP16, same coords   Can return a value for kernel to store.
  FP32 value -> FP16 output          This compute interface preserves dtype;
                                      changing dtype needs store fallback.
  Transformed destination coords     Returning a value loses that mapping.
  Multiple destination stores        One returned value/one store is not enough.

Coordinate example:
  Kernel's output coordinates:       [5,128]
  Required transformed destination:  [128,5]

  compute(...) returning only val
  └─ Kernel would still store at its own [5,128].

  store(...) owning the write
  └─ Callback can use the required [128,5].

The classifier also has a switch that can disable compute lambdas.
This MAP-driven epilogue path explicitly rejects tile fused-output arguments.
Tile interfaces exist elsewhere; this does not mean this path can select them.

[[pink|When is the choice fixed, and what do inactive fields contain?]]
[[bind-input|The binding helpers]] install concrete callbacks and no-fusion sentinels.

  input wrapper
  ├─ in_fusion           = generated input functor
  ├─ out_fusion          = _NoFusionOut
  ├─ compute_fusion      = _NoComputeFusion
  ├─ compute_fusion_tile = _NoComputeFusionTile
  └─ output_fusion_tile  = _NoOutputFusionTile

[[fusion-flags|Compile-time flags]] derive from the specialized access role and callback types.
The compute-output binding also has a store-fallback overload: its actual
callback type matters, not just the access-role name.

  Plain-load specialization: load(coords) reads E.
  Add specialization:        load(coords) reads A/B and adds.
  Within either: coordinates vary at runtime; callback code is determined.

The kernel does not inspect all five fields for every element to decide what
to do. Input and output interfaces can be used together by the same gather.

[[pink|Complete logical execution flow for this gather.]]
SOURCE · [[execute|registered callbacks]] · [[coordinate|coordinate worker]]

  Goal: H[5,128:132] = E[IDs[5],128:132]
  Example: IDs[5]=42; E[42,128:132]=[1,-2,3,-4]

  Gather processes output beginning at [5,128].
  ├─ Obtain the selected row.
  │  └─ [[green|indices_fn]](...)
  │     └─ [[green|indices._fused_load]](...)
  │        └─ [[green|indices.in_fusion.load]](...)
  │           └─ Return token ID 42.
  ├─ Form source coordinates [42,128].
  ├─ Obtain embedding values.
  │  └─ [[green|input_fn]][width=4](...)
  │     └─ [[green|input._lambda_load]](...)
  │        ├─ Adapt coordinates to IndexList.
  │        └─ [[green|input.in_fusion.load]](...)
  │           ├─ Plain case: read E[42,128:132].
  │           └─ Return [1,-2,3,-4].
  └─ Write output values.
     └─ [[green|output_fn]]([5,128],[1,-2,3,-4])
        └─ [[green|output._lambda_store]](...)
           └─ [[green|output.out_fusion.store]](...)
              └─ Plain case: H[5,128:132] = [1,-2,3,-4].

This is a logical source flow; inlining can remove individual call boundaries.
[[green|_lambda_load]] is a value-access operation inside the kernel's work.
It does not enqueue a separate GPU kernel. This gather uses input-load and
output-store callbacks; it does not call the compute-output or tile-output
interfaces. See the existing GPU-enqueue cell for the separate launch path.
