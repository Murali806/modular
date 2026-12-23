<!-- rms-comment:input-prologue -->
		Q&A 1 · Does input_fn only load activation inputs from a buffer on the host?

		**No. In your GPU execution example, input_fn reads activation values from GPU memory.**
		In CPU execution, it reads from host memory. The RMSNorm row algorithm invokes
		this callback on the selected backend. See [[math|rowwise_normalization.mojo]].

		Think of `input_fn` as answering:

		    “Give RMSNorm the activation values at this coordinate.”

		For example, suppose `X[512,4096]` is already in GPU memory. An illustrative
		request for four values works like this:

		    GPU: RMSNorm is processing a row
		    │
		    ├─ input_fn asks for row 5, columns 128–131
		    │  └─ `input._lambda_load(...)`
		    │     └─ Read `X[5,128:132]` from GPU memory
		    │        └─ Return four activation values
		    │
		    └─ RMSNorm uses those values in its calculation

		That delegation happens in [[rms-lambda-load|_lambda_load]].

		**Creating the callback on the host does not mean its loads execute on the host.**
		The host prepares and schedules the work; the GPU invokes the callback while
		executing that work. `input_fn` itself does **not** transfer activations from
		CPU to GPU.

		There is one additional possibility: the callback can also perform
		**fused computation**. If the compiler legally combines `X = A + B` with
		RMSNorm, the request could behave like:

		    Read four values from GPU buffer A
		    Read four values from GPU buffer B
		    Add them
		    Return the four sums as RMSNorm's input

		That is why it is called an **input prologue**: it supplies the values RMSNorm
		needs, potentially calculating them during the load. A plain memory load is
		the basic case. The compiler generates that access behavior in
		[[rms-emit-prologue|MOGGOps.cpp]].


		Q&A 2 · When and where is fused computation added?

		**Fused computation is added during model compilation**, after Python records
		the graph and before the model executes. The compiler combines operations
		already present in the graph. The compilation pipeline runs fusion before
		generating the executable kernels. See [[rms-fusion-pipeline|GraphCompiler.cpp]].

		Your handwritten `input_fn` stays the same. **What changes is the generated**
		**implementation behind input.in_fusion.load(...).**

		Consider this illustrative graph:

		    A ──┐
		        ADD ──► X ──► RMSNorm ──► Y
		    B ──┘

		Assume the compiler chooses input-prologue fusion for this example.

		1. **The compiler initially describes a plain load.**

		   RMSNorm's input prologue says:

		       When asked for coordinate (row, col):
		           read X[row, col]
		           return that value

		   This initial access description is created by `buildLoadPrologue()` in
		   [[rms-prologue-ir|MOToMAP.cpp]].

		2. **The fusion pass checks whether the producer can be incorporated.**

		   `FuseProloguePass` considers an elementwise producer feeding a kernel's
		   input prologue. This particular pass requires a sole-use producer and
		   applies other eligibility checks. It does not fuse every neighboring
		   operation. See [[rms-fusion-select|PrologueFuser.cpp]].

		3. **The compiler replaces “load X” with the computation producing X.**

		   Conceptually, the prologue becomes:

		       When asked for coordinate (row, col):
		           a = read A[row, col]
		           b = read B[row, col]
		           return a + b

		   **This is where the addition enters the prologue.** In `spliceIntoClosure()`,
		   the compiler copies the producer's instructions into the prologue, removes
		   its intermediate store, and replaces the old load with the computed value.
		   See [[rms-fusion-splice|InputFusion.cpp]].

		4. **The compiler generates the callback; execution later runs it.**

		   `TensorCreatePrologueOp::emitMojo()` generates the load functor from that
		   transformed prologue and attaches it to the input wrapper.
		   See [[rms-emit-prologue|MOGGOps.cpp]].

		       Later, during GPU execution:

		       RMSNorm requests activation values
		       └─ `input_fn(coords)`                  your existing function
		          └─ `input._lambda_load(coords)`
		             └─ `input.in_fusion.load(...)`   generated implementation
		                ├─ load A values
		                ├─ load B values
		                └─ add and return them

		For **the specific A+B → RMSNorm pattern**, this checkout also has a
		specialized rewrite that selects `RMSNormResidualAdd`, producing both the
		sum and normalized output. Therefore, the generic prologue example above
		is conditional; that model pattern may take the specialized route instead.
		See [[fusion|Fusion.cpp]].

SOURCE · input_fn → the input prologue: obtain values for RMSNorm.
Scope: this standalone ReduceRMSNorm registration. Examples use X[512,4096]
and gamma[4096]; widths and optional fused graphs below are illustrative.

  input_fn is the handwritten adapter shown here. The compiler generates
  the concrete load implementation attached to input.in_fusion.
  {var input} captures the access wrapper, including its callback state.
  It does not duplicate the activation array.

  When [[math|rowwise_normalization.rms_norm]] needs an input vector:

  row load(width, alignment, coordinate)
  └─ input_fn[width, alignment](coords)
     └─ [[rms-lambda-load|input._lambda_load[width=width, element_alignment=alignment](coords)]]
        ├─ check coordinate rank; convert Coord to IndexList
        └─ input.in_fusion.load[dtype, rank, width, alignment](index)
           └─ generated prologue reads the needed buffers and returns a SIMD
              └─ RMSNorm consumes these values in its row calculation

  Source excerpt from ManagedTensorSlice._lambda_load(IndexList):

      comptime assert (
          Self._has_input_fusion
      ), "_lambda_load called on unfused tensor"
      return self.in_fusion.load[
          Self.dtype, Self.rank, width, element_alignment
      ](ridx)

  width is the number of SIMD values requested at this coordinate.
  alignment carries the caller's element-alignment guarantee.
  Example: coords=(5,128), width=4 → X[5,128:132].
  The callback returns four channel values, not the entire token batch.

  What does "prologue" mean here?
  It is the input access/computation performed when RMSNorm asks for values.
  These callbacks can run repeatedly as the row algorithm needs them.

  Plain access                         Optional fused producer X = A + B
  load(row,col,width):                  load(row,col,width):
    return X[row,col:col+width]           a = A[row,col:col+width]
                                         b = B[row,col:col+width]
                                         return a + b

  The two bodies above are explanatory pseudocode, not emitted Mojo dumps.
  With that fusion, RMSNorm receives A+B directly from the callback; an
  intermediate X buffer may be unnecessary. Fusion legality and other uses
  determine whether that is allowed. FusedInputTensor also supports a plain
  load, so its name alone does not prove adjacent arithmetic was fused.

  Where is the attached implementation generated?

  [[rms-prologue-ir|MOToMAP.cpp · buildLoadPrologue]]
  └─ create a prologue region initially containing load + yield
     └─ eligible compiler fusion can add producer computation to this region
        └─ [[rms-emit-prologue|MOGGOps.cpp · TensorCreatePrologueOp::emitMojo]]
           ├─ [[rms-emit-functor|emitMapFusionFunctor]] emits a PrologueLoadFunctor and load method
           ├─ captures hold required source pointers/layouts at runtime
           └─ [[rms-bind-input|_bind_to_fused_input(functor)]] attaches the generated implementation
              └─ input.in_fusion.load(...) executes the region's work

  In this ManagedTensorSlice path the compiler can use a placeholder base
  slice for input; the real reads go through the functor's captures.
  Do not treat input's base pointer as proof that a standalone X allocation
  exists. GPU loads happen when the dispatched row work calls the callback.
  Defining input_fn does not launch a separate kernel or load the whole X.

  An eligible residual-add + norm may instead use the separate
  RMSNormResidualAdd registration from section 00. The A+B example above
  explains the callback mechanism; it does not claim that route was selected.

<!-- rms-comment:output-epilogue -->
SOURCE · output_fn → the output epilogue: consume and store RMSNorm values.

  [[math|rowwise_normalization.rms_norm]] computes a SIMD result after normalizing
  X and applying gamma. It calls this handwritten output adapter:

  row write: normalize input → scale by gamma → result
  └─ output_fn[width, alignment](coords, result)
     └─ [[rms-lambda-store|output._lambda_store(..., coords, val)]]
        ├─ check coordinate rank; convert Coord to IndexList
        └─ output.out_fusion.store[dtype, rank, width, alignment](index, val)
           └─ generated epilogue performs any fused consumer work and stores

  Source excerpt from ManagedTensorSlice._lambda_store(IndexList):

      comptime assert (
          Self._has_output_store_fusion
      ), "_lambda_store called on unfused tensor"
      self.out_fusion.store[Self.dtype, Self.rank, width, element_alignment](
          ridx, val
      )

  {var output} retains access to the output wrapper and its callback state.
  rebind[SIMD[output.dtype, width]](val) reconciles the compiler-visible SIMD
  type at this boundary; it does not numerically convert the values or copy
  an output buffer. The store callback performs the actual write.

  What does "epilogue" mean here?
  It consumes values produced by RMSNorm, optionally transforms them, then
  writes the chosen destination. It runs when output_fn is invoked.

  Plain store                          Optional fused consumer Z = 2 * Y
  store(row,col,val):                   store(row,col,val):
    Y[row,col:col+width] = val            Z[row,col:col+width] = 2 * val

  Explanatory pseudocode, conditional on legal fusion. With that epilogue,
  a separate Y buffer and a separate multiply pass may be unnecessary.
  Gamma multiplication belongs to the RMSNorm math before output_fn;
  the optional factor 2 above is an additional downstream operation.

  Where is the attached implementation generated?

  [[rms-epilogue-ir|MOToMAP.cpp · buildStoreEpilogue]]
  └─ create an epilogue region initially containing the destination store
     └─ eligible compiler fusion can incorporate consumer computation
        └─ [[rms-emit-epilogue|MOGGOps.cpp · TensorCreateEpilogueOp::emitMojo]]
           ├─ [[rms-emit-functor|emitMapFusionFunctor]] emits an EpilogueStoreFunctor and store method
           ├─ captures hold destination access and any extra inputs
           └─ [[rms-bind-output|_bind_to_fused_output(functor)]] attaches that implementation
              └─ output.out_fusion.store(...) runs it for this result vector

  This FusedOutputTensor argument uses the store interface. The compiler
  has other output interfaces, but this wrapper explicitly calls .store.
  Calling output_fn does not allocate Y or enqueue a kernel per vector.
  The surrounding compiled execution supplies valid destination storage.

  Full path for one illustrative width-4 access:

    source buffers → generated input prologue → X[5,128:132]
                                                   │
                       row sum of squares → inverse RMS
                                                   │
                 gamma[128:132] → normalize and scale
                                                   │
    destination buffer ← generated output epilogue ← result[4]

  The inverse RMS depends on the entire row of 4096 channels. A four-lane
  callback participates in that row calculation; it does not independently
  normalize only those four values.

<!-- rms-comment:gamma-view -->
SOURCE · Why gamma.to_tile_tensor[.int64]()?
The same conversion appears in both the static-width and dynamic-width calls.

  This adapter receives gamma as InputTensor: a graph-compiler tensor view.
  The numerical [[math|rowwise_normalization.rms_norm]] API takes:

      gamma: TileTensor[mut=False, dtype, ...],

  to_tile_tensor() supplies that pointer/layout view for the numerical API.
  A TileTensor here represents access to the existing gamma vector; creating
  the view does not split gamma into GPU blocks or move it into shared memory.

  Actual [[rms-tile-view|ManagedTensorSlice.to_tile_tensor]] implementation:

      def to_tile_tensor[
          coord_dtype: DType = .int64
      ](
          self,
          out result: TileTensor[
              Self.dtype,
              origin=MutUntrackedOrigin,
              LayoutType=Self.RuntimeLayout,
          ],
      ):
          return {
              self.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
              self._runtime_layout,
          }

  Existing gamma allocation, BF16 example:

    gamma : InputTensor[4096]         TileTensor view passed to rms_norm
    ├─ pointer ───────────────────┬── pointer
    ├─ layout: shape [4096]       │   layout: the same runtime layout
    │           stride [1]       │   dtype: BF16, preserved as Self.dtype
    └─ dtype: BF16               │
                                 ▼
                       existing gamma values[4096]

  There is no allocation, data copy, host → GPU transfer, or value cast in
  this method. The surrounding execution must keep gamma's storage alive.
  The explicit origin cast changes the view's origin information; it does
  not extend the allocation's lifetime. The callee reads the view immutably.

  Why [.int64]? In this receiver's API the parameter is named coord_dtype,
  not the element dtype. In this checkout the body does not use coord_dtype:
  it forwards the existing runtime layout. It does not convert BF16 gamma
  values to int64, and it does not construct a new layout with int64 values.

  Where are gamma's actual values read?
  Source excerpt from [[rms-row-gamma|rowwise_normalization.rms_norm's write callback]]:

      var col = Int(idx.coord[reduce_dim])
      var g_raw = strided_load[width, g_stride, alignment=alignment](
          gamma.ptr_at_offset(Coord(col))
      )

  For last-axis RMSNorm, g_stride=1. At idx=(5,128), width=4, this loads
  gamma[128:132]. Row 6 uses those same four channel weights at column 128.
  Gamma's 4096 values are reused across all 512 rows without expanding into
  a [512,4096] weight array. The callback combines them with normalized X,
  then invokes output_fn. gamma.to_tile_tensor() itself reads no gamma values.

  The nearby axis-size argument is independent of the gamma view:
  ├─ ComptimeInt[rms_cols]() → preserve a statically known row width
  └─ Int(input.shape()[rank - 1]) → supply a runtime row width
     The wrapper selects one branch during specialization. Both pass the
     same kind of gamma view; the static form enables the row-cache path
     described in the source comment above the branch.

  The separate reduce_rms_norm_shape function below returns input's shape
  and checks gamma's dtype/rank. It describes the result shape; it does not
  perform the row normalization or allocate/copy gamma.
