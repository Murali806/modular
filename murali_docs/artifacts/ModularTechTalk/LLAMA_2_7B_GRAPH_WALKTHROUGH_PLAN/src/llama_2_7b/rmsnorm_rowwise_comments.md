<!-- rms-comment:math-navigation -->
SOURCE · Section 04's functions, explained with the same thread as 04.1

**Read the source in this order: launch → assign a row → load tiles → square/add → join → write.**
The nested function definitions describe work. The `rowwise.launch(...)` call
near the bottom submits it; the GPU later invokes body and its callbacks.

**Keep the same concrete example throughout this tree.**
Selected cached block route: X[512,4096], BF16 input/output/gamma, FP32 accumulation.
grid=512 blocks, BS=256 threads/block, W=8 values per SIMD tile, reduction axis=1.
Follow block 5, thread 1: its tiles are X[5,8:16] and X[5,2056:2064].
These are the illustrative selected settings from 04.1, not a dispatch guarantee.
Accessors here perform ordinary GPU loads/stores; gamma has 4096 shared scale values.

Use these file labels to locate each part:

    A = [[dispatch|max/kernels/src/algorithm/rowwise.mojo]]
        Row owns this thread's cached tiles; its methods organize reduce/write.
    B = [[gpu|max/kernels/src/algorithm/gpu/rowwise.mojo]]
        Launch the blocks, assign rows, and combine threads' partial sums.
    C = [[math|max/kernels/src/graph_compiler/builtin_kernels/rowwise_normalization.mojo]]
        RMSNorm's body supplies load, square, inverse RMS, and write.
    D = [[sum-state|max/kernels/src/graph_compiler/builtin_kernels/monoids.mojo]]
        ReduceSum holds the eight FP32 lane totals and knows how to add them.

**One connected tree — the numbered steps match 04.1.1–04.1.5.**

`rms_norm[...](input_fn, output_fn, shape, axis_size, gamma, context)`   HOST · C
├─ choose accum=FP32 and requested W=8; make axis_size_accum=4096.0
├─ define body and capture the accessors, gamma view, and row length
└─ `rowwise.launch[...](body, shape, context)`                  [[dispatch|A · launch]]
   └─ `_gpu_launch` → B's `launch` → `_launch`                  [[gpu-dispatch|B · select route]]
      └─ selected block route: prepare and enqueue k           [[gpu-block-enqueue|B · enqueue]]
         ├─ `k = _BlockKernel[...](body, shape_dc)`             [[block-kernel|B · constructor]]
         │  Retain body/captures and shape; build the row-coordinate indexer.
         ├─ `ctx.enqueue_function(k, grid_dim=num_blocks, block_dim=BS, ...)`
         │  Here num_blocks=512, BS=256; DeviceContext submits the work.
         │  Select `_BlockKernel.__call__`; pack `host_args=(k,)`.
         └─ GPU executes the entry after launch dependencies
            └─ `_BlockKernel.__call__`                         [[gpu-block-entry|B · device entry]]
               ├─ [1 · 04.1.1] block 5 selects row 5; all its threads participate
               │  ├─ row loop: `range(block_idx.x, num_rows, grid_dim.x)` [[fold:row-loop]]
<!-- rms-fold:row-loop -->
               │  │  This loop **assigns token rows to each GPU block**:
               │  │
               │  │  `range(block_idx.x, num_rows, grid_dim.x)`
               │  │        └─ start    └─ stop    └─ step
               │  │
               │  │  - `block_idx.x`: this block’s ID.
               │  │  - `num_rows`: total rows to process—512 for `X[512,4096]`.
               │  │  - `grid_dim.x`: total blocks launched.
               │  │
               │  │  Each block starts at its own ID, then advances by the number
               │  │  of launched blocks.
               │  │
               │  │  **Your example: 512 rows, 512 blocks**
               │  │
               │  │  Block 5 executes `range(5, 512, 512)`:
               │  │
               │  │  `row_idx = 5`       → process X[5,:]
               │  │  next = 517       → outside 512 rows; loop ends
               │  │
               │  │  Every block therefore processes one row:
               │  │
               │  │  block 0   → row 0
               │  │  block 1   → row 1
               │  │  ...
               │  │  block 511 → row 511
               │  │
               │  │  **If only 128 blocks were launched for those same 512 rows:**
               │  │
               │  │  Block 5 executes `range(5, 512, 128)`:
               │  │
               │  │  row 5 → row 133 → row 261 → row 389 → stop
               │  │
               │  │  The loop lets each block process additional rows when there
               │  │  are more rows than blocks.
               │  │
               │  │  **What do the 256 threads inside block 5 do?**
               │  │
               │  │  All execute the same row loop and receive the same `row_idx`.
               │  │  Their channel assignments differ:
               │  │
               │  │  block 5, current row = 5
               │  │  ├─ thread 0   → X[5,0:8]       and X[5,2048:2056]
               │  │  ├─ thread 1   → X[5,8:16]      and X[5,2056:2064]
               │  │  │  ...
               │  │  └─ thread 255 → X[5,2040:2048] and X[5,4088:4096]
               │  │
               │  │  The **row loop chooses which token row** the block handles.
               │  │  The **Row traversal assigns channel tiles** to its threads.
<!-- /rms-fold:row-loop -->
               │  └─ `with PDL():` coordinates dependencies; create the row Context.
               └─ `self.body[Self.params](row_coords, ctx)`    [[gpu-block-body|B → C · call body]]
                  └─ body: follow thread 1 below              [[row-body|C · RMSNorm body]]
                     ├─ define load; its definition does not read X
                     ├─ [2 · 04.1.2] `row = Row(..., load)`   [[row-init|A · construct Row]] [[fold:row-constructor]]
<!-- rms-fold:row-constructor -->
                     │  └─ `Row.__init__(row_coords, axis_size, ctx_p, load)`
                     │     │  Initialize this GPU thread's Row value (`out self`).
                     │     │  Constructor's input_fn argument receives C's load callback.
                     │     ├─ `self.row_coord = row_coords` → identify token row 5
                     │     ├─ `self.axis_size = axis_size` → row length 4096
                     │     ├─ `self.ctx = ctx` → keep the supplied row execution Context
                     │     ├─ `self._row_regs = Array[SIMD[Self.dtype, Self._W], Self._NCH](...)`
                     │     │  `fill=SIMD[Self.dtype, Self._W](0)` initializes both tiles to zero.
                     │     ├─ `self._reduce_index = 0` → initialize the reduction-call counter
                     │     └─ `comptime if Self._fuse` → cached path in this example
                     │        ├─ `participant = Self._participant()` → thread_idx.x = 1
                     │        ├─ `base = self.row_coord` → row 5 with its channel axis at the base
                     │        ├─ `al = ctx.element_alignment[Self.dtype, Self._W]()`
                     │        │  Select the load's element-alignment parameter.
                     │        └─ `comptime for chunk in range(Self._NCH)` → chunk 0, then 1
                     │           ├─ `pos = participant * Self._W + chunk * Self._PSTRIDE`
                     │           │  chunk 0 → pos=8; chunk 1 → pos=2056
                     │           └─ `if pos < Self._cols` → both positions are below 4096
                     │              ├─ `idx = base.at_axis[Self.axis](pos)`
                     │              │  Coordinates correspond to [5,8] or [5,2056].
                     │              └─ `self._row_regs[chunk] = input_fn[Self._W, al](idx)`
                     │                 └─ `load[8,al](idx)` → outer activation accessor
                     │                    └─ GPU X read → save eight original BF16 values
                     │                       chunk 0 → _row_regs[0] = X[5,8:16]
                     │                       chunk 1 → _row_regs[1] = X[5,2056:2064]
                     │
                     │  The constructor returns to body with the two cached tiles ready.
                     │  If `_fuse=False`, it skips this cache-fill loop; later methods load X.
                     │  SOURCE · [[row-init|constructor assignments]] · [[row-cache-loop|cache-fill loop]] · [[row-load|C's load callback]]
                     │
                     │  **`chunk` identifies which cached tile this thread is loading.**
                     │  In our example, its values are **0 and 1**.
                     │
                     │  Using the selected cached route with 4096 columns, 256 threads,
                     │  and SIMD width 8:
                     │
                     │  _W        = 8                     values per tile
                     │  _PSTRIDE  = 256 × 8 = 2048         distance between this thread's tiles
                     │  _NCH      = ceildiv(4096,2048) = 2 cached tiles per thread
                     │
                     │  `range(_NCH)` → `range(2)` → chunk = 0, 1
                     │
                     │  These quantities are defined in [[row-cache-layout|rowwise.mojo]].
                     │
                     │  **For block 5, thread 1**, `participant=1`, so your position formula becomes:
                     │
                     │  pos = 1 × 8 + chunk × 2048
                     │
                     │  chunk    pos     Tile loaded
                     │    0        8     X[5,8:16]
                     │    1     2056     X[5,2056:2064]
                     │
                     │  `base.at_axis[Self.axis](pos)` sets the channel coordinate, producing
                     │  coordinates corresponding to `[5,8]` and `[5,2056]`. The callback loads
                     │  eight values at each position. See the [[row-cache-loop|constructor loop]].
                     │
                     │  **`self._row_regs` is the current thread’s array of cached activation tiles.**
                     │  Its declaration is:
                     │
                     │  `var _row_regs: Array[SIMD[Self.dtype, Self._W], Self._NCH]`
                     │
                     │  For our example, this means **an array containing two SIMD vectors,**
                     │  **each holding eight BF16 values**. It is a field of that thread’s `Row`
                     │  object. [[row-cache-field|Source]]
                     │
                     │  thread 1's Row object
                     │  └─ self._row_regs
                     │     ├─ [0] → eight original values from X[5,8:16]
                     │     └─ [1] → eight original values from X[5,2056:2064]
                     │
                     │  The cached values are reused:
                     │
                     │  load X → _row_regs
                     │            ├─ row.reduce:      square these values and accumulate separately
                     │            └─ row.elementwise: use original values to normalize and write Y
                     │
                     │  The reduction reads the cache without replacing its original X values
                     │  with squares. See the [[row-reduce|cached reduction]].
                     │
                     │  Finally, **`comptime for` unrolls the two iterations during compilation**.
                     │  The resulting loads execute when the GPU kernel runs. [[row-cache-loop|Source]]
<!-- /rms-fold:row-constructor -->
                     ├─ define square; its definition does not square values
                     ├─ `row.reduce[ReduceSum[FP32,8]](square, load)` [[row-reduce|A · reduce]] [[fold:row-reduction]]
<!-- rms-fold:row-reduction -->
                     │  **This call turns the threads' cached X tiles into the full row's sum of squares.**
                     │  Follow the same block 5, thread 1 from 04.1.3–04.1.4:
                     │  _row_regs[0] = X[5,8:16]; _row_regs[1] = X[5,2056:2064].
                     │  All 256 threads execute this call, each with its own tiles and state.
                     │
                     │  **Read the arguments first.**
                     │
                     │  `row.reduce[ReduceSum[FP32,8]](square, load)`
                     │             └─ M: reduction-state TYPE └─ callbacks passed as values
                     │  M = ReduceSum[FP32,8]     eight FP32 running totals per thread
                     │  contribute = square      callback that returns squared values
                     │  input_fn = load          callback available when X must be loaded
                     │  self = row               this thread's Row, including its original X tiles
                     │  Return type = M          the combined state; caller reads its .acc field
                     │
                     │  Passing square and load supplies callbacks. Row.reduce decides when to call them.
                     │  The cached route already loaded X in Row.__init__, so this call reuses it.
                     │  SOURCE · [[row-reduce|Row.reduce signature and callback arguments]]
                     │
                     │  **Expanded call stack — the cached block route.**
                     │
                     │  └─ `Row.reduce[M](square, load)`                         A · GPU execution
                     │     ├─ [3 · 04.1.3] `var state = M()`                    [[sum-identity|D · initialize]]
                     │     │  └─ ReduceSum.__init__ → state.acc = [0,0,0,0,0,0,0,0]
                     │     │     This state holds squares separately from Row's cached original X.
                     │     ├─ `comptime if Self._fuse` → selected cached path
                     │     │  ├─ participant=1; _W=8; _PSTRIDE=2048; _NCH=2
                     │     │  └─ `comptime for chunk in range(Self._NCH)`
                     │     │     ├─ `pos = participant * Self._W + chunk * Self._PSTRIDE`
                     │     │     │  chunk 0 → pos=8; chunk 1 → pos=2056
                     │     │     └─ `if pos < Self._cols` → valid tile position
                     │     │        ├─ `idx = base.at_axis[Self.axis](pos)` → [5,8] or [5,2056]
                     │     │        ├─ `contribute[8](self._row_regs[chunk], idx)`
                     │     │        │  └─ `square[8](tile, idx)`                [[row-square|C · square]]
                     │     │        │     ├─ `tile.cast[accum]()` → eight FP32 values
                     │     │        │     └─ return tile_accum * tile_accum → eight squares
                     │     │        └─ `state.accumulate[FP32,8](squares, positions)`
                     │     │           └─ ReduceSum.accumulate                 [[sum-accumulate|D · add lanes]]
                     │     │              ├─ Self.pad converts/pads the contribution to eight lanes
                     │     │              └─ self.acc += contribution → eight lane-wise additions
                     │     ├─ [4 · 04.1.4] `pjoin(state, self.ctx)`             [[row-join|A · join dispatch]]
                     │     │  └─ `_gpu_pjoin(state, ctx)` → block branch        [[gpu-join|B · block join]]
                     │     │     ├─ `s = state.reduce()`                       [[sum-horizontal|D · sum eight lanes]]
                     │     │     │  └─ ReduceSum.reduce → self.acc.reduce_add()
                     │     │     │     Return ReduceSum[FP32,1]; thread 1's scalar is 1496.
                     │     │     ├─ `s.join_parallel(BlockReducer[256]())`      [[sum-parallel|D · join threads]]
                     │     │     │  └─ `reducer.sum(s.acc[0])`                  [[gpu-block-reducer|B · BlockReducer.sum]]
                     │     │     │     └─ `block.sum[block_size=256, broadcast=True](val)`
                     │     │     │        └─ `_block_reduce` → `_block_reduce_with_padding`
                     │     │     │           ├─ eight warps compute eight warp sums
                     │     │     │           ├─ warp leaders store sums; barrier()
                     │     │     │           ├─ warp 0 adds eight sums; its unused lanes use zero
                     │     │     │           ├─ leader stores full sum; barrier(); all threads read it
                     │     │     │           └─ final barrier() protects shared-memory reuse
                     │     │     └─ `state = State(s)` → full sum repeated in eight SIMD lanes
                     │     └─ `return state` → caller reads `.acc` → ssq
                     │        Return to the same body; the next expression computes inv_rms.
                     │
                     │  SOURCE · [[row-cached-accumulate|cached contribution call]] · [[gpu-block-sum|block.sum]] · [[gpu-block-shared|warp sums, shared memory and barriers]]
                     │
                     │  **Read each part of state.accumulate[FP32,8](squares, positions).**
                     │
                     │  state       this thread's ReduceSum[FP32,8] object, created by M()
                     │  state.acc   its eight FP32 running totals; each SIMD lane is one total
                     │  accumulate  updates those totals by adding corresponding lanes
                     │  FP32        compile-time val_dtype: the incoming squares use Float32
                     │  8           compile-time w: eight values handled by this thread per call
                     │  squares     runtime SIMD[FP32,8]: the eight values returned by square
                     │  positions   runtime SIMD[int64,8]: each value's channel index in the row
                     │
                     │  `[FP32,8]` specializes the method; `(squares, positions)` supplies values.
                     │  The walkthrough names the source's two argument expressions squares/positions.
                     │  The state also uses FP32 here. Input BF16 values are cast before squaring.
                     │  SOURCE · [[sum-state|state and argument types]] · [[row-square|cast then square]]
                     │
                     │  **See both calls — the same thread and illustrative values as 04.1.3.**
                     │
                     │  chunk 0: pos = 1*8 + 0*2048 = 8; tile = X[5,8:16]
                     │    positions        [8,9,10,11,12,13,14,15]
                     │    original values  [1,2,3,4,5,6,7,8]
                     │    squares          [1,4,9,16,25,36,49,64]
                     │
                     │  chunk 1: pos = 1*8 + 1*2048 = 2056; tile = X[5,2056:2064]
                     │    positions        [2056,2057,2058,2059,2060,2061,2062,2063]
                     │    original values  [9,10,11,12,13,14,15,16]
                     │    squares          [81,100,121,144,169,196,225,256]
                     │
                     │  Each call adds its squares to the same thread-local state:
                     │
                     │  state.acc initially          [ 0,  0,  0,  0,  0,  0,  0,  0]
                     │  after square/add of chunk 0  [ 1,  4,  9, 16, 25, 36, 49, 64]
                     │  after square/add of chunk 1  [82,104,130,160,194,232,274,320]
                     │                                  │ sum the eight lanes
                     │                                  ▼
                     │  thread 1's scalar contribution  1496
                     │                                  │ join all 256 threads
                     │                                  ▼
                     │  S = sum of squares over every channel of X[5,:]
                     │                                  │ repeat in each thread's wide state
                     │                                  ▼
                     │  returned state.acc = [S,S,S,S,S,S,S,S]
                     │  ssq                = [S,S,S,S,S,S,S,S]
                     │
                     │  S cannot be determined from thread 1's values alone; the other threads
                     │  contribute the remaining channels. Gamma is read later by write.
                     │
                     │  Example lane 0: state.acc[0] = 1*1 + 9*9 = 82, from channels 8 and 2056.
                     │  Each accumulator lane combines that lane's values across this thread's tiles.
                     │  **ReduceSum ignores positions:** it adds squares[j] to state.acc[j].
                     │  Positions travel through the generic interface for reductions such as ArgMax,
                     │  which must remember the channel index where a selected value occurred.
                     │  SOURCE · [[sum-accumulate|lane-wise addition; idx is unused]]
                     │
                     │  **The two methods named reduce have different jobs.**
                     │
                     │  row.reduce(square, load)   Row method: visit tiles, accumulate, join, return
                     │  state.reduce()            ReduceSum method: collapse this thread's eight lanes
                     │  state.accumulate(...)     ReduceSum method: add one tile's contributions lane by lane
                     │
                     │  The cached contribution call in source is:
                     │
                     │  `state.accumulate[Self.accum, Self._W](`
                     │      `contribute[Self._W](self._row_regs[chunk], idx),`
                     │      `Self._index_vector[Self._W](pos),`
                     │  `)`
                     │
                     │  Read inside out: square returns its values before accumulate receives them.
                     │  `_index_vector` supplies channel positions; ReduceSum does not use those indices.
                     │  The original cached X stays unchanged and is reused by row.elementwise.
                     │
                     │  **Where do the other branches fit?**
                     │
                     │  _fuse=False: `_gpu_reduce(..., state, reduce_tile)` visits assigned positions.
                     │  Its callback calls load → square → accumulate; pjoin still combines the result.
                     │  Invalid tile positions contribute nothing; threads still participate in the join.
                     │  The _num_phases > 1 branch is for the phased schedule described in 04.1.7–04.1.8.
                     │  That branch is inactive in this ordinary block example, which uses one launch.
                     │  SOURCE · [[gpu-reduce-state|streaming traversal]] · [[row-reduce|Row.reduce branch selection]]
<!-- /rms-fold:row-reduction -->
                     ├─ [5 · 04.1.5] `inv_rms = rsqrt(ssq / 4096.0 + epsilon)`
                     │  Every thread has the same row-5 factor.
                     ├─ define write; its definition does not store Y
                     └─ `row.elementwise(write, load)`        [[row-elementwise|A · output pass]]
                        └─ for each original cached X tile
                           └─ `g[8](tile, idx)` = `write[8](tile, idx)`
                              ├─ load gamma[8:16] or gamma[2056:2064]
                              ├─ X tile × inv_rms × (gamma tile + weight_offset)
                              │  Apply the configured multiply/cast order.
                              └─ `output_fn[8,alignment](idx.coord, result)`
                                 Write Y[5,8:16] or Y[5,2056:2064].

The 1496 value covers only thread 1's sixteen illustrative inputs. The join
adds every thread's contribution before anyone uses the full row's inv_rms.
All 256 threads follow body for row 5, each with its own Row/state and channel
positions. Together they write Y[5,:]; other blocks handle other token rows.
The original X tiles remain available while ReduceSum separately accumulates squares.

SOURCE · [[row-cache-load|two cached loads]] · [[row-square|square callback]] · [[sum-parallel|ReduceSum.join_parallel]]
SOURCE · [[row-join|shared pjoin]] → [[gpu-join|GPU pjoin]] → [[gpu-block-reducer|BlockReducer.sum]]
SOURCE · [[row-write|write callback]] → [[rms-lambda-store|output accessor]]

**Translate the callback names while reading.**

    contribute = square          calculate the eight squared contributions
    Row's input_fn = load        obtain an original X tile when needed
    g = write                    normalize/scale that X tile and store Y
    C's load → outer input_fn    forward to the activation accessor

**After this cached path is clear, read the alternatives.**

    streaming path: no cache fill in Row's constructor; no X read here
    ├─ row.reduce → `_gpu_reduce(..., state, reduce_tile)`
    │  └─ for assigned positions: load → square → accumulate, then pjoin
    └─ row.elementwise → `_gpu_reduce(..., emit_tile)`
       └─ for assigned positions: load original X again → write

The GPU helper visits positions; callbacks supply the math. The streamed and
cached paths produce the same kind of row statistic and per-channel output.
SOURCE · [[gpu-reduce-state|stateful traversal]] · [[gpu-reduce-map|output traversal]] · [[row-cache|cache conditions]]

Bounds/tails are in 04.1.6; phases and the separate split-K schedule are in
04.1.7–04.1.8. This block example performs reduce and write in one launch.
The launch comment below keeps the separate BS and COOPERATIVE_BLOCK_SIZE branches.

A imports B's helpers as `_gpu_launch`, `_gpu_reduce`, and `_gpu_pjoin`.
Calls back into A or C still execute on GPU once inside the device entry.
`body` is the callback inside this kernel. Definitions and source-file changes
do not themselves enqueue work. Captures carry accessors/views; they do not
copy all X/gamma/Y values. `ctx_p` is the row Context; DeviceContext is the
host queue handle. These are source calls that may be inlined, not a GPU trace.
SOURCE · [[row-gpu-import|A/B imports]] · [[callable-kernel|device-entry selection]] · [[callable-pack|launch argument pack]]

<!-- rms-comment:flat-shape -->
SOURCE · "Flat" describes the shape's dimension structure

Here `shape` is a Coord describing dimensions. The predicate is:

    is_flat = (rank == flat_rank)
    rank      = number of top-level dimension entries
    flat_rank = number of leaf entries after flattening nested coordinates

Schematic dimension descriptions, not executable Mojo literals:

    (512, 4096)          two top-level entries, two leaves → flat; rank 2
    (512, (64, 64))      two top-level entries, three leaves → not flat

For X[512,4096], this assertion accepts an ordinary rank-2 shape. It does not
reshape X into a 1D tensor, inspect its values, or check memory contiguity.
The `comptime assert` checks the Coord type's structure during specialization;
the dimension sizes themselves can still be runtime values.

SOURCE · [[flat-shape|Coord.rank, flat_rank and is_flat]]

<!-- rms-comment:simd-width -->
SOURCE · Choose a vector width and a type for the reduction arithmetic

First distinguish three similar names:

    dtype       input/output element TYPE              example: BF16
    accum       reduction arithmetic TYPE              example: FP32
    ssq         actual sum-of-squares VALUE             computed later

`get_accum_type[dtype]()` selects `accum` at compile time. In this call, BF16
and FP16 use FP32; FP32 stays FP32. Widening intermediate values reduces
rounding error during the sum. It does not convert the entire input buffer.

Now read the helper's arguments:

    rowwise.pick_simd_width[
        ReduceSum[accum, 1],    reduction-state TYPE at one lane
        target,                target used to select natural SIMD widths
        64,                    GPU reduction-state budget: BYTES per thread
        dtype, accum           element types whose natural widths are compared
    ]()

`ReduceSum` is a struct that holds an accumulator and knows how to add and
combine partial sums. In the picker, `ReduceSum[accum,1]` is only a type used
to estimate storage. It does not perform a sum or force the chosen width to 1.

`rowwise.pick_simd_width` is defined in algorithm/rowwise.mojo:

    candidate W = maximum natural SIMD width among dtype and accum
    ├─ CPU → return that width
    └─ GPU → while sizeof(one-lane reduction state) * W > 64 and W > 1:
                halve W
             return the resulting width

Illustration: IF target widths are BF16=8 and FP32=4, candidate W=8.
A ReduceSum state with one FP32 accumulator occupies 4 bytes:
4 * 8 = 32 bytes ≤ 64, so W stays 8. These are sizing calculations,
not a measurement of the kernel's total registers or GPU occupancy.

W counts values per vector callback. It is not the number of threads in a
warp or the row length (4096). Backend traversal can use narrower callbacks
for tails or other layout constraints; `params` supplies the body context.

SOURCE · [[accum-type|get_accum_type]] · [[simd-picker|pick_simd_width]] · [[sum-state|ReduceSum]]

<!-- rms-comment:axis-scalar -->
SOURCE · Make one floating-point divisor from the row length

    axis_size                         4096 (static or runtime dimension value)
        │ Int(axis_size)
        ▼
    integer length                    4096
        │ Scalar[accum](...)
        ▼
    axis_size_accum                    4096.0 in FP32, if accum=FP32

`Scalar[T]` is a one-lane SIMD type: conceptually `SIMD[T,1]`.
The square brackets select its dtype; the parentheses construct/convert the
value. `Scalar[accum](Int(axis_size))` therefore makes ONE numeric value,
ready for the later `ssq / axis_size_accum` division.

It neither allocates an array of length 4096 nor loads 4096 activations.
When ssq has several SIMD lanes, scalar arithmetic supplies the same divisor
to each lane. The value is captured by `body` for the row calculation.

SOURCE · [[scalar-type|std/simd.mojo · Scalar alias]] · [[math|rms_norm setup and division]]

<!-- rms-comment:square-tile -->
SOURCE · Here a "tile" is the small SIMD vector passed to square

`tile: SIMD[dtype,width]` contains activation values for one callback.
It is not a new tensor allocation or the TileTensor view used for gamma.
For the last-axis RMSNorm example, its lanes cover adjacent channels:

    X[row, col : col+width]
              │ load(idx) → input_fn(...), or previously cached input
              ▼
    tile          [3, 4, 0, 0]      illustrative width=4
              │ tile.cast[accum]()
              ▼
    tile_accum    [3, 4, 0, 0]      values represented in FP32
              │ tile_accum * tile_accum
              ▼
    contribution  [9,16, 0, 0]      per-lane squares, not yet their sum

`width` specializes how many values this particular callback receives.
`idx` describes their position; square does not need it because squaring
depends only on the values. The empty `{}` means square captures no runtime
variables from its enclosing scope. `accum` is already a compile-time type.

The return value feeds ReduceSum inside `row.reduce(square,load)` below.
For a 4096-channel row, traversal supplies enough tiles/participants to cover
the whole row; this four-value illustration is only a small arithmetic example.

SOURCE · [[math|square callback]] · [[row-reduce|Row.reduce invokes its contribution callback]]

<!-- rms-comment:sum-squares -->
SOURCE · square supplies contributions; ReduceSum combines them

**Does this call square and load?** It calls square for each assigned tile.
It calls load in the streaming path; the cached path already has the X values.
In 04.1's cached example, thread 1 processes X[5,8:16] and X[5,2056:2064].
Steps 04.1.3–04.1.4 explain the per-thread accumulation and block join below.
The block-route call tree is:

`row.reduce[ReduceSum[accum, params.simd_width]](square, load)`   GPU
└─ `Row.reduce` in algorithm/rowwise.mojo                       [[row-reduce|source]]
   ├─ bind `contribute = square`, method's `input_fn = load`
   ├─ create `state = ReduceSum[accum,W]()` → zero accumulator  [[sum-state|state type]]
   ├─ choose ONE input path at compile time
   │  ├─ cached (`_fuse=True`)
   │  │  └─ for each cached tile
   │  │     ├─ `contribute(tile, idx)` = `square(tile, idx)`    [[row-square|square]]
   │  │     │  └─ cast and square → return contributions
   │  │     └─ `state.accumulate(...)` → add returned contributions
   │  └─ streaming (`_fuse=False`)
   │     └─ `_gpu_reduce(..., state, reduce_tile)`             [[gpu-reduce-state|GPU traversal]]
   │        └─ `reduce_tile[ws](state, idx)` for assigned coordinates
   │           ├─ method's `input_fn[ws,al](idx)` = `load[ws,al](idx)`
   │           │  └─ outer `input_fn[ws,al](idx.coord)` → activation values
   │           ├─ `contribute[ws](tile,idx)` = `square[ws](tile,idx)`
   │           │  └─ cast → per-lane squares
   │           └─ `state.accumulate(...)` → add contributions
   ├─ `pjoin(state, self.ctx)`                                 [[row-join|shared dispatch]]
   │  └─ `_gpu_pjoin` → combine lanes and block participants    [[gpu-join|GPU reduction]]
   └─ return state → caller reads `.acc` → `ssq`

The GPU helper named `reduce` performs tile traversal; `ReduceSum` provides
the state/addition operations, and `pjoin` combines participants. All these
calls execute inside the same GPU kernel for the ordinary block route.

`ReduceSum[accum,W]` is a type with an `acc: SIMD[accum,W]` value field.
`accum` is the arithmetic dtype; `.acc` is the numeric result, assigned to ssq.
Thread 1's illustrative contribution is 1496 before the block join. After
pjoin, ssq includes all 256 threads' contributions over row 5's 4096 channels.
Each token row gets its own sum; the join does not mix token rows.

Other schedules can store partial sums and combine them in a later launch.
That split-row path is separate from the `_BlockKernel` tree above; a partial
sum is not yet the full-row statistic. The earlier SIMD picker used a one-lane
ReduceSum type for sizing; this call uses the width of the selected context.

<!-- rms-comment:inverse-rms -->
SOURCE · Convert the sum of squares into a normalization factor

    ssq / axis_size_accum                 mean of the squared values
                 │
                 ▼
    mean_square + epsilon                stabilize the denominator
                 │
                 ▼
    rsqrt(...) = 1 / sqrt(...)            inverse root mean square

For each row r, with D channels:

    ssq[r]     = sum over c of X[r,c]^2
    inv_rms[r] = 1 / sqrt(ssq[r] / D + epsilon)
    Y[r,c]     = (X[r,c] * inv_rms[r]) * (gamma[c] + weight_offset)

The formula omits dtype-rounding steps; `multiply_before_cast` below chooses
whether gamma multiplication happens before or after casting the normalized
value back to dtype. RMSNorm does not subtract the activation mean.

Small arithmetic example, using epsilon=0 only to make the numbers exact:

    X = [3,4,0,0] → ssq=25 → mean_square=25/4=6.25
       → sqrt=2.5 → inv_rms=0.4 → normalized=[1.2,1.6,0,0]
    gamma=[1,2,1,1], weight_offset=0 → Y=[1.2,3.2,0,0]

The configured epsilon is normally positive. A zero-valued row then still
has a nonzero denominator.

Only `epsilon.cast[accum]()` is under `comptime` here: the compiler converts
that fixed setting to the arithmetic dtype. `ssq` depends on activations,
so the mean-square and inverse-RMS calculation happen during execution.
For last-axis RMSNorm, the same row factor scales every channel in that row;
`inv_rms.slice[width]()` supplies the width needed by each write callback.

SOURCE · [[math|rms_norm · ssq, inv_rms and the write callback]]

<!-- rms-comment:row-elementwise -->
SOURCE · Row.elementwise calls write with each assigned activation tile

**Yes, it calls write.** Its internal callback parameter is named `g`.
In 04.1.5, thread 1 calls it for its two original cached X tiles. The calls
read gamma[8:16] and gamma[2056:2064], then write the matching Y slices.
The block-route call tree is:

`row.elementwise(write, load)`                                  GPU
└─ `Row.elementwise` in algorithm/rowwise.mojo                  [[row-elementwise|source]]
   ├─ bind `g = write`, method's `input_fn = load`
   └─ choose ONE input path at compile time
      ├─ cached (`_fuse=True`)
      │  └─ loop over this thread's cached X tiles
      │     └─ `g[W](self._row_regs[chunk], idx)` = `write[W](tile, idx)`
      └─ streaming (`_fuse=False`)
         └─ `_gpu_reduce(..., emit_tile)`                      [[gpu-reduce-map|GPU traversal]]
            └─ `emit_tile[ws](idx)` for assigned coordinates
               ├─ method's `input_fn[ws,al](idx)` = `load[ws,al](idx)`
               │  └─ outer `input_fn[ws,al](idx.coord)` → original X tile
               └─ `g[ws](tile,idx)` = `write[ws](tile,idx)`

Both paths call the same RMSNorm callback:

`write[width](tile, idx)`                                       [[row-write|RMSNorm write]]
├─ load gamma for the current channel(s)
├─ normalize X using `inv_rms`, then apply gamma/offset and cast order
└─ `output_fn[width,alignment](idx.coord, result)`              [[rms-lambda-store|output accessor]]
   └─ generated epilogue / output store → Y

No square callback runs in this output pass. It uses original X values,
the completed row statistic, and gamma. Y keeps X's shape.
The GPU helper's stateless `reduce` overload here only visits tiles; this
output pass does not perform another sum or call pjoin.

**Why supply load again?** It supplies X when no cache is available.
`is_cached=True` requests reuse when the cache conditions hold: a GPU route
outside split-K, a known positive inner-axis length divisible by the SIMD
width, and a per-thread input strip within the cache budget. Otherwise the
method reads X again. SOURCE · [[row-cache|the exact cache conditions]]

This Row method executes inside the already submitted kernel; it does not
enqueue a separate max.algorithm.elementwise kernel. Row's `_fuse` cache
policy reuses values. Compiler fusion into the input/output callbacks is
a separate mechanism, described in cell 03. Split-row schedules run the
final output callback only after the row statistic is complete.

<!-- rms-comment:row-launch -->
SOURCE · How rms_norm reaches enqueue, and which block size is used

`rms_norm[...](input_fn, output_fn, shape, axis_size, gamma, context)`
├─ select arithmetic types and vector width; create body closure
└─ `rowwise.launch[...](body, shape, context)`                   [[dispatch|algorithm/rowwise.mojo]]
   ├─ CPU specialization → `_cpu_launch(...)`                   [[cpu|CPU worker route]]
   └─ GPU specialization → `_gpu_launch(...)`                   [[row-gpu-import|import alias]]
      └─ `algorithm/gpu/rowwise.mojo: launch(...)`               [[gpu|GPU launch]]
         ├─ special wide-index fallback, when required
         └─ otherwise → `_launch(body, shape, ctx)`             [[gpu-dispatch|choose GPU route]]
            ├─ select traversal, effective SIMD width, block count and size
            └─ selected block dispatcher constructs `_BlockKernel` and enqueues it

**Keep the selected kernel parameters and launch dimensions together.**
The source contains different branches, not interchangeable spellings of BS:

`_launch(...)` selects a route
├─ inner-axis block route                                     [[gpu-variable-block|variable-BS example]]
│  ├─ `block_params.BLOCK_SIZE = BS`
│  └─ `ctx.enqueue_function(`
│        `_BlockKernel[rank, block_params, Body](body, shape_dc),`
│        `grid_dim=num_blocks, block_dim=BS, attributes=...)`
│     BS is specialized by the chosen dispatcher. The default block variant
│     uses `block_params.BLOCK_SIZE = BLOCK_SIZE` and `block_dim=BLOCK_SIZE`.
│     SOURCE · [[gpu-default-block|default block variant]]
└─ cooperative non-inner-axis route                            [[gpu-cooperative-block|cooperative launch]]
   ├─ `coop_params.BLOCK_SIZE = COOPERATIVE_BLOCK_SIZE`
   ├─ `coop_params.simd_width = 1`
   └─ `ctx.enqueue_function(`
         `_BlockKernel[rank, coop_params, Body](body, shape_dc),`
         `grid_dim=coop_num_blocks, block_dim=COOPERATIVE_BLOCK_SIZE, attributes=...)`

The shared wrapper supplies defaults BLOCK_SIZE=256 and
COOPERATIVE_BLOCK_SIZE=128. A selected inner-axis dispatcher can choose a
different BS. Llama's last-axis RMSNorm is an inner-axis case; this does not
guarantee the block route because other dispatch conditions also apply.
Keep `params.BLOCK_SIZE` consistent with the submitted block dimension.

`ctx.enqueue_function(k, ...)` launch settings
├─ `grid_dim=num_blocks` → how many blocks are submitted
├─ `block_dim=BS` → how many GPU threads are in each block
└─ `attributes=pdl_launch_attributes(_PDL_LEVEL)` → dependency launch attributes
   └─ device entry uses `with PDL():`; these attributes do not choose the RMS math

`rowwise.launch[...]` settings supplied by rms_norm
├─ `axis=reduce_dim` → default rank-1; [512,4096] reduces 4096 channels per row
├─ `simd_width=simd_width` → vector width request; backend handles layout/tails
├─ `target=target` → CPU or GPU specialization
├─ `num_phases=2` → reduction phase followed by the final output phase
├─ `dtype_size=size_of[dtype]()` → bytes per value; informs split-row scheduling
└─ `computationally_expensive=True` → GPU scheduling hint, ignored on CPU

**Two phases do not automatically mean two GPU launches.** The ordinary
block route performs reduce and write inside one `_BlockKernel.__call__`.
Some long-row schedules coordinate partial sums across separate launches.
`body` is the RMSNorm callback executed by the selected kernel, not a second
kernel independently enqueued by this block entry.

The full enqueue → device entry → body → load/square/write tree is in the
opening callback-map comment. `context` is the host device/queue handle;
`ctx_p` inside body is the row execution context supplied by the GPU kernel.
Submission can return before Y stores finish; later work follows the
execution dependencies. The trees are SOURCE explanations, not GPU traces.
