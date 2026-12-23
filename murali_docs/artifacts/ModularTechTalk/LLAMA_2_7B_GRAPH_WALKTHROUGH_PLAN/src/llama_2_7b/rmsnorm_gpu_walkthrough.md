**Start with 04.1.1 and use “Next” at the bottom of each step.** Follow one row all the way to its output before opening the bounds and split-K sections. [Section 04's call tree](#comment-body-rms-math-navigation) maps these same steps onto the source functions.

```text
One block route, in execution order:

row + thread → load SIMD tiles → square → accumulate
                                             │
                                             ▼
                  write Y ← gamma × X × inv_rms ← join all thread sums

04.1.1–04.1.5: the main calculation
04.1.6:        bounds and uneven sizes
04.1.7–04.1.8: phases and the separate split-K schedule
04.1.9:        execution timeline and runtime
```

SOURCE · The running example is a **selected, cached block route** with BF16 X/Y/gamma, FP32 arithmetic, static width 4096, 256 threads per block, and SIMD width 8. Use T=512 and grid=512 to picture it. These are illustrative selected settings; dispatch can choose other routes. Accessors in this example perform ordinary tensor loads/stores. No GPU timing is claimed.

<!-- rms-topic:map|Give each row and thread its work -->
**What are we calculating?** One normalization factor for each token row, then one output for each channel:

```text
X[T,4096]                  gamma[4096]                  Y[T,4096]
activations                learned scale               normalized activations

row r: X[r,0:4096] ──► ssq[r] = sum(X[r,c]^2)
                              inv_rms[r] = 1/sqrt(ssq[r]/4096 + epsilon)
          │                         │
          └────── multiply ─────────┘
                     │
                     └──── × (gamma[c] + weight_offset) ──► Y[r,c]
```

The labels `ssq[r]` and `inv_rms[r]` describe logical per-row results. The block route holds these in thread-local values; it does not allocate a separate T-element statistics tensor here.

**Follow block 5, thread 1 throughout the next steps.**

```text
host: enqueue _BlockKernel, grid=512, block=256
  │
  ▼ GPU: _BlockKernel.__call__ runs on the launched threads
block 0 ──► row 0       block 5 ──► row 5       block 511 ──► row 511
                            │
                            ├─ thread 0
                            ├─ thread 1  ← follow this thread
                            ├─ ...
                            └─ thread 255

All 256 threads in block 5 invoke body for row 5.
They own different channel positions; together they cover that row.
```

The actual entry calls `body` inside its row loop:

[[snippet:block-entry]]

`grid_dim.x` is the number of blocks. If the grid is smaller than T, block b handles rows `b, b+grid_dim.x, b+2*grid_dim.x, ...` while the row number is below T. With grid=T=512, each block handles one row.

**State carried into body:** shape and axis, input/output accessors, gamma view, axis length, and arithmetic settings. `ctx` here is the row execution context. The host `DeviceContext` was the launch/queue handle.

SOURCE · [[block-kernel|_BlockKernel]] · [[row-body|RMSNorm body]]

<!-- rms-topic:tiles|A tile is eight values owned by one thread -->
**A SIMD tile here is a small value vector, `SIMD[dtype,width]`.** For W=8, it holds eight activation values. It is not the entire row and it is not a group of eight GPU threads.

```text
one GPU thread                         NVIDIA warp in this illustration
└─ SIMD[BF16,8]                        └─ 32 GPU threads
   ├─ lane 0: one value                   each thread has its own SIMD values
   ├─ lane 1: one value
   └─ ... lane 7: one value

4096 channels / 8 values per tile = 512 tiles in one row
512 tiles / 256 threads           = 2 tiles per thread
```

For this block route, the channel positions follow:

```text
col(t, chunk) = t*W + chunk*(B*W)        B=256, W=8, B*W=2048

thread       tile 0                     tile 1
   0         X[5,   0:   8]             X[5,2048:2056]
   1         X[5,   8:  16]             X[5,2056:2064]  ← our thread
   2         X[5,  16:  24]             X[5,2064:2072]
 ...
 255         X[5,2040:2048]             X[5,4088:4096]

tile 0 across all threads covers channels    0–2047
tile 1 across all threads covers channels 2048–4095
```

The slice end is exclusive: `8:16` means channels 8 through 15. A BF16 tile has 8×2=16 bytes of values. Two cached tiles contain 32 bytes per thread; this is a value-size calculation, not a measured register allocation.

**Who loads these tiles?** In our cached route:

```text
body creates Row(..., load)
└─ Row.__init__ sees cache eligibility (_fuse=True)
   └─ for this thread's two positions
      └─ load[8,alignment](idx)
         └─ input_fn[8,alignment](idx.coord)
            └─ GPU read of X → self._row_regs[chunk]

thread 1's cached values:
  _row_regs[0] = X[5,8:16]
  _row_regs[1] = X[5,2056:2064]
```

These cached tiles belong to the thread's Row value. The reduction and output pass reuse them. When caching is unavailable, those passes invoke load separately; the arithmetic is the same.

SOURCE · [[row-cache|cache conditions]] · [[row-cache-load|constructor's tile load]] · [[row-load|load forwards to the input accessor]]

<!-- rms-topic:accumulate|Square the tiles; understand M and M() -->
**`M` is a type parameter naming the reduction-state type.** In this RMSNorm call:

```text
row.reduce[ReduceSum[accum, params.simd_width]](square, load)
           └────────────────┬────────────────┘
                            ▼
          M = ReduceSum[FP32,8]           TYPE in our example
          M()                             construct one instance of that type
          var state = M()                 this thread's running state
          state.acc                       its eight FP32 accumulator values

M is not a matrix dimension or a buffer of M elements.
M() invokes the selected type's initializer; for ReduceSum it starts at zero.
```

The `ReduceSum` initializer contains:

[[snippet:state-zero]]

`accum` is the **dtype FP32**. `state.acc` is the **numeric accumulator**. The generic Row code also supports other state types, whose initial values and fields can differ.

**Now execute square for each of thread 1's two cached tiles.** Here is the actual callback:

[[snippet:square]]

`tile.cast[accum]()` widens the eight values to FP32; multiplication squares corresponding lanes. The callback returns eight squares. It does not sum them.

Use these illustrative values at our thread's assigned positions:

```text
X[5,8:16]       = [1, 2, 3, 4, 5, 6, 7, 8]
X[5,2056:2064]  = [9,10,11,12,13,14,15,16]

state.acc initially       [  0,  0,  0,  0,  0,  0,  0,  0]
square(first tile)        [  1,  4,  9, 16, 25, 36, 49, 64]
                          └──────── lane-wise ADD ──────────┘
state.acc after tile 0    [  1,  4,  9, 16, 25, 36, 49, 64]
square(second tile)       [ 81,100,121,144,169,196,225,256]
                          └──────── lane-wise ADD ──────────┘
state.acc after tile 1    [ 82,104,130,160,194,232,274,320]

sum these eight lanes → thread 1 contributed 1496
                        (only its 16 values, not the whole row)
```

The call sequence is `square(tile,idx)` → return contributions → `state.accumulate(contributions,...)`. `ReduceSum.accumulate` adds lane by lane. Other threads build their own independent states in the same way.

**Where does that happen in source?** `Row.reduce` calls its callback argument `contribute`. Passing `square` supplies that callback, so `contribute[8](...)` below calls `square[8](...)`.

```text
body → row.reduce[ReduceSum[FP32,8]](square, load)
└─ Row.reduce                         contribute = square; input_fn = load
   ├─ state = M()                     this thread's eight zeroed accumulators
   ├─ for each valid cached tile owned by this thread
   │  ├─ contribute[8](_row_regs[chunk], idx) → square[8](tile, idx)
   │  │  └─ cast to FP32, square each lane, return eight contributions
   │  └─ state.accumulate[FP32,8](returned contributions, channel indices)
   │     └─ ReduceSum.accumulate → add each contribution to its own lane
   └─ pjoin(state, ctx)               combine threads afterward; see 04.1.4
```

The actual call in the **cached branch of `Row.reduce`**, in `max/kernels/src/algorithm/rowwise.mojo`, is:

[[snippet:cached-accumulate]]

Read the nested expression from inside out: `contribute(...)` returns the squared tile, then `state.accumulate(...)` receives it. The `square` callback itself only returns values; `Row.reduce` makes both calls. This branch reads the tile already cached in `_row_regs`, so it does not call load again here.

The body of **`ReduceSum.accumulate`**, in `max/kernels/src/graph_compiler/builtin_kernels/monoids.mojo`, is:

[[snippet:sum-accumulate]]

Here `self` is that thread's `state`, and `val` is the returned squared tile. `Self.pad` converts to the accumulator dtype and pads a narrower tile with zeros; our eight-lane tile already fills the eight-lane state. `+=` adds corresponding lanes. The channel indices are supplied by the generic reduction interface; `ReduceSum.accumulate` does not use them. The block-wide join happens after the tile loop.

SOURCE · [[row-reduce|Row.reduce and M()]] · [[sum-state|ReduceSum state and accumulate]] · [[sum-horizontal|horizontal sum of a thread's SIMD lanes]]

<!-- rms-topic:join|Join the thread sums and give everyone the result -->
At this point each thread has only part of the sum. **Joining means adding those partial results together.** It is a collective operation within this block, not a CPU thread join.

```text
thread 0: eight lane totals ── horizontal sum ──► q0
thread 1: eight lane totals ── horizontal sum ──► q1=1496
thread 2: eight lane totals ── horizontal sum ──► q2
 ...
thread255: eight lane totals ─ horizontal sum ──► q255
                                                   │
                                                   ▼
                     ssq[5] = q0 + q1 + ... + q255
                                                   │
                      broadcast the result ────────┘
                      ├─ thread 0 gets ssq[5]
                      ├─ thread 1 gets ssq[5]
                      └─ ... thread 255 gets ssq[5]
```

`Row.reduce` calls `pjoin`. The GPU block branch contains:

[[snippet:block-join]]

Read those lines in order: `state.reduce()` collapses each thread's SIMD lanes into a one-lane state; `join_parallel` combines the threads; `State(s)` constructs the wide state from that joined scalar. For ReduceSum this broadcasts the scalar across its SIMD lanes, so later width-specific callbacks can read it uniformly.

**How does the block combine 256 threads?** For this FP32 sum on the illustrated 32-thread-warp GPU, `BlockReducer.sum` calls `block.sum(..., broadcast=True)`:

```text
256 thread scalars
├─ warp 0: threads   0– 31 ──► warp sum 0 ──┐
├─ warp 1: threads  32– 63 ──► warp sum 1 ──┤
├─ ...                                    ├─ warp leaders write shared memory
└─ warp 7: threads 224–255 ──► warp sum 7 ──┘
                                           │
                              block barrier: warp sums are ready
                                           │
                              warp 0 adds the eight warp sums
                              unused lanes contribute zero
                                           │
                              leader writes the block sum to shared memory
                                           │
                              barrier → every thread reads the same sum
                                           │
                              final barrier protects shared-memory reuse
```

Shared memory is temporary storage visible to threads in the same block. Warp reductions exchange/combine lane values; the source's block helper supplies the shared-memory handoff and barriers between warps. Inactive data positions contribute zero but still participate in the required collective operations.

**Brief source call stack for this diagram** — the selected 256-thread block route with FP32 sums:

```text
Row.reduce(square, load)
└─ pjoin(state, ctx)                         algorithm/rowwise.mojo
   └─ _gpu_pjoin(state, ctx)                 algorithm/gpu/rowwise.mojo: pjoin
      ├─ s = state.reduce()                 ReduceSum: eight lanes → one scalar/thread
      ├─ s.join_parallel(BlockReducer[256]())
      │  └─ BlockReducer.sum(s.acc[0])
      │     └─ block.sum[block_size=256, broadcast=True](val)
      │        └─ _block_reduce             scalar → tuple overload; eight warps
      │           └─ _block_reduce_with_padding
      │              ├─ warp.sum           each warp combines its 32 thread scalars
      │              ├─ lane 0 per warp → shared_mem[warp_id] = warp sum
      │              ├─ barrier()          all eight warp sums are ready
      │              ├─ warp 0 only
      │              │  ├─ lanes 0–7 load sums; lanes 8–31 use zero
      │              │  ├─ warp.sum        combine the eight sums
      │              │  └─ lane 0 → shared_mem[0] = full block sum
      │              ├─ barrier()          final sum is ready for every thread
      │              ├─ every thread reads shared_mem[0]
      │              └─ barrier()          protect storage until all reads finish
      └─ state = State(s)                  full sum repeated in this thread's SIMD lanes
```

All participating GPU threads execute this collective; the lane/warp conditions select who performs each shared-memory operation. Inside the block helper, `warp_reduce_fn` forwards to `warp.sum`. After the calls return, each thread has the same row sum and continues to `inv_rms` in body.

SOURCE · [[row-join|shared pjoin dispatcher]] · [[sum-parallel|ReduceSum.join_parallel → reducer.sum]] · [[gpu-block-reducer|BlockReducer.sum]] · [[gpu-block-sum|block.sum → _block_reduce]] · [[gpu-block-shared|warp sums, shared memory and three barriers]]

Blocks working on different rows do not combine their statistics. Block 5's result belongs only to X[5,:]. Floating-point addition order can affect rounding; this parallel sum is not a promise of bit-for-bit agreement with a serial left-to-right sum.

SOURCE · [[gpu-join|GPU pjoin]] · [[gpu-block-reducer|BlockReducer]] · [[gpu-block-sum|block.sum]] · [[gpu-block-shared|shared-memory and barrier implementation]]

<!-- rms-topic:output|Compute inverse RMS, apply gamma, and write Y -->
Each thread now has the full row sum. The RMSNorm body evaluates:

[[snippet:inv-rms]]

```text
ssq[5] / 4096             mean square for row 5
       + epsilon          keep the denominator away from zero
       rsqrt(...)         reciprocal square root = 1 / sqrt(...)
               │
               ▼
         inv_rms for row 5
         the same value is available in every thread of block 5
```

Each participating thread follows this expression using the broadcast sum. Source-level execution does not send the sum to one special CPU routine. `rsqrt` can use a target-specific math implementation; the code does not guarantee a particular machine instruction or cycle count.

**Return to thread 1's two original X tiles.** `row.elementwise(write,load)` invokes write on each of them. This excerpt locates gamma and normalizes X:

[[snippet:gamma-load]]

```text
thread 1, row 5
├─ tile 0: cached X[5,8:16]
│  ├─ gamma[8:16]                 one gamma for each channel
│  └─ X tile × inv_rms[5] × gamma tile ──► Y[5,8:16]
└─ tile 1: cached X[5,2056:2064]
   ├─ gamma[2056:2064]
   └─ X tile × inv_rms[5] × gamma tile ──► Y[5,2056:2064]

another row, same channels:
X[6,8:16] × inv_rms[6] × gamma[8:16] ──► Y[6,8:16]
             differs       same learned gamma values
```

For this last-axis operation, `g_stride=1`: gamma's SIMD lanes refer to consecutive channels. Gamma is a read-only view of 4096 values shared logically across all token rows. The kernel reads it while producing output; it does not learn or update gamma.

The full scale is `gamma + weight_offset`. The example uses offset=0. The flag controls rounding order:

| Setting | Order of arithmetic |
|---|---|
| `multiply_before_cast=True` | Normalize and multiply gamma in `accum`, then cast the result to `dtype`. |
| `multiply_before_cast=False` | Cast the normalized value to `dtype`, then multiply gamma in that dtype. |

Finally `output_fn` stores each tile. All threads write disjoint channel ranges. Together they fill Y[5,:], while other blocks fill their rows. In this cached example, the output pass reuses X from the Row cache; gamma is loaded by write.

Arithmetic sanity check, still width 4096: if a row contains only 2s, gamma contains only 1s, offset=0, and epsilon=0 **for illustration**, then ssq=16384, mean square=4, inverse RMS=0.5, and Y contains only 1s. Real configured epsilon is normally positive.

SOURCE · [[row-write|write and cast-order branches]] · [[row-elementwise|output traversal]] · [[rsqrt|rsqrt implementation]]

<!-- rms-topic:bounds|Stay inside the row and handle SIMD tails -->
For our width 4096, W=8 example, each assigned tile is complete: 4096 is divisible by 8. The last tile is `4088:4096`; channel 4096 is never part of it.

**There are separate checks for rows and channels.**

```text
row selection:
  r = block_idx.x, then r += grid_dim.x
  process only while r < T

channel traversal within one row:
  lane_base = tile_base + thread_idx.x * W
  ├─ lane_base >= D → no load, square, or write at this position
  └─ lane_base < D
     ├─ at least W values remain → callback[W] on a full tile
     └─ fewer than W remain     → callback[1] for each valid value
```

The streaming block loop in the GPU helper is:

[[snippet:bounds]]

Here `lane_base` is the starting **channel coordinate of this thread's SIMD tile**. It is not a GPU warp lane ID. The cached route uses known, SIMD-divisible row widths and checks `pos < cols` before loading each complete tile.

**Distinguish the generic tail mechanism from the selected launch.** This block dispatcher normally chooses SIMD width 1 for a row width that is not divisible by its wider requested SIMD width. For example, a D=4099 row generally takes that scalar specialization here. The loop above also supports safe scalar tail callbacks when a selected context supplies a wider width.

```text
Generic tail illustration only: requested W=8, start=4096, D=4099
  available channels = 4096, 4097, 4098
  callback[1] at each valid channel
  no eight-value load from 4096 through 4103

Input/state handling:
  skip an invalid position → no contribution
  scalar contribution in a wider ReduceSum → unused state lanes padded with zero
  no work for a thread → its sum stays zero, but it still joins the block reduction
```

The same valid-coordinate traversal controls output and its gamma loads. These checks keep traversal within the supplied logical shape; tensor accessors and buffers must represent that shape. Skipping a tile does not mean returning early from a required block-wide barrier.

SOURCE · [[gpu-reduce-state|streaming traversal]] · [[row-cache-load|cached loads]] · [[gpu-default-block|SIMD divisibility in dispatch]] · [[sum-state|zero padding in ReduceSum]]

<!-- rms-topic:phases|What phase means, and when split-K applies -->
**You have now followed the complete ordinary block calculation.** A phase is a logical stage whose inputs must be ready before the next stage uses its results.

```text
ordinary block route for RMSNorm

ONE kernel launch
└─ sum squares across the row → join → inverse RMS → write all row values
   └──────── reduction stage ───────┘  └──── output stage ──────────────┘

rowwise.launch(num_phases=2) describes those two stages.
It does not force two launches or automatically activate split-K.
```

**Split-K means splitting the reduction axis across several blocks.** K refers to the dimension being reduced, not the number of token rows. In this implementation the *pointwise split-K* route coordinates dependent stages using separate kernel launches.

The dispatcher applies row-count and row-byte thresholds. For BF16 X[T,4096], one row is 4096×2=8192 bytes. FP32 makes it 16384 bytes. Both are below this source's 224 KiB threshold, so **the phased pointwise split-K route is not selected for either of these 4096-wide cases**, even at T=1.

To understand that branch separately, picture a much longer row: BF16 D=131072 is 256 KiB. A small number of such rows can satisfy the split-K conditions. The actual number of splits is chosen by dispatch; four splits are drawn below only to make the handoff visible.

```text
long row r split across S blocks

phase 0, first kernel launch: produce partial sums
  block (r,0) ──► p0 ─┐
  block (r,1) ──► p1 ─┤
  block (r,2) ──► p2 ─┼─ GPU scratch slots for this row
  block (r,3) ──► p3 ─┘
          │
          ▼ same-stream launch ordering makes phase-0 writes ready

phase 1, second kernel launch: consume partials and produce Y
  every block for row r combines p0+p1+p2+p3 → full ssq[r]
  every block computes inv_rms[r]
  each block writes only its own assigned channels
```

The host enqueues the same `_PointwiseSplitkKernel` type for `phase=0` then `phase=1`. Each launch creates fresh thread-local state and runs the same RMSNorm body. The scratch buffer carries partial results across launches; thread registers do not persist between them. This route uses launch ordering rather than a cross-block atomic completion counter.

**How does Row know what to do this time?** `i` is the zero-based reduction-call index inside body; RMSNorm has only one, so i=0. `phase` is the current launch's phase number.

[[snippet:phase-control]]

| RMSNorm phase | Condition | What Row.reduce does |
|---|---|---|
| 0 | `i == phase` | Create `partial = M()`, traverse this block's assigned X tiles, and store its partial sum. |
| 1 | `i < phase` | Read and combine the previously stored partials; return the full-row statistic. |

The general `i > phase` branch skips a future dependent reduction by returning its initial state. RMSNorm's i=0 does not take that branch in these two launches.

In phase 0, body may form an intermediate inverse from the returned partial, but `Row.elementwise` suppresses output until the final phase. That intermediate value is not the final row normalization; unused calculations may be optimized away. In phase 1, write uses the combined statistic.

Ordinary block parameters leave the internal phase machinery disabled. The pointwise split-K dispatcher explicitly sets `num_phases` in its context parameters, activating the `Row.reduce` branch above.

SOURCE · [[split-threshold|byte threshold]] · [[gpu-dispatch|complete dispatch conditions]] · [[split-phases|phase enqueue loop]] · [[split-kernel|_PointwiseSplitkKernel]]

<!-- rms-topic:splitk|splitk_reduce_tile, traversal, partial store, and combine -->
**Keep these three jobs separate:** choose positions, calculate a contribution, then save the block's combined partial.

```text
phase 0: Row.reduce
├─ partial = M()                     one running state per thread, initially zero
├─ _gpu_reduce(..., partial, splitk_reduce_tile)
│  └─ for each tile assigned to this thread in this split block
│     └─ splitk_reduce_tile[ws](partial, coords)
│        ├─ load values              input_fn here means the load callback
│        ├─ square values            contribute here means square
│        └─ add to partial           state.accumulate(...)
└─ _pointwise_splitk_store_partial(partial, ctx, i)
   ├─ collapse each thread's SIMD state
   ├─ join threads within this block
   └─ thread 0 writes ONE combined block partial to GPU scratch
```

`splitk_reduce_tile` is a nested device callback. It is not a separate GPU launch, and it does not itself write the scratch slot. This is its exact source:

[[snippet:split-callback]]

Unpack its nested expression in execution order:

```text
input_fn[ws,al](coords)                     → X tile
contribute[ws](X tile, coords)              → squared tile in accum dtype
state.accumulate(squared tile, positions)  → update this thread's partial

mut state: M   means the callback updates the caller's running state.
ws             is the callback's SIMD width, not the number of split blocks.
coords         identifies the row and this tile's starting channel.
```

The traversal call is immediately followed by the separate store helper:

[[snippet:split-traverse-store]]

**Which positions belong to a split block?** The split axis is traversed in stripes; a split does not necessarily own one contiguous slice.

```text
s = split number, t = thread number, B = threads/block, W = SIMD width

first channel = (s*B + t)*W
next tile     = first channel + S*B*W, then add S*B*W again, ...

Illustration: S=4, B=128, W=8 → row stripe stride=4096 channels
split 0, thread 0: [0:8],       [4096:4104], ...
split 1, thread 0: [1024:1032], [5120:5128], ...
split 2, thread 0: [2048:2056], [6144:6152], ...
split 3, thread 0: [3072:3080], [7168:7176], ...

Other threads fill the adjacent tiles inside each stripe.
The blocks' assigned positions cover the row without overlap.
```

The split dispatcher enables wider SIMD only when its divisibility and work-size conditions hold; otherwise it uses width 1. Here `ReduceSum[FP32,W].Single` fits the fixed scratch-state slot required by this route.

**Now store one partial per block.**

[[snippet:partial-store]]

```text
GPU scratch, logical layout: [row, reduction_index, split]

                    split 0    split 1    split 2    split 3
row r, reduce i=0     p0         p1         p2         p3
                     ▲          ▲          ▲          ▲
                     one thread-0 store from each phase-0 block

RMSNorm has one reduction index, i=0.
Each physical slot reserves 128 bytes; the FP32 sum itself uses one scalar.
The host allocates this scratch before the phased launches.
```

**Phase 1: every output block needs the full row result.**

[[snippet:partial-combine]]

```text
inside EACH phase-1 block for row r
├─ first S threads each read one saved partial: p0, p1, ...
├─ remaining threads start with the identity value: zero for ReduceSum
├─ block join → ssq[r], broadcast to every thread
└─ body computes inv_rms → output traversal uses that block's own channel stripes
   └─ load original X again → apply gamma → store that part of Y
```

Every split block repeats the small combination so all its threads have the needed statistic. The final Y stores cover disjoint coordinates. `num_splits` is capped at the block's thread count so each partial can be assigned to a participating thread. This is the pointwise, phased split-K route; the source also contains a different atomic-finish route for other reductions.

SOURCE · [[split-callback|splitk_reduce_tile]] · [[gpu-reduce-state|GPU stripe traversal]] · [[split-store|partial store]] · [[split-combine|partial combine]] · [[split-slots|scratch slot addressing]]

<!-- rms-topic:timeline|Execution timeline and what runtime means -->
**Time here means order of execution first.** The diagrams are not drawn to a measured timescale.

```text
ordinary block route — one launch

HOST  construct callable → enqueue → return to host work .................
GPU   dependencies ready → load → square/add → block join → inv_rms
                                                           │
                                                           └─ gamma/write → Y ready

Within a block, threads work on their own tiles concurrently.
The join/barriers ensure the row statistic is ready before output uses it.
Blocks for different rows can be scheduled at different times.
```

```text
phased pointwise split-K route — two launches for RMSNorm

HOST  allocate scratch → enqueue phase 0 → enqueue phase 1 → return ...
GPU                     [partial sums / stores]
                                              │ launch ordering
                                              ▼
                                              [combine / inv_rms / write]

No CPU readback of partial sums is needed between these launches.
```

If by time you mean **elapsed runtime**, source alone cannot give a reliable microsecond value. The GPU model, T, selected route, compiler, fusion, memory/cache behavior, and queued work all matter. A host timer around enqueue alone does not establish when Y finished; a completed-work measurement needs suitable GPU timing or completion synchronization.

For the main cached BF16 example, the source-level accesses per row are easy to count:

| Access | Logical payload per 4096-value row |
|---|---|
| Read X once into the thread caches | 8192 bytes |
| Read gamma while writing the row | 8192 bytes |
| Write Y | 8192 bytes |

That is 24 KiB of logical payload. Gamma's same 8 KiB vector is reused across rows and may be served by hardware caches, so these counts are not measured DRAM traffic. Streaming X again adds another 8 KiB of logical reads per row. The core per-element work scales with T×4096; actual elapsed time depends on scheduling and data movement as well as the math.

**When returning to the source, use this short route:**

```text
_BlockKernel.__call__
└─ body
   ├─ Row construction             know where the X tiles come from
   ├─ row.reduce(square,load)      M() → contributions → joined row statistic
   ├─ inv_rms                     one factor for the row
   └─ row.elementwise(write,load)  original X + factor + gamma → output

Only when the split-K route is selected:
  Row.reduce phase branch → splitk_reduce_tile → store partial → later combine
```

SOURCE · [[gpu-block-entry|kernel entry]] · [[row-body|body]] · [[row-reduce|Row.reduce]] · [[row-elementwise|Row.elementwise]] · [[split-phases|phased launch ordering]]
