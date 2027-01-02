@@ kernel-contract | 00 · What this guide implements
This page follows the mathematics and GPU programming of every block in the MiniMax decoder. Read the full lifecycle tree for startup/compilation. Here the focus is: which values a kernel reads, what each cooperating group computes, how it synchronizes, and where it stores the result.

The fixed example is eight requests with 64 prefill tokens each on eight B200 GPUs. DP attention gives each rank64 rows. Each of the62 layers has its own256 experts; a token selects8. FP8 block-scaled projections and BF16 activation/cache examples are used. Source guards, rather than the model name alone, determine which kernel variant runs.

```text
Python                    Mojo host                         GPU entry
record operation ──────→ receive typed views ────────────→ threads/warps
                          choose implementation            load / compute
                          allocate scratch if needed        synchronize
                          bind kernel parameters            store
                          ctx.enqueue_function(kernel) ────→

TensorValue during trace     runtime tensor view          device tensor memory
symbolic handle              pointer+layout+shape          actual bytes
```

Kernel code is a normal Mojo function or callable kernel object. `ctx.enqueue_function` supplies grid, block, arguments and shared-memory bytes. Template/comptime parameters specialize the entry. This differs from executing a Python forward method on the GPU.

SOURCE links open the complete file at the cited line, with syntax highlighting. Excerpts below are exact local source ranges, not reconstructed pseudocode. Mathematical diagrams use ideal arithmetic unless finite-precision behavior is explicitly discussed. No GPU execution was performed for this guide.

@@ embedding-math | 01 · Embedding gather, vocabulary sharding and DP split
Gather is row selection: for each token, read all 3,072 channels of its embedding row. There is no dot product or channel reduction.

```text
512 token IDs → broadcast → gather and mask on each vocabulary shard
              → SUM allreduce → {OUTPUT:replicated H[512,3072]}
              → DP split     → {OUTPUT:H_local[64,3072]} per GPU in this example
```

Follow the same token throughout: row 5 has ID 25,011. GPU 2 owns it and reads local embedding row 3. In this section, {SHAPE:input} and {SHAPE:indices} are sky blue, and {OUTPUT:output} is teal.

### embedding-shards | 01.1 · Vocabulary sharding: which GPU owns each token?
#### embedding-shards-explanation | 01.1.1 · Q&A · GPU count, row ranges and order of work
**Why eight GPUs?** This walkthrough assumes eight GPUs configured through the device list (for example, with `--devices`). The table shape does not set the GPU count. The [[embedding|self.num_devices = len(self.devices)|embedding setup]] uses `num_devices = len(devices)` and `shard_size = ceil(vocab_size / num_devices)`. Each shard keeps all 3,072 channels.

**What does sharding look like?** With eight vocabulary rows and four GPUs, GPU 1 holds IDs 0–1, GPU 2 holds 2–3, GPU 3 holds 4–5, and GPU 4 holds 6–7. For token ID 2, GPU 2 reads local row 0. The other GPUs contribute zero, so the sum on every GPU is the embedding for ID 2.

In MiniMax, `200064 / 8 = 25008` rows per GPU. Code ranks start at 0; GPU labels in the guide start at 1.

```text
GPU   Rank     First ID      Last ID (inclusive)
 1      0             0                   25,007
 2      1        25,008                   50,015
 3      2        50,016                   75,023
 4      3        75,024                  100,031
 5      4       100,032                  125,039
 6      5       125,040                  150,047
 7      6       150,048                  175,055
 8      7       175,056                  200,063
```

Rank `r` owns `[25008*r, min(25008*(r+1), 200064))`. For the last rank, `r=7`; multiplying by 8 gives the exclusive end, 200,064.

**Why use a safe local row, then mask again?** The first mask makes every requested row safe to read. The second mask zeros the values read for unowned IDs so that only the owner contributes to the sum.

```text
{SHAPE:input_mask[t]}     = start ≤ {SHAPE:indices[t]} < end
{SHAPE:safe_local_ids[t]} = ({SHAPE:indices[t]} − start) × {SHAPE:input_mask[t]}
{OUTPUT:partial_r[t,d]}    = {SHAPE:embedding_shard[safe_local_ids[t],d]} × {SHAPE:input_mask[t]}
{OUTPUT:H[t,d]}            = sum over ranks of {OUTPUT:partial_r[t,d]}

ID[5] = 25011:
  GPU 2 (rank 1): {SHAPE:input_mask[5]}=1 → {SHAPE:local row 25011−25008=3} → keep the values
  Other ranks:   {SHAPE:input_mask[5]}=0 → {SHAPE:safe local row 0}          → zero the values
  SUM allreduce: every GPU gets {OUTPUT:H[5,:]} = {SHAPE:E_1[3,:]}
```

**Does each GPU gather 64 or 512 token rows?** All 512. Each GPU has different *vocabulary* rows but receives the same batch of IDs. After the allreduce, `split_batch_replicated` uses request boundaries and row offsets to slice the replicated {OUTPUT:`H`} and rebase offsets. The 64-token local slice comes from this example's eight equal requests.

#### embedding-shards-functions | 01.1.2 · Source-linked setup and graph call tree
```text
SOURCE · SETUP
[[block|@424|MiniMaxM2.__init__]](config)
└─ self.embed_tokens = VocabParallelEmbedding(200064, 3072, dtype, config.devices)
   └─ [[embedding|@160|VocabParallelEmbedding.__init__]]
      ├─ num_devices = len(devices); shard_size = ceil(vocab_size / num_devices)
      ├─ self.weight = Weight(shape=[200064,3072], device=CPU, ...)
      └─ self.allreduce = Allreduce(num_accelerators=num_devices)

SOURCE · GRAPH FORWARD
[[block|@537|MiniMaxM2.__call__]](tokens, ..., signal_buffers, data_parallel_splits, ...)
├─ {OUTPUT:h} = self.embed_tokens(tokens, signal_buffers)
│  └─ [[embedding|@200|VocabParallelEmbedding.__call__]]({SHAPE:indices}, signal_buffers)
│     ├─ {SHAPE:input} = TensorValue({SHAPE:indices})
│     ├─ {SHAPE:indices_per_device} = [[broadcast_graph|def distributed_broadcast(|ops.distributed_broadcast]]({SHAPE:input}, signal_buffers)
│     ├─ for device_idx in range(num_devices):
│     │  └─ [[embedding|def _per_device_call|VocabParallelEmbedding._per_device_call]]({SHAPE:indices_per_device[device_idx]}, device_idx)
│     │     ├─ start = shard_size×device_idx; end = min(shard_size×(device_idx+1), vocab_size)
│     │     ├─ {SHAPE:embedding_shard} = weight[start:end].to(device)  ← records rank placement
│     │     ├─ {SHAPE:input_mask} = (start ≤ {SHAPE:indices} < end)
│     │     ├─ {SHAPE:indices} = ({SHAPE:indices} − start) × {SHAPE:input_mask}
│     │     ├─ {OUTPUT:result} = [[l_graph_gather|def gather(|ops.gather]]({SHAPE:embedding_shard}, {SHAPE:indices}, axis=0)
│     │     └─ return {OUTPUT:result} × cast(unsqueeze({SHAPE:input_mask}, −1), {OUTPUT:result}.dtype)
│     └─ self.allreduce({OUTPUT:outputs}, signal_buffers)
│        └─ [[allreduce_layer|def __call__|Allreduce.__call__]] → ops.allreduce.sum({OUTPUT:outputs}, signal_buffers)
│           └─ SUM matching coordinates → {OUTPUT:H[512,3072]} replicated on each GPU
└─ if self.dp_attention:
   └─ [[dp|def split_batch_replicated(|split_batch_replicated]](devices, {OUTPUT:h}, offsets, ..., data_parallel_splits)
      └─ slice by request and rebase offsets → {OUTPUT:H_local[64,3072]} in this example
```

The graph-forward tree shows the BF16 example. The source also has a conditional dequantize between gather and masking.

### embedding-accessors | 01.1a · Q&A · The three gather callbacks
**How does {SHAPE:`input_fn`} see {SHAPE:`input`} without receiving it as an argument?** {SHAPE:`{var input}`} captures a copy of the outer {SHAPE:`input`} accessor from `Gather.execute`. The function and its captured state form a *closure*. The caller supplies `coords`: the coordinate says *where* to read; the captured accessor says *which tensor and how to read it*. Copying the accessor does not copy the embedding weights. The same rule applies to {SHAPE:`{var indices}`} and {OUTPUT:`{var output}`}. [[mojo_closures|## Capture by copy:|Mojo capture rules]]

```text
SOURCE · the wrapper uses the callbacks in this order

1  {SHAPE:indices_fn[1](Coord(5))}
   captures {SHAPE:{var indices}}; uses {SHAPE:indices._fused_load}
   → get one integer {SHAPE:safe_local_ids[5] = 3} for all eight channels

2  {SHAPE:input_fn[8,8](Coord(3,96))}
   captures {SHAPE:{var input}}; uses {SHAPE:input._lambda_load}
   → get eight BF16 values from {SHAPE:embedding_shard[3,96:104]}

3  {OUTPUT:output_fn[8,8](Coord(5,96), data)}
   captures {OUTPUT:{var output}}; uses {OUTPUT:output._lambda_store}
   → store the eight values at {OUTPUT:output[5,96:104]}
```

**What do the access methods do?** {SHAPE:`_lambda_load`} converts `Coord` to an index list and calls {SHAPE:`input.in_fusion.load`}; its load functor supplies the shard values. {SHAPE:`_fused_load`} on {SHAPE:`indices`} can read a materialized buffer or call a fused producer. {OUTPUT:`_lambda_store`} calls {OUTPUT:`output.out_fusion.store`}, which controls the final write and any fused work. Its caller passes the original destination coordinate and gathered values. `rebind` adapts the SIMD type for the store; it does not numerically convert the values.

**What do the two 8s mean?** `width=8` gives eight values to one thread. `element_alignment=8` is alignment in elements, or 16 bytes for BF16. The ID lookup needs `width=1` because one ID identifies the source row for the entire group.

SOURCE · [[l_gather_tensor_access|def _lambda_load[|load functor]] · [[l_gather_tensor_access|def _fused_load[|direct or fused read]] · [[l_gather_tensor_access|def _lambda_store[|store functor]]

### embedding-call-path | 01.2 · Source-linked call tree: Python result → GPU store
The Python code calls the local ID tensor {SHAPE:`indices`}; this guide calls it {SHAPE:`safe_local_ids`} after subtraction and masking. Follow these two operands and the destination through the lowering and launch.

```text
SOURCE · TRACE → COMPILE → HOST → GPU
[[l_graph_gather|def gather(|ops.gather]]({SHAPE:embedding_shard}, {SHAPE:safe_local_ids}, axis=0)
└─ Graph.current._add_op_generated(rmo.MoGatherOp, ...)
   ├─ {SHAPE:input=embedding_shard} [25008,3072]; {SHAPE:indices=safe_local_ids} [512]
   ├─ {OUTPUT:result=TensorType}({SHAPE:input.dtype}, {OUTPUT:output_shape=[512,3072]}, {SHAPE:input.device})
   ├─ {OUTPUT:output_param_decls} = ParamDeclArrayAttr([])
   ├─ {OUTPUT:[0].tensor} returns the symbolic result for the next graph operation
   └─ {IR:RMO → MO} · [[gather_rmo_types|void MOGatherOp::inferMOTypesImpl|infer the gather result type]]
      └─ {IR:MO → MAP} · [[l_mo_map|lowerToOpaque(Operation *op|lowerToOpaque]]
         ├─ add a {OUTPUT:destination block argument} for the result
         ├─ buildStoreEpilogue({OUTPUT:out}) defines how to store a value at its coordinate
         └─ {IR:MAP → MOGG} · [[l_gather_epilogue_kind|LogicalResult IterOpaqueOp::lowerToMOGG|lowerToMOGG]]
            ├─ add a {OUTPUT:destination pointer} argument and reconstruct its writable view
            ├─ [[l_gather_mogg_ops|Bind the functor onto the store target|Bind the store functor to a FusedOutputTensor]]
            └─ {IR:MOGG → MGP} · [[l_gather_mogg_ops|RoutineOp::lowerToAsync|lowerToAsync]]
               ├─ [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|createOutputStorage]] → plan backing bytes from the result
               ├─ {MEM:mgp.buffer.alloc} or reuse/slice backing storage via the memory plan
               └─ HOST · compiled routine supplies the writable operand
                  └─ [[gather_adapter|struct Gather:|Gather.execute]]({OUTPUT:output}, {SHAPE:input}, {SHAPE:indices}, ctx)
                     ├─ bind shard and local IDs as the two runtime accessors
                     ├─ capture {SHAPE:input} in {SHAPE:input_fn}, {SHAPE:indices} in {SHAPE:indices_fn}, {OUTPUT:output} in {OUTPUT:output_fn}
                     └─ gather(axis, {SHAPE:input_shape}, {SHAPE:indices_shape}, {OUTPUT:output_shape}, callbacks, ctx)
                        └─ [[gather_gpu|def _gather_impl[|_gather_impl]] · HOST
                           ├─ validate shape/axis, skip empty work, select SIMD width
                           ├─ gather_elementwise_fn captures shapes, axis and all three callbacks
                           └─ elementwise(gather_elementwise_fn, {OUTPUT:Coord(output_shape)}, ctx)
                              └─ [[elementwise_host|def _elementwise_impl[|_elementwise_impl]] → [[elementwise_gpu|def _elementwise_impl_gpu[|_elementwise_impl_gpu]]
                                 └─ _elementwise_impl_gpu_grid_stride(func, {OUTPUT:shape}, ctx)
                                    ├─ [[elementwise_gpu|var k = _GridStrideKernel|k = _GridStrideKernel(func, shape, counts, ...)]]
                                    │  k.func = gather_elementwise_fn
                                    └─ {GPU:ctx.enqueue_function(k, grid_dim=num_blocks, block_dim=block_size, ...)}
                                       └─ [[device_mojo|host_args=(func,),|callable launch passes host_args=(func,)]]; here func = k
                                          └─ [[elementwise_gpu|struct _GridStrideKernel[|_GridStrideKernel.__call__]](self=k) · GPU ENTRY
                                             ├─ map thread/group index to {OUTPUT:Coord(t,d)}
                                             └─ self.func[width,alignment]({OUTPUT:Coord(t,d)})
                                                └─ gather_elementwise_fn → [[gather_gpu|def gather_elementwise_fn_wrapper[|gather_elementwise_fn_wrapper]]
                                                   ├─ {SHAPE:indices_fn} → look up local row
                                                   ├─ {SHAPE:input_fn} → load from local row at channel d
                                                   └─ {OUTPUT:output_fn} → store at original (t,d)
```

**Which function is enqueued?** On this path the host enqueues the callable object `k`, whose GPU entry is {GPU:`_GridStrideKernel.__call__`}. `_gather_impl` is host code; `gather_elementwise_fn` is the closure reached via `k.func` on each GPU thread. The [[device_mojo|FuncType: ImplicitlyCopyable & RegisterPassable & def() -> None,|register-passable overload]] uses `FuncType.__call__` as the entry and sends `k` as the kernel argument. The accessors reach the GPU inside the three callbacks captured by `k.func`; the thread supplies only the coordinate.

**Who creates the explicit {OUTPUT:`output`} argument?** The compiler uses *destination passing*. Python's {OUTPUT:`result=TensorType(...)`} describes dtype, shape and device, and {OUTPUT:`[0].tensor`} retrieves a symbolic handle. {OUTPUT:`output_param_decls=[]`} says there are no extra symbolic output parameter declarations; it does not allocate anything. The MAP/MOGG/MGP steps above turn the tensor result into a writable operand for `Gather.execute`.

**Stack variable, heap variable or an allocation?** {OUTPUT:`FusedOutputTensor`} is an accessor. Its tensor bytes live in runtime-managed GPU global memory, outside thread stack and shared memory. A standalone BF16 result takes {OUTPUT:`512 × 3072 × 2 = 3,145,728 bytes = 3 MiB`} per GPU. The memory plan can [[compiler_passes|### SimpleBufferReuse|reuse storage]]. For an allocation that remains, [[mgp_primitives|def mgp_buffer_alloc(|the runtime primitive]] calls {OUTPUT:`enqueue_create_buffer[.int8](byte_size)`} to request raw bytes; the tensor view still describes BF16.

### embedding-launch | 01.3 · Q&A · How are the B200 grid and block chosen?
**What is fixed and what is calculated?** This is a source calculation for one B200 GPU, BF16, the default launch defines and `USE_CLC_WORK_STEALING=False`. The gather uses vectors here because `axis=0` selects a row and leaves the final axis for contiguous channels. Gathering on the last axis selects width 1.

```text
SOURCE DEFAULTS
SIMD width W         = 128 target bits / 16 BF16 bits = 8 values/thread
B200 block size      = 128 threads = 4 warps × 32 threads
B200 target record   = 148 SMs, 2048 resident threads/SM max

COVERAGE
{OUTPUT:Output values}        = 512 × 3072 = 1,572,864
{OUTPUT:Packed groups}        = 1,572,864 / 8 = 196,608
Blocks for coverage  = ceil(196,608 / 128) = 1,536
Grid cap            = 148 × floor(2048 / 128) × NUM_WAVES(32) = 75,776
```
<!-- nested-comments -->
```text
Selected blocks      = clamp(1,536, 1, 75,776) = 1,536

{GPU:grid_dim  = (1536, 1, 1)}   → 196,608 logical threads
{GPU:block_dim = ( 128, 1, 1)}   → 6,144 logical warps across the grid
```

The NVIDIA default `ELEMS_PER_THREAD=4` unrolls the grid-stride loop. It does not enter the coverage division. Only one group per thread is in range here (01.5). If CLC is enabled, dispatch can use `_ClcKernel.__call__` instead. These launch counts do not measure occupancy.

SOURCE · [[cuda_targets|comptime B200|B200 target]] · [[simd_info|def simd_width_of[|SIMD formula]] · [[elementwise_gpu|comptime default_block_size =|default block size]] · [[elementwise_gpu|var num_blocks: Int = clamp|grid formula]] · [[elementwise_gpu|comptime if _USE_CLC_WORK_STEALING and|CLC dispatch]]

#### embedding-grid-cap | 01.3.1 · Q&A · What is the grid cap?
The **grid cap** is the most blocks this MAX launcher will put in one launch. Our gather needs only **1,536 blocks**, so the cap of **75,776** does not change the launch.

```text
One SM:  2048 thread slots ÷ 128 threads per block = 16 blocks
One GPU: 148 SMs × 16 blocks                       = 2,368 blocks
Cap:     2,368 × NUM_WAVES (32)                    = 75,776 blocks

Actual launch: min(1,536 needed, 75,776 cap)        = 1,536 blocks
```

The **16 blocks per SM** is an estimate based on thread slots alone. Register use and other resource limits can reduce how many blocks are resident at once.

**What if one-pass coverage needs 100,000 blocks?** The launcher starts 75,776 blocks. Each thread handles its first group, then jumps ahead by `block_dim.x × grid_dim.x` groups to pick up more work if any remains. This **grid-stride loop** covers all groups even when the launch is capped.

SOURCE · [[elementwise_gpu|var num_blocks: Int = clamp(|apply the cap]] · [[elementwise_gpu|var tid = thread_idx.x + Self.block_size * block_idx.x|thread index and grid-stride loop]]

#### embedding-num-waves | 01.3.2 · Q&A · What does NUM_WAVES=32 mean?
{GPU:`NUM_WAVES=32`} tells MAX to allow up to 32 times the number of blocks it estimates can fit on the GPU at once. For this B200 example, **one estimated wave** is 2,368 blocks across the 148 SMs. Change only `NUM_WAVES`:

```text
NUM_WAVES    Grid cap    Blocks launched for our gather
        1       2,368                             1,536
        2       4,736                             1,536
       32      75,776                             1,536
```

**Why allow more blocks than can run at once?** For a large workload, more blocks can be ready to run as earlier ones finish. With a smaller cap, the launcher starts fewer blocks and their threads process more groups through the grid-stride loop. Either way, the kernel covers the same work.

**32 is the compile-time default.** It sets the launch ceiling; the GPU does not execute 32 synchronized rounds. The value is independent of the 32 threads in a warp. For our gather, even `NUM_WAVES=1` is enough, so changing it to 32 leaves the launch unchanged.

SOURCE · [[elementwise_gpu|comptime num_waves = get_defined_int["MOJO_ELEMENTWISE_NUM_WAVES", 32]()|NUM_WAVES compile-time setting]]

#### embedding-num-waves-default | 01.3.3 · Q&A · Where is NUM_WAVES=32 set, and why 32?
**Modular’s kernel authors chose `32` as the default.** MAX does not calculate it from the B200’s SM count, warp size, or tensor shape. [[elementwise_gpu|comptime num_waves = get_defined_int["MOJO_ELEMENTWISE_NUM_WAVES", 32]()|_elementwise_impl_gpu]] resolves it at compile time:

```mojo
comptime num_waves = get_defined_int["MOJO_ELEMENTWISE_NUM_WAVES", {GPU:32}]()
```

If the build provides `MOJO_ELEMENTWISE_NUM_WAVES`, Mojo uses that value. Otherwise it uses `32`. The launcher then multiplies it by the estimated number of blocks the GPU can hold at once.

**Why exactly 32?** Git history shows that it was originally hard-coded. Commit `97c6857984` (*Tune GPU elementwise short-row dispatch*) made it configurable while keeping the same default. That commit discusses B200 short-row tuning, but it does not show a comparison of wave counts or explain why 32 was originally picked. The source explains **why the cap exists**: a large launch can offer enough blocks to keep the SMs busy, while the grid-stride loop handles extra work. The exact multiplier is a tuning choice.

For our gather, even `NUM_WAVES=1` caps the grid at **2,368 blocks**, above the **1,536** needed. Both `1` and `32` launch the same grid here, so this example cannot tell us which value performs better for larger workloads.

### embedding-grid | 01.4 · Q&A · What does one block, warp or lane cover?
**How does a 1D grid cover a 2D tensor?** Each block covers {OUTPUT:`128 × 8 = 1024`} contiguous values here. Since `3072 / 1024 = 3`, three consecutive blocks cover each token row.

```text
SOURCE · {OUTPUT:output[512,3072]} on ONE GPU
{OUTPUT:Token row}         {OUTPUT:channels 0…1023}    {OUTPUT:1024…2047}      {OUTPUT:2048…3071}
    0                block 0          block 1        block 2
    5                block 15         block 16       block 17
  511                block 1533       block 1534     block 1535

Block 15 · row 5
  warp 0   threads  0…31   → {OUTPUT:channels   0…255}
  warp 1   threads 32…63   → {OUTPUT:channels 256…511}
  warp 2   threads 64…95   → {OUTPUT:channels 512…767}
  warp 3   threads 96…127  → {OUTPUT:channels 768…1023}

Warp 0: lane 0 → {OUTPUT:0…7}; lane 1 → {OUTPUT:8…15}; lane 12 → {OUTPUT:96…103}; lane 31 → {OUTPUT:248…255}
```

**What do the warp's 32 lanes do together?** They issue the same operation on their own coordinates. Each lane transfers eight adjacent BF16 values; adjacent lanes handle adjacent groups, which suits coalescing. There is no warp-level dot product or sum. Blocks 15–17 all use the same source row for this token and read different channels. With width 8, aligned groups start at multiples of 8: lane 12 starts at 96.

### embedding-thread | 01.5 · Watch · GPU 2, block 15, thread 12
**How does one thread turn its IDs into a load and a store?** Step through the animation below. It follows lane 12 of warp 0 for token ID 25,011 and shows the values used by the exact source excerpts.

```text
SOURCE · block 15, thread 12
tid = 15×128 + 12 = 1932;   stride = 1536×128 = 196608
{OUTPUT:flat} = 1932×8 = 15456;      {OUTPUT:(t,d)} = divmod(15456,3072) = {OUTPUT:(5,96)}

{SHAPE:indices[5]} → 3
{SHAPE:embedding_shard[3,96:104]} → eight learned BF16 values → {OUTPUT:output[5,96:104]}

Contiguous BF16 byte offsets from respective buffer bases:
  {SHAPE:source}      = (3×3072 + 96)×2 = 18624
  {OUTPUT:destination} = (5×3072 + 96)×2 = 30912
```

With rank-1 {SHAPE:`indices`} and rank-2 {SHAPE:`input`}, the wrapper has `skip_factor=0`. The coordinate loops use token row 5 to load the index, replace axis 0 with row 3, and keep channel 96. The wrapper normalizes negative IDs and checks bounds; the safe ID 3 stays unchanged. This callback overload disables prefetch.

**Why does the unrolled loop only do one group?** The four group indices are {OUTPUT:`1932, 198540, 395148, 591756`}; only 1932 is below 196,608. The next base index, 788,364, is also out of range. The row length is divisible by 8, so the entry uses the aligned SIMD branch and has no scalar tail.

### embedding-memory | 01.6 · Q&A · Device buffers, fusion and synchronization
**What moves, and who waits?** `weight[start:end].to(device)` records shard placement during graph tracing. When the gather runs, it uses that prepared shard and writes to the destination supplied in 01.2. The store stays on the GPU for masking, allreduce and later decoder work.

```text
SOURCE · ONE GPU
predecessor operations make the shard and ID operands ready
  → {SYNC:PDL predecessor wait} on kernel entry
  → {MEM:global memory}: {SHAPE:embedding_shard} and local IDs (or fused producer)
  → thread loads its eight BF16 values into registers
  → {MEM:global memory}: {OUTPUT:output} through its store accessor
  → {SYNC:PDL releases dependent grids} on exit
  → masked rank contributions → allreduce across GPUs → DP split
```

Threads write disjoint coordinates, so the gather does not need shared staging, a block barrier or a warp reduction. PDL orders dependent kernels; the [[allreduce_gpu||allreduce implementation]] has its own peer synchronization.

**Are the safe IDs and masked result separate buffers?** They can be. The compiler can also fuse the safe-ID producer into the index load or fold masking into the gather's store. The math is the same either way; inspection of compiled IR would establish what this graph actually does.

@@ norm-math | 02 · Pre-attention, pre-MoE and final RMSNorm
**One GPU block normalizes one complete token row.** Its 256 threads cooperate to find the row’s RMS, then each thread writes its own channels. Follow GPU 2 / rank 1, local row 5, thread 12. Keep this same example through the call tree, source excerpts and animation.

```text
{SHAPE:input X[64,3072]} ─── one independent calculation per token row ───→ {OUTPUT:Y[64,3072]}
                              │
             3072 squares → one sum → one inv_rms
                              │
            original X × inv_rms × {SHAPE:gamma[3072]} → {OUTPUT:3072 output values}
```

{SHAPE:Input and gamma names are sky blue}. {OUTPUT:Output names are teal}. {IR:Compiler work is purple}; {MEM:storage is amber}; {GPU:GPU launch is green}; {SYNC:synchronization is pink}.

SOURCE · This section follows the standalone BF16 RMSNorm path, the checked-in B200 target record, and default tuning settings. The walkthrough assumes eight configured GPUs with DP attention and EP MoE, as in Stage 01. Compiled fusion can change the actual launch; see 02.8. The animation evaluates teaching numbers in the browser; it does not run a GPU.

### norm-questions | 02.0 · Your Stage 01 questions → the reading order here
The questions below are collected from the conversation. Each has one main home in this section.

```text
Stage 01 question                              RMSNorm answer to read
Why eight GPUs? What is split or replicated?    02.1 · rows, gamma and model objects
Which Python functions do the work?            02.1.1 · setup and per-rank graph calls
How do checkpoint values reach the kernel?     02.1.2 · weight declaration → GPU gamma
What is the maths for one real-sized row?      02.2 · 3072-channel worked example
How do operands reach the enqueued function?   02.3 · one source-linked lifecycle tree
What does {SHAPE:{var input}} capture?         02.3.1 · load, gamma and store callbacks
Who creates the explicit output argument?     02.3.2 · destination, allocation and views
Where do grid/block/warp/thread sizes come?    02.4 · evaluate the source’s guards
What is the grid cap? Why the number 32?       02.4.1 / 02.4.2 · separate rowwise knob
What happens inside each GPU thread?          02.5 · source walk + selectable animation
Where do the private sums get added?          02.6 · SIMD → warp → block → broadcast
What lives in registers/shared/global memory? 02.7 · owners, bytes and reuse
What does compilation change? What waits?     02.8 · fusion and inter-kernel ordering
```

RMSNorm takes {SHAPE:input} and {SHAPE:gamma}; it has **no indices tensor**. A thread’s row/channel coordinate is not a token-ID lookup. The last-token gather before the final norm is a separate operation.

### norm-sites | 02.1 · Q&A · Which rows and weights does this GPU own?
**Why eight GPUs?** That is the deployment example, taken from the configured device list. The hidden width 3,072 does not choose the GPU count. With eight equal 64-token requests, DP splits the 512 packed token rows into eight local batches of 64. Every local row still has **all 3,072 channels**.

```text
Packed batch H[512,3072] after Stage 01’s embedding allreduce
  GPU 1 / rank 0 : packed rows   0…63   → local rows 0…63
  GPU 2 / rank 1 : packed rows  64…127  → local rows 0…63
                  local row 5 = packed row 64 + 5 = 69
  …
  GPU 8 / rank 7 : packed rows 448…511  → local rows 0…63
```

Stage 01 watched packed row 5 during embedding gather, **before** this DP split. Here, GPU 2’s local row 5 is packed row 69. We keep the same tensor widths and deployment, and use a new synthetic row for transparent arithmetic.

**Where is this norm called?** There are two such sites in every decoder block and one final site. Each site has its own learned {SHAPE:gamma}. Q/K projection norms are covered in Stage 05.

```text
Site             {SHAPE:Input on one GPU}                   {OUTPUT:Destination / next operation}
Pre-attention    hidden state [64,3072]            normalized rows → Q/K/V projection
Pre-MoE          hidden + attention [64,3072]      normalized rows → router / experts
Final           last-token rows [8,3072]         normalized rows → lm_head

Every layer i:
  layers.i.input_layernorm.weight          {SHAPE:gamma_attn[3072]}
  layers.i.post_attention_layernorm.weight {SHAPE:gamma_moe[3072]}
After the 62-layer loop:
  norm.weight                              {SHAPE:gamma_final[3072]}
```

**Why is gamma replicated?** Each rank normalizes all 3,072 channels of each local row. It therefore needs the whole {SHAPE:gamma[3072]} vector. Embedding splits *vocabulary rows*; this norm replicates its *channel scale vector*. Token row 5 and token row 6 on the same GPU use the same site’s gamma, but compute different RMS statistics from their own input values. No cross-GPU sum is needed for this complete-row norm.

#### norm-object-tree | 02.1.1 · Source-linked objects, setup and graph calls
```text
SOURCE · PYTHON OBJECTS
[[model|def graph_specs(|MiniMaxM2Model.graph_specs]]
└─ nn_model = MiniMaxM2(config)
   ├─ [[block|create_norm = functools.partial|create_norm]] = RMSNorm factory
   │  dim=3072; eps=1e-6; weight_offset=0; multiply_before_cast=False
   ├─ layers[i]: MiniMaxM2TransformerBlock
   │  ├─ [[block|self.input_layernorm = create_norm()|input_layernorm]]: RMSNorm → own weight declaration
   │  │  └─ input_layernorm_shards[0…7] → one RMSNorm wrapper per rank
   │  └─ post_attention_layernorm: RMSNorm → a different weight declaration
   │     └─ post_attention_layernorm_shards[0…7]
   └─ [[block|self.norm = create_norm()|norm]]: RMSNorm → separate final weight
      └─ norm_shards[0…7]

Each [[l_norm|def shard(|RMSNorm.shard]] calls self.weight.shard(devices).
└─ ShardingStrategy.replicate: each wrapper refers to a full replica of that site’s weight.
   [[l_norm|self.weight = Weight(|RMSNorm.__init__]] declares the vector on the CPU;
   load_state_dict / GraphSpec bind the checkpoint values by name.

SOURCE · GRAPH FORWARD
[[block|norm_xs = forward_sharded_layers|MiniMaxM2TransformerBlock.__call__]]
├─ [[l_transformer|def forward_sharded_layers(|forward_sharded_layers]](input_layernorm_shards, xs)
│  └─ rank r: input_layernorm_shards[r]({SHAPE:xs[r]}) → {OUTPUT:norm_xs[r]}
├─ attention({OUTPUT:norm_xs}) → _post_attention(xs, attention_out)
├─ forward_sharded_layers(post_attention_layernorm_shards, {SHAPE:hs})
│  └─ rank r: post_attention_layernorm_shards[r]({SHAPE:hs[r]}) → {OUTPUT:norm_outs[r]}
└─ MoE({OUTPUT:norm_outs}) → second residual → next decoder block

[[block|last_token_per_dev =|MiniMaxM2.__call__ tail]]
├─ gather last row of each local request: input_row_offsets[1:] − 1
│  One request per rank here → one local last-token row per rank.
├─ allgather → eight last-token rows on every rank
└─ forward_sharded_layers(norm_shards, {SHAPE:last_token_distributed})
   └─ {OUTPUT:norm_last_token[8,3072]} → lm_head
```

**What does `self` mean here?** In `MiniMaxM2.__call__`, it is the whole model. In a transformer block, it is that layer’s block object. In `RMSNorm.__call__`, it is one norm wrapper. For GPU 2’s pre-attention norm, that wrapper is `input_layernorm_shards[1]`; its {SHAPE:self.weight} supplies this site’s gamma. Python’s per-rank loop records graph operations; GPU threads are launched later.

#### norm-weight-storage | 02.1.2 · Q&A · From checkpoint bytes to the gamma load
```text
SOURCE · STORAGE / WRAPPERS
safetensors checkpoint
└─ [[l_weights_safetensors|def _load_tensor|named host buffer / WeightData]]
   └─ GraphSpec weight registry binds the model’s named declarations
      └─ [[l_graph_weight|def _mlir_value(self)|Weight._mlir_value]] for a replica
         ├─ resolve host declaration and replicate strategy
         ├─ [[l_graph|mo.constant_external,|mo.constant_external]] → external graph reference
         └─ device placement / cast records the required prepared GPU value
            └─ [[l_norm|weight: TensorValue = self.weight.cast(x.dtype)|RMSNorm.__call__]]
               {SHAPE:weight} = self.weight.cast({SHAPE:x.dtype}).to({SHAPE:x.device})
               └─ graph weight operand → Mojo {SHAPE:gamma: InputTensor}
                  └─ {SHAPE:gamma.to_tile_tensor()} → pointer + layout view
                     └─ write callback loads {SHAPE:gamma[col:col+8]} on the GPU
```

The graph’s external reference identifies the prepared values; it does not embed a Python copy of the full matrix. Placement can require {MEM:device allocation and host-to-device copy during weight preparation}; tracing itself records that requirement. A norm launch reads the ready GPU gamma and does not reopen a checkpoint or transfer gamma from the CPU per token. The factory can declare FP32 norm weights; this BF16 path uses the BF16 cast selected from {SHAPE:x.dtype}.

SOURCE · [[l_graph_weight|def replicate_sharding_strategy|full replicas]] · [[l_graph_weight|def _mlir_value(self)|host declaration and placement]] · [[l_norm|def __call__(self, x: TensorValue)|dtype and device preparation]]

### norm-equation | 02.2 · Q&A · What is the full-row calculation?
**What is RMSNorm doing?** Square the values, take their mean, add epsilon, and compute the inverse square root. Multiply each original channel by this row scalar and its learned channel weight. It does not subtract the row mean.

```text
For one token row t, d = 0…3071:
  ssq[t]     = Σ FP32({SHAPE:x[t,d]})²
  mean_sq[t] = ssq[t] / 3072
  inv_rms[t] = rsqrt(mean_sq[t] + 1e−6)
  {OUTPUT:y[t,d]} = BF16(BF16(FP32({SHAPE:x[t,d]}) × inv_rms[t]) × {SHAPE:gamma[d]})

Same inv_rms for all 3072 channels in THIS row.
Different gamma[d] for different channels; same gamma[d] across token rows.
Different rows have separate ssq and inv_rms.
```

**Why two BF16 roundings?** MiniMax’s factory explicitly sets `multiply_before_cast=False`: normalize in FP32, cast that normalized value to BF16, then multiply by BF16 gamma. The result remains BF16. With `True`, gamma multiplication would happen in FP32 before the final cast. `weight_offset=0` leaves gamma unchanged. The actual code computes the mean from an FP32 sum and FP32 axis size.

#### norm-example | 02.2.1 · The same 3,072-channel row, with checkable numbers
Use six groups of 512 channels with values 1, 2, 3, 4, 5, 6; use {SHAPE:gamma[d]=1}. These are teaching values, not checkpoint measurements. The row size and GPU indexing remain the real example’s sizes.

```text
Channels       0…511   512…1023  1024…1535  1536…2047  2048…2559  2560…3071
{SHAPE:x[t,d]}              1          2          3          4          5          6
Sum of x²        512       2048       4608       8192      12800      18432

ssq = 512 × (1² + 2² + 3² + 4² + 5² + 6²) = 46,592
mean_sq = 46,592 / 3,072 ≈ 15.1666667
inv_rms = 1 / sqrt(mean_sq + 1e−6) ≈ 0.2567763

Thread 12 later writes:
  channels   96…103  : {SHAPE:x=1} → {OUTPUT:y=0.255859375}  after BF16 rounding
  channels 2144…2151 : {SHAPE:x=5} → {OUTPUT:y=1.28125}      after BF16 rounding
```

If a channel’s gamma were 2, its stored value would be twice the BF16-normalized value, with BF16 multiplication rounding. Gamma does not enter the sum of squares. SOURCE · [[rms_body|var ssq = row.reduce|sum and inverse RMS]] · [[rms_body|var result = normed.cast[dtype]()|cast-before-gamma branch]] · [[l_rms_numerics|def get_accum_type[|BF16 uses FP32 accumulation]]

### norm-call-path | 02.3 · One source-linked tree: graph operands → final GPU stores
Read down one route. The branches describe work inside that route; helper callbacks do not mean extra kernel launches. The detailed cells below answer capture and allocation questions at their boundaries.

```text
SOURCE · A · PYTHON GRAPH TRACE
[[l_norm|def __call__(self, x: TensorValue)|RMSNorm.__call__]]({SHAPE:x[64,3072]})
├─ validate x.shape[-1] == self.weight.shape[0] == 3072
├─ {SHAPE:`weight = self.weight.cast(x.dtype).to(x.device)`}
└─ [[l_rms_graph|def rms_norm(|ops.rms_norm]]({SHAPE:input=x}, {SHAPE:weight}, epsilon, ...)
   └─ Graph.current._add_op_generated({IR:mo.ReduceRmsNormOp}, ...)
      ├─ {SHAPE:input}, {SHAPE:weight}: symbolic tensor operands
      ├─ epsilon=1e−6; weight_offset=0; multiply_before_cast=False
      ├─ {OUTPUT:result=TensorType(BF16, input.shape, input.device)}
      └─ {OUTPUT:output_param_decls=[]}; return {OUTPUT:[0].tensor}
         Result describes Y[64,3072]; no output array is allocated by this Python call.

SOURCE · B · COMPILER / RUNTIME DESTINATION
[[l_q_mo_ops|def MO_ReduceRMSNormOp :|mo.reduce.rms_norm]]  ← this op starts in MO
└─ {IR:MO → MAP} · [[l_mo_map|lowerToOpaque(Operation *op|lowerToOpaque]]
   ├─ make a load prologue for {SHAPE:input}; retain {SHAPE:weight} as a plain operand
   ├─ give the result a {OUTPUT:destination block argument} and store epilogue
   └─ {IR:MAP → MOGG} · [[l_gather_epilogue_kind|LogicalResult IterOpaqueOp::lowerToMOGG|lowerToMOGG]]
      ├─ wrap {SHAPE:input} as FusedInputTensor; {SHAPE:gamma} as InputTensor
      ├─ wrap {OUTPUT:output} as FusedOutputTensor with its store accessor
      └─ {IR:MOGG → MGP} · [[l_gather_mogg_ops|RoutineOp::lowerToAsync|lowerToAsync]]
         ├─ [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|createOutputStorage]]
         │  └─ plan {MEM:device backing storage} for {OUTPUT:Y}; reuse may remove a fresh alloc
         └─ runtime binds prepared input/weight/output views and device context
```

<!-- inline-comment:norm-buffer-reuse -->

```text
SOURCE · C · HOST EXECUTES THE MOJO ADAPTER
Example: one rank's {SHAPE:BF16 X[64,3072]}, {SHAPE:gamma[3072]} → {OUTPUT:Y[64,3072]}.
Target: [[cuda_targets|comptime B200|B200 target record]] → 148 SMs. These are source-derived standalone defaults.

[[rms_adapter|struct ReduceRMSNorm:|ReduceRMSNorm.execute]]({OUTPUT:output}, {SHAPE:input}, {SHAPE:gamma}, ctx)
├─ require output.shape() == input.shape()
├─ {SHAPE:input_fn} captures {SHAPE:{var input}} → _lambda_load(coords)
├─ {OUTPUT:output_fn} captures {OUTPUT:{var output}} → _lambda_store(coords, val)
├─ rms_cols=3072 → ComptimeInt[3072] preserves the known width
└─ [[rms_body|def rms_norm[|rms_norm]]({SHAPE:input_fn}, {OUTPUT:output_fn}, shape, axis_size, {SHAPE:gamma.to_tile_tensor()}, ctx)
   ├─ accumulator dtype=FP32; axis_size_accum=3072.0
   ├─ [[rowwise|def pick_simd_width[|pick_simd_width]] → candidate SIMD width=8
   │  ├─ BF16 natural width=8; FP32 natural width=4 → choose max=8
   │  └─ FP32 reduction state: 8 × 4 bytes = 32 bytes/thread ≤ 64-byte budget
   ├─ construct body capturing {SHAPE:input_fn}, {OUTPUT:output_fn}, {SHAPE:gamma}, axis_size, axis_size_accum
   │  └─ This packages the RMSNorm calculation; the GPU calls body for each assigned row.
   └─ [[rowwise|def launch[|rowwise.launch]](body, shape, ctx)
      ├─ axis=1; num_phases=2; dtype_size=2; computationally_expensive=True
      │  {GPU:Two phases: reduce the row, then normalize/store its channels.}
      │  {GPU:On the selected block tier, both phases run inside the SAME GPU launch.}
      ├─ [[rowwise|# Normalize-shaped: output keeps|normalize-shaped GPU branch]] → output keeps input.shape
      │  ├─ BLOCK_SIZE=256; COOPERATIVE_BLOCK_SIZE=128; WARP_BLOCK_WARPS=4
      │  └─ supports_splitk=False disables the reduce-only split-K tier.
      │     num_phases/dtype_size still permit checking the pointwise split-K tier.
      └─ [[rowwise_gpu|def launch[|GPU launch]](body, shape, ctx)  ← {HOST:host-side Mojo dispatcher}
         └─ [[rowwise_gpu|def _launch[|_launch · tier selection]](body, shape, ctx)
            ├─ shape_dc=[64,3072]; rank=2; axis=1 == rank−1 → inner-axis route
            │  num_rows=64; row_size=3072; dtype_size=2; effective_simd=8
            │  sm_count=148; warp_size=32
            │
            ├─ WATCH · A tier chooses how threads cooperate on one row
            │  ├─ [[rowwise_gpu|struct _WarpKernel[|_WarpKernel]]: one warp per row; several rows per block
            │  ├─ [[rowwise_gpu|struct _BlockKernel[|_BlockKernel]]: one whole block cooperates on a row
            │  └─ [[rowwise_gpu|struct _PointwiseSplitkKernel[|_PointwiseSplitkKernel]]: several blocks split a large row
            │     Separate phase launches make the partial reductions available before stores.
            │
            ├─ 1 · [[rowwise_gpu|comptime if num_phases > 1 and dtype_size > 0:|pointwise split-K gate]]
            │  ├─ num_phases > 1 and dtype_size > 0 → 2>1 and 2>0 → true
            │  ├─ num_rows < sm_count → 64 < 148 → true
            │  ├─ num_rows <= [[rowwise_gpu|comptime _SPLITK_MAX_ROWS_FOR_SPLIT = 16|16-row limit]] → {FAIL:64 <= 16 → false}
            │  ├─ row_size × dtype_size >= [[rowwise_gpu|comptime _SPLITK_MIN_ROW_BYTES =|224 KiB floor]]
            │  │  {FAIL:3072 × 2 = 6144 bytes = 6 KiB < 224 KiB → false}
            │  └─ {FAIL:Required conditions fail → skip this tier.}
            │     {GPU:Pointwise split-K Several blocks process different channel ranges of one large row,}
            │     {GPU:with separate launches coordinating partial results and final output.}
```

<!-- inline-comment:norm-tier-pointwise -->

```text
            │
            ├─ 2 · [[rowwise_gpu|var warp_simd = effective_simd > 1|warp-per-row gate]]
            │  ├─ 3072 % 8 == 0 → SIMD width 8 is eligible
            │  ├─ [[rowwise_gpu|comptime _WARP_TIER_CHUNK_CAP =|warp_cap default]] = 8 chunks
            │  ├─ warp_max = 32 threads × 8 values × 8 chunks = 2048 channels
            │  └─ {FAIL:3072 > 2048 → skip this tier.}
            │     This is a tuning cutoff; a warp can loop over a longer row.
            │     {GPU:Warp per row · One warp’s 32 threads cooperate on a row.}
            │     {GPU:Multiple warps can process different rows in one block.}
```

<!-- inline-comment:norm-tier-warp -->

```text
            │
            ├─ 3 · [[rowwise_gpu|# Split-K: under-saturated grid|reduce-only, single-launch split-K gate]]
            │  └─ supports_splitk=False for this normalize-shaped route → skip.
            │
            └─ 4 · [[rowwise_gpu|# Block tier: 2D SIMD-width heuristic|block-per-row tier selected]]
               │  {GPU:Block per row · All threads of one block cooperate on the same row.}
               │  {GPU:Selected for the current X[64,3072] example.}
```

<!-- inline-comment:norm-tier-block -->

```text
               ├─ Calculate how many blocks to enqueue
               │  ├─ [[rowwise_gpu|comptime _SM_OVERPROVISION = 32|_SM_OVERPROVISION]] = 32
               │  ├─ grid cap = 148 × 32 = 4736 blocks
               │  └─ [[rowwise_gpu|var num_blocks = min(num_rows, sm_count * _SM_OVERPROVISION)|num_blocks]] = min(64,4736) = 64
               │     This cap bounds the launched grid; it is not an SM residency limit.
               │
               ├─ [[rowwise_gpu|# Pick BS adaptively:|Choose block size]]
               │  ├─ rows_saturate_gpu = num_rows >= sm_count → 64 >= 148 → false
               │  ├─ Smaller 64/128-thread paths require rows_saturate_gpu → skip.
               │  ├─ Larger 1024-thread path requires row_size >= 1024 × effective_simd
               │  │  3072 < 1024 × 8 = 8192 → skip.
               │  └─ Keep default BLOCK_SIZE=256 → 256/32 = 8 warps per block.
               │
               └─ [[rowwise_gpu|def dispatch_bs_default()|dispatch_bs_default]]()
                  ├─ Check use_simd_full
                  │  ├─ effective_simd=8 > 1 → true
                  │  ├─ row_size % 8 == 0 → 3072 % 8 == 0 → true
                  │  ├─ row_size >= BLOCK_SIZE × effective_simd → 3072 >= 2048 → true
                  │  ├─ iters_full = ceil(3072 / 2048) = 2
                  │  └─ computationally_expensive=True sets SIMD iteration thresholds to 1
                  │     2 >= 1 → use_simd_full=True
                  │
                  └─ unswitch(use_simd_full, dispatch) → dispatch[True]()
                     ├─ Select the SIMD-specialized branch; sw=8.
                     │  These guards choose a compiled path; they do not benchmark candidates.
                     ├─ block_params = ContextParams(axis=1, BLOCK_SIZE=256,
                     │                                  simd_width=8, target="gpu", ...)
                     ├─ [[rowwise_gpu|struct _BlockKernel[|construct _BlockKernel]](body, shape_dc)
                     │  ├─ body → RMSNorm closure
                     │  │  Captures {SHAPE:input_fn}, {OUTPUT:output_fn}, {SHAPE:gamma}, axis_size, axis_size_accum.
                     │  ├─ shape → [64,3072]
                     │  └─ rows → _RowIndexer; row 5 becomes Coord(5,0)
                     │     Views identify prepared GPU buffers; packaging copies metadata,
                     │     not all the values of {SHAPE:X} or {SHAPE:gamma}, or a new {OUTPUT:Y} array.
                     └─ {GPU:ctx.enqueue_function}(  [[rowwise_gpu|@2037|enqueue source]]
                           {GPU:_BlockKernel[rank, block_params, Body](body, shape_dc)},
                           {GPU:grid_dim=num_blocks}, {GPU:block_dim=BLOCK_SIZE}, ...)
                        ├─ WATCH · grid_dim=(64,1,1); block_dim=(256,1,1)
                        │  64 blocks × 256 threads = 16,384 launched threads; 8 warps/block.
                        │  ONE enqueue submits these 64 blocks together.
                        └─ [[device_mojo|host_args=(func,),|launch transports the callable’s captured state]]
                           ├─ DeviceFunction[FuncType.__call__, ...] names the GPU entry.
                           ├─ host_args=(func,) passes the _BlockKernel value and its captures.
                           └─ GPU starts at {GPU:_BlockKernel.__call__}; follow SOURCE · D below.

SOURCE · D · GPU ENTRY, ALL 256 THREADS OF BLOCK 5
[[rowwise_gpu|@1147|_BlockKernel.__call__]](self=the enqueued callable)
├─ Every GPU thread executes this entry; thread_idx.x gives its ID inside the block.
├─ num_rows = _num_outputs_excluding_axis[Self.params.axis](self.shape) → 64
└─ {SYNC:with PDL()} → wait for required predecessor-grid work
   ├─ var ctx = Context[Self.params].empty()
   └─ for row_idx in range(block_idx.x, num_rows, grid_dim.x)
      ├─ WATCH · grid_dim.x=64 assigns rows as follows
      │  Block 0  → {SHAPE:X[0,:]}  → {OUTPUT:Y[0,:]}
      │  Block 1  → {SHAPE:X[1,:]}  → {OUTPUT:Y[1,:]}
      │  …
      │  Block 5  → {SHAPE:X[5,:]}  → {OUTPUT:Y[5,:]}   ← all 256 threads cooperate here
      │  …
      │  Block 63 → {SHAPE:X[63,:]} → {OUTPUT:Y[63,:]}
      │  For block 5: first row_idx=5; next is 5+64=69, outside the local 64 rows.
      │  If the grid is capped below num_rows, this same loop assigns further rows.
      └─ var row_coords = self.rows.coords(self.shape, row_idx) → Coord(5,0)
         └─ self.body[Self.params](row_coords, ctx) → [[rms_body|    def body[|RMSNorm body]]
            │  _BlockKernel assigns the row; body performs its RMSNorm calculation.
            │  All threads get Coord(5,0); Row helpers use thread_idx.x to divide channels.
            ├─ load(idx) captures {SHAPE:input_fn}; forwards idx.coord
            ├─ [[rowwise|struct Row[|Row]](..., is_cached=True)
            │  └─ [[rowwise|var pos = participant * Self._W + chunk * Self._PSTRIDE|stage this thread’s chunks]]
            │     ├─ first_channel = thread_idx.x × 8 + chunk × (256 × 8)
            │     ├─ Thread 12, chunk 0: 12×8 = 96 → {SHAPE:X[5,96:104]}
            │     ├─ Thread 12, chunk 1: 96+2048 = 2144 → {SHAPE:X[5,2144:2152]}
            │     ├─ Thread 200, chunk 0: 200×8 = 1600 → {SHAPE:X[5,1600:1608]}
            │     └─ Thread 200, chunk 1: 1600+2048 = 3648 >= 3072 → skip load/store.
            │        Both threads still participate in the reduction and block barriers.
            │        Private {SHAPE:_row_regs} retains owned BF16 values for both phases.
            │        SIMD width 8 means eight values per thread; it is not eight threads.
            ├─ square(tile): BF16 → FP32; return tile_accum × tile_accum
            ├─ [[rowwise|    def reduce[|row.reduce]](square, load)
            │  ├─ each thread accumulates its width-8 FP32 state
            │  │  Thread 12 with 02.2.1's values: eight 1² + eight 5² → private sum 208.
            │  └─ [[rowwise_gpu|def pjoin[|pjoin]] → state.reduce() → ReduceSum.join_parallel
            │     └─ [[rowwise_gpu|def sum[dtype: DType](self, val: Scalar[dtype])|BlockReducer.sum]] → block.sum[broadcast=True]
            │        └─ [[rms_block_sum|def _block_reduce_with_padding[|shared-memory block reduction]]
            │           ├─ warp sums → eight leaders publish eight shared scalars
            │           ├─ {SYNC:barrier 1} → warp 0 sums the eight scalars
            │           ├─ warp 0 lane 0 publishes ssq=46,592 for 02.2.1's teaching row
            │           └─ {SYNC:barriers 2 and 3} → every thread receives the same ssq
            ├─ inv_rms = rsqrt(ssq / axis_size_accum + epsilon) ≈ 0.2567763
            │  All 256 threads use this same row scalar; other blocks reduce their own rows.
            └─ [[rowwise|    def elementwise[|row.elementwise]](write, load)
               └─ replay each cached chunk, retaining its original row/channel coordinate
                  └─ [[rms_body|        def write[|write]](tile, idx)
                     ├─ col=idx.coord[1]; load {SHAPE:gamma[col:col+8]}
                     ├─ normed=FP32(tile) × inv_rms
                     ├─ {OUTPUT:result}=BF16(normed) × {SHAPE:gamma}  (weight_offset=0)
                     └─ {OUTPUT:output_fn[8,8](idx.coord, result)}
                        └─ {OUTPUT:output._lambda_store} → compiled store accessor
                           └─ {MEM:device-global write} at {OUTPUT:Y[5,col:col+8]}
                              Thread 12, gamma=1: {OUTPUT:Y[5,96:104]=0.255859375}
                                                  {OUTPUT:Y[5,2144:2152]=1.28125}
                              Other threads store their own channels; downstream GPU work reads Y.
```

**Which function is enqueued?** The host enqueues the callable object {GPU:_BlockKernel}. The GPU starts at {GPU:_BlockKernel.__call__}. `ReduceRMSNorm.execute` and the outer `rms_norm` prepare this launch on the host. `body`, `load`, `square`, `write` and the accessors execute within that GPU entry. `row.elementwise` is the second phase of this same row body; it does not enqueue Stage 01’s `_GridStrideKernel`.

#### norm-buffer-reuse | 02.3.0.1 · Allocation and reuse · compiler call stack
SOURCE · The explanation below follows the repository compiler passes; it does not report a measured allocation from a model run.

**RMSNorm initially gets `mgp.buffer.alloc`, just like embedding gather.** Section 02.3 abbreviated the calls underneath `createOutputStorage`; that omission should not imply that RMSNorm automatically reuses memory.

There are **two separate compiler steps**: create an allocation operation, then check whether later optimization can replace it.

**First, create storage for the tensor result.** The missing portion of the tree is:

```cpp
{IR:MOGG → MGP} · [[l_gather_mogg_ops|RoutineOp::lowerToAsync|lowerToAsync]]
└─ [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|createOutputStorage]](...)
   ├─ [[l_gather_lowering_state|MOOpLoweringState::createOutputTensorSpecs()|createOutputTensorSpecs]]()
   │  └─ {OUTPUT:Y: BF16[64,3072]}, on this rank’s GPU
   │
   └─ [[l_gather_lowering_state|FailureOr<BufferizedTensor> MOOpLoweringState::createBuffer(|createBuffer]](...)
      ├─ calculate required bytes
      │     {MEM:64 × 3072 × 2 = 393,216 bytes = 384 KiB}
      │
      └─ [[l_mgp_buffer_builder|Value MGPBufferBuilder::bufferAlloc(|bufferBuilder.bufferAlloc]](...)
         └─ create {MEM:mgp.buffer.alloc} in the compiled graph
            └─ pass the resulting buffer as the kernel’s {OUTPUT:output destination}
```

`createOutputStorage` calls `createBuffer`, which calls `bufferAlloc`. This **inserts an allocation operation during compilation**; executing that operation supplies the memory later. [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|Storage creation]] · [[l_mgp_buffer_builder|Value MGPBufferBuilder::bufferAlloc(|Allocation operation]]

**Next, decide whether an earlier buffer can be reused.** The compiler’s `SimpleBufferReusePass` groups allocations using this exact key:

```cpp
{IR:ReuseKey} = (runtimeSize, device, alignment)
```

Then it checks their uses:

| Check | What it means |
|---|---|
| Same size value in the IR | The allocations request the same byte-size value. |
| Same device | A GPU 0 buffer cannot supply GPU 1’s storage. |
| Same alignment | The backing address must satisfy the required alignment. |
| Safely ordered uses | Every use of the old contents must finish before any use of the new contents. |
| No shared operation | This pass rejects two buffers used by the same operation. |

These conditions are implemented in the [[mgp_buffer_reuse|bool canSafelyReuseBuffer|reuse pass]]. It checks execution dependencies, so simply appearing earlier in the source is insufficient.

The **call tree for that decision** has a pipeline setup part and a pass execution part. `addPass(...)` adds a pass to the pipeline; the pass manager subsequently invokes its `runOnOperation()`. [[l_compiler|void M::MO::buildMgpPipeline|MGP pipeline setup]]

```cpp
COMPILER · SET UP THE MGP PASS PIPELINE

[[l_compiler|void M::MO::buildMgpPipeline|M::MO::buildMgpPipeline]](pm, opts)
├─ pm.addPass(MGP::createExecInvariantCodeMotionPass())
├─ pm.addPass([[l_compiler|pm.addPass(MGP::createSimpleBufferReusePass());|MGP::createSimpleBufferReusePass]]())
└─ pm.addPass([[l_compiler|pm.addPass(MGP::createDynamicMemoryPlanningPass());|MGP::createDynamicMemoryPlanningPass]]())
   These passes run in this order.
   Simple reuse is checked before the larger memory-pool plan.


COMPILER · RUN SimpleBufferReusePass

[[mgp_buffer_reuse|void runOnOperation() override|SimpleBufferReusePass::runOnOperation]]()
├─ modelOp = getOperation()
│  This is the compiled model IR being inspected.
│
├─ getAnalysis<BufferLifetimeAnalysisPass>()
│  └─ obtain cached analysis, or construct it:
│     └─ [[mgp_buffer_lifetime|BufferLifetimeAnalysisPass::BufferLifetimeAnalysisPass(Operation *op)|BufferLifetimeAnalysisPass]](modelOp)
│        └─ [[mgp_buffer_lifetime|DependencyTree DependencyTree::getDependencyTree(Block *block)|DependencyTree::getDependencyTree]](block)
│           └─ [[mgp_buffer_lifetime|void buildRunsAfter(|buildRunsAfter]](...)
│              Record which operations must execute after which others.
│
└─ modelOp->walk(... each IR block ...)
   ├─ skip bodies belonging to mogg.routine.async
   │
   ├─ collect this block’s MGP::BufferAllocOp operations
   │  └─ group by ReuseKey:
   │       runtimeSize + device + alignment
   │
   ├─ depTree = analysis.getDepTree(block)
   │
   └─ for each group with at least two allocations
      ├─ [[mgp_buffer_lifetime|M::MGP::getAllocUses(MGP::BufferAllocOp allocOp)|getAllocUses]](alloc)
      │  ├─ collect operations using that buffer
      │  ├─ follow aliases/views and their users
      │  └─ exclude an allocation if its uses cannot be safely tracked
      │
      └─ compare currentAlloc with candidateAlloc
         │  Example:
         │    currentAlloc   → allocation for {OUTPUT:new Y}
         │    candidateAlloc → allocation for {SHAPE:earlier temporary P}
         │
         ├─ do their use lists contain the same operation?
         │  └─ yes → reject this pair
         │
         ├─ [[mgp_buffer_reuse|bool canSafelyReuseBuffer|canSafelyReuseBuffer]](currentUses, candidateUses, depTree)
         │  └─ for every currentUse
         │     └─ for every candidateUse
         │        └─ [[mgp_buffer_lifetime|bool DependencyTree::executesAfter(Operation *a, Operation *b)|depTree.executesAfter]](currentUse, candidateUse)
         │           ├─ false → reject reuse
         │           └─ true for every pair → reuse is safe
         │
         └─ if reuse is safe
            ├─ [[mgp_buffer_reuse|currentAlloc->replaceAllUsesWith(candidateAlloc);|currentAlloc->replaceAllUsesWith]](candidateAlloc)
            │  Y’s users now reference P’s backing allocation.
            │
            ├─ [[mgp_buffer_reuse|currentAlloc->erase();|currentAlloc->erase]]()
            │  Remove Y’s separate {MEM:mgp.buffer.alloc} from the IR.
            │
            └─ merge the two use lists
               Later decisions must account for both P’s and Y’s uses.
```

The pipeline order is in [[l_compiler|void M::MO::buildMgpPipeline|GraphCompiler.cpp]]. The use analysis follows aliases and views, so a view that still has readers keeps its backing buffer live. [[mgp_buffer_lifetime|M::MGP::getAllocUses(MGP::BufferAllocOp allocOp)|Lifetime analysis]]

All of this tree executes **on the host during compilation**. Replacing allocation references edits the IR; it does not copy tensor values.

For example, this reuse is possible **if the dependencies prove the ordering**:

```text
Earlier temporary {SHAPE:P: BF16[64,3072], GPU 0}
        │
        ├─ producer writes P
        ├─ all readers finish using P
        │
        └─ RMSNorm can now write {OUTPUT:Y} into the same backing memory
           {OUTPUT:Y: BF16[64,3072]}, GPU 0
```

The RMSNorm kernel produces Y’s new contents. The previous contents belonging to P are no longer needed.

**Why can’t it simply overwrite RMSNorm’s input `X`?** Matching shapes alone do not permit that. In this MiniMax block, the original `X` is still needed for the attention residual:

```text
{SHAPE:X} ──┬──► RMSNorm ──► {OUTPUT:Y} ──► attention ──► attention_output
    │
    └────────────────────────────────► X + attention_output
```

Overwriting `X` with normalized values would destroy the values needed by that addition. The Python graph explicitly preserves this use through `_post_attention(xs, attn_outs, ...)`. [[block|norm_xs = forward_sharded_layers(self.input_layernorm_shards, xs)|Source]]

Also, this particular reuse pass rejects buffers used by the same operation. Therefore, it does not turn RMSNorm’s input and output into the same buffer merely because they have equal sizes.

**There is also pooled allocation.** The later `DynamicMemoryPlanningPass` can replace eligible individual allocations with slices of a larger device buffer:

```cpp
[[l_memory|void runOnOperation() override|DynamicMemoryPlanningPass::runOnOperation]]()
├─ collect eligible allocations for each device
├─ use dependency analysis to calculate which lifetimes can share space
├─ create [[l_memory|auto bufferPlanOp = BufferPlanOp::create|BufferPlanOp]] → pool size and slice offsets
├─ allocate the larger pool
├─ create slices for the individual tensors
└─ replace individual allocation results with those slices
```

Thus, Y can have storage even when its individual `mgp.buffer.alloc` has disappeared. Pool planning can handle allocations of different sizes; the identical-size key above belongs specifically to `SimpleBufferReusePass`. [[l_memory|// canShare[i][j] = 1 iff all uses of i run after all uses of j, or vice|Source]]

The differentiator is **the required storage plus the proven lifetime of existing buffers**. The similar gather/RMSNorm declarations—and `output_param_decls=[]`—do not decide reuse. Section 02.3’s “reuse may remove a fresh alloc” describes a possible later optimization; it does not establish that reuse occurred for this particular RMSNorm.

#### norm-tier-pointwise | 02.3.0.2 · Pointwise split-K · a large row, partial sums and two launches
```text
SOURCE · A wider RMSNorm example that passes this gate
This illustrates the same source on B200. It does not change MiniMax's 3072-channel width.
{SHAPE:X: BF16[1,131072]}; {SHAPE:gamma[131072]=1}; {OUTPUT:Y: BF16[1,131072]}; epsilon=1e−6.

HOST · [[rowwise_gpu|comptime if num_phases > 1 and dtype_size > 0:|_launch · pointwise split-K gate]]
├─ num_phases=2 > 1; dtype_size=2 > 0 → true
├─ num_rows=1 < 148 → true; num_rows=1 <= 16 → true
├─ row_size × dtype_size = 131072 × 2 = 262144 bytes = 256 KiB
│  256 KiB >= 224 KiB → true
```

<!-- inline-comment:norm-pointwise-gates -->

```text
└─ {GPU:All required conditions pass → choose pointwise split-K.}
   ├─ [[rowwise_gpu|var num_splits = min(|num_splits]] = min(128, max(1,4736//1), max(1,1024//1)) = 128
   │  Constants: [[rowwise_gpu|comptime _SPLITK_BLOCK_SIZE =|128 threads/block]], 148×32=4736, [[rowwise_gpu|comptime _SPLITK_TOTAL_BLOCKS_TARGET =|total-block target 1024]].
```

<!-- inline-comment:norm-pointwise-splits -->

```text
   ├─ total_blocks = num_rows × num_splits = 1 × 128 = 128
   ├─ SIMD gate: 131072 % 8 == 0; 131072 >= 128 × 128 × 8 → use width 8
   ├─ {MEM:ctx.enqueue_create_buffer[.uint8]} → partials_buf  [[rowwise_gpu|var partials_buf = ctx.enqueue_create_buffer[.uint8](|allocation source]]
   │  1 row × (2−1) reduction × 128 splits × [[rowwise_types|comptime _SPLITK_STATE_BYTES =|128-byte slot]]
   │  = 16384 bytes = 16 KiB of device-global scratch.
   │  Each slot holds one block's FP32 sum here; the fixed slot reserves 128 bytes.
   └─ [[rowwise_gpu|for phase in range(num_phases):|for phase in range(2)]]
      └─ {GPU:ctx.enqueue_function(_PointwiseSplitkKernel(..., phase), ...)}
         phase=0 → first launch; phase=1 → second launch, on the same stream.
         BOTH launches: {GPU:grid_dim=(128,1,1)}, {GPU:block_dim=(128,1,1)}; 4 warps/block.
         The two launches have separate thread invocations; scratch connects their results.
```

<!-- inline-comment:norm-pointwise-extra-launches -->

```text

WHO OWNS WHICH CHANNELS?
[[rowwise_gpu|struct _PointwiseSplitkKernel[|_PointwiseSplitkKernel.__call__]]
├─ (row_idx, split) = divmod(block_idx.x, num_splits)
│  Here row_idx=0 for all 128 blocks; split=block_idx.x.
└─ [[rowwise_gpu|var row_tid = block_in_row * ctx.BLOCK_SIZE + tid|first channel]] = (split × 128 + thread_idx.x) × 8
   Later stripes advance by 128 splits × 128 threads × 8 = 131072 channels.
   This row needs only the first stripe.

{SHAPE:X[0,0:131072]} → 128 disjoint channel ranges, each containing 1024 values
   block 0   → channels      0…1023
   block 1   → channels   1024…2047
   …
   block 63  → channels  64512…65535
   block 64  → channels  65536…66559
   …
   block 127 → channels 130048…131071

WATCH · block 64, thread 12
   (64×128 + 12)×8 = 65632 → {SHAPE:X[0,65632:65640]}
   It owns eight channels inside block 64's range.

TEACHING VALUES · use these to check the partial sums
   channels 0…65535       : {SHAPE:x=1}
   channels 65536…131071  : {SHAPE:x=2}
   {SHAPE:gamma=1} in every channel.

LAUNCH 1 · phase=0 · each block writes ONE partial sum
[[rms_body|    def body[|RMSNorm body]] → [[rowwise|var i = self._reduce_index|Row.reduce]]
├─ reduction index i=0; phase=0 → i == phase
├─ load this block's 1024 input values and square them in FP32
│  Each thread contributes its eight owned values; all 128 threads join their sums.
└─ [[rowwise_gpu|def _pointwise_splitk_store_partial[|_pointwise_splitk_store_partial]]
   ├─ block reduction combines the 128 thread contributions
   └─ thread 0 writes [[rowwise_types|def phase_partial[|scratch[row=0, reduce=0, split]]]
      blocks 0…63   → 1024 × 1² = 1024 per block
      blocks 64…127 → 1024 × 2² = 4096 per block

   scratch: [1024, 1024, … 64 entries …, 4096, 4096, … 64 entries …]
   [[rowwise|if Int(self.ctx._phase) == Self.params._num_phases - 1:|row.elementwise phase guard]]: phase 0 != final phase 1 → no Y stores yet.

                         {SYNC:Same-stream launch ordering}
   All first-launch scratch writes become available to the second launch.
   A block barrier joins only that block's threads. This cross-block handoff
   uses the launch boundary; this path has no atomic completion counter or PDL scope.

LAUNCH 2 · phase=1 · EVERY block combines, then stores its own channels
[[rms_body|    def body[|RMSNorm body]] → [[rowwise|if i < phase:|Row.reduce · i=0 < phase=1]]
└─ [[rowwise_gpu|def _pointwise_splitk_combine[|_pointwise_splitk_combine]]
   ├─ In EACH block, thread t loads partial[t], for t=0…127.
   ├─ Block reduction sums all 128 partials and broadcasts the result to its threads.
   │  ssq = 64×1024 + 64×4096 = 327680
   │  Every block independently obtains this same whole-row ssq.
   └─ inv_rms = rsqrt(327680/131072 + 1e−6)
      mean_sq=2.5; inv_rms≈0.6324554

[[rowwise|if Int(self.ctx._phase) == Self.params._num_phases - 1:|row.elementwise · phase=1 is final]]
└─ Read this block's input range again; call write for its owned channels.
   ├─ {OUTPUT:y[0,c]} = BF16(FP32({SHAPE:x[0,c]}) × inv_rms) × {SHAPE:gamma[c]}
   ├─ blocks 0…63   store {OUTPUT:0.6328125} in channels 0…65535
   ├─ blocks 64…127 store {OUTPUT:1.265625} in channels 65536…131071
   └─ block 64 / thread 12 stores {OUTPUT:Y[0,65632:65640]=1.265625}

The block partial sums are added to get ONE row statistic, ssq.
The 128 blocks' output ranges are placed beside each other to fill {OUTPUT:Y[0,:]}.
Output channels themselves are not added together.

SOURCE · [[rowwise_gpu|for phase in range(num_phases):|host launches]] · [[rowwise_gpu|struct _PointwiseSplitkKernel[|GPU entry]]
         [[rowwise_gpu|def _pointwise_splitk_store_partial[|partial stores]] · [[rowwise_gpu|def _pointwise_splitk_combine[|every-block combine]]
         [[rowwise|if Int(self.ctx._phase) == Self.params._num_phases - 1:|final stores only]] · [[rms_body|        def write[|BF16 cast and gamma]]
```

##### norm-pointwise-gates | 02.3.0.2.1 · Why are these three checks required?
```text
SOURCE · Follow the same example: {SHAPE:X: BF16[1,131072]} on the B200 target record.

1 · num_phases > 1 AND dtype_size > 0
├─ [[rms_body|        num_phases=2,|RMSNorm passes num_phases=2]]:
│     phase 0 → reduce the row's squares
│     phase 1 → normalize and store every channel
├─ [[rowwise|        num_phases: Total phase count|num_phases]] tells this dispatcher that the body has dependent
│  reduction work followed by per-element output. That fits this phased route.
├─ [[rms_body|        dtype_size=size_of[dtype](),|dtype_size=2]] means one BF16 input value occupies two bytes.
│  A positive value opts the body into this route and supplies the byte count
│  needed by check 3. The default value 0 leaves this tier disabled.
└─ {GPU:For this split-K route, two phases become two kernel launches.}
   The block-per-row route handles these same two phases within one launch.

2 · num_rows < sm_count AND num_rows <= 16
├─ num_rows=1 < sm_count=148 → the block-per-row route exposes only ONE block.
│  One block executes on one SM. The other SMs cannot help with that block.
│  Splitting creates independent blocks from the same row, so more SMs can help.
│
│     one wide row → [ one block ]
│                        ↓ split
│                    [block 0] [block 1] … [block 127]
│                     Different channel ranges of the SAME row.
│
├─ num_rows <= [[rowwise_gpu|comptime _SPLITK_MAX_ROWS_FOR_SPLIT = 16|16]] is an ADDITIONAL tuning gate.
│  More rows already provide more independent blocks. Extra launches, partial
│  combines and repeated reads can then cost more than splitting saves.
│  Source comments describe a B200 crossover near 20 rows; 16 leaves a margin.
│  Example: 32 < 148 passes the first test, but 32 <= 16 fails this second test.
└─ Here 1 < 148 AND 1 <= 16 → both pass.

3 · row_size × dtype_size >= 224 KiB
├─ This counts the input bytes in ONE row:
│     131072 values × 2 bytes/value = 262144 bytes = 256 KiB.
├─ Splitting adds a launch, scratch stores/loads and a combine in every block.
│  A large row has enough work for extra parallelism to repay those costs.
│  For a short row, doing everything inside one launch is often cheaper.
├─ [[rowwise_gpu|comptime _SPLITK_MIN_ROW_BYTES =|224 KiB]] is the source's tuning floor.
│  Its comments describe a B200 softmax crossover near 192 KiB and choose
│  224 KiB to leave a margin. This is a workload threshold, not shared-memory size.
└─ Here 256 KiB >= 224 KiB → passes.

READ THE GATES AS THREE QUESTIONS
   Phase-aware body + known value size? ──yes──▶ Too few rows to use the GPU well?
                                                            │ yes, and <=16
                                                            ▼
                                                Enough bytes in EACH row?
                                                            │ yes, >=224 KiB
                                                            ▼
                                                 Consider pointwise split-K

148 comes from the target's SM record. 16 and 224 KiB are source tuning choices.
The benchmark rationale above is recorded in source comments; it is not a
measurement of this illustrated RMSNorm input.
SOURCE · [[rowwise_gpu|comptime if num_phases > 1 and dtype_size > 0:|complete gate]] · [[rowwise|        dtype_size: Normalize-shaped|dtype opt-in]]
         [[rowwise_gpu|# Re-measured on B200 (fixed|byte-floor rationale]] · [[rowwise_gpu|# Upper bound on `num_rows`|row-limit rationale]]
```

##### norm-pointwise-splits | 02.3.0.2.2 · Why 128, 4736 and 1024 in num_splits?
```text
SOURCE · num_splits counts BLOCKS PER ROW. total_blocks counts the WHOLE GRID.

   R = num_rows
   S = num_splits
   {GPU:total_blocks = R × S}

[[rowwise_gpu|var num_splits = min(|Source formula]]:
   S = min(
       128,                    # maximum partial sums the combine can handle
       max(1, 4736 // R),       # hardware-scaled total-block budget / rows
       max(1, 1024 // R),       # tuned total-block budget / rows
   )

WHY EACH TERM?
├─ 128 = [[rowwise_gpu|comptime _SPLITK_BLOCK_SIZE =|_SPLITK_BLOCK_SIZE]]
│  Each block has 128 threads. In [[rowwise_gpu|def _pointwise_splitk_combine[|the combine]], each thread loads ONE partial.
│  Therefore this implementation caps the row at 128 partials / 128 splits.
│
│     launch 1: 128 blocks → [partial 0] [partial 1] … [partial 127]
│     launch 2: each combining block has 128 threads
│                              thread 0     → partial 0
│                              thread 1     → partial 1
│                              …
│                              thread 127   → partial 127
│  Here 128 threads/block and 128 blocks/row are different counts; the
│  one-partial-per-thread combine is why this code connects their limits.
│
├─ 4736 = 148 SMs × [[rowwise_gpu|comptime _SM_OVERPROVISION = 32|_SM_OVERPROVISION=32]]
│  The source uses 32 as a software tuning multiplier for its grid budget.
│  This allows more queued blocks than SMs, to be processed as SMs become free.
│  4736 is a cap on launched work here; it does not mean 4736 resident blocks.
│  The constant 32 is chosen in source; this formula does not derive it.
│
├─ 1024 = [[rowwise_gpu|comptime _SPLITK_TOTAL_BLOCKS_TARGET =|_SPLITK_TOTAL_BLOCKS_TARGET]]
│  Source comments describe B200 tests with wide BF16 softmax rows.
│  The useful eight-row configuration had 8 rows × 128 splits = 1024 blocks.
│  This target keeps the total from growing unchecked as more rows are added.
│     16 rows × 128 splits = 2048 blocks   ← without this tighter budget
│     16 rows ×  64 splits = 1024 blocks   ← with this budget
│  1024 is a software tuning target for the whole launch.
│
└─ WHY DIVIDE BY R, WHY max(1,...), AND WHY min(...) ?
   ├─ A total budget must be shared across R rows: R×S <= budget.
   │  So the per-row allowance is floor(budget/R), written budget // R.
   ├─ max(1,...) keeps the formula from producing zero splits.
   │  For the admitted B200 examples below, both quotients already exceed 1.
   └─ min(...) takes the smallest allowance, so all three limits are respected.

CALCULATE OUR ONE-ROW EXAMPLE
   cap from combine       = 128
   cap from SM budget     = max(1,4736//1) = 4736
   cap from tuned budget  = max(1,1024//1) = 1024
                            │
                            ▼
   {GPU:S = min(128,4736,1024) = 128}
   {GPU:grid = R×S = 1×128 = 128 blocks per launch}

SAME WIDE ROW SIZE, DIFFERENT ROW COUNTS
   Rows R   Combine cap   4736//R   1024//R   Splits S   Total blocks R×S
      1         128         4736      1024        128          128
      8         128          592       128        128         1024
     16         128          296        64         64         1024

For this B200 record, 1024 is tighter than 4736. In the one-row case, the
128-partial combine cap is tighter than both. A budget sets an upper bound;
the formula does not require the grid to contain 148, 1024 or 4736 blocks.
SOURCE · [[rowwise_gpu|# Total-block target for the PER-ELEMENT-OUTPUT split-K tier|why the target is 1024]] · [[rowwise_gpu|var num_splits = min(|selection formula]]
```

##### norm-pointwise-extra-launches | 02.3.0.2.3 · What is an extra launch? One grid versus two grids
```text
SOURCE · A launch is one {GPU:ctx.enqueue_function(...)} submission of a GPU grid.
Each grid contains many blocks. Each block contains many threads.

Use the SAME {SHAPE:X: BF16[1,131072]} row for this comparison.

BLOCK PER ROW · one enqueue → ONE GPU launch
   Host: {GPU:ctx.enqueue_function(_BlockKernel(...))}
                              │
                              ▼
   GPU grid: one block owns this row
   ┌─────────────────────────────────────────────────────────────────┐
   │ sum all x² → inv_rms → normalize all channels → store Y[0,:]    │
   └─────────────────────────────────────────────────────────────────┘
   The same block handles the reduction and the per-element stores.

POINTWISE SPLIT-K · two enqueues → TWO GPU launches
   Host: {GPU:ctx.enqueue_function(_PointwiseSplitkKernel(..., phase=0))}
                              │
                              ▼
   GPU launch 1: [block 0] [block 1] … [block 127]
                  │         │              │
                  ▼         ▼              ▼
   {MEM:global scratch}: [partial 0] [partial 1] … [partial 127]
                              │
                   {SYNC:same-stream launch ordering}
                              │
   Host: {GPU:ctx.enqueue_function(_PointwiseSplitkKernel(..., phase=1))}
                              │
                              ▼
   GPU launch 2: [block 0] [block 1] … [block 127]
   Every block combines ALL partials to obtain the same inv_rms.
   Each block then normalizes and stores ITS OWN channels of {OUTPUT:Y[0,:]}.

{GPU:2 launches − 1 launch = 1 EXTRA launch for RMSNorm.}
The two enqueues submit two grids, each containing 128 blocks.
The host can queue both calls without waiting between them. The stream orders
their GPU execution and makes first-launch writes available to the second.

WHAT EXTRA WORK DOES THE SPLIT ROUTE PAY FOR?
├─ Submission and scheduling of the second kernel grid.
├─ Scratch allocation and partial-sum stores/loads in device-global memory.
├─ Every second-launch block combines the row's partials.
└─ Second-launch blocks read their input channels again for the final stores.
   The previous launch's private registers do not carry over to this launch.

The benefit is more blocks sharing one long row. The byte/row gates choose
cases where that benefit is expected to repay the added work.
SOURCE · [[rowwise_gpu|for phase in range(num_phases):|one enqueue per phase]] · [[rowwise_gpu|def _pointwise_splitk_store_partial[|partial stores]]
         [[rowwise_gpu|def _pointwise_splitk_combine[|combine]] · [[rowwise_gpu|    def dispatch_bs_default() raises|block-per-row enqueue]]
```

#### norm-tier-warp | 02.3.0.3 · Warp per row · four separate rows in one block
```text
SOURCE · A narrower RMSNorm example that passes the warp gate
This illustrates the same B200 source. MiniMax's main example remains X[64,3072].
Use {SHAPE:X: BF16[64,1024]}, {SHAPE:gamma[1024]=1}, {OUTPUT:Y: BF16[64,1024]}, epsilon=1e−6.

HOST · [[rowwise_gpu|var warp_simd = effective_simd > 1|_launch · choose the warp tier]]
├─ Pointwise split-K: 64 rows > 16; one row is 1024×2 = 2 KiB < 224 KiB → skip.
├─ 1024 % 8 == 0 → SIMD width 8 is eligible.
├─ warp_max = 32 threads × 8 values × 8 allowed chunks = 2048 channels
├─ {GPU:1024 <= 2048 → warp gate passes.}
└─ [[rowwise_gpu|comptime WARP_BLOCK_SIZE = warp_size * WARP_BLOCK_WARPS|WARP_BLOCK_WARPS=4]]
   ├─ block size = 32 × 4 = 128 threads
   ├─ grid size = min(ceil(64/4), 148×32) = min(16,4736) = 16 blocks
   └─ [[rowwise_gpu|def dispatch_warp[|dispatch_warp[8]]]
      └─ {GPU:ctx.enqueue_function(_WarpKernel(...), grid_dim=16, block_dim=128)}
         One launch: {GPU:grid_dim=(16,1,1)}, {GPU:block_dim=(128,1,1)}.

GPU · [[rowwise_gpu|struct _WarpKernel[|_WarpKernel.__call__]]
├─ warps_per_block=128/32=4
├─ block_base = block_idx.x × 4
└─ row_idx = block_base + warp_id()
   Each warp calls the RMSNorm body on its own row.

   block 0 : warp 0 → row 0;  warp 1 → row 1;  warp 2 → row 2;  warp 3 → row 3
   block 5 : warp 0 → row 20; warp 1 → row 21; warp 2 → row 22; warp 3 → row 23
   block 15: warp 0 → row 60; warp 1 → row 61; warp 2 → row 62; warp 3 → row 63

ZOOM · block 5
   ┌────────────────────────────────────────────────────────┐
   │ warp 0 · threads   0…31  · all 1024 channels of row 20 │
   │ warp 1 · threads  32…63  · all 1024 channels of row 21 │
   │ warp 2 · threads  64…95  · all 1024 channels of row 22 │
   │ warp 3 · threads 96…127  · all 1024 channels of row 23 │
   └────────────────────────────────────────────────────────┘

HOW 32 THREADS COVER ONE 1024-CHANNEL ROW
   [[rowwise|var pos = participant * Self._W + chunk * Self._PSTRIDE|first channel]] = lane_id × 8 + chunk × (32 × 8)
   Each chunk covers 256 channels; 1024/256 = 4 chunks.

   chunk 0 → channels   0…255
   chunk 1 → channels 256…511
   chunk 2 → channels 512…767
   chunk 3 → channels 768…1023

WATCH · block 5, thread 76
   warp_id = 76//32 = 2; lane_id = 76%32 = 12; row_idx = 5×4+2 = 22
   chunk 0 → {SHAPE:X[22,96:104]}
   chunk 1 → {SHAPE:X[22,352:360]}
   chunk 2 → {SHAPE:X[22,608:616]}
   chunk 3 → {SHAPE:X[22,864:872]}
   32 threads × 4 chunks × 8 values = 1024 owned channels, exactly once each.

TEACHING VALUES FOR ROW 22
   channels 0…511: {SHAPE:x=1}; channels 512…1023: {SHAPE:x=2}; {SHAPE:gamma=1}.

[[rms_body|    def body[|RMSNorm body]]
├─ Each thread loads/caches its four width-8 groups and accumulates FP32 squares.
│  Thread 76: 8×1² + 8×1² + 8×2² + 8×2² = 80.
├─ [[rowwise_gpu|def pjoin[|pjoin]] → [[rowwise_gpu|struct WarpReducer[|WarpReducer.sum]] → warp.sum
│  Only warp 2's 32 threads join this row's sums: 32×80 = 2560.
│  All 32 threads receive ssq=2560 for row 22.
├─ inv_rms = rsqrt(2560/1024 + 1e−6) ≈ 0.6324554
└─ [[rowwise|    def elementwise[|row.elementwise]] → write each thread's owned groups
   Thread 76 stores {OUTPUT:0.6328125} at columns 96…103 and 352…359.
   Thread 76 stores {OUTPUT:1.265625} at columns 608…615 and 864…871.

Warp 0 independently normalizes row 20; warp 1 row 21; warp 3 row 23.
Their row sums are separate. The four warps do not combine four rows into one sum.
{GPU:Reduce and normalize/store both run inside this ONE warp-kernel launch.}

SOURCE · [[rowwise_gpu|var warp_simd = effective_simd > 1|warp eligibility and enqueue]] · [[rowwise_gpu|struct _WarpKernel[|row mapping]]
         [[rowwise_gpu|struct WarpReducer[|warp reduction]] · [[rms_body|        def write[|normalization and stores]]
```

#### norm-tier-block | 02.3.0.4 · Block per row · eight warps cooperate on one row
```text
SOURCE · The actual shape used by this walkthrough: {SHAPE:X: BF16[64,3072]} → {OUTPUT:Y: BF16[64,3072]}.
Use the same 02.2.1 teaching row and {SHAPE:gamma[3072]=1}; the target record is B200.

HOST · [[rowwise_gpu|def dispatch_bs_default()|dispatch_bs_default]]
└─ {GPU:ctx.enqueue_function(_BlockKernel(...), grid_dim=64, block_dim=256)}
   One launch; 64 blocks; 256 threads/block; 256/32 = 8 warps/block.
   SIMD width 8 gives each thread eight adjacent values per chunk.

GPU · [[rowwise_gpu|@1147|_BlockKernel.__call__]]
├─ block 0  → row 0
├─ block 5  → row 5 ← ALL eight warps cooperate on this row
└─ block 63 → row 63

ZOOM · block 5, row 5
   [[rowwise|var pos = participant * Self._W + chunk * Self._PSTRIDE|first channel]] = thread_idx.x × 8 + chunk × (256 × 8)
   chunk 0 covers 2048 values; chunk 1 covers the remaining 1024.

   Warp  Threads     Chunk 0 channels    Chunk 1 channels
     0     0…31           0…255             2048…2303
     1    32…63         256…511             2304…2559
     2    64…95         512…767             2560…2815
     3    96…127        768…1023            2816…3071
     4   128…159       1024…1279            outside row
     5   160…191       1280…1535            outside row
     6   192…223       1536…1791            outside row
     7   224…255       1792…2047            outside row

   Each row of this table covers different CHANNELS of the SAME token row 5.
   The warp-tier example above assigns different token rows to different warps.

WATCH · thread 12 / warp 0 / lane 12
   chunk 0 → {SHAPE:X[5,96:104]}; chunk 1 → {SHAPE:X[5,2144:2152]}.
   In 02.2.1's values, x=1 for the first group and x=5 for the second.
   Private sum = 8×1² + 8×5² = 208.

[[rms_body|    def body[|RMSNorm body]] → [[rowwise|    def reduce[|row.reduce]]
├─ Every thread reduces its private values.
├─ Each warp joins its 32 thread sums.
│  warp sums: [6656, 6656, 10240, 10240, 2304, 2304, 4096, 4096]
└─ [[rms_block_sum|def _block_reduce_with_padding[|block reduction]]
   ├─ warp leaders publish eight scalars to shared memory
   ├─ {SYNC:block barriers} let warp 0 combine them and broadcast the result
   └─ ssq = 46592 → same whole-row sum for all 256 threads

inv_rms = rsqrt(46592/3072 + 1e−6) ≈ 0.2567763
└─ [[rowwise|    def elementwise[|row.elementwise]] → write each thread's original channel groups
   Thread 12 stores {OUTPUT:Y[5,96:104]=0.255859375}.
   Thread 12 stores {OUTPUT:Y[5,2144:2152]=1.28125}.
   Other threads fill the remaining channels of {OUTPUT:Y[5,:]}.

{GPU:All eight warps reduce and store row 5 inside the SAME block-kernel launch.}
Other blocks independently normalize their own rows.

COMPARE THE THREE EXAMPLES
   Tier                  Shape          Who cooperates on one row?     Launches
   Pointwise split-K     [1,131072]      128 blocks                      2
   Warp per row          [64,1024]      32 threads of one warp          1
   Block per row         [64,3072]      all 256 threads of one block    1

The RMSNorm formula is the same. The selected tier changes how its work is divided.
SOURCE · [[rowwise_gpu|def dispatch_bs_default()|enqueue]] · [[rowwise_gpu|@1147|GPU entry]] · [[rms_body|    def body[|RMSNorm body]]
```

#### norm-accessors | 02.3.1 · Q&A · How do captured variables survive until the GPU call?
**Why is there no `input` argument when `input_fn(coords)` is called?** {SHAPE:{var input}} copies the surrounding input accessor into the closure. The closure carries that accessor wherever the function value goes. `coords` selects the elements; the captured accessor identifies the backing tensor and the load operation.

```text
HOST → GPU CAPTURE CHAIN
{GPU:_BlockKernel}
├─ shape = [64,3072]
└─ body
   ├─ axis_size = ComptimeInt[3072](); axis_size_accum = FP32(3072)
   ├─ {SHAPE:gamma} = TileTensor view of this site’s device scale vector
   ├─ {SHAPE:input_fn}
   │  └─ captured {SHAPE:input: FusedInputTensor} → pointer / layout / load functor
   └─ {OUTPUT:output_fn}
      └─ captured {OUTPUT:output: FusedOutputTensor} → destination / store functor

Inside GPU body:
  load(idx) → {SHAPE:input_fn[8,8](idx.coord)} → {SHAPE:input._lambda_load}
  write(tile, idx) captures {SHAPE:gamma}, inv_rms, {OUTPUT:output_fn}, ctx_p
             → load gamma → scale → {OUTPUT:output_fn[8,8](idx.coord, result)}
                                      └─ {OUTPUT:output._lambda_store}
```

**Are these copies of the activation tensor?** They are copies of small views/callable state. Copying a pointer and layout does not duplicate 384 KiB of activations. The compiler packages the register-passable callable for launch; its device pointers still identify the prepared allocations.

**What does `_lambda_load` do?** It turns `Coord` into the index representation expected by {SHAPE:input.in_fusion.load} and invokes that load functor. A plain load reads the input buffer; a fused producer may calculate the value as part of the accessor. `_lambda_store` similarly calls {OUTPUT:output.out_fusion.store}. This is where a fused store operation can be attached. The `rebind` in the wrapper adjusts the SIMD type; it does not perform another numeric cast.

**Where is gamma’s callback?** Gamma is a plain `InputTensor`, converted to a `TileTensor` view. `write` loads it directly with `strided_load` from `gamma.ptr_at_offset(Coord(col))`. It uses the channel coordinate only: {SHAPE:gamma[96:104]} serves {SHAPE:X[5,96:104]} and the same channels of every other row.

**What do `[8,8]` and `{}` mean?** The parameters specify SIMD width 8 and alignment 8 elements, or 16 bytes for BF16. One thread operates on eight values; this does not create eight threads. `square` has an empty capture list `{}` because its arguments plus compile-time types provide everything it needs.

SOURCE · [[rms_adapter|        def input_fn[|input and output closures]] · [[rms_body|    def body[|body capture list]] · [[l_gather_tensor_access|def _lambda_load[|load accessor]] · [[l_gather_tensor_access|def _lambda_store[|store accessor]] · [[mojo_closures|## Capture by copy:|Mojo capture rules]]

#### norm-destination | 02.3.2 · Q&A · Python returns a tensor; who creates Mojo’s output argument?
**Does `output_param_decls=[]` allocate it?** No. It declares no extra output shape parameters. The op still has a {OUTPUT:result} with shape `[64,3072]`, dtype BF16 and a device. During lowering, the compiler turns this result into a {OUTPUT:writable destination argument}. Its shape and the memory plan determine the storage required at execution.

```text
TRACE       {OUTPUT:%y = mo.reduce.rms_norm(%x, %gamma)} : BF16[64,3072]
                       │ result handle; no matrix entries yet
COMPILER    {OUTPUT:destination block argument} + store epilogue
                       │ allocation/reuse plan + asynchronous dependencies
RUNTIME     bind {OUTPUT:output} to ready device storage
                       │ view + pointer + shape/layout + store accessor
HOST        ReduceRMSNorm.execute({OUTPUT:output}, input, gamma, ctx)
                       │ carries the accessor inside the enqueued callable
GPU         {OUTPUT:output_fn(coords, result)} → writes actual BF16 elements
```

**Is output on the stack, heap, or shared memory?** The matrix’s backing bytes are device-global storage managed by the runtime. The {OUTPUT:FusedOutputTensor} variable is a view/accessor passed to the function; it is not a matrix allocated on each thread’s stack. The private accumulator and block shared scratch in 02.7 have different owners and lifetimes.

**Does each invocation call a fresh allocator?** The compiler first plans the destination, then reuse passes/runtime allocation policy can reuse backing storage. If an `mgp.buffer.alloc` remains, `mgp_buffer_alloc` requests bytes on the selected device. An allocation provides storage; the RMSNorm stores provide its values. This stage has no inherent host-to-device activation copy or device-to-host output copy.

```text
Standalone materialized output, per GPU:
  Pre-attention / pre-MoE : {OUTPUT:64 × 3072 × 2 = 393,216 bytes = 384 KiB}
  Final norm             : {OUTPUT: 8 × 3072 × 2 =  49,152 bytes =  48 KiB}
```

SOURCE · [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|output storage lowering]] · [[compiler_passes|### SimpleBufferReuse|buffer reuse]] · [[mgp_primitives|def mgp_buffer_alloc(|runtime device allocation]]

### norm-launch | 02.4 · Q&A · Derive grid, block, warp and SIMD sizes from source
**These are source-derived settings for this path.** They are not the maximum supported grid/block sizes and are not measured launch data. B200’s checked-in target record has 148 SMs; the example uses BF16 and a known contiguous last dimension of 3,072.

```text
1. SIMD candidate
   target SIMD width = 128 bits
   BF16: 128 / 16 = 8 values; FP32: 128 / 32 = 4 values
   pick larger width, subject to reduction-state budget → 8
   FP32 state = 8 × 4 bytes = 32 bytes/thread ≤ 64-byte budget

2. Choose inner-axis tier for input[64,3072], axis=1
   Pointwise split-K: 3072 × 2 = 6 KiB < 224 KiB gate → skip
   Warp-per-row: 32 × SIMD(8) × warp_cap(8) = 2048 < 3072 → skip
   Block-per-row → consider source’s block-size guards

3. Choose block size
   num_rows=64 < sm_count=148 → small 64/128-thread paths not selected
   row_size=3072 < 1024 × 8 = 8192 → large 1024-thread path not selected
   default BLOCK_SIZE = 256 threads → 256/32 = 8 warps

4. Keep SIMD=8 in this block tier
   3072 % 8 = 0; 3072 ≥ 256×8; ceil(3072 / 2048) = 2 steps
   computationally_expensive=True allows SIMD from one step → gate passes
```

SOURCE · [[cuda_targets|comptime B200|B200 target]] · [[rowwise|def pick_simd_width[|SIMD selection]] · [[rowwise|# Normalize-shaped: output keeps|default block size]] · [[rowwise_gpu|# Pick BS adaptively:|block-size guards]] · [[rowwise_gpu|def dispatch_bs_default()|SIMD gate and actual enqueue]]

**Now calculate the grid.** The block tier uses a row count and its own cap:

```text
Grid cap = 148 SMs × _SM_OVERPROVISION(32) = 4,736 blocks
```
<!-- nested-comments -->
```text
Site                 Rows   {GPU:grid_dim}     {GPU:block_dim}    Warps/block   Threads launched
Pre-attn / pre-MoE      64   (64,1,1)     (256,1,1)           8             16,384
Final norm               8   ( 8,1,1)     (256,1,1)           8              2,048

grid.x = min(rows, 4736)
block.x = 256; block.y = block.z = 1
One thread owns one or two width-8 groups, not an entire row.
```

**Must the grid have 148 blocks because there are 148 SMs?** No. The per-layer grid has 64 blocks because it has 64 rows. Hardware schedules those blocks on SMs. This calculation does not establish actual placement, occupancy or register counts.

#### norm-grid-cap | 02.4.1 · Q&A · What does the rowwise grid cap do?
It limits how many blocks the host enqueues on this block path. It is not an SM residency limit. If there are fewer rows than the cap, each block handles one row. If there are more rows, each block’s row loop moves forward by `grid_dim.x`.

```text
64 rows here:   block 5 → row 5 → next row 5+64=69 is outside shape → stop
5000 rows:     grid.x=min(5000,4736)=4736
               block 5 → row 5 → row 4741 → next row 9477 is outside → stop
               blocks 0…263 handle a second row; the other blocks handle one
```

SOURCE · [[rowwise_gpu|var num_blocks = min(num_rows, sm_count * _SM_OVERPROVISION)|block cap calculation]] · [[rowwise_gpu|for row_idx in range(block_idx.x, num_rows, grid_dim.x):|row grid-stride loop]]

#### norm-overprovision | 02.4.2 · Q&A · Why 32? Is this Stage 01’s NUM_WAVES?
`_SM_OVERPROVISION=32` is a constant in the rowwise GPU module. The source uses it to bound queued work relative to SM count, but does not provide benchmark justification for that exact number. It is not calculated from the tensor dimensions. There is no `get_defined_int` override on this declaration.

```text
Stage 01 gather: 148 × floor(2048/128) × MOJO_ELEMENTWISE_NUM_WAVES(32)
Stage 02 norm:   148 × _SM_OVERPROVISION(32)
```

The equal value 32 does not make them the same setting. Changing gather’s compile-time knob does not change the rowwise constant. For our 64-row grid, this cap does not reduce the launched block count at all. SOURCE · [[rowwise_gpu|comptime _SM_OVERPROVISION = 32|rowwise declaration]] · [[elementwise_gpu|MOJO_ELEMENTWISE_NUM_WAVES|separate gather setting]]

#### norm-warp-cap | 02.4.3 · Q&A · Why warp_cap=8, and why does 3,072 need a block?
This is a different setting again: `get_defined_int["warp_cap", 8]()` limits how many SIMD chunks **one warp** handles for a row. The source documents a B200 crossover sweep: longer rows make the warp’s serial work too expensive, especially for bodies with multiple phases, so the default cutoff is eight chunks.

```text
One warp step = 32 threads × 8 values = 256 channels
Row needs      = 3072 / 256 = 12 warp steps
Allowed        = 8 → this row moves to the block tier
```

The selected block has eight warps cooperating on the **same** row. The number 8 in `warp_cap`, the SIMD width 8, and the selected block’s eight warps have different meanings. SOURCE · [[rowwise_gpu|comptime _WARP_TIER_CHUNK_CAP =|default, override and source tuning notes]]

### norm-thread | 02.5 · Follow the GPU code with one block and one thread
The animation below lets you choose a norm site, block/row and thread. Watch the same values travel through loads, private sums, shared reduction and final stores. Its phases explain the algorithm; they do not claim that a GPU executes all warps in this visual order.

#### norm-thread-map | 02.5.1 · Q&A · Which channels belong to each warp and thread?
```text
Block 5 → local row 5; all 256 threads participate in that row
Warp w = thread_id // 32; lane = thread_id % 32

Start column = thread_id × 8 + chunk × (256 × 8)
chunk=0 or 1; keep a group only when its start < 3072

Warp    Threads       Chunk 0 channels      Chunk 1 channels
 0        0…31             0…255               2048…2303
 1       32…63           256…511               2304…2559
 2       64…95           512…767               2560…2815
 3       96…127          768…1023              2816…3071
 4      128…159         1024…1279              outside row
 5      160…191         1280…1535              outside row
 6      192…223         1536…1791              outside row
 7      224…255         1792…2047              outside row

Thread 12: warp 0 / lane 12
  chunk 0: 12×8 = 96         → {SHAPE:X[5,96:104]}
  chunk 1: 96+2048 = 2144    → {SHAPE:X[5,2144:2152]}
Thread 128:
  chunk 0: 128×8 = 1024      → {SHAPE:X[5,1024:1032]}
  chunk 1: 1024+2048 = 3072  → skip load and store
```

There are `128×16 + 128×8 = 3072` owned channel values, exactly once each. The second step has only 128 active loaders, but all 256 threads still participate in the reduction and barriers. `SIMD[BF16,8]` is one thread’s eight-element vector. Warp lanes are 32 different threads; these are different uses of the word “lane.”

SOURCE · [[rowwise|var pos = participant * Self._W + chunk * Self._PSTRIDE|exact channel formula]] · [[rowwise|    def _participant()|block participant is thread_idx.x]]

#### norm-gpu-body | 02.5.2 · Read the body in source order
```text
[[rowwise_gpu|struct _BlockKernel[|_BlockKernel.__call__]]
├─ num_rows excludes axis 1 → 64
├─ {SYNC:PDL scope}; create Context; choose row_idx=5 and row_coords=(5,0)
└─ [[rms_body|    def body[|body]](row_coords, ctx_p)
   ├─ load: forward a RowCoord’s .coord into the captured {SHAPE:input_fn}
   ├─ Row: retain axis_size=3072 and this thread’s owned BF16 groups
   ├─ square: convert each value to FP32 before multiplying it by itself
   ├─ row.reduce: accumulate chunks, join threads, return the row ssq
   ├─ inv_rms: FP32 rsqrt(ssq/3072 + epsilon)
   ├─ write: load {SHAPE:gamma}, normalize, cast, scale, pass {OUTPUT:result} to the store
   └─ row.elementwise: call write for each owned group in the same row
```

The statically known 3,072 width enables the private `_row_regs` cache. It holds each thread’s chunks between reduce and write. With a dynamic width or a larger row failing the cache budget, the streaming branch reads input again for the second phase. The maths is unchanged.

### norm-sync | 02.6 · Q&A · Where are the private accumulated values added?
#### norm-private-sum | 02.6.1 · Inside one thread: two chunks → one private sum
`ReduceSum` is the helper holding a running sum. Here its `acc` is eight FP32 values. `state.accumulate` adds the current squared chunk to those eight entries; the `comptime` loop makes the two chunk bodies available at compile time.

```text
Thread 12                    SIMD slot 0 … SIMD slot 7
Start acc                    [0, 0, 0, 0, 0, 0, 0, 0]
chunk 0: eight values=1       [1, 1, 1, 1, 1, 1, 1, 1]
chunk 1: eight values=5       [26,26,26,26,26,26,26,26]
state.reduce(): sum 8 slots   8×26 = 208 (one FP32 scalar)
```

Each scalar represents only that thread’s channels. It is not an output channel and it is not yet the row sum. `pjoin` first performs this within-thread fold, then calls `ReduceSum.join_parallel → BlockReducer.sum`. FP32 takes the scalar sum path, rather than the generic multi-field reduction.

SOURCE · [[rms_monoids|struct ReduceSum[|ReduceSum state]] · [[rms_monoids|        r.acc[0] = self.acc.reduce_add()|horizontal fold]] · [[rowwise_gpu|def pjoin[|thread-to-block join]] · [[rowwise_gpu|def sum[dtype: DType](self, val: Scalar[dtype])|BlockReducer.sum]]

#### norm-warp-sum | 02.6.2 · Within each warp: 32 thread sums → one warp sum
The NVIDIA FP32 sum path uses register shuffle/add. At XOR offsets 16, 8, 4, 2, 1, each lane exchanges its current partial sum with a partner and adds it. After five stages, every lane has its warp’s sum. No other block participates.

```text
Warp 0: 32 threads; each contributes 208 in this teaching row
  after local sum   :   208
  XOR partner 16   :   416   (2 thread contributions)
  XOR partner  8   :   832   (4)
  XOR partner  4   : 1,664   (8)
  XOR partner  2   : 3,328   (16)
  XOR partner  1   : 6,656   (32)

Eight warp totals:
  warp       0      1       2       3      4      5      6      7
  sum     6656   6656   10240   10240   2304   2304   4096   4096
```

All 32 lanes obtain the sum, but only lane 0 writes that warp’s shared-memory slot. SOURCE · [[rms_warp_sum|def _lane_group_broadcast_reduce[|NVIDIA shuffle fallback]] · [[rms_block_sum|    if lid == 0:|warp leaders publish]]

#### norm-block-sum | 02.6.3 · Across eight warps: shared slots and three barriers
```text
SOURCE · shared_mem[0…7], one array belonging to this block
Warp leaders write:
  [6656, 6656, 10240, 10240, 2304, 2304, 4096, 4096]
                   │
        {SYNC:barrier 1 — all leaders’ writes are ready}
                   │
Warp 0 lanes 0…7 load the eight slots; lanes 8…31 start from zero.
Warp 0 reduces them → 46,592; lane 0 writes shared_mem[0] = 46,592.
                   │
        {SYNC:barrier 2 — combined total is ready}
                   │
Every thread reads shared_mem[0] into its own scalar.
                   │
        {SYNC:barrier 3 — protect scratch from reuse before readers finish}
                   │
Every thread now has the same ssq=46,592 and computes inv_rms.
```

**Does warp 4 add into warp 0’s output channels?** No. The shared reduction combines squared values to obtain the row statistic. After that, each thread writes its **own** output coordinates. The output vectors are not added across threads or blocks.

**Why must threads with no second chunk reach the barriers?** They still own their first chunk and belong to this block reduction. The out-of-range guard surrounds the optional chunk load/store; it does not surround the whole reduction. A block barrier synchronizes participating threads of this block, not other blocks or GPUs.

SOURCE · [[rms_block_sum|def _block_reduce_with_padding[|shared scratch, leader writes and three barriers]]

### norm-memory | 02.7 · Q&A · Registers, shared memory and device output are different storage
```text
Owner / lifetime             What is stored                       Logical size here
GPU, prepared weight         {SHAPE:gamma[3072]} for one norm site       6 KiB in BF16
GPU, current invocation      {SHAPE:X[64,3072]}                         384 KiB
GPU, output destination      {OUTPUT:Y[64,3072]}                         384 KiB if materialized

Each thread, private         up to 2 BF16×8 cached input groups    32 bytes of values
Each thread, private         FP32×8 reduction state                32 bytes of values
Each block, shared           8 FP32 warp-sum slots                  32 bytes
Each thread after reduction  ssq / inv_rms and temporaries           compiler-managed
```

**Where is shared allocation written in source?** `_block_reduce_with_padding` uses `unsafe_stack_allocation[..., address_space=.SHARED]`. For one reduction, eight warps and no needed padding, it declares eight FP32 slots. Every thread computes an accessor to the same block-local array. It is not eight arrays per warp or 256 arrays per block. Another resident block has its own shared allocation.

**Is the whole 6 KiB input row copied to shared memory?** Not on this path. Input chunks are loaded into each thread’s private cache; shared memory communicates just the eight warp partial sums. Gamma is read from its device tensor. Shared scratch is neither the persistent model weights nor the output matrix.

**Are the listed private bytes the actual register count?** They count values held by the source algorithm. The compiler can optimize, reuse or spill registers. The source’s cache gate uses a 256-byte per-thread budget, and this row’s 32-byte cache fits. Actual registers/occupancy require generated-code inspection or a GPU run.

**Where does thread 12 store?** In a contiguous standalone output view, `[5,96]` has byte offset `(5×3072+96)×2 = 30,912`. The second group `[5,2144]` starts at 35,008 bytes. The store functor handles the compiled output layout; fusion can change the final destination. The next GPU operation consumes those device values, so this norm itself does not copy the matrix back to the host.

SOURCE · [[rowwise|comptime _FUSE_BYTE_BUDGET =|private cache gate]] · [[rms_block_sum|    var shared_mem = unsafe_stack_allocation[|block shared allocation]] · [[rms_body|                output_fn[width, alignment](idx.coord, result)|output callback store]]

### norm-fusion | 02.8 · Q&A · What can the compiler fuse, and what orders the next kernel?
**Must each Python norm become exactly this one independent kernel?** This lesson derives the standalone adapter’s route. The compiler can combine a matching residual add with the norm, or combine RMSNorm with following FP8 quantization. A fusion pattern in source does not prove that a particular compiled model used it.

```text
Standalone:       materialized X → RMSNorm → {OUTPUT:BF16 Y} → next operation
Residual fusion:  residual + attention_out → combined add/norm operation
                  may return both residual sum and normalized result
FP8 fusion:       RMSNorm + dynamic quantization → quantized values / scales
```

These transformations may alter load/store functors, intermediates, shared memory or launches. Section 02.3’s compiler tree explains why input/output accessors can carry fused work. Inspect the actual compiled IR or kernel profile before treating the derived standalone grid as a measured model launch.

**What does `num_phases=2` mean here?** First reduce, then normalize/store within `_BlockKernel.__call__`. This 6 KiB row did not enter the pointwise split-K path that uses multiple launches and global partial storage. `row.elementwise` here is an in-kernel traversal over owned channels.

**Does `ctx.enqueue_function` wait for every output store to finish?** Submission may return before device execution completes. Runtime dependencies and stream ordering keep consumers behind the required work. This B200 path also passes PDL launch attributes; its `with PDL()` scope waits for the required predecessor-grid work and releases dependents at the end. The three reduction barriers only coordinate threads inside one block. They are not a host wait or an inter-GPU collective.

SOURCE · [[l_rms_fusion|struct RMSNormResidualAddPattern|residual-add fusion]] · [[l_rms_fusion|struct RMSNormFusedQuantizeDynamicScaledFP8Pattern|FP8 fusion]] · [[grid_controls|struct PDL[|grid dependency scope]] · [[rowwise_gpu|def dispatch_bs_default()|PDL launch attributes]]

@@ quant-math | 03 · FP8 values, scales and the GPU threads that create them
Continue from Stage 02 with {SHAPE:X[64,3072], BF16} on one B200. This stage prepares {OUTPUT:qx[64,3072], FP8} and {OUTPUT:x_scales[24,64], FP32} for QKV projection. A scale belongs to one token and one 128-feature group. The next GEMM needs both arrays.

SOURCE · The example retains eight configured GPUs, DP attention and EP MoE. The launch below is derived from the standalone default source path. CPU-RUN · The watch uses explicit teaching values in the full-sized tensor. GPU-LAB · It does not report a measured model launch or occupancy.

### quant-questions | 03.0 · Your Stage 01/02 questions → the reading order here
The supplied conversation has no timestamps for individual questions. These are the questions gathered from it, with one home for each answer.

```text
Your question                                      Read here
Why eight GPUs? Which rows belong to this GPU?       03.1
Which self owns the weights and their scales?       03.1.1
What does FP8 actually store? Why two outputs?      03.2
Follow input all the way to the enqueue operation  03.3
Explain {var input}, input_fn and _lambda_load      03.3.1
Who supplies output arguments and their memory?    03.3.2
Derive grid, block, warp, thread and SIMD sizes      03.4
What is the cap? Where do its tuning numbers arise? 03.4.1–03.4.2
What does each thread load, calculate and store?   03.5 + interactive watch
Where do private values combine? Who waits?        03.6
Registers, shared memory, global memory, copies     03.7
How do values/scales enter the real dot product?    03.8
What fusion can change this path?                  03.9
```

{SHAPE:Inputs and captured readers are sky blue}. {OUTPUT:Quantized outputs, scales and destinations are teal}. Other highlights identify {GPU:kernel enqueue and entry}, {MEM:storage/movement}, {IR:compiler transformations} and {SYNC:synchronization}. Exact source excerpts are nested cells; source links open the complete file in another tab.

**Where is Stage 01’s `indices` tensor?** Quantization visits coordinates `(row,col)` directly. It has no gather index tensor or `indices_fn`. Also, this adapter has two plain output views; its stores do not use gather’s `output_fn` callback.

### quant-shapes | 03.1 · Q&A · Which inputs, outputs and scales belong to this GPU?
**Why 64 rows?** Eight equally sized requests give 512 packed tokens. With the walkthrough’s eight configured devices and DP split, each GPU receives one 64-token request. GPU 2 means rank 1; its local row 5 is packed row 69. The model sets width 3072; the deployment and request lengths set the local row count.

```text
Packed embedding result [512,3072]
        │ DP split, then this layer's pre-attention RMSNorm
        ▼
GPU 2 / rank 1: {SHAPE:X[64,3072]}
        │ dynamic quantization, 128 features per group
        ├─────────► {OUTPUT:qx[64,3072]}      FP8 E4M3FN values
        └─────────► {OUTPUT:x_scales[24,64]} FP32 dequantization factors
                       │
                       └─ {OUTPUT:x_scales[b,t]} serves {SHAPE:X[t,128b:128b+128]}

3072 / 128 = 24 groups per token; 64 × 24 = 1536 scales
```

**Why is the scale shape `[24,64]` and not `[64,24]`?** The helper declares `[K/group_size, padded_rows]`, and the kernel writes `scales.store((group_idx,row), scale_factor)`. Its row dimension is padded to a 16-byte boundary for the blockwise path: FP32 uses multiples of four rows. Sixty-four already meets that requirement.

**Does one scale cover a whole block of tokens?** No. The activation scale covers **one row × 128 features**. Separately, each checkpoint weight scale covers **128 output rows × 128 input features**. Sharing a CUDA block does not make different token rows share a scale.

SOURCE · [[l_kernels|def _dynamic_scaled_float8_quant_out_types(|group size, scale shape and padding]] · [[quant_config|def blockscaled_fp8(|activation and weight scale contracts]] · [[quant_gpu|scales.store((group_idx, row), scale_factor)|actual scale store]]

#### quant-objects | 03.1.1 · Source-linked objects, weights and graph setup
```text
[[block|class MiniMaxM2(|MiniMaxM2]] instance
└─ layer.self_attn → [[attention|class MiniMaxM2Attention|MiniMaxM2Attention]] instance
   ├─ {SHAPE:self.q_proj.weight}       [6144,3072], FP8
   │  {SHAPE:self.q_proj.weight_scale} [  48,  24], FP32
   ├─ {SHAPE:self.k_proj.weight}       [1024,3072], FP8
   │  {SHAPE:self.k_proj.weight_scale} [   8,  24], FP32
   ├─ {SHAPE:self.v_proj.weight}       [1024,3072], FP8
   │  {SHAPE:self.v_proj.weight_scale} [   8,  24], FP32
   ├─ [[attention|def wqkv|wqkv property]] → concat Q/K/V output rows
   │     {SHAPE:Wstack[8192,3072]} → record .to(device)
   └─ [[attention|def _qkv_weight_scale|_qkv_weight_scale]] → concat corresponding scale rows
         {SHAPE:weight_scale[64,24]} → placed on the input device by the caller

[[l_linear|def _infer_weight_scale_shape|Linear scale declaration]]:
    ceil(output_features/128) × ceil(input_features/128)
[[quant_ops|def quantized_fused_qkv_matmul|quantized_fused_qkv_matmul]]:
    dynamic block-FP8 branch → compute new {OUTPUT:x_scales} from this step's X
```

**What does `self` mean at these points?** In the property it is the attention object. Each `q_proj`/`k_proj`/`v_proj` is a Linear object owning its own weight declarations. Later, GPU `self` is the enqueued `_QuantizeFp8Kernel` object carrying input and output views; it is not the Python attention object.

**Are the weight scales recalculated from X?** No. The checkpoint provides weight values and weight scales. This quantizer computes activation scales only. The weight adapter renames `weight_scale_inv` to `weight_scale`; that rename itself performs no reciprocal operation. Use the consuming kernel’s multiplication convention when interpreting the stored scale.

**Does reading `wqkv` copy trained weights per token?** Python creates symbolic concat/placement operations and weight references. Compilation/runtime preparation determines joined device storage and any required weight transfer. The quantization kernel receives X and two output views; it does not receive or load Wstack. Wstack enters Stage 04’s GEMM.

SOURCE · [[weights|MINIMAX_M2_SAFETENSOR_MAP|checkpoint name mapping]] · [[l_linear|self.weight_scale = Weight(|scale declarations]] · [[quant_ops|@861|activation scale dtype follows the weight scale dtype]]

### quant-equation | 03.2 · Q&A · What is the exact calculation for one group?
Let `t` be a token row and `b` a feature group. Here `b=0…23`. The selected scale type is FP32, output type is E4M3FN, and the Python default `scale_ub` is 1200.0.

```text
Group input: {SHAPE:X[t,128b : 128b+128]}      128 BF16 numbers

amax = max(abs(X[t,k]))                   k in this group
{OUTPUT:s} = FP32(min(amax,1200) / 448)       E4M3FN max finite value is 448
inv_s = guarded_inv_scale(s)             normally 1/s

For each k in the group:
    scaled = FP32(X[t,k]) × inv_s
    bounded = clamp(scaled, -448, +448)
    {OUTPUT:qx[t,k]} = cast_E4M3FN(bounded)

{OUTPUT:x_scales[b,t]} = s
Reconstructed value ≈ {OUTPUT:qx[t,k]} × {OUTPUT:x_scales[b,t]}
```

**Is FP8 an integer from 0 to 255?** It is an 8-bit floating-point encoding. It can represent positive and negative values, with fewer significant bits than BF16. `qx=320`, for example, is a representable numeric FP8 value; its encoded byte is not the integer 320.

**What is `scale_ub` bounding?** This implementation first applies `min(amax,scale_ub)`, then divides by 448. Thus 1200 caps the max-absolute statistic used to derive the scale. An input larger than that cap is saturated during conversion. FP32 accumulation in later GEMM cannot recover information removed here.

SOURCE · [[l_kernels|def quantize_dynamic_scaled_float8(|scale_ub=1200.0 default]] · [[l_heads_cast|def compute_dynamic_fp8_scale[|scale formula and reciprocal guard]] · [[l_heads_cast|def fp8_quantize[|multiply, clamp and cast]]

#### quant-numbers | 03.2.1 · Same [64,3072] tensor: one 128-feature group with checkable values
Use local row 5, group 2: columns 256…383. These are teaching values for the post-norm tensor, not measured model activations and not the six-band input used in Stage 02’s separate watch.

```text
Eight lanes own consecutive 16-value slices:
lane within group    0      1     2     3     4     5     6     7
ordinary X value     1     -2     3    -4     5    -6     7    -7
columns             256   272   288   304   320   336   352   368
                    └─ each starting column represents 16 elements ─┘

Two deliberate exceptions in lane 0:
  X[5,256]=1.0625, X[5,257]=1.09375; its other 14 values are 1.

amax=7 → {OUTPUT:s=7/448=1/64}; inv_s=64
X=5       → scaled=320 → {OUTPUT:qx=320} → reconstruct 320/64=5
X=−7      → scaled=−448→ {OUTPUT:qx=−448}→ reconstruct −448/64=−7
X=1.0625  → scaled=68  → {OUTPUT:qx=64}  → reconstruct 1
X=1.09375 → scaled=70  → {OUTPUT:qx=72}  → reconstruct 1.125
```

Around 68, E4M3 has representable neighbours 64 and 72. Nearest-even rounding picks 64 at the midpoint; 70 rounds to 72. This explains why `qx × s` approximates X even with an exact power-of-two scale.

The watch fills every group of the full tensor using this pattern multiplied by `2^((row+group) mod 3 − 1)`. The factor is 0.5, 1 or 2, so different groups really have different scales. For `(row,group)=(5,2)`, the factor is 1.

#### quant-edge-cases | 03.2.2 · Q&A · Zero, tiny and clipped groups
**All zeros:** `amax=0`, `s=0`. `guarded_inv_scale` returns zero, avoiding `1/0`. Every quantized value is zero; reconstructing with the stored zero scale gives zero.

**Very small finite values:** FP32 division may underflow the scale, or `1/s` may overflow. The helper returns a zero reciprocal when the scale is zero or its reciprocal is non-finite. Those effectively-zero groups quantize to zero. The watch’s “Tiny” case uses BF16-representable values around `2^-130` to expose this guard.

**A clipped group:** With `amax=1792` and `scale_ub=1200`, `s=1200/448`. The largest value would scale to about 669.013; it is clamped to 448. Its reconstruction is about 1200, showing intentional loss at the cap.

**Do we use E8M0 scales here?** The MiniMax blockscaled-FP8 example uses FP32 scales. The alternate `_group_scale` branch for E8M0 has its own lower bound and scale-format conversion; it is a different contract. The default `amax_floor=0` does not modify this FP32 calculation. Likewise, `ENABLE_PER_TENSOR_FP8_QUANTIZE` is a separate optional compile-time override, disabled by default; this walkthrough follows the groupwise path.

SOURCE · [[l_heads_cast|def guarded_inv_scale[|zero and non-finite guard]] · [[quant_gpu|    def _group_scale[|FP32 versus E8M0 branches]] · [[quant_gpu|ENABLE_PER_TENSOR_FP8_QUANTIZE|optional per-tensor override]]

### quant-call-path | 03.3 · One source-linked call tree: Python operands → two GPU outputs
Read the tree continuously. Nested helpers execute inside the indicated host routine or GPU entry; each helper is not a separate kernel launch.

```text
SOURCE · A · PYTHON GRAPH TRACE
[[attention|    def __call__(|MiniMaxM2Attention.__call__]]({SHAPE:x}, ...)
└─ [[quant_ops|def quantized_fused_qkv_matmul|quantized_fused_qkv_matmul]]
   ├─ BLOCKSCALED_FP8; dynamic input scales; FP32 weight scales
   └─ [[l_kernels|def quantize_dynamic_scaled_float8(|quantize_dynamic_scaled_float8]]({SHAPE:input=x}, scale specs, ...)
      ├─ [[l_kernels|def _dynamic_scaled_float8_quant_out_types(|_dynamic_scaled_float8_quant_out_types]]
      │  ├─ group_size=128; num_cols=3072; padded_rows=64
      │  └─ {OUTPUT:out_types=[FP8[64,3072], FP32[24,64]]} on input.device
      ├─ values=[{SHAPE:input}, constant(1200, FP32, CPU)]
      ├─ parameters={group_size_or_per_token:128}
      └─ [[quant_graph_custom|def custom(|ops.custom]]("mo.quantize_dynamic_scaled_float8", ...)
         ├─ record {IR:mo.custom} with that registered symbol and two result types
         └─ return {OUTPUT:result[0].tensor, result[1].tensor} → {OUTPUT:qx, x_scales}
            These are graph values; tracing has not quantized a token.

SOURCE · B · COMPILER / RUNTIME STORAGE
{IR:MO custom op → MAP opaque kernel call}
└─ [[l_mo_map|lowerToOpaque(Operation *op|lowerToOpaque]] reads the registered signature
   ├─ {SHAPE:input: FusedInputTensor} → build its load prologue
   ├─ {OUTPUT:output, scales: OutputTensor} → two plain writable destination arguments
   │  No fused output store epilogue is requested by these two plain output types.
   └─ {IR:MAP → MOGG} · [[l_gather_epilogue_kind|LogicalResult IterOpaqueOp::lowerToMOGG|lowerToMOGG]]
      └─ {IR:MOGG → MGP} · [[l_gather_mogg_ops|RoutineOp::lowerToAsync|lowerToAsync]]
         ├─ [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|createOutputStorage]] for {OUTPUT:both results}
         ├─ allocation/reuse planning + runtime dependencies
         └─ runtime binds {SHAPE:input}, {OUTPUT:output}, {OUTPUT:scales}, scale_ub, ctx

SOURCE · C · HOST EXECUTION
[[quant_adapter|struct QuantizeDynamicScaledFloat8:|QuantizeDynamicScaledFloat8.execute]]({OUTPUT:output}, {OUTPUT:scales}, {SHAPE:input}, scale_ub, ctx)
├─ {SHAPE:input_fn} captures {SHAPE:{var input}}
│  └─ input._lambda_load[width, element_alignment=alignment]((row,col))
└─ [[quant_gpu|def quantize_dynamic_scaled_fp8[|quantize_dynamic_scaled_fp8]]
   ├─ {SHAPE:input_fn}; {OUTPUT:output.to_tile_tensor()}, {OUTPUT:scales.to_tile_tensor()}
   ├─ group_size=128; simd_width=16; lanes_per_group=8
   ├─ groups_per_warp=4; warps_per_block=4; num_threads=128; rows_per_block=16
   ├─ wrap captures {SHAPE:input_fn} and forwards (row,col)
   ├─ {GPU:kernel = _QuantizeFp8Kernel}(wrap, {OUTPUT:output}, {OUTPUT:scales}, scale_ub, ...)
   │  Address-space casts make GENERIC pointer views; they copy no matrix bytes.
   └─ {GPU:ctx.enqueue_function(kernel, grid_dim=(4,24,1), block_dim=128)}
      ├─ attributes=pdl_launch_attributes(PDLLevel.ON)
      └─ [[device_mojo|host_args=(func,),|launch packages the callable's state]]

SOURCE · D · GPU ENTRY: EVERY LAUNCHED THREAD STARTS HERE
[[quant_gpu|    def __call__(self):|_QuantizeFp8Kernel.__call__]]
├─ _groups_per_warp[128,16]()=4 → select _quantize_warp_groups()
└─ [[quant_gpu|    def _quantize_warp_groups(self):|_quantize_warp_groups]]
   ├─ copy small fields/views from self into locals
   ├─ group_idx=block_idx.y; lane=lane_id(); lane_in_group=lane%8
   ├─ row_in_block=warp_id()*4 + lane//8
   ├─ col=group_idx*128 + lane_in_group*16
   ├─ row_end=self.num_rows=64
   └─ {SYNC:with PDL()} → predecessor dependency scope
      └─ for tile in range(block_idx.x*16, row_end, grid_dim.x*16)
         ├─ row=tile+row_in_block; live=row<row_end
         ├─ if live: {SHAPE:input_vec=input_fn[16,16](row,col).cast[FP32]()}
         │  └─ wrap → captured input_fn → {SHAPE:input._lambda_load}
         ├─ private_max=abs(input_vec).reduce_max()
         ├─ [[rms_warp_sum|def lane_group_max[|warp.lane_group_max[8]]]
         │  └─ [[rms_warp_sum|def lane_group_reduce[|shuffle reduction]] at XOR offsets 4,2,1
         │     Eight lanes of this row/group get the same group_max.
         ├─ [[quant_gpu|    def _group_scale[|_group_scale]] → compute_dynamic_fp8_scale
         │  └─ derive {OUTPUT:scale_factor} and its guarded reciprocal
         └─ if live
            ├─ if lane_in_group==0:
            │  {OUTPUT:scales.store((group_idx,row), scale_factor)}
            └─ {OUTPUT:output.store((row,col), fp8_quantize(input_vec, reciprocal))}
               └─ multiply → clamp → FP8 cast → 16 consecutive device values

SOURCE · E · NEXT CONSUMER
Python wires {OUTPUT:qx}, {OUTPUT:x_scales} into the fused QKV matmul op.
At runtime, its required dependencies order quantization before those loads.
{SHAPE:Wstack} and {SHAPE:weight_scale} arrive independently as GEMM inputs.
Continue to Stage 04 for GEMM and Q/K/V destination routing.
```

**Which function is enqueued?** {GPU:_QuantizeFp8Kernel} is the callable object passed to `ctx.enqueue_function`; {GPU:_QuantizeFp8Kernel.__call__} is its GPU entry. `QuantizeDynamicScaledFloat8.execute` and `quantize_dynamic_scaled_fp8` prepare that launch on the host. The entry’s generated name contains output dtype, scale dtype, group size, SIMD width and thread count, for example the source template `fp8_quantize_…_gs128_w16_t128`.

#### quant-accessors | 03.3.1 · Q&A · How can input_fn read input without an input argument?
**What is `{var input}`?** It captures the surrounding input accessor by copy in the function value. Calling `input_fn(row,col)` supplies the coordinate; the capture already holds the input view/load functor. It does not copy all `[64,3072]` values into the closure.

```text
HOST builds this object; GPU receives its callable state:
{GPU:_QuantizeFp8Kernel}
├─ {SHAPE:input_fn} field = wrap closure
│  └─ wrap captures {SHAPE:input_fn} made by the adapter
│     └─ input_fn captures {SHAPE:input: FusedInputTensor}
│        └─ pointer/layout + generated load functor
├─ {OUTPUT:output}: TileTensor view of FP8 destination
├─ {OUTPUT:scales}: TileTensor view of FP32 scale destination
├─ scale_ub=1200; amax_floor=0; num_rows=64
└─ row_limit=None on this ordinary QKV path

GPU call at row=5, col=320:
  wrap[16,16](5,320)
    → input_fn[16,16](5,320)
      → {SHAPE:input._lambda_load[16,16]((5,320))}
        → generated load: {SHAPE:X[5,320:336]}
```

**What does `_lambda_load` do?** It converts the coordinate to the accessor’s index form and invokes `input.in_fusion.load`. A simple reader loads the underlying tensor. If an eligible producer is fused, its generated load functor can calculate values there. The GPU does not call a Python function.

**Where are `indices_fn` and `output_fn`?** This algorithm has neither. The row/column calculation replaces a gather lookup, and `output.store`/`scales.store` use plain TileTensor destinations. Treating every adapter as the same three-callback gather pattern would hide this distinction.

**Does `to_tile_tensor` or `.address_space_cast[.GENERIC]()` allocate storage?** They construct views of existing backing memory. The casts change pointer/view types. Width 16 means sixteen BF16 values loaded by one thread; alignment 16 here is in elements, corresponding to 32 input bytes. It does not mean sixteen threads.

SOURCE · [[quant_adapter|struct QuantizeDynamicScaledFloat8:|adapter capture]] · [[quant_gpu|@458|forwarding closure]] · [[l_gather_tensor_access|def _lambda_load[|load accessor]] · [[mojo_closures|## Capture by copy:|capture-by-copy semantics]]

#### quant-destinations | 03.3.2 · Q&A · Python returns two tensors; who supplies Mojo’s output arguments?
The {OUTPUT:out_types} list declares two results. The compiler uses the registered `execute` signature to map those results to two writable `OutputTensor` arguments. There is no user-created output array in this Python call.

```text
TRACE       {OUTPUT:%qx, %sx} = mo.custom(%x, %scale_ub)
                            result types: FP8[64,3072], FP32[24,64]
COMPILER    materialize {OUTPUT:two destination arguments}; plan storage/reuse
RUNTIME     bind prepared device buffers to {OUTPUT:output} and {OUTPUT:scales}
HOST        execute({OUTPUT:output}, {OUTPUT:scales}, input, scale_ub, ctx)
GPU         write {OUTPUT:qx[row,col:col+16]} and {OUTPUT:sx[group,row]}
```

**Is this caused by `output_param_decls=[]`?** That field appeared in gather’s generated graph op. This helper uses `ops.custom(..., out_types=[...])`. The essential information is the two result types and registered adapter contract, not an empty list allocating memory.

**Stack or heap?** The two tensor views are small values. The matrix bytes belong to runtime-managed **device-global storage**. `createOutputStorage` and buffer planning may permit reuse; do not assume every invocation calls a fresh allocator. If allocation survives lowering, the runtime allocation primitive supplies device backing memory. GPU stores supply the contents.

**What if there are 65 rows?** For FP32 scales, `padded_rows=ceil(65/4)*4=68`: {OUTPUT:qx[65,3072]}, {OUTPUT:scales[24,68]}. Kernel loops stop at row 65; padding columns 65…67 in the scale tensor are not valid token scales. Padding changes the scale row stride, not the logical token count.

SOURCE · [[quant_graph_custom|def custom(|custom results correspond to out_types]] · [[l_kernels|padding_size = 16 // scales_type.size_in_bytes|scale padding]] · [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|destination storage]] · [[mgp_primitives|def mgp_buffer_alloc(|runtime allocation]] · [[compiler_passes|### SimpleBufferReuse|buffer reuse]]

### quant-launch | 03.4 · Q&A · Derive grid, block, warp, thread and SIMD sizes
For this QKV input, `num_rows=64`, `num_cols=3072` and `group_size=128`. NVIDIA warp size is 32. The source first tries SIMD 16 when the group size is divisible by 16; this group qualifies.

```text
simd_width       = 16                     values handled by one thread
lanes_per_group  = 128 / 16 = 8            cooperating threads for one scale
groups_per_warp  = 32 / 8 = 4              different rows, same feature group
warps_per_block  = _SUBWARP_BLOCK_WARPS=4   source tuning constant
threads/block   = 4 × 32 = 128
rows/block      = 4 warps × 4 rows/warp = 16

grid_rows       = ceil(64 / 16) = 4
num_groups      = 3072 / 128 = 24
{GPU:grid_dim      = (4,24,1)}
                   │ │ └─ unused third axis
                   │ └── feature group b=0…23
                   └──── groups of 16 token rows
{GPU:block_dim     = (128,1,1)}

blocks          = 4 × 24 = 96
logical threads = 96 × 128 = 12,288
value coverage  = 12,288 × 16 = 196,608 = 64 × 3072
scale stores    = 96 × 16 = 1,536 = 64 × 24
```

The ordinary launch uses this direct coverage; it does not use Stage 01’s gather `NUM_WAVES`. Thread count is not an instruction to allocate 12,288 physical arithmetic units. Blocks run as the GPU has resources. A warp remains 32 threads even though this algorithm partitions it into four cooperating groups of eight. A 148-SM target does not require 148 blocks: this small input needs 96. For zero input rows, the host returns before enqueueing a kernel.

SOURCE · [[quant_gpu|@443|group/SIMD geometry]] · [[quant_gpu|comptime _SUBWARP_BLOCK_WARPS = 4|four-warps tuning constant]] · [[quant_gpu|def _groups_per_warp[|subgroup eligibility]] · [[quant_gpu|@528|actual launch]]

#### quant-cap | 03.4.1 · Q&A · What is the optional row-bounded grid cap?
This cap belongs to the expert grouped-quantization route. The allocated receive buffer can be much taller than the rows actually received. `row_offsets[-1]`, produced on the GPU, tells the quantizer the live count. The host launches using capacity; GPU threads read the bound and grid-stride over live rows.

```text
SOURCE defaults for group_size=128 on B200:
  blocks_per_sm = 12                     tuning target, not measured occupancy
  grid_row_cap  = max(1, ceil(148 × 12 / num_groups))
  grid_rows     = min(ceil(capacity_rows/16), grid_row_cap)

Expert down width=1536 → num_groups=12
  grid_row_cap  = ceil(148×12/12) = 148

Illustrative capacity=4096, device-published live_rows=37:
  uncapped rows = ceil(4096/16) = 256
  {GPU:grid_dim=(148,12,1)}, {GPU:block_dim=(128,1,1)}
  block x=0 covers rows 0…15
  block x=1 covers rows 16…31
  block x=2 covers rows 32…36; its other rows skip loads/stores
  later block-x tiles have no live row and exit their loop

If more rows are live, each block advances by 148×16=2368 rows.
Changing the cap changes work distribution; the loop still covers every live row.
```

The example capacity and live count above are chosen to explain the loop. They are not reported expert-routing measurements. Skipped rows retain previous buffer contents; they are not zero-filled by this operation. Ordinary QKV quantization has `row_bounded=False`, so this cap is not applied to `(4,24,1)`.

SOURCE · [[strategy|    def grouped_quantize(|MoE passes expert row offsets]] · [[quant_adapter|struct QuantizeDynamicScaledFloat8RowBounded:|adapter selects the last prefix-sum entry]] · [[quant_gpu|comptime blocks_per_sm = 12 if groups_per_warp > 0 else 64|row cap formula]] · [[cuda_targets|comptime B200|B200 target record: 148 SMs]]

#### quant-tuning | 03.4.2 · Q&A · Who chose four warps and 12 blocks per SM? Why these constants?
The checked-in implementation sets `_SUBWARP_BLOCK_WARPS=4`. That gives 16 independent row-groups per block for this SIMD/group size. For row-bounded launches it chooses `blocks_per_sm=12` on this subgroup path, or 64 on the other path. The comment says this provides several rounds of device coverage while reducing empty-block overhead for sparse decode buffers.

These constants are software tuning decisions. The source shown here gives the rule and motivation, but not benchmark evidence that proves four or twelve is optimal for every shape. Twelve is a launch-work target, not a statement that twelve such blocks are resident on each SM. Register use and hardware limits still constrain residency.

**Why SIMD 16?** The selector uses `16` when `group_size%16==0`, else `8` when divisible by eight, else `4`. This is a predefined vector-width rule. Here it leads to eight lanes per group, fitting four independent groups in a warp. The code checks whether that division fits the warp; wider groups follow a block-reduction path.

SOURCE · [[quant_gpu|@444|vector-width rule]] · [[quant_gpu|comptime _SUBWARP_BLOCK_WARPS = 4|block warp constant]] · [[quant_gpu|# Cover the device several times over|cap motivation in source]]

### quant-thread | 03.5 · Watch · Follow a block, one thread and its two stores
Use the controls to choose any of the 96 blocks and any of its 128 threads. Block x picks 16 rows; block y picks a 128-feature group. Start with block `(0,2)`, thread 44: it reads local row 5, columns 320…335. Select thread 40 to see the rounding examples at columns 256 and 257.

#### quant-thread-map | 03.5.1 · Q&A · Which exact row and columns belong to each thread?
```text
block=(0,2): feature group 2, columns 256…383, token rows 0…15

warp 0 / threads   0…31: [lanes 0…7 → row 0] [8…15 → row 1]
                         [16…23 → row 2] [24…31 → row 3]
warp 1 / threads  32…63: rows 4,5,6,7 in the same four lane groups
warp 2 / threads  64…95: rows 8,9,10,11
warp 3 / threads 96…127: rows 12,13,14,15

Selected thread=44:
  warp=44//32=1; lane=44%32=12; lane_in_group=12%8=4
  row_in_block=1×4 + 12//8=5
  row=block.x×16 + row_in_block=5
  col=block.y×128 + lane_in_group×16=320

  {SHAPE:input_fn[16,16](5,320)} → {SHAPE:X[5,320:336]}
  {OUTPUT:output[5,320:336]} receives this thread's 16 FP8 results
  thread 40 (lane_in_group=0) writes {OUTPUT:scales[2,5]}
```

One warp works on **four token rows of the same feature group**, not four adjacent feature groups in one row. All four warps share the block’s `group_idx`, but they have different rows. This quantizer’s “group” is a scale group; it is not a GEMM block tile or warp tile.

SOURCE · [[quant_gpu|var group_idx = block_idx.y|mapping starts here]] · [[quant_gpu|var row_in_block = warp_id()|row within block]]

#### quant-body-order | 03.5.2 · Read the GPU helper in source order
```text
1. Get views from self              Small pointer/layout values; no matrix copy.
2. Decode block/warp/lane IDs        Select this row and 16-feature slice.
3. Find row_end                     num_rows; optional device live count.
4. Enter PDL scope                  Required predecessor-grid ordering.
5. Loop over row tiles              Advance by grid_dim.x × rows_per_block.
6. Load if live                     16 BF16 values; cast to FP32 registers.
7. abs(...).reduce_max()             One private maximum over those 16.
8. lane_group_max[8](...)            Combine eight maxima for this row/group.
9. _group_scale(...)                Same scale and reciprocal in all eight lanes.
10. Leader writes scales[group,row] One scalar writer per group.
11. Quantize and output.store       Every live lane writes its own 16 values.
12. Next row tile; leave PDL scope   Downstream work observes required ordering.
```

There is no persistent `acc` dot-product variable here. The reduction is a maximum used to choose a scale. The GEMM’s FP32 sum of products belongs to Stage 04.

### quant-sync | 03.6 · Q&A · Where do the private maxima combine? How are threads synchronized?
Each thread first reduces its own 16 values to one FP32 maximum. Then eight neighbouring lanes exchange maxima. Their combined maximum is broadcast to all eight participating lanes.

```text
ONE ROW / ONE FEATURE GROUP · subgroup lanes 0…7
Initial private maxima: [1.09375, 2, 3, 4, 5, 6, 7, 7]

XOR offset 4: compare lane i with lane i^4
                        [5, 6, 7, 7, 5, 6, 7, 7]
XOR offset 2: compare lane i with lane i^2
                        [7, 7, 7, 7, 7, 7, 7, 7]
XOR offset 1: compare lane i with lane i^1
                        [7, 7, 7, 7, 7, 7, 7, 7]

Every lane now derives {OUTPUT:s=1/64}.
Only subgroup lane 0 writes {OUTPUT:scales[group,row]}.
All eight lanes write disjoint {OUTPUT:16-value output slices}.
```

**Does the warp mix all four rows?** XOR offsets 4, 2 and 1 change only the low three lane bits. Lanes 0…7 stay together; 8…15, 16…23 and 24…31 form three more independent groups. Each group reduces its own row. Maxima from other rows or other feature groups are not added.

**Where is `barrier()` or shared memory?** The selected eight-lane branch exchanges register values through warp shuffles. It needs no block shared scratch or explicit block-wide `barrier()`. The wider-group fallback contains `block.max`; that is a separate branch. A source file containing both implementations does not mean both execute.

**Why do inactive rows still participate?** At a partial final row tile, inactive lanes load zeros but still execute the shuffle sequence. Their row-groups store nothing. Keeping warp lanes convergent is required by the shuffle contract. For 64 rows and 16 rows/block, every launched row-group is live.

**Does the scale writer need to wait before other lanes use its scale?** Each lane already calculated the same scale locally after the reduction. It uses that private reciprocal to quantize; it does not reload the leader’s global store. The later GEMM reads the published scale after the required kernel dependencies.

SOURCE · [[rms_warp_sum|def lane_group_max[|subgroup max]] · [[rms_warp_sum|def _lane_group_broadcast_reduce[|dispatch: eight lanes take the shuffle path]] · [[rms_warp_sum|comptime for i in reversed(range(limit))|XOR offset loop]] · [[quant_gpu|Rows past the bound still run the shuffles|inactive-row rule]]

### quant-memory | 03.7 · Q&A · Registers, global buffers, host copies and completion
```text
OWNER / SPACE                   CONTENTS FOR THIS EXAMPLE
Runtime / device global         {SHAPE:X}: 64×3072×2 = 393,216 bytes = 384 KiB
Runtime / device global         {OUTPUT:qx}: 64×3072×1 = 196,608 bytes = 192 KiB
Runtime / device global         {OUTPUT:scales}: 24×64×4 = 6,144 bytes = 6 KiB

One GPU thread / private state  input_vec[16] in FP32, private/group maximum,
                                scale, reciprocal, row/column and predicates
One block / shared memory       no shared scratch in this selected subgroup branch
Host callable / small views     input reader + two destination views + scalar fields

Separate GEMM input             {SHAPE:Wstack[8192,3072]} FP8 = 24 MiB
Separate GEMM input             {SHAPE:weight_scale[64,24]} FP32 = 6 KiB
```

The FP32 vector contains 64 logical bytes per thread. Actual register allocation is a compiler result; do not turn that payload size into a measured register count. `var` alone does not mean a heap allocation or a separate device buffer per thread.

**Is there a host-to-device copy in this quantization launch?** Its X is already on the GPU. The output buffers are on that GPU. `scale_ub` starts as a CPU scalar operand and reaches the adapter as a Float32 launch field; this is not a transfer of the activation matrix. Earlier weight preparation may have transferred checkpoint buffers. This kernel stores its results to device-global memory for the next kernel; it does not copy them to the host.

**Does enqueue wait for completion?** Host submission can return before stores finish. Runtime/stream dependencies and the PDL launch contract order the consumer. `with PDL()` waits for required predecessor-grid work and releases dependents on exit. It is distinct from subgroup shuffles and from a host synchronization call. The host obtains matrix bytes only if a later explicit readback requests them.

SOURCE · [[quant_gpu|struct _QuantizeFp8Kernel[|carried views and scalars]] · [[quant_gpu|    def _quantize_warp_groups(self):|private registers and global stores]] · [[grid_controls|struct PDL[|grid dependency scope]] · [[quant_gpu|@532|launch attributes]]

### quant-dot-product | 03.8 · Q&A · How do these two outputs produce the QKV answer?
The next operation logically computes `X × Wstack.T`. Its stored weights have shape `[8192,3072]`; the transposed interpretation for multiplication is `[3072,8192]`. For token t and output channel n, use the following coordinate-matched factors.

```text
b = floor(k/128)      activation feature group, 0…23
a = floor(n/128)      weight output-row group, 0…63

X[t,k] ≈ {OUTPUT:qx[t,k]} × {OUTPUT:x_scales[b,t]}
Wstack[n,k] ≈ {SHAPE:qw[n,k]} × {SHAPE:weight_scale[a,b]}

C[t,n] ≈ Σ(b=0…23) {OUTPUT:x_scales[b,t]} × {SHAPE:weight_scale[a,b]} ×
                      Σ(k=128b…128b+127) {OUTPUT:qx[t,k]} × {SHAPE:qw[n,k]}

Follow C[5,1671]: a=1671//128=13
  b=0  uses {OUTPUT:x_scales[0,5]}  × {SHAPE:weight_scale[13,0]};  k=0…127
  b=1  uses {OUTPUT:x_scales[1,5]}  × {SHAPE:weight_scale[13,1]};  k=128…255
  b=2  uses {OUTPUT:x_scales[2,5]}  × {SHAPE:weight_scale[13,2]};  k=256…383
  ...
  b=23 uses {OUTPUT:x_scales[23,5]} × {SHAPE:weight_scale[13,23]}; k=2944…3071
```

The formula may be written mathematically as `sx[t,b]`; the actual runtime activation-scale layout here is `x_scales[b,t]`. Keeping those two conventions explicit prevents a transposed scale lookup.

**One numeric product:** At `(t,k)=(5,320)`, the watch has `qx=320` and `x_scale=1/64`. Choose a teaching checkpoint value `qw=8`, `weight_scale=1/8`; its reconstructed weight is 1. This term contributes `(320×8)×(1/64)×(1/8)=5`. The other 3071 terms have their own coordinates; the GEMM adds them into C[5,1671].

**Why not multiply one scale at the very end?** Different 128-feature groups can have different activation and weight scales. They belong inside the sum over groups. Only when those factors are equal can a common factor be pulled outside.

**SIMT or tensor cores?** This quantizer uses per-thread SIMD loads/conversion and warp reductions. It does not call a matrix-multiply instruction. Stage 04’s selected SM100 GEMM consumes these buffers and uses its own tiled compute path. The “128” here describes scale coverage; it does not choose that GEMM’s block tile.

SOURCE · [[quant_ops|def quantized_fused_qkv_matmul|Python passes values and scales into fused QKV]] · [[qkv_kernel|def _matmul_blockwise_scaled_fp8_common[|blockwise-scaled consumer]] · [[quant_gpu|def blockwise_scaled_fp8_with_epilogue[|dispatch to scaled GEMM and its epilogue]]

### quant-fusion | 03.9 · Q&A · Can RMSNorm or SiLU be fused with this stage?
**Does Stage 02’s general RMSNorm+FP8 fusion note guarantee fusion here?** No. The checked-in `RMSNormFusedQuantizeDynamicScaledFP8Pattern` requires tokenwise quantization (`group_size==-1` or the full row width), a sole use of the norm result, and `multiply_before_cast=True`. This example has `group_size=128`, width 3072, and the ordinary norm’s cast order. That particular rewrite does not match it.

```text
This standalone route:
  Stage 02 RMSNorm → {SHAPE:materialized BF16 X}
                  → {GPU:_QuantizeFp8Kernel}
                  → {OUTPUT:FP8 qx + FP32 scales} → Stage 04 GEMM

Separate explicit API:
  rms_norm_quantize_dynamic_scaled_float8(input,gamma,...)
      → a registered fused operation for groupwise scaling
      → its own kernel and launch, if that API is used
```

An available fused API is not proof that MiniMax’s shown QKV caller invokes it. Likewise, a later MoE quantizer’s `FusedInputTensor` can carry eligible pointwise work such as SiLU×up in its load functor. That capability can remove a materialized intermediate; inspect compiled IR to establish the actual fusion for a run.

**Does fusion change the meaning of the output scale?** It still must match the values actually quantized. Fusion changes where the input calculation and stores occur. If it selects another kernel, derive that kernel’s grid and synchronization separately rather than carrying `(4,24,1)` into it.

SOURCE · [[l_rms_fusion|struct RMSNormFusedQuantizeDynamicScaledFP8Pattern|exact compiler guards]] · [[l_kernels|def rms_norm_quantize_dynamic_scaled_float8(|explicit groupwise fused API]] · [[quant_adapter|struct QuantizeDynamicScaledFloat8:|fused input contract]] · [[strategy|activated = _gated_activation_ops|MoE activation producer]]

@@ qkv-math | 04 · Q/K/V projection: one joined algebra, several implementation duties
The attention input is X[64,3072]. Query output width is6144, key width1024 and value width1024. The larger Q width is intentional:48 query heads require48×128 channels even though the residual width is3072.

```text
Stored weights                  Logical multiplication
WQ[6144,3072] ─┐
WK[1024,3072] ─┼→ Wstack[8192,3072]
WV[1024,3072] ─┘                   │ transpose view
                                  ▼
              X[64,3072] × Wstack.T[3072,8192]
                         = Q | K | V
```

Follow token5 and Q coordinate1671. The result is sum(k=0…3071) X[5,k]WQ[1671,k]. No other output feature's sum is added into it. The implementation groups many such dot products into tiles to reuse the same X and W data across output values.

FP8 input preparation supplies quantized X and its scales. Joined weight scales follow Q,K,V row order. The registered `.scale` adapter reconstructs cache views and invokes the scaled ragged implementation. This preserves the meaning of output columns when storing them.

```text
Python attention.wqkv
  → quantized_fused_qkv_matmul
  → registered scaled QKV/cache adapter
  → _matmul_blockwise_scaled_fp8_common
      ├─ allocate scratch[64,8192] in output dtype
      ├─ blockwise_scaled_fp8_with_epilogue
      │    ├─ selected SM100 FP8 GEMM writes scratch
      │    └─ elementwise value_epilogue_wrapper reads scratch
      └─ callback routes Q to output, K/V into paged cache
```

The SM100 dense block-FP8 wrapper has its own configuration: for128-column scale granularity it builds an MMA shape(128,192,32), cluster(2,1,1), cta_group=2. Its MatmulConfig derives block tiles. This is a different path from the MoE grouped GEMM later in this guide. Do not reuse the A100 lesson's128×128 or grid(96,4,1).

Global scratch bytes for BF16 are64×8192×2=1MiB. This scratch is not dynamic shared memory. Shared staging holds only the currently processed tile/chunks per CTA. Source: [[attention|def wqkv|join]], [[quant_ops|def quantized_fused_qkv_matmul|format dispatch]], [[qkv_kernel|def _matmul_blockwise_scaled_fp8_common|scratch]], [[quant_gpu|def blockwise_scaled_fp8_with_epilogue|SM100 guard and two duties]].

@@ qk-norm | 05 · Q/K RMSNorm: full projection widths and cache callbacks
Q and K have different normalization widths. Q reduces6144 values per token. K reduces1024. Dividing Q by128 or K by128 would implement a different model.

```text
Q[64,48,128] → flatten[64,6144]
    mean_Q[t]=Σ(c=0…6143) Q[t,c]² /6144
    Qhat[t,c]=Q[t,c]×rsqrt(mean_Q[t]+eps)×gammaQ[c]
            → reshape[64,48,128]

K cache current token row:8 heads ×128 channels
    mean_K[t]=Σ(c=0…1023) K[t,c]² /1024
    Khat[t,c]=K[t,c]×rsqrt(mean_K[t]+eps)×gammaK[c]
```

The Q Python helper flattens the projection explicitly before `ops.rms_norm`. The K helper supplies callbacks to the same normalization family, allowing a logical row to live in paged storage rather than a contiguous temporary matrix.

```text
key_cache_input_fn(idx=(t,c))
  bi,ti       = locate t in input_row_offsets
  p           = cache_lengths[bi]+ti
  head,dim    = divmod(c,128)
  return k_cache.load(bi,p,head,dim)

rowwise RMSNorm performs the1024-value reduction and gamma scaling

key_cache_output_fn(idx=(t,c),value)
  recompute the same bi,p,head,dim
  k_cache.store(bi,p,head,dim,value)
```

The input/output callbacks map storage. They do not change the mathematical reduction width. New K entries are normalized in place after QKV stores and before RoPE. V is unaffected. The block-local reduction needs synchronization between participating lanes; the graph chain/stream protocol orders the separate cache-writing operations.

Watch token5, K coordinate263: head=2,dim=7. This coordinate's value contributes to the same statistic as all other1023 K values for token5. Source: [[attention|def _apply_q_rms_norm|Q helper]], [[norm_cache|def rms_norm_kv_cache_ragged_paged|K helper]], [[norm_cache|def key_cache_input_fn|load callback]], [[norm_cache|def key_cache_output_fn|store callback]].

@@ partial-rope | 06 · Partial RoPE: exact pairs, frequencies and GPU callback
MiniMax rotates the first 64 channels of each Q/K head in this non-interleaved path. It pairs prefix channel j withj+32 for j=0…31. Channels64…127 pass through. This is neither a rotation of all 128 channels nor adjacent-pair interleaving.

```text
ν_j = 5000000^(−2j/64)
φ   = position ×ν_j

old_a = x[j]             old_b = x[j+32]
y[j]    = old_a cosφ − old_b sinφ
y[j+32] = old_a sinφ + old_b cosφ

Both formulas use the OLD pair. Do not overwrite old_a then reuse y[j].
```

The coefficient tensor has 32 cosine/sine pairs, flattened to 64 scalars per position. The callback obtains `rope_dim` from this width. The MiniMax subclass divides the frequency exponent by64, not128.

```text
rope_fn[width,alignment](idx)
  idx=(token_row,head_axis,channel_group)
  bi = request containing token_row
  ti = token_row−offsets[bi]
  position = cache_lengths[bi]+ti
  head_axis<48     → Q output
  head_axis≥48     → K cache head(head_axis−48)
```

For our rank, offsets=[0,64]. Row5 has bi=0,ti=5,position5 during prefill. At the next decode invocation, offsets=[0,1], row0 has position64 because the prefix cache has 64 tokens. `bi` is a request index within that rank's local batch; it is not the GPU rank.

The semantic callback domain is[64,56,128]. Elementwise selects a SIMD width and backend traversal; `_GridStrideKernel` and `_ClcKernel` are available backend forms. The callback executes inside the selected kernel entry. A kernel can grid-stride over more coordinate groups than resident threads.

Q suffix callbacks copy identity-transformed values into Q output. K suffix work returns without modifying those already-normalized cache values. The K helper rotates only current-token positions; old cached prefixes remain available. Source: [[qk_rope|comptime has_nope_prefix|branch]], [[qk_rope|def rope_fn|callback]], [[qk_rope|def rope_q_proj|Q helper]], [[qk_rope|def rope_k_cache|K helper]], [[elementwise_gpu|struct _GridStrideKernel|backend]].

@@ kv-math | 07 · KV append and page addressing, including views
The QKV store callback maps joined output columns into three destinations. Q is a transient output. K and V enter persistent paged storage for this layer.

```text
column c                     destination and head/channel
0 ≤c<6144                    Q[t,c]
6144 ≤c<7168                 K: divmod(c−6144,128)
7168 ≤c<8192                 V: divmod(c−7168,128)
```

K normalization and RoPE later modify K's current entries. V stays as produced by QKV. A KV view holds storage plus address/layout information; constructing a view does not allocate another pool or duplicate stored prefix tokens.

```text
Illustrative page sizeP=16, cache positionp=53
logical page=53//16=3; slot=53%16=5
LUT[request0,logical page3]=physical page91

base pool + layer7 + K/V selector + physical page91
          + slot5 + head2 + channel7
```

The actual byte address follows the source strides/layout. The drawing gives logical selectors without assuming a universal physical dimension order. K and V views select different halves/kinds within the managed storage. `layer_idx=7` selects that decoder layer's entries; it is unrelated to the expert index.

With BF16 cache, one cached token at one layer needs2×8×128×2=4096 bytes for K and V. Across62 layers that is253952 bytes=248KiB per token, excluding padding/page/metadata overhead. For one 64-token request it is15.5MiB; across eight such requests124MiB. This is payload math, not the allocated KV pool capacity.

Data/chain order is QKV store→K RMSNorm→K partial RoPE→attention read. Prefix ownership/cache length updates belong to the cache manager and request protocol. Source: [[l_kv_types||typed cache views/addressing]], [[qkv_kernel|def _store_fused_qkv_element|output mapping]], [[norm_cache|var k_cache = kv_collection.get_key_cache|K view]].

@@ attention-math | 08 · GQA = scores, causal softmax and weighted V together
Query head h uses KV head floor(h/6). For h=13, KV head2 supplies both keys and values. Heads12…17 share that KV head, but each has a different query projection and its own probability distribution.

```text
For head13 and token t:
s[t,p] = Σ(d=0…127) Qhat_rot[t,13,d] Khat_rot[p,2,d] /sqrt128
s[t,p] = −∞ when p > prefix_length+t

P[t,p] = exp(s[t,p]−max(s[t,:])) / Σ_visible exp(s[t,p]−max(s[t,:]))
O[t,13,d] = Σ_visible P[t,p] V[p,2,d]
```

For prefix-free prefill, conceptual scores for one request have shape[48,64,64]. Token5 can see only positions0…5. For next decode it has one query row and 65 visible key positions. These conceptual matrices explain the math; FlashAttention avoids a full stored score/probability matrix.

Online softmax uses chunks of K/V. For one query row/head it carries running maximum m, denominator l and numerator o[d]. When a new tile raises the maximum, previous l/o must be rescaled.

```text
new_m = max(old_m, tile_max)
alpha = exp(old_m−new_m)
p     = exp(tile_scores−new_m)
new_l = alpha×old_l + sum(p)
new_o = alpha×old_o + p@V_tile
final O = new_o/new_l
```

This is how chunks combine into the same full softmax result. Averaging tile-local softmax outputs is wrong because each tile has another denominator. Split-key implementations merge partial outputs with their max/logsumexp information for the same reason.

Source path: [[attention|attn_out = flash_attention_ragged|Python causal GQA]], [[l_builtin_attention||registered attention]], [[l_mha|def flash_attention_ragged|host dispatcher]], [[sm100_attention|def mha_sm100_dispatch|SM100 dispatch]].

@@ attention-gpu | 09 · SM100 attention warps: loads, two matrix products and correction
The B200 attention path is not just a call to the QKV GEMM kernel. It fuses QKᵀ, masking/online softmax and PV while reading paged K/V. The implementation assigns warps different duties and coordinates them with shared/TMEM pipelines.

```text
load warp              MMA warp             softmax warps        correction warps
Q/K/V tiles ─ready─→    QKᵀ scores ─ready─→   mask,max,exp,sum ─→   running scale/output
                            ↑                       │
                            └────── P @ V ←─────────┘
```

In the linked `SM100MHA2Q.kernel` role dispatch, warps0…7 handle softmax,8…11 correction,13 loads, and 12 MMA. Other warps serve initialization/unused roles as the selected configuration dictates. The code also has a runtime1Q-compatible path. These are source branch roles, not a claim that every 64-token case runs the same2Q configuration.

The host constructs `KernelStruct=SM100MHA2Q[...]` and enqueues `KernelStruct.kernel`. Grid comes from `SchedulerType.grid_dim(batch_size,block_x,num_partitions)`; block threads and shared-memory bytes come from the selected FA4 configuration. Cluster size/split-key choices depend on the dispatcher. This guide does not substitute an arbitrary256-thread grid for those contracts.

```text
watch for one scheduled work tile
  request        = local request0
  query head(s)  = selected48-head output group
  KV head        = GQA mapping
  query rows     = a tile within64 rows
  visible keys   = cache prefix + current causal range
  K/V addresses  = page table lookup, not contiguous dense B assumption
```

Load completion and buffer-reuse barriers protect shared tiles. MMA completion makes score/output fragments available in TMEM. Softmax and correction warps retain per-query statistics. Epilogue writes only the output region assigned to the work tile. Source: [[sm100_attention_body|struct SM100MHA2Q|kernel structure]], [[attn_load||load duties]], [[attn_mma||MMA duties]], [[attn_softmax||softmax]], [[attn_correct||correction]].

@@ output-residual | 10 · Output projection, first residual and MoE-input norm
Attention produces[64,48,128]. Merging heads gives[64,6144] without summing the heads. Output projection maps this wider feature vector back to the3072-wide residual stream.

```text
A[t,128h+d] = attention_output[t,h,d]
D[t,j] = Σ(k=0…6143) A[t,k] WO[j,k]
H1[t,j] = H[t,j]+D[t,j]
U = RMSNorm(H1,gamma_moe)
```

WO storage shape is[3072,6144]; its transpose view is[6144,3072]. This is a matrix multiply like QKV, with different dimensions and weights. Residual addition is only coordinatewise addition; RMSNorm additionally needs a row reduction.

DP attention keeps all heads local and therefore does not allreduce O-projection partial sums across ranks. In TP mode, ranks would own partial head features and need the mode-specific collectives. Do not insert those collectives into this DP example.

H1 must remain available until the second residual after MoE. A compiler cannot reuse H1's backing memory for unrelated scratch before its live consumers finish unless it preserves the required values elsewhere. Source: [[attention|return self.o_proj(attn_out)|output call]], [[block|def _post_attention|mode behavior]], [[block|post_attention_layernorm_shards|MoE-input norm]].

@@ router-math | 11 · Router mathematics: sigmoid, correction bias and top8
The router is a learned3072→256 projection. Its input is the normalized hidden vector U, not the token ID or Q attention vector.

```text
l[t,e] = Σ(d=0…3071) U[t,d] Wrouter[e,d]
s[t,e] = 1/(1+exp(−l[t,e]))
selection_key[t,e] = s[t,e]+bias[e]
I[t,:] = top8 expert IDs by selection_key

w[t,r] = s[t,I[t,r]] / Σ(j=0…7) s[t,I[t,j]]
```

The final factor also includes `routed_scaling_factor`; this MiniMax gate construction uses its default1. The zero-selected-sum guard keeps zero weights rather than dividing by zero. This is not a softmax over 256 logits. Sigmoid gives an independent score to each expert, followed by normalization over the selected set.

Correction bias changes competition for selection. It does not add directly to the final mixture coefficient. A source-level `moe_router_group_limited(...,n_groups=1)` emits the specialized single-group op; the general multi-group kernel is a different path.

```text
outputs
topk_ids[64,8]         integer destination experts
router_weights[64,8]   floating-point mixture coefficients

Neither output is an expert activation vector.
They control later dispatch and weighted return.
```

Source: [[router|class SigmoidTopKRouter|gate]], [[l_kernels|if n_groups == 1:|graph op choice]], [[router_adapter|struct Struct_moe_single_group_router|adapter]].

@@ router-gpu | 12 · Router GPU kernel, lane by lane
The selected launcher uses 4 tokens/block and 4 warps/block. For64 local token rows, grid=(16,1,1), block=(128,1,1). One warp computes one token's top8. This source-derived launch is a useful concrete contrast with GEMM's many-warps-cooperating-on-one-tile pattern.

```text
token_idx = block_idx.x×4 + warp_id
block1: warp0→token4, warp1→token5, warp2→token6, warp3→token7

vec=4; span=4×32=128; steps=ceil(256/128)=2
lane l loads:
  step0: experts4l…4l+3
  step1: experts128+4l…131+4l
```

Each lane stores eight original scores, expert IDs and corrected keys. It locally sorts those eight candidates. In each of eight rounds, lanes compare their current best key using a warp maximum; ties choose the lower expert ID. The winning lane removes that candidate, exposing its next candidate for later rounds.

After selecting all 8, shuffles move each winner's original unbiased score to the lane assigned its output slot. Lanes0…7 normalize their scores and store IDs/weights. The algorithm need not globally sort256 numbers into a full output array.

```text
warp token5
  32 lanes ×8 candidates → local sorted heads
             │
        round0 maximum → slot0 ID
        round1 maximum → slot1 ID
                  …
        round7 maximum → slot7 ID
             │
        original-score shuffles → sum → normalize → stores
```

Each token warp is independent, so the four warps do not combine their candidate sets. PDL/stream dependencies connect the kernel to score producers and EP consumers; warp shuffles coordinate selection within the token warp. Source: [[router_gpu|def single_group_router_kernel|kernel]], [[router_gpu|comptime tokens_per_block = 4|launch]], [[router_gpu|comptime for r in range(n_experts_per_tok)|selection rounds]].

@@ ep-math | 13 · Expert-parallel dispatch, receive rows and synchronization
The512 global tokens produce512×8=4096 selected token–expert assignments in one layer. Experts are partitioned across ranks. With ordinary contiguous ownership, owner(e)=floor(e/32), local_expert=e%32.

```text
rank0 owns experts  0…31       rank4 owns128…159
rank1 owns experts 32…63       rank5 owns160…191
rank2 owns experts 64…95       rank6 owns192…223
rank3 owns experts 96…127      rank7 owns224…255
```

DP attention and EP MoE are different distributions. Rank3 initially owns request R3's64 rows. During MoE it sends each row to its selected expert owners and also receives rows from other DP ranks for its local experts. After combine, it regains results for its original64 rows.

```text
source rank3, token5, top-k slot1 selects expert35
    ├─ source identity (3,5,1)
    ├─ expert owner rank1, local expert3
    └─ payload hidden[3072] + format metadata/scales
             │ peer communication
             ▼
rank1 receives assignments from all source ranks
packs expert35 rows into its contiguous expert segment
row_offsets delimit segments; expert_ids selects weight sets
```

For the FP8 dispatch variant the graph chooses `ops.distributed_ep.dispatch_fp8`. Its output includes received hidden/scales, offsets, expert IDs and source information. The source information must survive because outputs arrive in packed/expert order, not original request order.

The non-overlap path binds `dispatch_kernel` in the EP host implementation. It combines sending and receiving/offset duties. On the NVIDIA branch its grid uses the target SM count and its block uses the target max thread-block size. The B200 target record gives148 and 1024 respectively for that branch; this is a different launch from the128-thread router or224-thread grouped GEMM.

```text
communication CTA: copy/publish payload to the destination
auxiliary CTA:     observe completion counts; prepare offsets/readiness
receiver CTA:      wait for arrivals; copy into grouped input layout

payload writes → ordered ready signal → receiver may consume
```

A block barrier coordinates one CTA. Peer counters/signals and memory ordering coordinate GPUs. Stream/device-chain dependencies order the graph operations. Replacing all these mechanisms with a single `barrier()` would not synchronize the distributed computation.

Actual rows per expert are dynamic.16 rows/expert is merely4096/256. `EPBatchManager._common_grouped_matmul_metadata()` supplies CPU constants for maximum per-expert capacity and local-expert count; live work is still described by device offsets/IDs. Thus `usage_stats.to(CPU)` in this path need not perform a measured-count D2H copy.

Source: [[ep_forward|def _ep_forward|multi-device forward]], [[ep_ops|elif is_fp8:|FP8 op]], [[ep_host|def ep_fused_dispatch_kernel_api|host dispatch]], [[ep_gpu|def dispatch_kernel|GPU entry]], [[ep_manager|def _common_grouped_matmul_metadata|metadata distinction]].

@@ expert-math | 14 · One expert's gate/up/down mathematics
Each expert transforms a3072-channel input back to 3072 channels through its 1536-channel gated intermediate. The256 experts in a layer have different weights. Eight selected experts evaluate the same token vector; their results are later weighted and summed.

```text
G[t,j]  = Σ(d=0…3071) U[t,d] Wgate[j,d]
Up[t,j] = Σ(d=0…3071) U[t,d] Wup[j,d]
Z[t,j]  = (G[t,j]/(1+exp(−G[t,j]))) × Up[t,j]
D[t,d] = Σ(j=0…1535) Z[t,j] Wdown[d,j]
```

Gate/up join output rows into Wgu[3072,3072]. Joined output J has 3072 channels: G first 1536, Up next1536. The word gate in this expert means its SwiGLU projection; it is not the top8 router's256-score gate.

```text
U_e[m_e,3072] × Wgu_e.T[3072,3072] → J_e[m_e,3072]
                   J_e = [ G_e | Up_e ]
                     SiLU(G_e)×Up_e
                           ▼
                       Z_e[m_e,1536]
                           │ ×Wdown_e.T[1536,3072]
                           ▼
                       D_e[m_e,3072]
```

In a grouped GEMM, A stores segments of rows for several experts and B has an expert dimension. Offset[g]:offset[g+1] identifies A/C rows for group g. expert_ids[g] selects the corresponding expert weight matrix. A single launch schedules tiles across many groups; it does not multiply all groups by one shared W.

```text
Packed A on rank1
offset[0] ┌──────── expert32 rows ────────┐
offset[1] ├──────── expert33 rows ────────┤
offset[2] ├──────── expert34 rows ────────┤
offset[3] ├──────── expert35 rows ────────┤ ← uses Wgu[local3]
          │             …               │
offset[32]└─────────────────────────────┘
```

If an expert receives0 rows, it contributes no real tile work for this batch. Padding for alignment is not another token. Shifting expert indices or mismatching offsets/scales would produce the wrong model even if the GEMM arithmetic itself were correct.

Source: [[moe_fp8|def _local_ep_compute|local compute]], [[strategy|def grouped_matmul|operand contract]], [[gemm|def grouped_matmul_dynamic_scaled_fp8|GPU dispatcher]].

@@ expert-gpu | 15 · B200 grouped FP8 GEMM: derive tiles and launch geometry
The SM100 grouped-FP8 dispatcher selects MMA shape(64,128,32), cta_group=1, cluster(1,1,1). The configuration helper derives the block tile as(mma_M/cta_group,mma_N/cta_group,128/sizeof(FP8)). Thus this branch's block tile is(64,128,128).

```text
BM=64; BN=128; BK=128
MMA_K=32

gate/up: N=3072, K=3072
  output-column tiles =3072/128=24
  K chunks            =3072/128=24
  MMA depth steps/chunk=128/32=4

down: N=3072, K=1536
  output-column tiles =24
  K chunks            =1536/128=12
  MMA depth steps/chunk=4
```

For an expert with 16 real rows, there isceil(16/64)=1 row tile. Gate/up therefore has 24 output tiles for that expert, each with only 16 valid rows. For80 rows,ceil(80/64)=2 row tiles and 48 output tiles. Edge masks/bounded loads preserve correctness for incomplete tiles. These examples illustrate live row counts; the actual distribution is dynamic.

The persistent launch is grid=(148,1,1), block=(224,1,1). It launches `blackwell_gmm_tma_umma_warp_specialized_blockwise_fp8_kernel`. CTAs keep asking their tile scheduler for work across expert segments. The grid is148 persistent workers, not the number of expert output tiles.

```text
one 224-thread CTA =7 warps
warp0…3     epilogue: read completed accumulators, convert/store
warp4       scheduler role reserved by the launch/role layout
warp5       main load: TMA/partial-tile input pipeline
warp6       MMA: tcgen05 instructions and accumulator lifetime
```

The current body constructs TileScheduler and uses `fetch_next_work()` in its active role loops. The launcher reserves a scheduler warp; do not infer an additional work-stealing protocol simply from that role's name. Each role must follow the same tile identity to load/compute/store the correct expert's output.

```text
work=(expert35,m_tile0,n_tile2)
  valid A rows: expert35 segment intersected with rows0…63
  output cols:256…383
  K chunks:0…23 for gate/up
  result: Dtile[row,256…383] after ALL chunks
```

FP32 Tensor Core accumulation uses TMEM in this SM100 implementation. Epilogue code reads accumulator fragments, applies block-scale corrections as required, converts to output dtype and stores only valid rows/columns. TMA/shared descriptors encode tile layout/swizzles; they do not replicate the whole W into shared memory.

An A-scale row-stride alignment check can fall back to the naive grouped FP8 kernel. Empty workloads skip launches. Source: [[gemm|comptime umma_shape: IndexList[3] = Index(64, 128, 32)|configuration]], [[sm100_config|def _compute_block_tile_shape|tile derivation]], [[gemm|def grouped_matmul_sm100_blockwise_scaled_fp8_persistent|launch preparation]], [[gemm|def blackwell_gmm_tma_umma_warp_specialized_blockwise_fp8_kernel|GPU body]], [[sm100|struct WarpRole|roles]].

@@ pipeline-math | 16 · Shared-memory slots, circular reuse, barrier phases and TMEM
Take one gate/up output tile[64,128]. To finish it the CTA needs64 rows×all 3072 input features and all 3072 features×128 output columns. It processes128 input features at a time.

```text
chunk j:
  A_tile[64,128] × logical B_tile[128,128]
      → contribution to THE SAME C_tile[64,128]

C_tile = contribution0 + contribution1 + … + contribution23
```

Every output coordinate receives3072 multiply-add terms. BK=128 means128 terms per chunk×24 chunks. MMA_K=32 gives four depth steps inside each chunk. A warp's role is not one scalar output: Tensor Core instructions compute fragments cooperatively and place accumulated results in TMEM.

Shared-memory slots hold staged input chunks/scales. Each CTA has its own region. If S stages are available, the ring reuses slot j%S after the previous consumer releases it. Stage index and phase distinguish generations of the same physical storage.

```text
S=3 illustration
chunk0 →slot0   chunk1 →slot1   chunk2 →slot2
chunk3 →slot0 reused only after chunk0's consumer releases it
chunk4 →slot1 reused only after chunk1's consumer releases it

producer: wait EMPTY → issue load → publish FULL
consumer: wait FULL  → MMA consumes → publish EMPTY
```

The real stage count is computed from shared-memory capacity. For this branch FP8 A/B and FP32 scales give per-stage payload64×128+128×128+64×4=24832 bytes. Two8-byte stage barriers bring the pipeline term to 24848 bytes. Other allocations—output staging, accumulator barriers, scheduler response/barriers and TMEM-address bookkeeping—are reserved first.

```text
budget        = B200.shared_memory_per_multiprocessor −1024
reserved      = CLC/scheduler + accumulator barriers + output/TMEM bookkeeping
per_stage     = A_tile_bytes + B_tile_bytes + A_scales_bytes +2×8
S             = floor((budget−reserved)/per_stage)
launch_smem   = reserved + S×per_stage
```

This is not simply floor(shared_capacity/A_tile_size), and it is not the full model/input/output footprint. The exact reserved terms come from config/output dtype. The source asserts S≥1.

`external_memory[...,address_space=SHARED]()` gets a view/pointer into the dynamic shared allocation provided by the launch. All threads in that CTA refer to the same region. Local pointer/view variables can exist in every thread without allocating224 independent copies of that region. A separate block gets separate shared storage.

TMEM stores Tensor Core accumulators. It has its own allocation/commit/read/deallocation synchronization; it is neither ordinary global model memory nor another spelling of shared memory. Input full/empty barriers, MMA-completion barriers and epilogue completion protect different resources.

Source: [[gemm|var base_ptr_smem = external_memory|shared region]], [[gemm|comptime max_pipeline_stages: Int|stage count]], [[tma_state|struct PipelineState|index/phase]], [[pipeline|struct ProducerConsumerPipeline|producer-consumer contract]].

@@ silu-down | 17 · SiLU×up, quantization and the down projection
For each received row and intermediate channel j, compute z=SiLU(g)×up. Gate/up values come from the same expert and row; mixing one expert's gate with another's up would be incorrect.

```text
joined gate/up row[3072]
       G[0…1535]       Up[1536…3071]
             \          /
              SiLU(G[j]) × Up[j]
                       │
                    Z[1536]
                       │128-value scale groups → FP8 Z + scales
                       ▼
             Wdown[3072,1536] grouped GEMM
                       ▼
                  expert output[3072]
```

The selected `Fp8Strategy.fused_silu_quantize` records `_gated_activation_ops` and then row-bounded quantization. The compiler can compose activation loads into the quantizer's input accessor. The launched quantizer is `_QuantizeFp8Kernel`; the separate shmem `fused_silu_kernel` is not the selected FP8 strategy here.

Inside a128-value quantization group, each of 8 lanes handles16 values. Lane-group max finds the scale. Converted FP8 values and scale are stored for down GEMM. Device expert offsets bound the live rows, avoiding work over the worst-case receive-buffer capacity.

The down grouped GEMM retains expert_start, expert_ids and usage metadata from dispatch while replacing hidden/scales with Z and its scales. It uses 12 K chunks instead of gate/up's24 because its input width is1536.

Source: [[strategy|def fused_silu_quantize|activation + quantization]], [[quant_gpu|struct _QuantizeFp8Kernel|GPU quantizer]], [[moe_fp8|down_inputs = (down_in, silu_scales)|metadata preserved into down GEMM]].

@@ combine-math | 18 · Combine eight expert outputs and add the second residual
The return path sends each3072-wide expert result back to its original rank/token/top-k slot. The original router_weights, which remained associated with the source token, supply the combination coefficients.

```text
for token t and hidden channel d:
    moe[t,d] = Σ(r=0…7) w[t,r] × Expert[I[t,r]](U[t,:])[d]
    H2[t,d]  = H1[t,d] + moe[t,d]
```

This sum is along the selected-expert axis. It neither joins features to 24576 channels nor reduces all tokens into one vector. Tokens and hidden channels remain distinct output coordinates.

```text
origin=(rank3,token5)
slot0 output[d] ─×w0─┐
slot1 output[d] ─×w1─┤
          …         ├─ SUM → moe[5,d]
slot7 output[d] ─×w7─┘

repeat for d=0…3071
```

The fused combine entry sends available expert results back, waits for required arrivals, then reduces/stores the token output. Receive order can differ from top-k order; origin/slot metadata preserves the association. Local block barriers coordinate local copying/reduction; remote arrival flags/counters provide cross-GPU readiness.

For the illustration with selected scores[.9,.8,.7,.6,.5,.4,.3,.2] and coordinate outputs[10,20,30,40,50,60,70,80], weighted numerator is156 and score sum4.4, giving 35.45454545. Adding H1 completes this layer. The next layer repeats all stages with its own weights and routing decisions.

Source: [[ep_host|def ep_fused_combine_kernel_api|host combine]], [[ep_gpu|def combine_kernel|GPU entry]], [[ep_gpu|def combine_wait_kernel|return reduction]], [[block|def _post_mlp|residual mode behavior]].

@@ tail-math | 19 · Final norm, vocabulary projection, sampling and host-visible IDs
After block61, choose the last current-token row for every request using offsets[1:]−1. In our DP example each rank initially contributes one[1,3072] row. Allgather makes all 8 request rows available to every vocabulary-head shard.

```text
last_h[8,3072]
  → final RMSNorm[8,3072]
  → each rank: × Whead_r.T[3072,25008]
  → local logits[8,25008]
  → allgather vocabulary axis
  → logits[8,200064], castFP32
```

For vocabulary ID25011, head rank1 produces local column3. Head rank0 produces IDs0…25007. This collective is a concatenation/allgather of different columns; embedding used a sum of masked contributions. Confusing the two would corrupt either token embeddings or logits.

The head is untied from the embedding table in this checkpoint. It is another learned projection. Target GEMM/GEMV dispatch may differ from QKV because only 8 rows reach the head in our example and each vocabulary shard has 25008 outputs.

Sampling operates after logits. Greedy argmax chooses a vocabulary column; stochastic settings can alter logits/probabilities and select with RNG. This top-k, if enabled, is vocabulary sampling and is unrelated to MoE's top8 expert routes.

```text
GPU logits → sampler → selected IDs[8]
                       │ device→host transfer/readiness
                       ▼
CPU detokenizer → text fragments / stop state
```

The selected-ID transfer is not a copy of every model activation. Prefix KV stays on device for decode. Next decode uses one new token per request, the same weights and the grown cache lengths. Source: [[block|last_token_per_dev =|tail]], [[l_linear|return ops.allgather(linear_outs|head gather]], [[l_sampler||sampling]], [[l_pipeline|generated_tokens_host.to_numpy()|host read]].

@@ kernel-programming | 20 · How to program these kernels: ownership and synchronization rules
Start with the output domain and its unique owner. Then choose how cooperating threads produce that owner's result. Use the actual layout to turn coordinates into addresses. Finally specify which resource becomes ready at each synchronization point.

```text
gather:       output(t,d) owns one selected embedding value
RMSNorm:      a row reduction precedes each scaled output coordinate
RoPE:         a pair needs both old values before either new value is stored
attention:    query/head owns running max, sum and weighted numerator
router:       one warp owns one token's256 candidates and top8 outputs
grouped GEMM: expert/output tile owns its accumulated dot products
EP combine:   source token/channel owns a sum across 8 route results
```

A TileTensor supplies layout, dtype and storage access. A tile/view changes the addressed region without necessarily allocating values. A callback supplies loads/stores or arithmetic allowed by an implementation's ABI. A kernel launch passes instantiated objects/settings to GPU execution; the Python model classes are gone by this point.

```text
global/model storage       shared staging              accumulators
weights/X/KV/EP buffers →  per resident CTA tiles  →  registers or SM100 TMEM
         lifetime: model     lifetime: CTA              lifetime: work tile
```

Threads run the same SPMD function but can choose roles from lane/warp/block indices. `external_memory(SHARED)` gives them references to the CTA's common region. A per-thread `var` accumulator/view/pointer does not imply that every thread owns an independent copy of the shared tensor.

Use warp shuffles/reductions for participating lanes; use `barrier()` for the block when all its threads must rendezvous. Async copies require their completion mechanism before consuming data. Producer/consumer/TMA barriers additionally manage staged-buffer reuse. Cross-GPU transfers require peer protocol synchronization. A graph/device chain orders side effects between operations. These scopes are not interchangeable.

```text
scope                 example
thread                private index / scalar arithmetic
warp                  router maximum / winner-score shuffle
CTA                   shared input tile load before read
pipeline stage        full/empty mbarrier phase
device stream         ordered launches / PDL contracts
multiple GPUs         EP payload publication + ready counters
CPU consumer          selected-ID Buffer ready before to_numpy
```

Grid and block dimensions count logical launched work. An SM is physical execution hardware. A persistent grid can have148 CTAs while computing far more output tiles over time. Residency is constrained by registers, shared memory, TMEM, warp/CTA limits and cluster requirements; launched threads are not simultaneously active physical cores.

SOURCE · [[device_mojo|def enqueue_function|launch API]], [[gpu_memory|def external_memory|shared address API]], [[gpu_sync|def barrier|block barrier]], [[pipeline|struct ProducerConsumerPipeline|staged resource protocol]].

@@ launches | 21 · Kernel-by-kernel execution ledger
This ledger lists the explained responsibilities and concrete source entries. Compiler fusion, runtime guards and specialized variants can change the observed launch list; a GPU trace is required for a measured list.

```text
work                    source entry / family                     writes
embedding gather        gather→elementwise selected backend        hidden partials
embedding collective    allreduce implementation                   replicated H
pre-attention RMSNorm   rowwise normalization launch               X
activation FP8 prepare  _QuantizeFp8Kernel / selected format         Xq,scales
QKV FP8 GEMM            selected SM100 blockwise FP8 entry           scratch
QKV output mapping     elementwise(value_epilogue_wrapper)          Q,current K,V
Q normalization         rowwise width6144                           normalized Q
K normalization         rowwise width1024 + cache callbacks         normalized K
partial RoPE            elementwise(rope_fn)                         Q′,rotated K
paged attention         selected SM100MHA2Q.kernel or guarded path  O
output projection       selected quantized Linear matmul            D
residual + next norm    elementwise/rowwise, eligible fusion         H1,U
router score matmul     gate_score Linear                           logits256
sigmoid/router          single_group_router_kernel + accessors      IDs,weights
EP dispatch             dispatch_kernel, FP8 protocol               expert rows
expert gate/up          blackwell_gmm_tma_umma_warp_specialized...    J
SiLU/quantization       _QuantizeFp8Kernel with activation reader    Zq,scales
expert down             same grouped family, K1536                  expert outputs
EP return               combine_kernel                              weighted MoE
second residual         elementwise/eligible fused path              H2
                         ↑ repeat62 decoder blocks
last-row gather         gather / collective                         last H
final norm              rowwise width3072                           normalized H
vocab projection        local Linear + allgather                     logits
sampler                 request-selected sampling graph             token IDs
host transfer           DeviceContext/driver copy                   CPU IDs
```

Concrete source-selected geometry examples in this guide: single-group router16×128 on one 64-token rank; persistent grouped GEMM148×224 for the shown B200 branch; fused NVIDIA EP dispatch uses target SM count×max block threads. Attention/rowwise/elementwise have source dispatchers and must retain their runtime/configuration dependence.

There is no extra Python-per-token loop over all trained Weight matrices inside a GPU kernel. Python builds the graph; compiled host routines and GPU entries perform each invocation. Source: [[router_gpu|comptime tokens_per_block = 4|router launcher]], [[gemm|block_dim=(32 * 7)|grouped launcher]], [[ep_host|def ep_fused_dispatch_kernel_api|EP launcher]], [[sm100_attention|def mha_sm100_dispatch|attention launcher]].

@@ checks | 22 · Arithmetic checks and what requires a GPU measurement
The lesson checks matrix dimensions, coordinate mappings, routed weighted sums, online-softmax merging, partial-RoPE pairing and source-link anchors on CPU. These checks establish the examples, not model inference accuracy/performance.

```text
shape checks
 48×128=6144;8×128=1024;6144+1024+1024=8192
 48/8=6 query heads per KV head
 512×8=4096 token–expert assignments
 256/8=32 experts owned per rank
 3072/128=24 gate/up K chunks
 1536/128=12 down K chunks

launch distinction
 router: ceil(64/4)=16 blocks,4warps/block,128threads/block
 grouped:148 persistent CTAs,7warps/CTA,224threads/CTA
```

GPU-LAB: confirm the actual checkpoint dtypes/scales loaded, compiler fusions, selected attention/FP8 variants, expert imbalance, peer traffic, memory reuse and launch parameters. Record the model/MAX revisions and flags with measurements. No real routing IDs or weight values are fabricated in this reader; synthetic numerical watches are labeled as such.
