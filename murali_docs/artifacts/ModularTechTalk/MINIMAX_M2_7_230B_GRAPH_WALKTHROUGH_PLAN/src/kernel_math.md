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
{HOST:_gather_impl is the host-side gather routine for this GPU path.} It prepares the callback and asks `elementwise` to launch it. The default GPU path enqueues the callable object `k`; its GPU entry is {GPU:_GridStrideKernel.__call__}. Inside that entry, each thread invokes `gather_elementwise_fn`, which calls `gather_elementwise_fn_wrapper` to select the embedding row and load/store its assigned channels.

SOURCE · [[gather_gpu|def _gather_impl|host routine]], [[elementwise_gpu|var k = _GridStrideKernel|kernel object and enqueue]], [[elementwise_gpu|struct _GridStrideKernel[|GPU entry and fields]]. The walkthrough below derives the launch for the page's B200 + BF16 example with the source defaults. It is a source calculation, not a measured launch.

{OUTPUT:OUTPUT} marks the result, destination, shape and coordinates as they move through the graph, compiler and kernel.

### embedding-shards | 01.1 · Review the vocabulary ranges and the order of work
#### embedding-shards-explanation | 01.1.1 · Vocabulary ranges and order of work
`ops.gather` records the graph operation; its GPU implementation is traced in 01.2. `split_batch_replicated` uses the supplied request split and row offsets. The 64 rows per rank come from this example's eight 64-token requests, rather than being a fixed size inside the helper.

Each integer token ID selects one row from the embedding table. A gather reads {OUTPUT:`H[t,d]`} `= E[token_id[t],d]` for channels 0 through 3,071.

Start with an 8-row table. Number the GPUs from 1 for readability. Device indexes and token IDs start at 0.

```text
GPU 1 (rank 0) → token IDs 0, 1
GPU 2 (rank 1) → token IDs 2, 3
GPU 3 (rank 2) → token IDs 4, 5
GPU 4 (rank 3) → token IDs 6, 7

Token ID 2 → GPU 2 reads local row 2 − 2 = 0
             The other GPUs contribute zero for this token.
             Allreduce sums the contributions, so every GPU gets E[2].
```

{SHAPE:Eight GPUs is the deployment assumed for this walkthrough.} The embedding dimensions do not determine the GPU count.

MAX takes a configured device list, for example through `--devices`. The [[embedding|self.num_devices = len(self.devices)|embedding implementation]] then calculates:

```python
self.num_devices = len(self.devices)
self.shard_size = math.ceil(self.vocab_size / self.num_devices)
```

MiniMax uses the same rule. Its table has 200,064 rows and 3,072 columns. In this eight-GPU example, dividing the rows gives 25,008 rows per GPU.

```text
GPU   Code rank   First token ID   Last token ID (inclusive)
 1        0               0                     25,007
 2        1          25,008                     50,015
 3        2          50,016                     75,023
 4        3          75,024                    100,031
 5        4         100,032                    125,039
 6        5         125,040                    150,047
 7        6         150,048                    175,055
 8        7         175,056                    200,063
```

The code uses `r = 0…7`. It starts rank `r` at `25,008 × r` and stops just before `25,008 × (r + 1)`. For the last GPU, `25,008 × 7 = 175,056` is the start and `25,008 × 8 = 200,064` is the exclusive end. The last valid ID is 200,063.

```text
valid[t] = (start_r ≤ id[t] < end_r)
local_id[t] = (id[t]−start_r) × valid[t]
{OUTPUT:partial_r[t,d]} = E_r[local_id[t],d] × valid[t]
{OUTPUT:H[t,d]} = Σ_r {OUTPUT:partial_r[t,d]}
```

For token ID 25,011, GPU 2 (rank 1) reads local row `25,011 − 25,008 = 3`. The other GPUs use local row 0 as a safe index, then zero the vector they read before the collective sum.

{SHAPE:Each GPU gathers all 512 token rows before the DP split.} A vocabulary shard splits the table's rows; it keeps all 3,072 channels. The embedding outputs are summed across ranks first. MiniMax then splits the replicated hidden states into the page's eight local batches of 64 tokens.

```text
512 token IDs ── broadcast ──┬─ GPU 1: E_0[25008,3072] → {OUTPUT:partial_0[512,3072]}
                            ├─ GPU 2: E_1[25008,3072] → {OUTPUT:partial_1[512,3072]}
                            │    ...
                            └─ GPU 8: E_7[25008,3072] → {OUTPUT:partial_7[512,3072]}
                                                        │
                                    allreduce SUM ──────┘
                                         │
                           {OUTPUT:H[512,3072]} replicated on every GPU
                                         │
                           DP split → each GPU keeps {OUTPUT:[64,3072]}

For token row t=5, ID[5]=25011:
  rank 1: valid=1, local_id=3 → E_1[3,:]
  all other ranks: valid=0, local_id=0 → E_r[0,:] × 0
  allreduce: {OUTPUT:H[5,:]} = E_1[3,:]
```

SOURCE · [[embedding|class VocabParallelEmbedding|Python object]], [[embedding|def _per_device_call|safe index, gather and output mask]], [[block|h = self.embed_tokens(tokens, signal_buffers)|embedding before the DP split]]. The ranges in the previous Q&A are correct when `r=0…7`; the inclusive last row is 200,063.

#### embedding-shards-functions | 01.1.2 · Source-linked function map
SOURCE · Function map for this section. `VocabParallelEmbedding.__init__` sets the shard size; `_per_device_call` builds each rank's vocabulary lookup; `VocabParallelEmbedding.__call__` orders broadcast, per-rank work and allreduce. `MiniMaxM2.__call__` then requests the DP split. Click any function name below to open its complete source in a new tab.

```text
SETUP · construct the Python objects
[[block|@424|MiniMaxM2.__init__]](config)
└─ self.embed_tokens = VocabParallelEmbedding(
       vocab_size=200064, hidden_dim=3072, dtype, devices=config.devices)
   └─ [[embedding|@160|VocabParallelEmbedding.__init__]](...)
      ├─ num_devices = len(devices)                       → 8 in our example
      ├─ shard_size = ceil(vocab_size / num_devices)       → 25008
      ├─ self.weight = Weight(shape=[200064,3072], ...)    → table declaration
      └─ self.allreduce = Allreduce(num_accelerators=8)
```

```text
GRAPH FORWARD · Python records these operations for compiled execution
[[block|@537|MiniMaxM2.__call__]](tokens, ..., signal_buffers, data_parallel_splits, ...)
├─ {OUTPUT:h} = self.embed_tokens(tokens, signal_buffers)
│  └─ [[embedding|@200|VocabParallelEmbedding.__call__]]({SHAPE:indices}, signal_buffers)
│     ├─ [[broadcast_graph|def distributed_broadcast(|ops.distributed_broadcast]]({SHAPE:indices}, signal_buffers)
│     │  Record the same 512 token IDs on each GPU.
│     ├─ for device_idx in range(num_devices):
│     │  └─ [[embedding|def _per_device_call|VocabParallelEmbedding._per_device_call]]({SHAPE:indices_on_this_gpu}, device_idx)
│     │     ├─ start = shard_size × device_idx
│     │     ├─ end = min(shard_size × (device_idx+1), vocab_size)
│     │     ├─ {SHAPE:embedding_shard} = weight[start:end].to(device)
│     │     │  Record placement of this rank's vocabulary rows.
│     │     ├─ {SHAPE:input_mask} = (start ≤ {SHAPE:indices} < end)
│     │     ├─ {SHAPE:indices} = ({SHAPE:indices} − start) × {SHAPE:input_mask}
│     │     │  Owned token → local row; unowned token → safe local row 0.
│     │     ├─ [[l_graph_gather|def gather(|ops.gather]]({SHAPE:embedding_shard}, {SHAPE:indices}, axis=0)
│     │     │  Select a complete 3072-channel row for each token.
│     │     └─ {OUTPUT:result} *= cast(unsqueeze({SHAPE:input_mask}, -1), {OUTPUT:result}.dtype)
│     │        Return this rank's {OUTPUT:partial[512,3072]}; unowned rows are zero.
│     └─ self.allreduce({OUTPUT:outputs}, signal_buffers)
│        └─ [[allreduce_layer|def __call__|Allreduce.__call__]] → ops.allreduce.sum({OUTPUT:outputs}, signal_buffers)
│           Sum matching coordinates across ranks.
│           Return a complete {OUTPUT:H[512,3072]} on each GPU.
└─ if self.dp_attention:
   └─ [[dp|def split_batch_replicated(|split_batch_replicated]](devices, {OUTPUT:h}, offsets, ..., data_parallel_splits)
      ├─ derive each rank's token slice from request boundaries
      ├─ slice its already-replicated {OUTPUT:H} and rebase its row offsets
      └─ our eight equal requests → {OUTPUT:H_local[64,3072]} on each GPU
```

### embedding-accessors | 01.1a · Gather input, index and output callbacks
{SHAPE:`{var input}`} means **“store a copy of the outer `input` value inside `input_fn`.”** That outer `input` is the `FusedInputTensor` argument of `Gather.execute`. `input_fn` is a *closure*: it carries the captured accessor with it, so the caller only needs to supply `coords`. The accessor is copied; the embedding matrix stays in GPU memory. [[mojo_closures|## Capture by copy:|Mojo capture rules]] · [[gather_adapter|@2043|Gather.execute]]

`input._lambda_load(...)` uses that captured accessor to **get the values at the supplied coordinate**. It converts `Coord` to an index list and calls `input.in_fusion.load(...)`. That load function knows how to produce the values for this input. `width` specifies how many values to return, and `element_alignment` specifies alignment in elements. [[l_gather_tensor_access|def _lambda_load[|_lambda_load implementation]]

For our example, `indices_fn` has already resolved token row `5` to local embedding row `3`. Here is what the next call does:

```text
input_fn[8,8](Coord(3,96))
              │
              ├─ supplied at the call: row 3, starting channel 96
              └─ already captured: accessor for this GPU’s embedding shard

returns: embedding_shard[3, 96:104]  →  eight BF16 values
```

The coordinate answers **“where in the tensor?”** The captured `input` answers **“which tensor, and how do I read it?”** [[gather_gpu|var data = input_fn[simd_width, element_alignment](data_indices)|GPU callback call site]]

**`indices_fn` looks up the local embedding row.** Its capture list, `{var indices}`, copies the outer index accessor into the closure. On a call, `coords` selects a position in the safe local IDs. The wrapper uses `width=1` because it needs one integer row ID for the entire group of embedding channels. `indices._fused_load` reads from a buffer if the IDs were materialized, or invokes the compiled load functor when the index producer is fused. [[gather_adapter|def indices_fn[|indices_fn definition]] · [[l_gather_tensor_access|def _fused_load[|direct and fused load branches]] · [[gather_gpu|var data_index = indices_fn[1](indices_index)|scalar index lookup]]

```text
indices_fn[1](Coord(5))
              ├─ supplied: token row 5 in the output batch
              └─ captured: accessor for safe_local_ids on rank 1

returns: safe_local_ids[5] = 25011 − 25008 = 3
```

**{OUTPUT:`output_fn`} writes the gathered values.** Its capture list, {OUTPUT:`{var output}`}, copies the outer destination accessor into the closure. The caller supplies the original output coordinate and the vector returned by `input_fn`. `rebind` gives the vector the type expected by the store without a numerical conversion. {OUTPUT:`output._lambda_store`} forwards the coordinate and vector to {OUTPUT:`output.out_fusion.store`}. That compiled store functor controls the final write and any work fused into it. Copying the accessor still lets it write to the destination it describes. [[gather_adapter|@2068|output_fn definition]] · [[l_gather_tensor_access|def _lambda_store[|compiled store dispatch]] · [[gather_gpu|output_fn[simd_width, element_alignment](coords, data)|wrapper passes the original output coordinate]]

```text
{OUTPUT:output_fn}[8,8]({OUTPUT:Coord(5,96)}, {OUTPUT:values})
               ├─ supplied: output row 5, starting channel 96
               ├─ supplied: eight BF16 values read from embedding row 3
               └─ captured: accessor for the gather destination

effect: store to {OUTPUT:output row 5, channels 96–103}
```

The GPU calls the three in this order: `indices_fn` finds row `3`, `input_fn` reads `(3,96)`, and {OUTPUT:`output_fn`} writes to {OUTPUT:`(5,96)`}. In 01.2, follow how those three closures reach the GPU through the enqueued object.

### embedding-call-path | 01.2 · Host call stack → enqueued object → GPU callback
{GPU:The host enqueues k.} Inside `k`, the `func` field holds `gather_elementwise_fn`. That closure holds `input_fn` and `indices_fn`, which carry the accessors for `embedding_shard` and `safe_local_ids`. A GPU thread supplies only its output coordinate when calling the closure. The captured accessors already provide the two inputs.

In the Python source, `safe_local_ids` is the guide's name for {SHAPE:`indices`} after subtracting `vocab_start_index` and applying `input_mask`. At trace time, both it and `embedding_shard` are symbolic tensors. `ops.gather` records them as the named {SHAPE:`input`} and {SHAPE:`indices`} operands of `rmo.MoGatherOp`, with `axis=0`. The adapter registered for `mo.gather` receives compiled runtime accessors for those logical inputs, along with a destination accessor. SOURCE · [[embedding|result = ops.gather(embedding_shard, indices, axis=0)|embedding call site]], [[l_graph_gather|rmo.MoGatherOp,|named graph operands]], [[gather_adapter|struct Gather:|registered Mojo adapter]].

```text
TRACE · create a symbolic tensor result
[[l_graph_gather|def gather(|ops.gather]](embedding_shard, safe_local_ids, axis=0)
└─ Graph.current._add_op_generated(rmo.MoGatherOp, ...)
   ├─ {OUTPUT:result}=TensorType(input.dtype, {OUTPUT:output_shape}, input.device)
   │  Declares one result with dtype BF16, {OUTPUT:shape [512,3072]} and this rank's GPU.
   ├─ {OUTPUT:output_param_decls}=ParamDeclArrayAttr([])
   │  No new symbolic output dimensions to declare. The result still exists.
   └─ {OUTPUT:[0].tensor} → {OUTPUT:y}, the symbolic result used by the next graph operation

COMPILE · generate the destination and bind it to Gather.execute
[[gather_rmo_types|void MOGatherOp::inferMOTypesImpl|RMO → MO · preserve the result type]]
└─ [[l_mo_map|lowerToOpaque(Operation *op|MO → MAP · lowerToOpaque]]
   ├─ add an {OUTPUT:output block argument} for the tensor result
   └─ buildStoreEpilogue({OUTPUT:out}) → default store at the supplied output coordinate
      └─ include that store accessor in the call's {OUTPUT:outputs}
         └─ [[l_gather_epilogue_kind|LogicalResult IterOpaqueOp::lowerToMOGG|MAP → MOGG · lowerToMOGG]]
            ├─ add a {OUTPUT:destination pointer} argument and build its writable tensor view
            ├─ [[l_gather_mogg_ops|Bind the functor onto the store target|Bind the store functor to a FusedOutputTensor]]
            └─ [[l_gather_mogg_ops|RoutineOp::lowerToAsync|MOGG → MGP · lowerToAsync]]
               ├─ [[l_gather_lowering_state|MOOpLoweringState::createOutputStorage(Value inChain)|createOutputStorage]] → plan backing bytes from the tensor result
               ├─ {MEM:mgp.buffer.alloc} or a memory plan that reuses/slices storage
               └─ supply the buffer as a writable output operand to the compiled routine

EXECUTE · resolve the storage before the adapter enqueues the GPU kernel
{OUTPUT:runtime backing buffer} → {OUTPUT:destination pointer and layout} → {OUTPUT:output: FusedOutputTensor}
└─ Gather.execute({OUTPUT:output}, input, indices, ctx)
   └─ {OUTPUT:output_fn} captures that accessor → GPU thread stores through it
```

**Yes. The compiler turns the graph result into a destination argument for `Gather.execute`.** It gets the destination’s dtype, shape, and device from {OUTPUT:`result=TensorType(...)`}. {OUTPUT:`output_param_decls=[]`} is an empty list of extra symbolic parameter declarations. It does not control whether the tensor result exists or gets storage. The gather op has one tensor result, and {OUTPUT:`[0].tensor`} returns its symbolic handle. [[l_graph_gather|@74|Python gather]] · [[gather_rmo_types|void MOGatherOp::inferMOTypesImpl|Gather result type inference]]

The two calls express the same work at different levels:

```text
Python graph trace:
    {OUTPUT:y} = gather(input, indices, axis=0)
    {OUTPUT:y} is symbolic. No output bytes are allocated here.

Compiled execution, when the result needs storage:
    {OUTPUT:destination} = runtime buffer for {OUTPUT:y}
    {OUTPUT:output} = writable accessor for {OUTPUT:destination}
    Gather.execute({OUTPUT:output}, input, indices, ctx)
    GPU threads write their assigned values through {OUTPUT:output_fn}.
```

The bridge is **destination passing**. `MOToMAP` creates an output block argument from the op’s tensor result and wraps it in a store callback. `MAPToMOGG` gives that output a pointer argument and rebuilds the writable tensor view from the pointer and result type. That is where the explicit {OUTPUT:`output`} in the Mojo call comes from. [[l_mo_map|@179|Creation of the output argument]] · [[l_gather_epilogue_kind|@1016|Creation of the writable tensor view]]

**Is it stack or heap?** {OUTPUT:`output: FusedOutputTensor`} is the small accessor that gets passed and captured. The actual values live in a **runtime-managed buffer**. On the GPU, its backing storage is device global memory. If the MiniMax example’s {OUTPUT:`[512, 3072]`} BF16 result is materialized separately, that is {OUTPUT:`512 × 3072 × 2 = 3 MiB`} per rank. The compiler can emit a buffer allocation outside the gather launch, and memory planning can reuse storage. If the output mask is fused into the store, the gather can write directly to the masked result’s buffer. Either way, {OUTPUT:`output_fn`} writes through the destination it was given. [[l_gather_lowering_state|@871|Output storage lowering]] · [[compiler_passes|### SimpleBufferReuse|Buffer reuse]] · [[gather_adapter|@2068|Mojo output store]]

When the allocation remains as `mgp.buffer.alloc`, its runtime primitive requests {OUTPUT:`enqueue_create_buffer[.int8](byte_size)`} on the target `DeviceContext`. The byte format here is for requesting storage. The tensor view still describes BF16 values. [[mgp_primitives|def mgp_buffer_alloc(|Runtime allocation primitive]]

```text
GRAPH OPERAND                       GATHER.EXECUTE ARGUMENT      CAPTURED BY
{SHAPE:embedding_shard} [25008,3072]    →   {SHAPE:input}                       → input_fn  {SHAPE:{var input}}
{SHAPE:safe_local_ids} [512]            →   {SHAPE:indices}                     → indices_fn {SHAPE:{var indices}}
{OUTPUT:gather result [512,3072]}        →   {OUTPUT:output} destination          → {OUTPUT:output_fn} {OUTPUT:{var output}}

HOST · follow the values passed at each call
[[gather_adapter|struct Gather:|Gather.execute]]({OUTPUT:output}, {SHAPE:input}, {SHAPE:indices}, ctx)
├─ input_fn      captures {SHAPE:input}   → calls {SHAPE:input}._lambda_load(coords)
├─ indices_fn    captures {SHAPE:indices} → calls {SHAPE:indices}._fused_load(coords)
├─ {OUTPUT:output_fn}     captures {OUTPUT:output}  → calls {OUTPUT:output._lambda_store(coords, val)}
└─ gather(Axis(0, {SHAPE:input}.rank), {SHAPE:input}.shape(), {SHAPE:indices}.shape(), {OUTPUT:output.shape()},
          input_fn=input_fn, indices_fn=indices_fn, {OUTPUT:output_fn=output_fn}, context=ctx)
   └─ {HOST:_gather_impl}(axis, input_shape, indices_shape, {OUTPUT:output_shape}, ..., context)
      ├─ validate shapes and skip empty input
      ├─ create gather_elementwise_fn({OUTPUT:idx}) with a capture list
      │  {var axis, var input_shape, var indices_shape, {OUTPUT:var output_shape},
      │   var input_fn, var indices_fn, {OUTPUT:var output_fn}, ...}
      └─ elementwise(gather_elementwise_fn, {OUTPUT:Coord(output_shape)}, context)
         └─ _elementwise_impl(func, {OUTPUT:shape}, context)  ← func = gather_elementwise_fn
            └─ _elementwise_impl_gpu(func, {OUTPUT:shape=shape}, ctx=...)
               └─ _elementwise_impl_gpu_grid_stride(func=func, {OUTPUT:shape=...}, ctx=ctx)
                  ├─ k = _GridStrideKernel(func, {OUTPUT:shape, packed counts}, ...)
                  │      k.func = func
                  └─ {GPU:ctx.enqueue_function(k, grid_dim=num_blocks, block_dim=block_size, ...)}
                     └─ launch overload passes host_args=(k,) to the GPU

WHAT THE SINGLE KERNEL ARGUMENT CARRIES · source-level view
k : _GridStrideKernel
├─ {OUTPUT:shape = [512,3072]} and {OUTPUT:packed/tail counts} for assigning thread work
└─ func = gather_elementwise_fn
   ├─ axis = 0 and input, index and output shapes
   ├─ input_fn   → captured {SHAPE:input} accessor    → {SHAPE:embedding_shard}
   ├─ indices_fn → captured index accessor    → {SHAPE:safe_local_ids}
   └─ {OUTPUT:output_fn}  → captured {OUTPUT:output} accessor   → {OUTPUT:gather destination}
```

{SHAPE:`{var input}`} and {SHAPE:`{var indices}`} copy the accessor values into their respective closures. This carries the access state, such as a pointer and layout or a generated load functor with its own captured inputs. The embedding values stay in GPU memory. In the register-passable callable overload, `DeviceContext.enqueue_function` uses `FuncType.__call__` as the entry and passes `func` by its host layout using `host_args=(func,)`. There the name `func` refers to `k` itself. Inside the GPU entry, `self` is that kernel argument, and `self.func` is the inner gather closure. SOURCE · [[gather_gpu|def gather_elementwise_fn[|closure capture list]], [[elementwise_gpu|var k = _GridStrideKernel|constructor and enqueue]], [[device_mojo|FuncType: ImplicitlyCopyable & RegisterPassable & def() -> None,|register-passable launch overload]], [[device_mojo|host_args=(func,),|single kernel argument]].

The accessor is how the thread gets the logical value. For `input_fn`, `_lambda_load` invokes the load functor for the shard. For `indices_fn`, `_fused_load` reads a buffer when the safe IDs were materialized, or invokes the compiled input functor if there is input fusion. Both routes return the same safe local ID. A compiler dump would show which route this particular graph uses. SOURCE · [[l_gather_tensor_access|def _lambda_load[|load functor dispatch]], [[l_gather_tensor_access|def _fused_load[|fused or direct index read]].

```text
GPU · same rank 1 / block 15 / thread 12 example as 01.5
[[elementwise_gpu|struct _GridStrideKernel[|_GridStrideKernel.__call__]](self=k)
├─ derive output coordinate from thread ID and grid stride → {OUTPUT:(t,d) = (5,96)}
└─ self.func[8,8]({OUTPUT:Coord(5,96)})
   └─ gather_elementwise_fn[8,8]({OUTPUT:idx=Coord(5,96)})
      └─ [[gather_gpu|def gather_elementwise_fn_wrapper[|gather_elementwise_fn_wrapper]](..., {OUTPUT:coords=(5,96)})
         ├─ indices_fn[1](Coord(5)) → safe_local_ids[5] = 3
         │  Rank 1 owns global token 25011. Its shard starts at 25008.
         ├─ use that row and retain channel 96 → input coordinate (3,96)
         ├─ input_fn[8,8](Coord(3,96)) → embedding_shard[3,96:104]
         │  Read eight BF16 channels 96 through 103.
         └─ {OUTPUT:output_fn}[8,8]({OUTPUT:Coord(5,96)}, {OUTPUT:values}) → {OUTPUT:destination row 5, channels 96–103}
```

For this gather, `input_shape=[25008,3072]`, `indices_shape=[512]`, {OUTPUT:`output_shape=[512,3072]`} and `axis=0`. The last input axis is 1, so `_gather_impl` takes its vector-width branch. Gathering along the last axis would select width 1 instead.

SOURCE · [[gather_adapter|struct Gather:|correct registered Gather adapter]], [[gather_gpu|def _gather_impl|callback and axis branch]], [[elementwise_host|def _elementwise_impl[|CPU / plugin / standard GPU dispatcher]], [[elementwise_gpu|def _elementwise_impl_gpu[|GPU configuration]]. The adapter link deliberately selects `Gather`, not the separate `GatherND` class.

### embedding-launch | 01.3 · Derive the grid and block from the B200 source defaults
Fix these inputs for the calculation: a B200 target record, BF16 embedding values, 512 token rows, 3,072 channels, the standard GPU backend, `USE_CLC_WORK_STEALING=False`, and no launch-define overrides. The BF16 choice matters because `_gather_impl` obtains its SIMD width from the dtype and target.

```text
SOURCE SETTINGS
target SIMD bit width      = 128 bits
BF16 value width           = 16 bits
{SHAPE:callback width W           = 128 / 16 = 8 values per thread}

B200 default block size    = 128 threads       [explicit B200 branch]
NVIDIA warp size           = 32 threads
warps per block            = 128 / 32 = 4
source B200 SM count        = 148
thread capacity per SM     = 2048
MOJO_ELEMENTWISE_NUM_WAVES  = 32               [grid-cap setting]

OUTPUT COVERAGE · on ONE GPU
{OUTPUT:values                     = 512 × 3072 = 1,572,864}
{OUTPUT:packed callback groups     = 1,572,864 / 8 = 196,608}
blocks needed for coverage = ceil(196,608 / 128) = 1,536

source grid cap            = 148 × floor(2048 / 128) × 32
                           = 75,776 blocks
num_blocks                 = clamp(1536, 1, 75776) = 1536

{GPU:grid_dim  = (1536, 1, 1)}
{GPU:block_dim = ( 128, 1, 1)}
launched threads           = 1536 × 128 = 196,608
launched warps             = 1536 × 4   = 6,144
```

The grid is one-dimensional even though the output tensor is two-dimensional. The GPU entry converts a flat group index back into {OUTPUT:`(token row, channel)`}. The grid's 1,536 blocks cover the output; the SMs schedule those blocks as resources allow. These are logical launch counts, not a measurement of simultaneous residency.

The two occurrences of 32 above have different jobs: `warp_size=32` is the number of threads in a warp; `NUM_WAVES=32` is a configurable multiplier used to cap the grid. Neither is the SIMD width, which is 8 here.

`MOJO_ELEMENTWISE_ELEMS_PER_THREAD` defaults to 4 on NVIDIA. It unrolls the grid-stride loop; the launcher explicitly does not divide the block count by 4. In this example, each thread has only one in-range group. The exact bounds check is shown in 01.5.

SOURCE · [[cuda_targets|comptime NvidiaBlackwellFamily|warp size and thread capacity]], [[cuda_targets|comptime _b100_target|SIMD target width shared by B200]], [[cuda_targets|comptime B200|B200 target record]], [[simd_info|def simd_width_of[|dtype-to-width formula]], [[elementwise_gpu|comptime default_block_size =|explicit B200 block size]], [[elementwise_gpu|var num_blocks: Int = clamp|grid formula]].

If the dtype, output shape, target or compile-time launch defines change, repeat this calculation. Enabling the optional CLC path can select `_ClcKernel.__call__` instead; this walkthrough follows the source's default `False` setting. SOURCE · [[elementwise_gpu|comptime _USE_CLC_WORK_STEALING|default flag]], [[elementwise_gpu|comptime if _USE_CLC_WORK_STEALING and|alternative dispatch guard]].

### embedding-grid | 01.4 · Zoom from the grid into one block, warp and thread
One output row contains {OUTPUT:`3072 / 8 = 384`} callback groups. One block has 128 threads, so three blocks cover a row. Each block stores {OUTPUT:`128 × 8 = 1024`} values.

```text
ONE GPU · {OUTPUT:output [512 token rows, 3072 channels]}
                          channels
                  {OUTPUT:0…1023}       {OUTPUT:1024…2047}      {OUTPUT:2048…3071}
token row 0      [block  0]     [block  1]     [block  2]
token row 1      [block  3]     [block  4]     [block  5]
   ...
token row 5      [block 15]     [block 16]     [block 17]
   ...
token row 511    [block1533]    [block1534]    [block1535]

Block 15 · token row 5, channels 0…1023
┌───────────┬───────────────┬─────────────────┬────────────────┐
│ Warp     │ thread_idx.x  │ {OUTPUT:Output channels} │ {OUTPUT:Values / warp}  │
├───────────┼───────────────┼─────────────────┼────────────────┤
│ 0        │   0…31        │   {OUTPUT:0…255}         │ {OUTPUT:32 × 8 = 256}   │
│ 1        │  32…63        │ {OUTPUT:256…511}         │ {OUTPUT:32 × 8 = 256}   │
│ 2        │  64…95        │ {OUTPUT:512…767}         │ {OUTPUT:32 × 8 = 256}   │
│ 3        │  96…127       │ {OUTPUT:768…1023}        │ {OUTPUT:32 × 8 = 256}   │
└───────────┴───────────────┴─────────────────┴────────────────┘

Zoom into warp 0:
  thread  0 / lane  0 → channels   {OUTPUT:0…7}
  thread  1 / lane  1 → channels   {OUTPUT:8…15}
  thread 12 / lane 12 → channels  {OUTPUT:96…103}
  thread 31 / lane 31 → channels {OUTPUT:248…255}
```

{SHAPE:SIMD width 8 means eight values inside one thread. A warp contains 32 such threads.} The warp issues instructions for its lanes, and each lane uses its own coordinate and register values. Adjacent lanes address adjacent groups of embedding channels, which suits coalesced memory access.

There is no warp-tile dot product here. Each thread copies its own eight embedding values to eight output coordinates; these threads do not add their channels together. For token 25,011, all three blocks for row 5 read different portions of the same local embedding row 3 on rank 1. The later allreduce sums rank contributions to each matching output coordinate.

The earlier illustrative `100…107` range has been replaced by {OUTPUT:96…103}: the actual width-8 groups in this aligned row start at multiples of 8. SOURCE · [[elementwise_gpu|def _start_indices_of_nth_element[|row-major coordinate conversion]], [[elementwise_gpu|var tid = thread_idx.x + Self.block_size * block_idx.x|GPU thread index and stride]].

### embedding-thread | 01.5 · Follow block 15, thread 12 line by line
Watch GPU 2, whose code rank is 1. Set `ID[5]=25011`. Rank 1 owns this ID, so the safe local index for token row 5 is 3 and the output mask is 1.

```text
1 · GPU IDs
    block_idx.x=15        thread_idx.x=12
    warp=12//32=0         lane=12%32=12

2 · _GridStrideKernel.__call__ computes its group index
    tid    = 12 + 128 × 15 = 1932
    stride = 128 × 1536    = 196608
    {OUTPUT:base_idx=1932}, e=0 → {OUTPUT:idx=1932}

3 · _start_indices_of_nth_element converts the flat value offset
    {OUTPUT:flat} = {OUTPUT:idx} × simd_width = 1932 × 8 = {OUTPUT:15456}
    {OUTPUT:t}    = 15456 // 3072 = {OUTPUT:5}
    {OUTPUT:d}    = 15456 %  3072 = {OUTPUT:96}
    {GPU:self.func[8,8]}({OUTPUT:Coord(5,96)})

4 · gather_elementwise_fn passes the coordinates to its wrapper
    {OUTPUT:coords=(5,96)}, axis=0
    indices_shape=[512], input_shape=[25008,3072]
    {OUTPUT:output_shape=[512,3072]}

5 · gather_elementwise_fn_wrapper locates the source row
    indices_index=(5)
    data_index = indices_fn[1]((5)) = 3
    normalized_coords=3             [valid nonnegative index]
    data_indices=(3,96)             [replace axis 0; retain channel 96]

6 · load eight BF16 values into this thread
    {MEM:input_fn[8,8]((3,96))}
      → input._lambda_load[width=8,element_alignment=8]((3,96))
      → E_1[3,96], E_1[3,97], …, E_1[3,103]

7 · store eight values at the original output coordinates
    {OUTPUT:output_fn[8,8]((5,96), data)}
      → {OUTPUT:output._lambda_store}[width=8,element_alignment=8](...)
      → {OUTPUT:output[5,96]}, {OUTPUT:output[5,97]}, …, {OUTPUT:output[5,103]}
```

The wrapper's `comptime for` loops build coordinate components. With rank-1 indices and a rank-2 input, `skip_factor=0`: it takes output coordinate 0 to find the token ID, replaces that coordinate with the ID, and keeps output coordinate 1 as the channel. It also normalises negative indices and checks bounds; our safe index 3 remains unchanged. The registered callback overload selects `has_prefetch=False`.

Here `width=8` is eight BF16 values. `element_alignment=8` is an alignment promise in elements, corresponding to 16 bytes for BF16. The row length 3,072 is divisible by 8, so the GPU entry selects its aligned SIMD branch and has no scalar tail.

```text
The four unrolled e cases for THIS thread:
 e=0 → {OUTPUT:idx=  1932} → below 196608 → do the eight-value gather
 e=1 → {OUTPUT:idx=198540} → out of range → skip
 e=2 → {OUTPUT:idx=395148} → out of range → skip
 e=3 → {OUTPUT:idx=591756} → out of range → skip

The next {OUTPUT:base_idx} would be 1932 + 4×196608 = 788364: loop finished.
Each launched thread therefore invokes the width-8 callback once here.

For contiguous BF16 buffers, measured from their respective logical bases:
 source element offset = 3×3072 + 96 =  9312 → byte offset 18624
 {OUTPUT:output element offset = 5×3072 + 96 = 15456 → byte offset 30912}
 Each operation covers eight values / 16 bytes.
```

The values are learned weights, so their numerical contents are left as `E_1[3,96…103]`. On a rank that does not own ID 25,011, the same output coordinates use safe local row 0 and the rank's output mask makes the contribution zero.

SOURCE · [[elementwise_gpu|struct _GridStrideKernel[|complete GPU entry]], [[elementwise_gpu|def _start_indices_of_nth_element[|flat-to-row/column mapping]], [[gather_gpu|def gather_elementwise_fn_wrapper[|index mapping, load and store]], [[gather_adapter|struct Gather:|accessor definitions]].

### embedding-memory | 01.6 · Buffers, fusion and synchronisation
The Python expression `self.weight[start:end].to(device)` records placement of the vocabulary shard. Compiled preparation and runtime buffer management supply device storage before gather reads it. {MEM:The gather entry reads the existing shard and writes the supplied output view}; it does not allocate another embedding table for each thread or request shared staging for a matrix tile.

```text
GPU global memory                One thread's registers        GPU global memory
E_1[25008,3072] ── input_fn ─────→ {OUTPUT:eight BF16 values} ── {OUTPUT:output_fn} ──→ {OUTPUT:H_part[512,3072]}
                                  thread's own {OUTPUT:(t,d)}, ID

For thread 12 in block 15:
E_1[3,96…103] ───────────────────────────────────────────────────→ {OUTPUT:H_part[5,96…103]}

Logical BF16 output size on one GPU:
{OUTPUT:512 × 3072 × 2 bytes = 3,145,728 bytes = 3 MiB}
The output stays on the GPU for masking, allreduce and later decoder work.
```

`input_fn`, `indices_fn` and {OUTPUT:`output_fn`} are accessor callbacks. For plain buffers they load and store the coordinates shown above. Their fused tensor types also allow the compiler to include surrounding operations in an accessor. The safe-index calculation and output mask must still have the Python formula's meaning; proving whether they became separate buffers/kernels or fused expressions requires inspection of the compiled graph. The output store here is a device-memory write, not a device-to-host copy.

```text
ORDER ON ONE GPU · default grid-stride entry
predecessor operations make shard / ID operands ready
                      │
                      ▼
{SYNC:with PDL():}  wait for predecessor grids on entry
    threads independently gather and store their coordinates
                each thread writes disjoint output values
    release dependent grids on exit
                      │
                      ▼
masked rank contributions ready
                      │
                      ▼
allreduce across the eight GPUs → {OUTPUT:replicated H} → DP split
```

This entry has no `barrier()`, warp reduction or shared-memory handoff between gather threads. The selected `_GridStrideKernel` uses `PDL` for ordering with other kernels. Cross-GPU allreduce uses its own peer synchronisation protocol; a block barrier could only coordinate threads of one block.

SOURCE · [[embedding|embedding_shard = self.weight|shard placement]], [[gather_adapter|struct Gather:|fused input/output accessors]], [[grid_controls|struct PDL[|predecessor wait and dependent release]], [[allreduce_gpu||collective implementation]]. The source snippets in these cells are exact local code, with links to the complete files. No GPU execution or occupancy measurement was performed.

@@ norm-math | 02 · Pre-attention, pre-MoE and final RMSNorm
The same operation family appears at three3072-channel sites: before attention, before MoE and after the last decoder block. Each site has its own gamma Weight. They do not share learned gamma just because they share code.

```text
For one token t and row width D=3072:
    ssq[t]     = Σ(d=0…3071) x[t,d]²
    inv_rms[t] = 1 / sqrt(ssq[t]/3072 +1e−6)
    y[t,d]     = x[t,d] × inv_rms[t] × gamma[d]
```

The reduction stage visits all channels of one row. Each thread/lane computes partial sums from the values assigned to it. A reduction combines those sums into the row statistic. Output work uses that statistic for every channel. Different rows have different statistics and can be processed independently.

```text
same row
  lanes load channel groups → squares in accumulation dtype
  lane partial sums → warp / row reduction → inv_rms
  lanes revisit/reuse row tiles → multiply gamma → store Y

rowwise.Row stores the access pattern and optional cached tiles
row.reduce performs the reduction
row.elementwise performs normalized scaling and output callback
rowwise.launch chooses the GPU traversal
```

For BF16 input the accumulation is wider. With `multiply_before_cast=False`, the source casts the normalized value before multiplying gamma in the input dtype. WithTrue, multiplication is in the accumulation dtype before the cast. Both implement the same real-number equation, but can differ after rounding. The MiniMax3072-wide norm factory explicitly setsFalse.

Final norm operates on8 last-token vectors per rank after their allgather. The two norms within a block operate on64 token rows per rank in our prefill. Source: [[block|create_norm = functools.partial|factory]], [[rms_body|def rms_norm[|Mojo algorithm]], [[rowwise_gpu||GPU row launch machinery]].

@@ quant-math | 03 · FP8 values, scales and real dot products
An FP8 value alone is not the reconstructed real number. For a scale convention storing dequantization factors, x≈qx×sx and w≈qw×sw. The checkpoint's block scales and runtime activation scales must match their corresponding coordinates.

For this block-FP8 case, activation groups contain128 input features per row, and weight scales cover128×128 weight blocks. Matrix weights are stored as[output,input]. The formula below fixes one token t and output feature n.

```text
k_group b = floor(k/128)
output-scale group a = floor(n/128)

C[t,n] ≈ Σ_b sx[t,b] × sw[a,b] ×
                      Σ(k=128b…128b+127) qx[t,k] × qw[n,k]
```

The scales can change from one 128-feature chunk to the next. Multiplying one global scale at the very end would be incorrect unless all relevant scales were equal. FP32 accumulation reduces summation error but does not undo the rounding used to quantize qx/qw.

Dynamic activation quantization first finds the maximum absolute value in each group, derives a representable scale, divides values by it and converts them to FP8. Zero/small groups require the source's guards. Its exact scale rounding/clamping depends on the configured scale dtype and quantization path.

```text
128 BF16 activation values
   → max(abs(x)) over the group
   → scale s suitable for FP8 range
   → qx=convert_fp8(x/s)
   → store qx[128] + one scale
```

For128-value groups the source chooses SIMD16. One group uses 8 lanes, so32-lane warp can process4 groups. Four warps/block give128 threads and 16 row-groups/block. Grid y indexes feature groups. For the expert down input width1536, there are12 groups. Row-bounded launches use device offsets to skip receive-buffer capacity beyond the live rows.

The selected launcher binds `_QuantizeFp8Kernel`; it passes a generated input reader. This reader may calculate SiLU×up before the quantizer sees its input. It is an accessor capability, not an arbitrary Python function called from the GPU. Source: [[quant_gpu|def quantize_dynamic_scaled_fp8|launcher]], [[quant_gpu|struct _QuantizeFp8Kernel|kernel object]], [[strategy|class Fp8Strategy|Python FP8 contract]].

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
