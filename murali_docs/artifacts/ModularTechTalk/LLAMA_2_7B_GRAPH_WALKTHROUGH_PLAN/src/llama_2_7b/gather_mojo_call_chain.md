[[pink|Gather: caller → backend → enqueue → callback]]
SOURCE · registered Llama embedding gather. These are logical source calls;
inlining can combine instructions. The examples are illustrative.

[[pink|1 · Read the folder structure from the repository root.]]

  modular/                              repository root
  └─ max/                               MAX project
     ├─ python/max/                     Python orchestration and graph APIs
     │    [[green|WHY: describe models, build graphs and orchestrate serving in Python.]]
     │    Heavy tensor operations can then use compiled implementations.
     │    └─ nn/embedding.py            builds ops.gather(weight, IDs, axis=0)
     │
     ├─ kernels/src/                    model-operation implementations in Mojo
     │    [[green|WHY: keep optimized operation code reusable across model architectures.]]
     │    ├─ graph_compiler/builtin_kernels/gather_scatter.mojo
     │    │    └─ Gather.execute        registered graph-op entry and accessors
     │    │       [[green|WHY: adapt the compiler's mo.gather contract to kernel callbacks.]]
     │    │       Registration/accessor handling stays beside the graph interface.
     │    └─ nn/gather_scatter.mojo
     │         [[green|WHY: keep gather's coordinate/selection math in the NN library.]]
     │         The graph adapter and direct kernel callers can reuse this math.
     │         ├─ gather                accepts the accessors/callbacks
     │         ├─ _gather_impl          prepares the gather body and work shape
     │         └─ gather_elementwise_fn_wrapper
     │              └─ gather-specific coordinate math, loads and stores
     │
     └─ mojo/                           source root for MAX's Mojo package
          └─ max/                       import name: max
             [[green|WHY: provide shared Mojo library APIs to kernels and other Mojo users.]]
             ├─ algorithm/              reusable data-parallel algorithms
             │    [[green|WHY: share traversal, SIMD and work distribution across operations.]]
             │    gather supplies the body; elementwise supplies output positions.
             │    ├─ __init__.mojo      exports elementwise to max.algorithm
             │    │    [[green|WHY: expose a package entry point while organizing code in modules.]]
             │    │    Callers import max.algorithm; implementation is in functional.mojo.
             │    ├─ functional.mojo
             │    │    ├─ elementwise   public entry point
             │    │    └─ _elementwise_impl
             │    │         └─ common target dispatcher
             │    │            [[green|WHY: centralize target selection behind the shared API.]]
             │    └─ backend/           execution-specific implementations
             │         [[green|WHY: tune CPU scheduling and GPU launches independently.]]
             │         Both invoke the supplied body with positions and SIMD widths.
             │         ├─ cpu/
             │         │    ├─ __init__.mojo  re-exports CPU implementations
             │         │    ├─ elementwise.mojo
             │         │    │    ├─ _elementwise_impl_cpu
             │         │    │    └─ 1D / ND traversal helpers
             │         │    └─ parallelize.mojo  CPU work distribution/join
             │         └─ gpu/
             │              ├─ __init__.mojo  re-exports GPU implementations
             │              └─ elementwise.mojo
             │                   ├─ _elementwise_impl_gpu
             │                   └─ launch helpers + callable GPU kernels
             ├─ gpu/host/               host-side device-context interfaces
             │    [[green|WHY: host code must manage device contexts, buffers and queued work.]]
             │    The host submits a launch; GPU threads execute its kernel body.
             └─ _plugin/                target-specific MAX plugin hooks
                  [[green|WHY: let a selected target supply specialized behavior through hooks.]]
                  The dispatcher can use that hook while preserving the gather API.

[[green|kernels/src/nn answers WHAT to compute; mojo/max/algorithm answers HOW to traverse it.]]
The gather worker maps an output position to an input position. The reusable
algorithm supplies positions and execution policy on the selected backend.
The Python and Mojo packages both use the name max, in their own languages;
this Mojo import does not invoke Python's max package.

[[pink|Why does max appear twice in some paths?]]
  max/python/max/  → project / Python source root / Python package named max
  max/mojo/max/    → project / Mojo source root   / Mojo package named max
Language/source roots organize development; the inner max supplies the
import namespace. __init__.mojo exposes selected names from its modules.
SOURCE · [[chain-api-export|algorithm package documentation and exports]]

[[pink|How do these folders become build packages?]]
[[chain-builtin-build|builtin_kernels/BUILD.bazel]] selects its Mojo sources and declares
library dependencies, including //max:nn, //max:algorithm and //max:max_mojo.
The folder layout groups responsibilities; build rules specify package inputs
and dependencies. The function calls below specify the execution order.

Example benefit: tuning GPU traversal in backend/gpu/elementwise.mojo can
benefit multiple elementwise callers while preserving their operation math.
SOURCE · [[chain-elementwise|shared elementwise API]] · [[gpu|GPU implementation]]

[[pink|2 · One call tree: follow preparation, dispatch, then the callback.]]
Example: E[32000,4096], IDs[512] → H[512,4096], axis=0.
W = SIMD width chosen by traversal; A = element-alignment factor.
Every branch marked [RUN] reaches the shared callback body shown once below.

BUFFERSTART
[2 / 3 · BUFFER PREPARATION] GPU prefill: request → selected batch → runtime
SOURCE · logical phase order; tokenizer and scheduler work precede this kernel.
E_gpu is the initialized weight from [1] in the first code block's startup tree.
├─ [2 · IDs ORIGIN] [[buffer-tokenize|TextTokenizer.new_context(request)]]
│  └─ encode prompt/messages → [[buffer-token-array|TokenBuffer(array=token_ids.astype(int64, copy=False))]]
│     └─ TextContext.tokens retains the request's IDs on the HOST
│        Token IDs are integer vocabulary row numbers, not embedding vectors.
│        A later selected batch uses each context's active token window.
├─ [2 · IDs STAGING] [[buffer-prepare|prepare_initial_token_inputs(replica_batches, ...)]]
│  └─ [[buffer-stage|_stage_ragged_token_inputs(context_batch)]]
│     ├─ N = sum(ctx.tokens.active_length); N counts active tokens across requests
│     │  Packing example: A=[1,42], B=[100] → IDs=[1,42,100], N=3
│     │  Separate row offsets=[0,2,3] describe request boundaries for attention.
│     │  Gather receives IDs; those row offsets are not its indices tensor.
│     ├─ with self._stager.stage() as staging:
│     │  └─ [[buffer-stage-get|staging.get("ragged_input_tokens", (N,))]] → host_tokens, device_tokens
│     │     ├─ [[buffer-token-descriptor|descriptor]]: dtype=int64, max_shape=(max_batch_active_tokens,)
│     │     │  WHY reserve a maximum? Reuse a stable device address as N varies.
│     │     ├─ [[buffer-device-arena|_Arena.device_buffers()]] → Buffer(..., device=GPU), first use only
│     │     │  RETAIN: stager's device arena. It may hold multiple input regions.
│     │     ├─ host arena → Buffer(..., usage=Usage.STAGING | Usage.UNTRACKED)
│     │     │  Fresh host staging per step; an older copy can still read its source.
│     │     └─ arena[offset:end].view(int64, (N,)) on each side
│     │        Same region, typed/shaped view; .view itself does not copy the IDs.
│     │        max capacity ≥ N; IDs[512] exposes 512 × 8 = 4096 active bytes.
│     ├─ np.concatenate([ctx.tokens.active, ...], out=host_tokens.to_numpy())
│     │  CPU WRITES the packed IDs directly into this host staging view.
│     │  Example: request arrays [1,42] + [100] → host_tokens [1,42,100]
│     └─ leave stage scope → [[buffer-stage-send|staging.send()]] → [[buffer-batch-copy|batch_inplace_copy(dsts, srcs)]]
│        READ host staging; WRITE device arena regions; preserve request order.
│        Adjacent staged regions can share one copy; allocation capacity and
│        actual copied ranges differ. There is no new ID payload at each call.
│        HOST staging IDs ── byte copy ──► device_tokens view → IDs_gpu
│        GPU work must observe copy ordering before reading these IDs.
└─ [[buffer-model-inputs|Llama3Inputs(tokens=device_tokens, ...).buffers]] → tuple of input Buffers
   └─ [[buffer-model-execute|self.model.execute(*model_inputs.buffers)]]
      ├─ bind this device_tokens buffer to the graph's symbolic tokens input
      │  The graph knows int64[N]; this call supplies N and this batch's IDs.
      │  E_gpu is retained model state, not another per-request Python argument.
      ├─ [3 · H STORAGE] execute the compiler's allocation/memory plan
      │  PLAN ORIGIN: [[buffer-routine|RoutineOp::lowerToAsync]] → [[buffer-output-storage|createOutputStorage]]
      │               → [[buffer-output-size|createBuffer]] → mgp.buffer.alloc (during compilation)
      │  RUNTIME: [[buffer-allocate|mgp_buffer_alloc(byte_size, device_context)]]
      │  └─ enqueue_create_buffer → owned GPU storage for materialized H
      │     Shape=[N,4096], BF16=2 bytes/value; N comes from the current batch.
      │     N=3: 24,576 bytes (24 KiB); N=512: 4,194,304 bytes (4 MiB).
      │     Space is supplied before the writer runs; gather then fills it.
      │     There is no host H array to upload and no required zero-fill first.
      │     [[buffer-memory-plan|Buffer reuse / memory planning]] may provide a reused storage slot;
      │     a logical H allocation does not imply fresh GPU malloc on every call.
      │     Fusion may change which intermediate needs materialized storage.
      │     This example follows a materialized dense embedding output H.
      └─ [[buffer-runtime-args|runtime routine supplies buffers, dimensions and device context]]
         ├─ input   → E_gpu:   initialized weights; gather READS
         ├─ indices → IDs_gpu: this batch's token IDs; gather READS
         └─ output  → H_gpu:   allocated destination; gather WRITES
            Output is passed into the kernel; it is not allocated by output_fn.
            Runtime owns storage/lifetimes; tensor accessors provide access.
            H must remain available for [[buffer-consumers|normalization and residual consumers]].
            Those consumers depend on gather's writes being ready.
            HOST E ─copy─► E_gpu ─┐
            HOST IDs ─copy─► IDs ─┼─► gather ─write─► H_gpu ─► transformer
            runtime alloc ─► H ──┘
         ▼ call registered implementation with these supplied accessors
BUFFEREND
[[registered|Gather.execute]][target, _trace_name, axis](output, input, indices, ...)
│  FILE: max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo
BUFFERSTART
│  BUFFER HANDOFF: input=access to E_gpu, indices=access to IDs_gpu,
│                  output=access to H_gpu. Initialization/staging/allocation
│  happened above; the following body prepares how the GPU will read/write them.
BUFFEREND
│  Builds tensor accessors: input_fn reads E; indices_fn reads IDs;
│  output_fn writes H. Graph construction starts in Python nn/embedding.py.
│  target is supplied when specializing this operation and forwarded below.
│  Creating a closure or finding a GPU does not select a new device here.
├─ [[callback|gather(callback overload)]][..., target=target](axis, shapes, callbacks, context)
│  │  FILE: max/kernels/src/nn/gather_scatter.mojo
│  │  This route passes has_prefetch=False; callbacks retain tensor access.
│  └─ [[impl|_gather_impl]][..., target=target](...)
│     ├─ [[chain-width|choose requested SIMD width]] + validate shapes
│     │  axis=0 in E[32000,4096] → use target-dependent vector width.
│     │  Gathering the last input dimension → request width 1 instead.
│     ├─ [[chain-closure|create gather_elementwise_fn closure]]
│     │  Captures axis, three shapes, accessors, prefetch and error pointer.
│     │  Retaining accessors does not copy the embedding matrix.
│     │  CPU: set up error_index=-1 and a pointer for invalid-ID reporting.
│     └─ [[chain-elementwise|elementwise]][simd_width=W, target=target, _trace_description="gather"](
│        │     gather_elementwise_fn, Coord(output_shape), context)
│        │  IN [...]: requested W, target label, trace name; inferred FuncType.
│        │  IN (...): closure + captured state, output extent [512,4096], context.
│        │  The shape is the output space to visit; IDs choose vocabulary rows.
│        │  OUT: None; output_fn writes supplied H. raises allows setup errors.
│        │
│        ├─ Import provenance [compile-time name resolution]
│        │  [[chain-import|from max.algorithm import elementwise]]
│        │  → [[chain-api-export|max/mojo/max/algorithm/__init__.mojo]]
│        │  → from .functional import elementwise → functional.mojo
│        │  .functional means the sibling module; importing does not run gather.
│        │  _elementwise_impl is an internal helper, not a compiler pass/package.
│        │
│        └─ [[dispatch|_elementwise_impl]][W, target=target, trace_description="gather"](
│           │     func, shape, context0)
│           │  FILE: max/mojo/max/algorithm/functional.mojo
│           ├─ context = [[chain-context|context0.cast_if_cpu]][target]()
│           │  Select the typed context view; preserve non-CPU context.
│           │  This does not copy tensors or move work to another device.
│           ├─ trace: operation name + output shape + SIMD width
│           └─ [[chain-branches|comptime dispatch: CPU → eligible plugin → GPU → unsupported]]
│              │  Select one route per specialization, not per output element.
│              │  Runtime shapes/data are processed when selected code executes.
│              │  target: compile-time kind label; predicates here test "cpu"/"gpu".
│              │  [[chain-target-tests|"cuda" is not an alias for "gpu" in these predicates]].
│              │  context.target: richer CompilationTarget for hardware/plugins.
│              │  context: runtime execution/queue handle; target is not GPU ID 0.
│              │  Compatible targets are required; this is not retry-on-error.
│              │
│              ├─ [[pink|CPU]]: is_cpu[target]() — takes priority, even in accelerator builds
│              │  ├─ func_wrap_cpu[width,alignment](coords) forwards to func
│              │  └─ [[cpu|_elementwise_impl_cpu]](func_wrap_cpu, shape, CPU context)
│              │     │  Import: .backend.cpu → [[chain-cpu-export|backend/cpu/__init__.mojo]]
│              │     │  → backend/cpu/elementwise.mojo; all under max/mojo/max/algorithm/.
│              │     ├─ rank=1: 1D traversal; otherwise [[chain-cpu-nd|ND traversal]]
│              │     │  [512,4096]: distribute outer positions, vectorize channels.
│              │     ├─ [[chain-cpu-coord|func]][W](Coord(indices.canonicalize()))
│              │     │  → func_wrap_cpu → [RUN] [[green|on CPU workers]]
│              │     └─ [[chain-cpu-join|join CPU work]]; outer gather then checks its error slot
│              │        A recorded invalid ID becomes a descriptive CPU Error.
│              │
│              ├─ [[pink|PLUGIN]]: non-CPU + accelerator arch set + _handles_elementwise=True
│              │  └─ [[chain-plugin|MaxPluginForTarget]][context.target].elementwise_fn(
│              │     │     adapter, shape_list, context)
│              │     │  Hook contract: [[chain-plugin-hook|max/mojo/max/_plugin/_trait.mojo]].
│              │     │  Default flag=False; selected plugin must opt in.
│              │     └─ plugin traversal supplies IndexList coordinates
│              │        └─ [[chain-adapter|_CoordToIndexListAdapter.__call__]]
│              │           → func[W,A](Coord(indices)) → [RUN] [[green|on plugin's backend]]
│              │           Converts coordinate representation; gather math is the same.
│              │           Plugin owns its scheduling; shared GPU code below is skipped.
│              │
│              ├─ [[pink|GPU]]: is_gpu[target](), with no earlier route selected
│              │  └─ [[gpu|_elementwise_impl_gpu]](func, shape, GPU context)
│              │     │  Import: .backend.gpu → [[chain-gpu-export|backend/gpu/__init__.mojo]]
│              │     │  → backend/gpu/elementwise.mojo; under max/mojo/max/algorithm/.
│              │     │  [[green|HOST: select traversal and prepare the launch.]]
│              │     ├─ choose block/work sizes using target info and output shape
│              │     │  [[pink|A · Read target info → choose threads per block (B).]]
│              │     │  [[chain-hw-info|ctx.default_device_info]] comes from the context's compile target.
│              │     │  These are repository target records, not live utilization readings.
│              │     │  SOURCE · [[chain-cuda-targets|CUDA target records and architecture families]]
│              │     │  Field / meaning                       H100       B200
│              │     │  architecture                          sm_90a    sm_100a
│              │     │  sm_count: processing units            132       148
│              │     │  warp_size: threads per warp           32        32
│              │     │  threads_per_multiprocessor: limit/SM   2048      2048
│              │     │  max_registers_per_block: 32-bit regs   65536     65536
│              │     │  One block = a group of GPU threads; one grid = all launch blocks.
│              │     │  Each block executes on one SM; many blocks cover the output.
│              │     │  [[chain-launch-policy|This helper's default sizing rule]] uses registers_per_thread=255:
│              │     │    unrounded = 65536 // 255 = 257
│              │     │    H100: round down to whole warps → 257 - (257 % 32) = [[green|B=256]]
│              │     │    B200: explicit source special case → [[green|B=128]] (4 warps)
│              │     │  WHY: use a register-budget heuristic and whole warps; B200 has a tuned default.
│              │     │  255 is a sizing assumption, not measured registers used by this kernel.
│              │     │
│              │     │  [[pink|B · Count output work → choose number of blocks (G).]]
│              │     │  [[chain-visual-sizing|WHY FOUR? → SIMD width, unrolled groups and the H100 example]]
│              │     │  Sizing example: BF16/FP16 E, axis=0, H[512,4096], default defines.
│              │     │  [[chain-simd-width|SIMD width rule]]: target's 128 bits / 16 bits per value → W=8.
│              │     │  W means values per callback in ONE thread; warp_size counts threads.
│              │     │  length = 512 * 4096 = 2,097,152 output values (not all E rows).
│              │     │  P, tail = divmod(length, W) → P=262,144 packed groups, tail=0.
│              │     │  Each group covers 8 channels; 4096 / 8 = 512 groups per token.
│              │     │  [[chain-grid-count|Grid-stride formulas]] (ceildiv rounds up; clamp limits the result):
│              │     │    cap = sm_count * (threads_per_multiprocessor // B) * num_waves
│              │     │    G = clamp(ceildiv(P, B), 1, cap); default num_waves=32
│              │     │  num_waves is a grid-cap multiplier; it is not warp_size or W.
│              │     │  cap is a launch policy limit, not measured simultaneous residency.
│              │     │    H100 cap = 132 * (2048 // 256) * 32 = 33,792
│              │     │    B200 cap = 148 * (2048 // 128) * 32 = 75,776
│              │     │  [[green|512-token prefill]]:
│              │     │    H100: G=ceildiv(262144,256)=1024 → grid_dim=1024, block_dim=256
│              │     │    B200: G=ceildiv(262144,128)=2048 → grid_dim=2048, block_dim=128
│              │     │  Both are below cap; both launch 262,144 threads for these groups.
│              │     │  [[green|One-token decode]]: H[1,4096] → P=512 → H100 G=2; B200 G=4.
│              │     │  WHY shape matters: fewer tokens need fewer blocks; E is still [32000,4096].
│              │     │
│              │     │  [[pink|C · Connect those numbers to the actual gather callback.]]
│              │     │  H100 prefill, first pass (W=8, B=256):
│              │     │    block 0, thread 0   → group 0   → H[0,0:8]       ← E[IDs[0],0:8]
│              │     │    block 0, thread 255 → group 255 → H[0,2040:2048]
│              │     │    block 1, thread 0   → group 256 → H[0,2048:2056]
│              │     │    block 2, thread 0   → group 512 → H[1,0:8]       ← E[IDs[1],0:8]
│              │     │  Thread t in block b starts at group b*B+t, scalar offset (b*B+t)*W.
│              │     │  [[chain-gpu-call|Grid-stride loop]]: stride=B*G; next groups are separated by stride.
│              │     │  Default elems_per_thread=4 on NVIDIA (1 on other targets):
│              │     │    up to 4 packed groups per loop iteration, if those groups exist.
│              │     │  Here B*G=P: only the first group per thread is valid, so 8 values/thread.
│              │     │  If P exceeds the grid cap's coverage, threads revisit further groups.
│              │     │  Do NOT divide G by elems_per_thread in this grid-stride formula.
│              │     │
│              │     │  [[pink|D · Know when this example's launch numbers change.]]
│              │     │  Compile-time overrides: MOJO_ELEMENTWISE_BLOCK_SIZE,
│              │     │  MOJO_ELEMENTWISE_NUM_WAVES, MOJO_ELEMENTWISE_ELEMS_PER_THREAD.
│              │     │  Different dtype → different W; uneven rows/tails use narrower callbacks.
│              │     │  length=0 → no launch; length <= UInt32.MAX → 32-bit shape indexing.
│              │     │  [[chain-clc-flag|CLC work stealing defaults OFF]]; examples above use grid-stride.
│              │     │  [[chain-clc-choice|If enabled on SM100+]], rows/tiles select CLC or a small-work fallback:
│              │     │    B200 prefill: 512 packed groups/row >= 9; tiles=262144/(128*4)=512.
│              │     │    CLC then uses G=512, B=128; its grid formula includes the factor 4.
│              │     │    B200 one-token decode: tiles=1 → grid-stride fallback B=64, G=8.
│              │     │  SOURCE-derived arithmetic, not GPU timings or measured occupancy.
│              │     └─ choose grid-stride or eligible work-stealing implementation
│              │        │  Expand the grid-stride route here:
│              │        └─ [[chain-grid|_elementwise_impl_gpu_grid_stride]]
│              │           ├─ k = _GridStrideKernel(func, shape, iteration metadata)
│              │           │  k.func retains gather_elementwise_fn and its captures.
│              │           │  [[chain-visual-object|READ THE CODE → _GridStrideKernel.__call__ with inline explanations]]
│              │           │  [[pink|What exactly is k? A callable Mojo struct value built on the host.]]
│              │           │  [[chain-kernel-fields|_GridStrideKernel definition]] · [[chain-kernel-build|constructor call]]
│              │           │  It combines the traversal code with the data that code needs.
│              │           │  @fieldwise_init supplies a constructor for the five fields below.
│              │           │  Example continues with H100, BF16, IDs int64, H[512,4096].
│              │           │  Object sketch (named values for reading, not executable Mojo):
│              │           │
│              │           │    k : _GridStrideKernel specialized with
│              │           │      rank=2, shape_dtype=uint32, simd_width=8,
│              │           │      block_size=256, elems_per_thread=4,
│              │           │      handle_uneven_simd=False, trace_description="gather"
│              │           │      FuncType = compiler-inferred type of gather_elementwise_fn
│              │           │      shape_types = Coord's static/dynamic dimension types
│              │           │    ├─ func                 = gather_elementwise_fn + captures
│              │           │    ├─ shape                = [512,4096] (uint32 IndexList)
│              │           │    ├─ num_packed_elems     = 262144     (number of 8-value groups)
│              │           │    ├─ unpacked_tail_length = 0          (leftover scalar values)
│              │           │    └─ packed_region_length = 2097152    (scalar values in full groups)
│              │           │
│              │           │  Parameters above specialize code; the five fields carry runtime state.
│              │           │  G=1024 is passed separately to enqueue; k reads grid_dim.x on GPU.
│              │           │  [[chain-launch-branch|unswitch]] selects launch[False] because 4096 % 8 == 0.
│              │           │  That selects the version without uneven-row handling.
│              │           │
│              │           │  [[pink|What does k.func look like? The closure made in _gather_impl.]]
│              │           │  [[chain-closure|Source capture list]] (conceptual contents; not a physical layout dump):
│              │           │    k.func = gather_elementwise_fn[W,A](idx: Coord)
│              │           │    ├─ axis=Axis(0,2)       → choose vocabulary rows from rank-2 E
│              │           │    ├─ input_shape          = [32000,4096]
│              │           │    ├─ indices_shape        = [512]
│              │           │    ├─ output_shape         = [512,4096]
│              │           │    ├─ input_fn             → captures input tensor accessor for E
│              │           │    ├─ indices_fn           → captures indices accessor for IDs
│              │           │    ├─ output_fn            → captures output accessor for H
│              │           │    ├─ prefetch_fn          = _no_prefetch (has_prefetch=False)
│              │           │    └─ error_index_ptr      = None (GPU route)
│              │           │  dtype=BF16, indices_type=int64, target="gpu" specialize the body.
│              │           │  W and A are supplied by traversal when it calls this closure.
│              │           │  [[chain-accessors|Accessor closures]] carry access to buffers; they do not contain E's values.
│              │           │  For the ordinary dense example, think device pointers + layout metadata:
│              │           │    k → func → input_fn   → E_device[32000,4096]
│              │           │             indices_fn → IDs_device[512]
│              │           │             output_fn  → H_device[512,4096]
│              │           │  Actual accessors support fusion; the arrows show the unfused case.
│              │           │  WHY retain captures? GPU execution happens after host preparation;
│              │           │  the callback still needs the axis, shapes and correct tensor accessors.
│              │           │  Buffer lifetimes must cover GPU use; capturing an accessor is not a copy of E.
│              │           └─ [[chain-enqueue|ctx.enqueue_function]](k, grid_dim=..., block_dim=...)
│              │              │  [[pink|ENQUEUE: submit traversal plus the gather callback.]]
│              │              │  Here: ctx.enqueue_function(k, grid_dim=1024, block_dim=256).
│              │              │  [[chain-callable-enqueue|Callable-struct overload]] selects FuncType.__call__ as device entry
│              │              │  and passes host_args=(k,) to the launch argument pack.
│              │              │  The outer FuncType here is type_of(k); its .func field has the closure type.
│              │              │  k's launch state reaches the device entry; E's data stays in its buffer.
│              │              │  Creating k does not run k.func. The GPU entry later executes k.__call__().
│              │              │  One launch covers many output positions.
│              │              │  Enqueue return does not mean all GPU stores finished;
│              │              │  later consumers need the appropriate dependency.
│              │              │  [[chain-visual-dispatch|PDL DEPENDENCIES → launch attribute, predecessor wait and successor signal]]
│              │              ▼ [[green|GPU: run the submitted kernel after its dependencies.]]
│              │              [[chain-gpu-call|_GridStrideKernel.__call__]]
│              │              └─ thread/block indices → assigned output coordinate
│              │                 │  [[pink|Expand the grid-stride loop for one real output position.]]
│              │                 │  Use block_idx.x=10, thread_idx.x=16 (same H100 prefill).
│              │                 │  tid = 16 + 256*10 = 2576; stride = 256*1024 = 262144.
│              │                 │  Source loop: base_idx in range(tid, P, stride*4).
│              │                 │  First base_idx=2576; unrolled e=0,1,2,3 tries:
│              │                 │    e=0 → idx=2576           < P → run callback
│              │                 │    e=1 → idx=2576+262144    > P → skip (e=2,3 also skip)
│              │                 │  Next base_idx=2576+4*262144 exceeds P → loop ends.
│              │                 │  [[chain-unflatten|Unflatten scalar offset]]: idx*8=20608; divmod(20608,4096)=(5,128).
│              │                 │  Therefore self.func[8,8](Coord(5,128)) runs on this GPU thread.
│              │                 │  The second 8 is element_alignment; this is the evenly divided path.
│              │                 │  k.func = self.func = the captured gather_elementwise_fn value.
│              │                 │  Suppose IDs[5]=42; this call follows the shared [RUN] body below:
│              │                 │    indices_fn[1]([5]) → 42
│              │                 │    input_fn[8,8]([42,128]) → E[42,128:136] (8 trained values)
│              │                 │    output_fn[8,8]([5,128], values) → H[5,128:136]; return None.
│              │                 │  Coordinates/slices above are explanatory notation for Coord loads/stores.
│              │                 │  WHY grid-stride? If capped G cannot cover every group in one pass,
│              │                 │  the same threads process groups farther along by adding stride.
│              │                 │  Larger packed batch example: H[32768,4096] (across requests).
│              │                 │    P=16777216; H100 G=33792 (cap); stride=8650752.
│              │                 │    Thread tid=0 visits groups 0 and 8650752 in e=0 and e=1;
│              │                 │    those map to H[0,0:8] and H[16896,0:8]. No extra enqueue.
│              │                 └─ [[chain-gpu-coord|self.func]][W,A](idx) → [RUN] [[green|on GPU threads]]
│              │                    Traversal handles vector tails and alignment.
│              │
│              └─ Otherwise → CompilationTarget.unsupported_target_error(...)
│
└─ [RUN] — shared callback body, expanded once for the selected route above
   └─ [[chain-closure|gather_elementwise_fn]][W,A](idx)
      │  The immediate caller of the wrapper. On GPU this runs inside the
      │  submitted traversal kernel; it does not enqueue a kernel per position.
      └─ [[worker|gather_elementwise_fn_wrapper]][..., simd_width=W, element_alignment=A](
         │     ..., coords=idx, error_index_ptr)
         │  Example: idx=[5,128], W=4, IDs[5]=42 (illustrative width).
         ├─ form indices_index=[5]; indices_fn[1](indices_index) → ID 42
         │  [1] requests one ID lane; that ID selects the vocabulary row.
         ├─ normalize/check ID; build data_indices=[42,128]
         ├─ input_fn[W,A](data_indices) → E[42,128:132]
         └─ output_fn[W,A](coords,data) → H[5,128:132]
            The original output coordinate is preserved. Return: None.
            The backend supplies positions/width; captured gather state selects data.
