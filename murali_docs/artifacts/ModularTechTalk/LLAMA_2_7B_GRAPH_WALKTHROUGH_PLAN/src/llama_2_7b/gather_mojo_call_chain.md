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

[[registered|Gather.execute]][target, _trace_name, axis](output, input, indices, ...)
│  FILE: max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo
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
│              │     └─ choose grid-stride or eligible work-stealing implementation
│              │        │  Expand the grid-stride route here:
│              │        └─ [[chain-grid|_elementwise_impl_gpu_grid_stride]]
│              │           ├─ k = _GridStrideKernel(func, shape, iteration metadata)
│              │           │  k.func retains gather_elementwise_fn and its captures.
│              │           └─ [[chain-enqueue|ctx.enqueue_function]](k, grid_dim=..., block_dim=...)
│              │              │  [[pink|ENQUEUE: submit traversal plus the gather callback.]]
│              │              │  One launch covers many output positions.
│              │              │  Enqueue return does not mean all GPU stores finished;
│              │              │  later consumers need the appropriate dependency.
│              │              ▼ [[green|GPU: run the submitted kernel after its dependencies.]]
│              │              [[chain-gpu-call|_GridStrideKernel.__call__]]
│              │              └─ thread/block indices → assigned output coordinate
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
