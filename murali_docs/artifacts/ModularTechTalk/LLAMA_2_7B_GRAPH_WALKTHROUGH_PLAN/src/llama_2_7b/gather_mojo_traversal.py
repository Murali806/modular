"""Source-adjacent gather coordinate, traversal and error-handling comments."""

LINKS = {
    'walk-elementwise': ('llama_functional', 'def elementwise['),
    'walk-cpu-coord': ('llama_elementwise_cpu', '            func[simd_width](Coord(indices.canonicalize()))'),
    'walk-gpu-coord': ('llama_elementwise_gpu', '                                self.func[Self.simd_width, alignment]('),
    'walk-slot': ('llama_gather', '        var error_index: Int = -1'),
    'walk-bounds': ('llama_gather', '                    error_index_ptr.value()[] = Int(data_index)'),
    'walk-report': ('llama_gather', '        # Check for bounds errors after elementwise'),
    'walk-assert': ('llama_gather', '            debug_assert[assert_mode="safe"]('),
    'walk-loop': ('llama_gather', '    # Get the indices of the index.'),
    'walk-scalar': ('llama_gather', '        # If we are gathering on the last dimension'),
    'walk-coord-export': ('llama_layout_coord', 'from std.utils.coord import ('),
    'walk-coord': ('mojo_coord', 'struct Coord['),
    'walk-dynamic': ('mojo_coord', 'comptime DynamicCoord['),
    'walk-value': ('mojo_coord', '    def value(self)', 'trait CoordLike('),
    'walk-replace': ('mojo_coord', '    def replace_dynamic['),
    'walk-optional': ('mojo_optional', 'struct OptionalReg['),
    'walk-unwrap': ('mojo_optional', '    def value(self)', 'struct OptionalReg['),
    'walk-origin': ('mojo_origin', 'comptime MutAnyOrigin ='),
    'walk-sync': ('mojo_cpu_parallel', 'def sync_parallelize['),
    'row-distribution': ('llama_elementwise_gpu', 'struct _GridStrideKernel['),
    'row-width': ('llama_gather', '    comptime target_simd_width =', 'def _gather_impl['),
    'dispatch-import': ('llama_gather', 'from max.algorithm import elementwise,'),
    'dispatch-backends': ('llama_functional', 'from .backend.cpu import ('),
    'dispatch-forward': ('llama_functional', '    _elementwise_impl[', 'def elementwise['),
    'dispatch-branches': ('llama_functional', '        comptime if is_cpu[target]():'),
    'dispatch-adapter': ('llama_functional', 'struct _CoordToIndexListAdapter['),
    'dispatch-cast': ('llama_device_context', '    def cast_if_cpu['),
    'dispatch-cpu-nd': ('llama_elementwise_cpu', 'def _elementwise_impl_cpu_nd['),
    'dispatch-gpu-launch': ('llama_elementwise_gpu', '        ctx.enqueue_function(', 'def _elementwise_impl_gpu_grid_stride['),
    'dispatch-gpu-call': ('llama_elementwise_gpu', '    def __call__(self):', 'struct _GridStrideKernel['),
}

READING_LINKS = {
    'dispatch-api-exports': '../../../../../../../max/mojo/max/algorithm/__init__.mojo',
    'dispatch-cpu-exports': '../../../../../../../max/mojo/max/algorithm/backend/cpu/__init__.mojo',
    'dispatch-gpu-exports': '../../../../../../../max/mojo/max/algorithm/backend/gpu/__init__.mojo',
    'dispatch-plugin': '../../../../../../../max/mojo/max/_plugin/_impl.mojo',
    'dispatch-plugin-hook': '../../../../../../../max/mojo/max/_plugin/_trait.mojo',
    'dispatch-target-tests': '../../../../../../../Mojo/stdlib/std/_gpu/host/info.mojo',
    'row-memory-guide': '../../driver_hardware/nvidia/memory_access_for_kernels.html#memory-map',
    'row-coalescing': 'https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/',
    'row-vectorization': 'https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/',
    'row-tma': 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/',
}

# Exact source lines, not line numbers, keep these cells beside their subjects.
CELLS = [
    (
        '            simd_width: Int, alignment: Int = 1',
        'row-copy', 'Why SIMD chunks instead of a whole-row DMA copy?',
        '''[[pink|Why read only SIMD-width elements at a time?]]
Why not the entire row of 4096 elements? Would a whole-row DMA gather
be more efficient?

SOURCE · [[row-distribution|GPU traversal]] · [[row-width|target-dependent SIMD width]]
GPU-LAB · the alternative mappings below are illustrative; no speedup measured.

[[row-memory-guide|Open: NVIDIA global/shared memory, transfers, coalescing and synchronization →]]

[[green|A whole-row copy is a sensible optimization to consider.]]
But simd_width describes the work of ONE callback invocation; many GPU
threads process those groups concurrently. It does not mean the GPU copies
four values, waits, then starts the next four. The current backend distributes
these groups across threads.

Assume a contiguous embedding table with FP16/BF16 values:

  IDs[5] = 42

  Logical operation:
      h[5, 0:4096] = E[42, 0:4096]

  Entire row:
      [[green|4096 elements x 2 bytes = 8192 bytes = 8 KiB]]

The question is how to distribute that 8 KiB copy across the hardware.

[[pink|Small SIMD groups can collectively copy the entire row.]]
For illustration, consider a specialized implementation using 256 threads,
with each thread copying four elements per iteration:

  One block cooperatively copies one selected row
  ─────────────────────────────────────────────────

  Iteration 0:
      Thread   0 → columns    0..3
      Thread   1 → columns    4..7
      Thread   2 → columns    8..11
          ...
      Thread 255 → columns 1020..1023

  Iteration 1: collectively copy columns 1024..2047
  Iteration 2: collectively copy columns 2048..3071
  Iteration 3: collectively copy columns 3072..4095

  [[green|256 threads x 4 elements x 4 iterations = 4096 elements]]

This is an illustrative mapping, not a claim about this checkout's exact
launch configuration. Adjacent threads accessing adjacent columns allows
the GPU to combine their requests into efficient memory transactions,
called coalescing. A small per-thread vector can therefore contribute
to a large, efficient transfer.
SOURCE · [[row-coalescing|NVIDIA: global-memory access and coalescing]] (online)

[[pink|Setting simd_width=4096 describes a different implementation from DMA.]]
It asks one callback to handle a logical vector containing the entire row.
That does not create one 8 KiB hardware load instruction. The compiler must
implement it using supported operations; a very large live vector can
increase register requirements, reduce the number of concurrently active
threads, or cause spilling. Modest vector widths balance instruction count
against those resource costs.
SOURCE · [[row-vectorization|NVIDIA: vectorized memory access and its tradeoffs]] (online)

  [[green|SIMD width]]
      How many values one callback handles together.

  [[green|Thread/block distribution]]
      How many callbacks can make progress concurrently.

  [[green|DMA transfer size]]
      How many bytes a copy operation asks a transfer engine to move.

[[pink|Your DMA proposal could avoid much of that per-thread work.]]
For example, NVIDIA Hopper's Tensor Memory Accelerator, or TMA, can move
large regions between global and shared memory, with a single thread
initiating the operation. It reduces per-element address calculation and
allows other work to overlap the transfer.
SOURCE · [[row-tma|NVIDIA: Hopper Tensor Memory Accelerator]] (online)

For this embedding, a possible TMA design would look like:

  Read token ID: IDs[5] = 42
             │
             ▼
  Describe selected row E[42,:]
             │
             ▼
  TMA: global embedding memory → shared-memory row
             │
             ▼
  Wait for transfer completion
             │
             ├─ consume row inside this kernel
             │
             └─ or copy/store it to global output h[5,:]

That diagram is a proposed design. For a standalone gather whose result
must be written to another global-memory buffer, staging through shared
memory introduces another stage and synchronization. If a following
computation can consume the row directly in shared memory, the tradeoff
can become more attractive.

[[green|Whether it wins requires measuring the complete path]], including setup
and waiting, not just the bulk transfer. This assessment follows from TMA's
transfer and synchronization model; it is not a measured result here.
SOURCE · [[row-tma|NVIDIA: TMA transfers and synchronization]] (online)

[[pink|The existing gather uses a general coordinate-based implementation.]]
It supports different axes and shapes, chooses a target-dependent SIMD
width, and delegates scheduling to elementwise. Its worker then calls the
supplied input/output accessors. It does not implement the specialized
row-DMA design above.
SOURCE · [[impl|_gather_impl]] · [[worker|gather_elementwise_fn_wrapper]]

For this Llama embedding, the useful comparison would be:

  Existing gather  |  Cooperative whole-row copy  |  Hardware bulk copy

Your proposed specialization may improve performance; the small SIMD
width alone does not establish that the existing implementation is inefficient.
''',
    ),
    (
        '            simd_width: Int, alignment: Int = 1',
        'elementwise', 'Why elementwise? SIMD width and alignment',
        '''[[pink|Why is gather_elementwise_fn called elementwise?]]
SOURCE · [[walk-elementwise|elementwise]] · [[api-captures|gather_elementwise_fn]]

Gather selects rows, but this implementation produces the output by visiting
its coordinates. Each callback computes one output scalar or a SIMD group.
The traversal decides which coordinates to visit; gather decides where each
group's input values come from.

  [[green|E: 32000 x 4096]]       IDs: 512 entries        h: 512 x 4096
  trained embeddings       IDs[5] = 42            output embeddings
            │                   │                         ▲
            └── read E[42,c] ◄───┘ ─── write h[5,c] ───────┘

  For one scalar: [[green|h]][t,c] = [[green|E]][IDs[t],c]
  t selects an entry in IDs; c selects a component of its embedding vector.
  Different output coordinates can reuse the same input row.

[[pink|Elementwise describes the output traversal, not identical input indices.]]
Unlike a pointwise h[t,c] = f(E[t,c]), gather remaps the row via IDs[t].
There is no dot product, reduction, or matrix multiplication in this copy.
The generic traversal already handles CPU parallelism or GPU scheduling,
SIMD widths and boundary cases. Gather supplies the coordinate remapping.

[[pink|simd_width is how many adjacent data values this call handles.]]
An illustrative width of 4, starting at idx=[5,128]:

  indices_fn[1]([5]) ──► one ID: 42
                             │
  input_fn[4,alignment]([42,128])
      │  E[42,128]  E[42,129]  E[42,130]  E[42,131]
      ▼
  output_fn[4,alignment]([5,128], data)
         h[5,128]   h[5,129]   h[5,130]   h[5,131]

The four values above are four SIMD lanes, not four dimensions.
coords.rank is still 2. Width 4 is an example, not a measured Llama setting.
The backend specializes this parameter and may use scalar calls for tails.
On a GPU, one worker can handle multiple values; the name does not imply
one GPU thread per scalar or a separate kernel launch per output value.
SOURCE · [[api-indices|read one ID]] · [[api-read-store|load and store the data group]]

[[pink|Why does alignment default to 1?]]
It is a compile-time alignment factor passed to the tensor accessors as
element_alignment=alignment. A factor of 1 is the conservative default;
the traversal may supply a stronger guarantee. It is not the SIMD width,
a byte address, or a request to realign/copy the tensor.
SOURCE · [[walk-gpu-coord|backend supplies width and alignment]]

[[pink|Why is a last-axis gather forced to width 1?]]
This implementation vectorizes the innermost output dimension. With the
gather axis last, adjacent outputs may select unrelated input locations:

  input: [2,5]    IDs=[4,0,2]    axis=1    output: [2,3]
  h[0,0]=input[0,4]   h[0,1]=input[0,0]   h[0,2]=input[0,2]
                not one contiguous three-value input load

For Llama axis=0, the contiguous 4096-component dimension remains last,
so SIMD copies along that dimension are eligible in this path.
SOURCE · [[walk-scalar|scalar-versus-vector dispatch]]

@inline(.always) requests that the compiler fold this small callback into
its caller, avoiding a separate call boundary. It does not itself launch
GPU work or choose the number of threads.
''',
    ),
    (
        '    error_index_ptr: OptionalReg[MutPointer[Int, MutAnyOrigin]] = None,',
        'errors', 'Optional pointer and CPU/GPU error handling',
        '''[[pink|What is error_index_ptr, and how does an invalid ID become an error?]]
SOURCE · [[walk-slot|create error slot]] · [[walk-bounds|write invalid index]]

  OptionalReg[ MutPointer[ Int, MutAnyOrigin ] ] = None
  └ optional   └ pointer   └ pointee   └ origin    └ default: absent

  [[green|OptionalReg]]   Holds either no value or a small register-passable value.
  [[green|MutPointer]]    Holds the address of writable storage; it does not own it.
  [[green|Int]]           The pointed-to slot stores the original invalid index.
  [[green|MutAnyOrigin]]  Mutable origin that may refer to any memory value.
                This does not allocate storage or make a pointer GPU-safe.
  [[green|None]]          No pointer supplied. It is not a pointer to an Int(-1).

SOURCE · [[walk-optional|OptionalReg definition]] · [[walk-origin|MutAnyOrigin definition]]

[[pink|1 · _gather_impl creates the CPU reporting slot before traversal.]]

  _gather_impl stack                 callback's captured value
  ┌───────────────────┐             ┌──────────────────────────┐
  │ error_index = -1  │ ◄─────────── │ optional pointer to slot │
  └───────────────────┘             └──────────────────────────┘
        owns the Int                   copies the pointer value

The CPU branch wraps MutPointer(..., to=error_index) in OptionalReg.
The closure captures that optional pointer. Each callback can write to
the same slot; copying the pointer does not create a separate error Int.
On GPU, the optional stays None and the CPU-only writes are compiled out.

[[pink|2 · The worker reads an ID, normalizes negatives, then checks bounds.]]
For E[32000,4096], the allowed normalized row is 0 through 31999:

  original ID    normalized row    CPU result
  ───────────    ──────────────    ──────────────────────────────────
       42              42         load E[42,c], store h[t,c]
       -1           31999         valid: select the last row
    32000           32000         store 32000 in error slot; return
   -32001              -1         store -32001 in error slot; return

Here -1 in the slot means no error was recorded; -1 as an input ID is
valid for this nonempty axis. The worker records the ORIGINAL bad ID,
not its normalized value. That preserves what the caller supplied.

[[pink|Read this assignment from left to right:]]

  error_index_ptr.value()[] = Int(data_index)
         │         │    │          │
         │         │    │          └ original ID converted to Int
         │         │    └ dereference pointer: write into the Int slot
         │         └ unwrap optional: obtain its pointer
         └ optional pointer copied into the callback

.value() assumes a present value in this path; it does not allocate one
or substitute a default. Calling the CPU worker directly with None is
not safe if an invalid index reaches this assignment. The normal CPU
_gather_impl caller supplies the pointer before starting the traversal.
SOURCE · [[walk-unwrap|OptionalReg.value delegates to unsafe_value]]

[[pink|3 · Return now; raise the detailed CPU Error after traversal.]]

  callback detects bad ID
  └─ record ID in shared slot
     └─ return from THIS callback before input load / output store
        ... other output work can still run ...
        └─ CPU traversal joins its workers
           └─ _gather_impl checks error_index != -1
              └─ raise Error("gather index 32000 is out of bounds
                              for axis 0 with size 32000")

The callback signature has no raises. The separate slot lets the outer
raising function report the error after CPU work completes. The CPU
sync_parallelize path waits for its workers, keeping the local slot alive.
The early return does not cancel the entire gather. Do not use the output
as a completed result on failure; some output positions may be unwritten.
This shared slot is not an atomic first-error log. Multiple bad indices
do not provide a guaranteed earliest index or an ordered error history.
SOURCE · [[walk-sync|synchronous CPU join]] · [[walk-report|outer Error construction]]

[[pink|GPU path: assertion/trap instead of the CPU reporting slot.]]

  GPU worker → normalize ID → debug_assert[assert_mode="safe"](...)
                             ├─ in range: continue load/store
                             └─ out of range: assertion/trap path

The source's GPU check asks for CPU execution for more detailed checking.
It does not write this CPU stack pointer or generate the detailed CPU
Error above. This describes the source, not an observed GPU execution.
SOURCE · [[walk-assert|safe-mode bounds assertion]]
''',
    ),
    (
        '            gather_elementwise_fn_wrapper[',
        'caller', 'Who calls gather_elementwise_fn_wrapper?',
        '''[[pink|Who calls gather_elementwise_fn_wrapper?]]
SOURCE · call order for the registered Llama embedding gather:

  [[registered|Gather.execute]]
  └─ [[callback|gather(callback overload)]]
     └─ [[impl|_gather_impl]]
        ├─ create gather_elementwise_fn closure with captured inputs
        └─ [[walk-elementwise|elementwise]](gather_elementwise_fn, Coord(output_shape), context)
           └─ [[dispatch|_elementwise_impl]]: select target backend
              ├─ CPU: [[cpu|_elementwise_impl_cpu]] → parallel/SIMD traversal
              ├─ GPU: [[gpu|_elementwise_impl_gpu]] → GPU traversal
              └─ accelerator plugin branch, if it handles elementwise
                    │
                    ▼ callback invocation for an output position
                 [[api-captures|gather_elementwise_fn]][W,A](idx)
                 └─ [[worker|gather_elementwise_fn_wrapper]][..., simd_width=W,
                       element_alignment=A](..., coords=idx, error_index_ptr)
                    ├─ indices_fn[1](indices_index) → selected input row
                    ├─ input_fn[W,A](data_indices) → W embedding values
                    └─ output_fn[W,A](coords,data) → write W output values

[[green|The immediate caller is gather_elementwise_fn.]]
The traversal invokes that closure through its func/body machinery.
The small backend adapters preserve this flow even when they translate
between IndexList and Coord. W is SIMD width; A is alignment factor.

Example: idx=[5,128], W=4, IDs[5]=42
  wrapper receives coords=[5,128]
  reads E[42,128:132] → writes h[5,128:132]

These are logical source calls. Inlining may combine their instructions;
each wrapper call is not another GPU launch or a Python call.
''',
    ),
    (
        '            gather_elementwise_fn_wrapper[',
        'dispatch', 'elementwise: folders, inputs and CPU/plugin/GPU dispatch',
        '''[[pink|Where do elementwise and _elementwise_impl live, and how do they choose a backend?]]
SOURCE · [[walk-elementwise|elementwise]] · [[dispatch|_elementwise_impl]]
This explains the checked-out source. The examples illustrate its control
flow; they are not captured compiler output or measured GPU execution.

[[pink|1 · Read the folder structure from the repository root.]]

  modular/                              repository root
  └─ max/                               MAX project
     ├─ python/max/                     Python orchestration and graph APIs
     │    └─ nn/embedding.py            builds ops.gather(weight, IDs, axis=0)
     │
     ├─ kernels/src/                    model-operation implementations in Mojo
     │    ├─ graph_compiler/builtin_kernels/gather_scatter.mojo
     │    │    └─ Gather.execute        registered graph-op entry and accessors
     │    └─ nn/gather_scatter.mojo
     │         ├─ gather                accepts the accessors/callbacks
     │         ├─ _gather_impl          prepares the gather body and work shape
     │         └─ gather_elementwise_fn_wrapper
     │              └─ gather-specific coordinate math, loads and stores
     │
     └─ mojo/                           source root for MAX's Mojo package
          └─ max/                       import name: max
             ├─ algorithm/              reusable data-parallel algorithms
             │    ├─ __init__.mojo      exports elementwise to max.algorithm
             │    ├─ functional.mojo
             │    │    ├─ elementwise   public entry point
             │    │    └─ _elementwise_impl
             │    │         └─ common target dispatcher
             │    └─ backend/           execution-specific implementations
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
             └─ _plugin/                target-specific MAX plugin hooks

[[green|kernels/src/nn answers WHAT to compute; mojo/max/algorithm answers HOW to traverse it.]]
The gather worker maps an output position to an input position. The reusable
algorithm supplies positions and execution policy on the selected backend.
The Python and Mojo packages both use the name max, in their own languages;
this Mojo import does not invoke Python's max package.

[[pink|2 · The import follows package exports; it does not execute the gather.]]

  max/kernels/src/nn/gather_scatter.mojo
  └─ [[dispatch-import|from max.algorithm import elementwise, ...]]
     └─ [[dispatch-api-exports|max/mojo/max/algorithm/__init__.mojo]]
        └─ from .functional import (elementwise, ...)
           └─ [[walk-elementwise|max/mojo/max/algorithm/functional.mojo]]
              └─ def elementwise[...](...)

Here .functional means the functional.mojo module in the same package.
The leading underscore in _elementwise_impl marks an internal helper by
naming convention. It is not a separate compiler pass or another package.

  functional.mojo imports its backends via package exports:
  ├─ from .backend.cpu import _elementwise_impl_cpu
  │    └─ [[dispatch-cpu-exports|backend/cpu/__init__.mojo]] → cpu/elementwise.mojo
  └─ from .backend.gpu import _elementwise_impl_gpu
       └─ [[dispatch-gpu-exports|backend/gpu/__init__.mojo]] → gpu/elementwise.mojo

SOURCE · [[dispatch-backends|backend imports in functional.mojo]]
The __init__.mojo links open repository files; function links open the
complete pinned files in the offline source viewer.

[[pink|3 · What exactly does _gather_impl pass to elementwise?]]

  elementwise[simd_width=W, target=target, _trace_description="gather"](
      gather_elementwise_fn,   # func: the closure to invoke at each position
      Coord(output_shape),     # shape: extent of the OUTPUT iteration space
      context,                 # runtime execution context
  )

  Compile-time inputs [...]          Runtime arguments (...)
  ─────────────────────────          ──────────────────────────────────────
  simd_width: requested vector width func: callback + captured gather state
  target: e.g. "cpu" or "gpu"         shape: e.g. [512,4096]
  trace description: "gather"         context: execution/queue handle
  FuncType: inferred callback type

For Llama, axis=0 and output_shape=[512,4096]. _gather_impl uses its
target-dependent SIMD width because axis is not the last input dimension.
Other gather axes may take the scalar-width branch.
SOURCE · [[row-width|width selection]] · [[walk-scalar|call to elementwise]]

[[green|elementwise schedules a callback over a coordinate space.]]
It does not decide which vocabulary row belongs to a token. That information
lives in the captured gather accessors, axis and shapes.
The public entry forwards the same body, shape and context:

  [[walk-elementwise|elementwise]]
  └─ [[dispatch-forward|_elementwise_impl]][W, target=target, trace_description="gather"](
         func, shape, context)

It has no tensor return value; the callback's output_fn writes into the
already-supplied output storage. The raises annotation permits errors
from setup/dispatch to propagate to its caller.

[[pink|4 · Where does target come from?]]

  [[registered|Gather.execute]][target: StaticString, ...]
  └─ gather[..., target=target](...)
     └─ _gather_impl[..., target=target](...)
        └─ elementwise[..., target=target](...)
           └─ _elementwise_impl[..., target=target](...)

The registered entry receives this parameter during specialization for the
operation's selected target. These helpers forward it. Creating the closure
does not choose the device, and finding a GPU on the machine does not force
every operation onto it.

  [[green|target]]          compile-time device-kind label used for dispatch
  [[green|context.target]]  richer compile-time CompilationTarget associated with
                  the DeviceContext type; used for plugin/hardware selection
  [[green|context]]         runtime value holding the execution context/handle

In this checkout the helper predicates literally test:
  is_cpu[target]() → target == "cpu"
  is_gpu[target]() → target == "gpu"

These labels are not GPU ordinals such as GPU 0, or CUDA architecture names.
The predicates here do not treat the string "cuda" as synonymous with "gpu".
SOURCE · [[dispatch-target-tests|actual is_cpu / is_gpu definitions]]

[[pink|5 · _elementwise_impl checks CPU, then plugin, then GPU.]]

  [[dispatch|_elementwise_impl]](func, shape, context0)
  ├─ context = [[dispatch-cast|context0.cast_if_cpu]][target]()
  │    └─ produce the appropriate typed context view for the CPU label
  │       or preserve the non-CPU view; this is not a tensor-data copy
  ├─ prepare trace description: shape + SIMD width + operation name
  └─ [[dispatch-branches|comptime dispatch chain]]
       │
       ├─ 1. is_cpu[target]()?
       │      YES → _elementwise_impl_cpu(...)
       │      CPU takes priority even in an accelerator-enabled build.
       │
       ├─ 2. Otherwise, accelerator architecture configured AND
       │      MaxPluginForTarget[context.target]._handles_elementwise?
       │      YES → plugin.elementwise_fn(...); return
       │
       ├─ 3. Otherwise, is_gpu[target]()?
       │      YES → _elementwise_impl_gpu(...)
       │
       └─ 4. Otherwise → CompilationTarget.unsupported_target_error(...)

This is the selection order, not three backends run in succession.
The callback never repeats this CPU/GPU selection for every output element.
The comptime chain chooses the implementation for a specialization; actual
shapes, positions and tensor data are processed when that code executes.
The context helpers require compatible targets; this is not an automatic
copy-to-another-device or a try-GPU-then-fall-back-on-error mechanism.

  Example conditions                  Selected path
  ──────────────────────────────────  ──────────────────────────────
  target="cpu"                        CPU, without consulting plugin
  target="gpu", plugin hook disabled  shared GPU backend
  non-CPU + eligible plugin hook      plugin handles elementwise
  no applicable branch               unsupported-target diagnostic

[[pink|6 · CPU: traversal calls the closure directly on CPU workers.]]
File: max/mojo/max/algorithm/backend/cpu/elementwise.mojo

  _elementwise_impl
  └─ create func_wrap_cpu[width,alignment](coords)
     └─ [[cpu|_elementwise_impl_cpu]](func_wrap_cpu, shape, CPU context)
        ├─ shape.rank == 1 → 1D traversal
        └─ otherwise → [[dispatch-cpu-nd|_elementwise_impl_cpu_nd]]
           └─ for shape=[512,4096]: distribute outer positions;
              vectorize the innermost 4096-component dimension
              └─ [[walk-cpu-coord|func]][width](Coord(indices.canonicalize()))
                 └─ func_wrap_cpu → original gather_elementwise_fn
                    └─ gather_elementwise_fn_wrapper

At the bottom, idx might be [5,128]. The wrapper reads IDs[5], chooses
E[IDs[5],128:128+W], then stores that group into h[5,128:128+W].
CPU traversal joins its worker tasks before returning, so the outer gather
can inspect its CPU error slot after completion.
SOURCE · [[walk-sync|sync_parallelize: wait for CPU work to complete]]

[[pink|7 · GPU: the host launches traversal; GPU threads invoke the closure.]]
File: max/mojo/max/algorithm/backend/gpu/elementwise.mojo

  HOST / LAUNCH SIDE
  [[gpu|_elementwise_impl_gpu]](func, shape, GPU context)
  ├─ choose block/work distribution using target info and shape
  ├─ choose grid-stride or eligible work-stealing implementation
  └─ example grid-stride route
     ├─ construct _GridStrideKernel carrying func and iteration metadata
     └─ [[dispatch-gpu-launch|ctx.enqueue_function]](k, grid_dim=..., block_dim=...)
                      │
                      ▼ GPU execution, after the launch dependencies
  GPU THREAD SIDE
  [[dispatch-gpu-call|_GridStrideKernel.__call__]]
  └─ derive work index → derive output coordinate
     └─ [[walk-gpu-coord|self.func]][W,A](Coord(start_indices...))
        └─ gather_elementwise_fn[W,A](idx)
           └─ gather_elementwise_fn_wrapper[..., simd_width=W,
                 element_alignment=A](..., coords=idx, error_index_ptr)
              └─ index lookup → data load → output store

The launch covers many callback invocations. One callback invocation is
not another GPU launch. Enqueueing GPU work does not imply a device-wide
wait before returning; later consumers need the appropriate dependency.

[[pink|8 · The plugin route overrides elementwise when its hook opts in.]]

  [[dispatch-plugin|MaxPluginForTarget]][context.target]
  └─ selected target's MAX hook type
     └─ [[dispatch-plugin-hook|_handles_elementwise]] must be True for this branch
        └─ plugin.elementwise_fn[shape.rank, W](adapter, shape_list, context)
           └─ plugin traversal invokes adapter with IndexList coordinates
              └─ [[dispatch-adapter|_CoordToIndexListAdapter.__call__]]
                 └─ func[width,alignment](Coord(indices))
                    └─ original gather_elementwise_fn → gather worker

The adapter lets the plugin's IndexList-based interface call the Coord-based
gather closure. It changes the coordinate representation, not which row's
embedding values are selected. The default hook flag is False; a selected
plugin must provide the opt-in behavior for this route to run.

[[green|Across the routes, func is the same logical gather body.]]
The backend supplies WHERE and HOW WIDE to execute it. Its captured
accessors and shapes supply WHAT to load/store for that output position.
For idx=[5,128] and IDs[5]=42, the gather mapping is still row 42 → row 5.
''',
    ),
    (
        '    coords: Coord,',
        'coords', 'What is Coord, and where does coords come from?',
        '''[[pink|coords: Coord — a position within the output tensor.]]
SOURCE · [[walk-coord|Coord definition]] · [[walk-coord-export|layout.coord re-export]]

Coord is a tuple-like Mojo type for coordinate components. Its component
types and rank are known at compile time; component values can be runtime
integers or compile-time integers. This gather path uses flat coordinates.
It carries a few numbers, not the tensor buffer or the embedding values.

  h has shape [512,4096]      coords = [5,128]
              │                       │
              └ extents               ├ 5: output row / token position
                512 rows              └ 128: embedding component
                4096 columns

  [[green|coords.rank = 2]]
  IDs[5] = 42                 the selected vocabulary row
  h[5,128] = E[42,128]        the actual data copy

[[pink|Shape and position can use the SAME Coord type, with different roles.]]

  _gather_impl
  └─ Coord(output_shape) = [512,4096]  ← traversal extents
     └─ elementwise backend chooses work positions
        └─ func[W,A](Coord(position))  ← e.g. [5,128]
           └─ gather_elementwise_fn(idx)
              └─ wrapper(..., coords=idx)

On CPU, the ND traversal builds row coordinates, vectorizes the innermost
dimension and calls func with Coord(indices.canonicalize()). On GPU,
the backend derives starting coordinates from its work indices and shape,
then calls its stored func with Coord(start_indices.canonicalize()).
SOURCE · [[walk-cpu-coord|CPU coordinate creation]] · [[walk-gpu-coord|GPU coordinate creation]]

The wrapper does not invent coords; it receives the backend's position.
For width 4, [5,128] denotes the first value of the group at columns
128..131. The coordinate still contains two components, not four.
The declaration coords: Coord permits the compatible specialized Coord
type inferred from the caller; it does not allocate a new output tensor.
''',
    ),
    (
        '    var indices_index = DynamicCoord[.int64, indices_shape.size]()',
        'index-loop', 'DynamicCoord and the compile-time coordinate loops',
        '''[[pink|DynamicCoord: build the coordinate used to read the IDs tensor.]]
SOURCE · [[walk-dynamic|DynamicCoord alias]] · [[walk-loop|the gather coordinate loop]]

  var indices_index = DynamicCoord[.int64, indices_shape.size]()
      │                            │      │                  │
      │                            │      │                  └ construct it
      │                            │      └ number of coordinate components
      │                            └ each component is a signed 64-bit scalar
      └ local mutable value, filled by the loop below

For IDs.shape=[512], indices_shape.size is 1, NOT 512.
DynamicCoord[.int64,1] is a Coord with ONE runtime Int64 component.
For IDs.shape=[2,3], it has TWO components, NOT six.
Its size/rank is fixed at specialization; "dynamic" describes the values.
The alias expands to Coord with size copies of Scalar[dtype] as its types.
It does not allocate another IDs tensor, read an ID, or resize a list.

[[pink|Why use a dynamic coordinate here?]]
Which token position is being handled changes with each callback.
The worker needs writable runtime slots for the extracted position, and
indices_fn expects a Coord. A statically fixed coordinate value would
not represent every output position in the traversal.

  output coordinate       coordinate inside IDs       ID value
       [5,128]    ─────►         [5]          ─────►      42
       coords                 indices_index           data_index
                                 │
                                 └ indices_fn[1]([5]) reads IDs[5]

[[pink|The loop extracts the middle coordinate chunk.]]
Gather replaces ONE input axis with ALL the indices tensor's dimensions:

  output coordinates = [input prefix | indices coordinates | input suffix]
                                      ▲ starts at axis

  Conceptual result: indices_index = coords[axis : axis + indices_rank]
  This slice is an explanation, not the actual Mojo implementation.

Exact source, with the roles highlighted:

  [[pink|comptime for]] i in range(indices_shape.size):
      [[pink|comptime for]] j in range(coords.rank):
          [[pink|if]] j == i + Int(axis):
              [[green|indices_index.replace_dynamic]][i](Int64(coords[j].value()))

  i   destination component in indices_index: 0 .. indices_rank-1
  j   candidate component in coords:           0 .. output_rank-1
  axis shifts destination component i to source component axis+i.

[[pink|Llama example:]] axis=0, indices_rank=1, output_rank=2, coords=[5,128].

  i   j    j == i + axis?       action
  ─   ─    ─────────────       ─────────────────────────────────────
  0   0       0 == 0: yes      indices_index[0] receives coords[0]=5
  0   1       1 == 0: no       do not copy 128 (embedding component)

  result [5] → IDs[5]=42 → input coordinate [42,128]

[[pink|Why two comptime loops instead of a runtime-selected subscript?]]
Why not simply write coords[i + Int(axis)]?
Inside this helper, axis is an ordinary Axis argument. Directly selecting
a Coord component with a runtime subscript would force the register-style
coordinate through memory, as the source comment explains. Each comptime
loop expands its small set of rank positions at specialization, so i and j
are fixed subscript choices. The ordinary if selects the matching choice.

For this rank-1/rank-2 example, the expansion is conceptually:

  if 0 == 0 + Int(axis):
      indices_index.replace_dynamic[0](Int64(coords[0].value()))
  if 1 == 0 + Int(axis):
      indices_index.replace_dynamic[0](Int64(coords[1].value()))

It expands TWO rank choices, not 512 token iterations or 4096 columns.
Traversal over tokens/columns belongs to elementwise. If inlining exposes
axis=0 as a constant, optimization may fold away the irrelevant branch.
This expansion is explanatory; it is not captured compiler IR.

[[pink|Break down the assignment.]]

  coords[j]                    choose component j with a static subscript
       .value()                extract that component's scalar value
  Int64(...)                   convert to the destination's signed 64 bits
  replace_dynamic[i](...)      overwrite dynamic component i in place

replace_dynamic requires a flat Coord, a valid compile-time position,
an already-dynamic destination component and the SAME scalar dtype.
The explicit Int64 conversion satisfies that dtype requirement. It does
not convert an output coordinate into a token ID; indices_fn does the read.
The square brackets on replace_dynamic select a compile-time position;
the parentheses pass the runtime value to store at that position.
SOURCE · [[walk-value|CoordLike.value contract]] · [[walk-replace|replace_dynamic checks and assignment]]

[[pink|A rank-2 indices example shows why more than one component is needed.]]

  input_shape=[2,5,4]    indices_shape=[2,3]    axis=1
  output_shape=[2,2,3,4]
  coords=[1,0,2,3]
          │ └─┬─┘ │
        prefix │ suffix
               └ indices coordinate [0,2]

  i=0 → choose j=1 → indices_index[0]=0
  i=1 → choose j=2 → indices_index[1]=2

  if IDs[0,2]=4: output[1,0,2,3] = input[1,4,3]

For scalar/rank-0 indices, this coordinate has zero components and the
outer loop has zero iterations; indices_fn then reads the scalar ID.
''',
    ),
]


def marker(slug):
    return 'GATHERWALK' + slug.replace('-', '').upper()


INLINE_NOTES = {}
for line, slug, title, text in CELLS:
    INLINE_NOTES.setdefault(line, []).append(
        (slug, title, marker(slug) + 'START\n' + text + '\n' + marker(slug) + 'END')
    )
