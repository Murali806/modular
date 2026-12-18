"""The registered mo.gather bridge, between the Python op and the Mojo worker."""

from gather_file_walkthrough import REFERENCES
from gather_mojo_kernel import LINKS as KERNEL_LINKS, annotated_listing


ALIAS = 'reg_gather_scatter'
LINKS = REFERENCES | KERNEL_LINKS | {
    'registration-api': ('registration_api', 'def register('),
    'shape-api': ('registration_api', 'def register_shape_function('),
    'resolution': ('mo_map', '      MOGG::getMojoKernelAdaptor(registry, op);'),
    'fused-aliases': ('gather_tensor_access', 'comptime _FusedInputTensor ='),
    'tensor-view': ('gather_tensor_access', 'struct ManagedTensorSlice['),
    'lambda-load': ('gather_tensor_access', '    def _lambda_load['),
    'fused-load': ('gather_tensor_access', '    def _fused_load['),
    'lambda-store': ('gather_tensor_access', '    def _lambda_store['),
    'tile-view': ('gather_tensor_access', '    def to_tile_tensor['),
    'gpu-kernel': ('llama_elementwise_gpu', 'struct _GridStrideKernel['),
    'gpu-kernel-call': ('llama_elementwise_gpu', '    def __call__(self):',
                        'struct _GridStrideKernel['),
    'gpu-enqueue': ('llama_elementwise_gpu', '        ctx.enqueue_function(',
                    'def _elementwise_impl_gpu_grid_stride['),
    'materialization': ('mojo_materialization', "Mojo's compile-time metaprogramming"),
    'materialize': ('mojo_materialize', 'def materialize['),
    'copyable': ('mojo_copyable', 'trait ImplicitlyCopyable('),
}

INTRO = """SOURCE · the ordinary mo.gather registration used for embedding.
The Gather and gather_shape_fn definitions below are copied in source order;
their API docstrings, imports and unrelated operations are omitted.
Source links open the complete file, including the omitted lines.

Python ops.gather(E, IDs, axis=0)       records a graph operation
               │ compiler resolves mo.gather
               ▼
Gather.execute                        adapts tensor access to callbacks
               │ gather(..., input_fn=..., indices_fn=..., output_fn=...)
               ▼
nn.gather_scatter.gather               supplies iteration + coordinate math

The [[imports|imports]] bring Axis, gather and gather_shape from nn.gather_scatter.
FusedInputTensor/FusedOutputTensor are aliases imported from extensibility.
This is source inspection, not evidence of a measured GPU launch or fusion.
"""

OPENING_CELL = """When does the GPU work get enqueued?
Registration and graph compilation prepare and specialize this implementation.
They do not submit the gather kernel for every request.

At model execution, Gather.execute prepares the callbacks, then:

HOST: compiled model reaches the embedding gather
└─ [[execute|Gather.execute(...)]]  prepare input_fn, indices_fn, output_fn
   └─ [[impl|_gather_impl(...)]]
      └─ [[dispatch|elementwise(...)]]
         └─ [[gpu|_elementwise_impl_gpu(...)]]
            ├─ create [[gpu-kernel|k = _GridStrideKernel(...)]], carrying the callback
            └─ [[pink|ctx.enqueue_function(k, grid_dim=num_blocks, block_dim=block_size)]] [[gpu-enqueue|↗ source]]
                                                   ▲ GPU WORK IS SUBMITTED HERE

GPU stream, after submission:
  [[gpu-kernel-call|k.__call__()]] → gather callback for assigned output coordinates
       ├─ [[green|indices_fn]] reads token ID
       ├─ [[green|input_fn]]   reads E[token_id,c]
       └─ [[green|output_fn]]  stores h[t,c]

The three callbacks are used by the launched kernel; they are not three
separate launches. For Llama, E[32000,4096] and IDs[N] produce h[N,4096].
enqueue submits asynchronous GPU work; submission can return before h is ready.
"""

AXIS_NOTES = {
    '        axis: Int,': [
        ('axis-materialization', 'materialization', """Can you expand a bit more on materialization?
SOURCE · [[materialization|Mojo manual]] · [[axis|Axis constructor]]

[[pink|Materialization]] makes a compile-time value available to runtime code.
For Int, the compiler can insert the known number into the generated program:
  [[pink|comptime]] axis: Int = 0
  [[pink|var]] runtime_axis = axis     # implicit materialization
The original axis remains compile-time; runtime_axis is a separate binding.

Embedding E[32000,4096]: input.rank=2, execute specializes with axis=0.
  execute[..., axis=0](...)
    └─ Axis(axis, input.rank) → conceptually Axis(0, 2)
       ├─ [[green|materialization]]: supply known 0 as an ordinary Int argument
       └─ [[green|construction]]: validate/normalize; set self.axis=0
          └─ gather(...) receives that Axis wrapper
Axis(...) is a temporary value, not a new local declaration named axis.
An ordinary argument can receive a known constant. No heap allocation is
required for this Int; optimization may remove the wrapper/temporary.
This is conceptual flow, not captured machine code.
"""),
        ('axis-explicit', 'when materialize() is needed', """For Int this is implicit; when do I need materialize()?
SOURCE · [[copyable|ImplicitlyCopyable]] · [[materialize|materialize implementation]]

Compile-time value needed at runtime?
  Int / Bool: [[green|ImplicitlyCopyable]] → automatic; no explicit call needed.
  List: not implicitly copyable → request its runtime representation.
Copyable allows explicit copying; ImplicitlyCopyable permits automatic copies.
The rule is a type permission, not a size threshold (even a tiny List).

  [[pink|comptime]] table: List[Int] = [10, 20, 30]
  [[pink|var]] values = [[green|materialize]][table]()
  # table is the compile-time parameter in [...]; () has no input arguments.
  # values is a runtime List; storage is populated with 10, 20, 30.
  # runtime idx=1 → values[idx] returns 20.

Only need its length? Compute that at compile time:
  [[pink|comptime]] count = len(table)
  [[pink|var]] runtime_count = count   # only Int 3 materializes automatically
For repeated runtime lookups, materialize the List before the loop to avoid
repeated allocation/initialization. A List constructed at runtime already has
a runtime representation. In Axis(axis,input.rank), only the Int is supplied
from compile time, so explicit materialize() is unnecessary.
"""),
    ],
}

NOTES = [
    ('Gather', 1, [
        ('    @staticmethod', """What does this registration do?
[[registration-api|@extensibility.register]] associates the name "mo.gather" with this
implementation type. [[resolution|Compiler kernel resolution]] uses that association.
The Python block above adds an operation to Graph; it does not run this body
or search the .mojo file at each request.

struct Gather groups the implementation; the decorator registers that group.
It does not construct the Llama model or allocate its embedding weights.
"""),
        ('        @inline(.always)\n        def input_fn[', """How do I read the signature?
@staticmethod: call Gather.execute without a Gather instance or self.
execute[...] contains compile-time parameters used to specialize the code:
  target       selected backend, e.g. "cpu"; forwarded to the gather kernel
  _trace_name  supplied trace name; this implementation does not read it
  axis         dimension to select; Llama embedding uses 0

execute(...) receives runtime tensor accessors and the device context:
  input    E[32000,4096]   trained embedding values
  indices  IDs[N]         integer token IDs; their dtype is independent of E
  output   h[N,4096]      accessor used to write the result
  ctx                     execution/device context, forwarded below

input: FusedInputTensor[dtype=output.dtype, ...] fixes its element dtype to
the output's dtype; the remaining type parameters are left unspecified here.
It does not cast IDs to the embedding dtype. raises allows errors to propagate.
The [[fused-aliases|fused tensor aliases]] use [[tensor-view|ManagedTensorSlice]], a non-owning
view. These arguments do not contain copies of all 32000*4096 values.
"""),
        ('        @inline(.always)\n        def indices_fn[', """input_fn: given an embedding coordinate, read its values.
def input_fn[...] defines a nested callable; it does not read E immediately.
width and element_alignment specialize the load; coords arrives at runtime.
SIMD[output.dtype,width] is the returned vector (width=1 is one scalar lane).
@inline(.always) requests that this small body be inlined into its caller.

{var input} captures the accessor needed when the callable is invoked.
The accessor is a non-owning view; its capture does not copy the matrix or
extend the allocation's lifetime. The surrounding execution owns the storage.

[[lambda-load|_lambda_load]] requires a compiler-provided input-load callback:
  input_fn(coords) → input.in_fusion.load(coords) → embedding values
It can express a fused producer. The callback's existence alone does not
prove that a neighboring model operation was fused with this gather.
"""),
        ('        @inline(.always)\n        def output_fn[', """indices_fn: read a token ID, before deciding which embedding row to read.
{var indices} captures the indices accessor. SIMD[indices.dtype,width]
preserves the integer ID type, rather than using the embedding element type.
The [[load-index|coordinate worker]] calls indices_fn[1] to obtain one ID.

Example: IDs=[0,2], coords=[1] → SIMD[int64,1](2).
That 2 selects row 2; this callback has not loaded the embedding row yet.

[[fused-load|_fused_load]] chooses at specialization time:
  input fusion available? → call in_fusion.load
                         → otherwise load directly from the tensor view
This differs from _lambda_load above, which requires the load callback.
"""),
        ('        gather[', """output_fn: write the selected values at their OUTPUT coordinates.
coords names positions in h; val carries width values of output.dtype.
{var output} captures the output accessor. [[lambda-store|_lambda_store]] delegates
to the compiler-provided output-store callback, self.out_fusion.store.

rebind[SIMD[output.dtype,width]](val) reconciles the compiler's type view.
It does not numerically convert the selected values, unlike a dtype cast.
The function returns no tensor; its effect is the output store.

Small illustration (width=1, not a measured kernel vector width):
  input = [[1,2], [3,4], [5,6]], IDs = [0,2], axis = 0
  output coordinate [1,1]
       → indices_fn([1]) = 2
       → input_fn([2,1]) = 6
       → output_fn([1,1], 6) writes output[1,1] = 6
  complete result = [[1,2], [5,6]]

Real Llama mapping: h[t,c] = E[IDs[t],c], 0 <= c < 4096.
An output-store callback may incorporate a fused consumer; this source alone
does not establish which surrounding operations were actually fused.
"""),
        (None, """This calls the CALLBACK overload in nn.gather_scatter.mojo below.
gather[output.dtype, indices.dtype, target=target] specializes element types
and backend; (...) supplies shapes, Axis, access callbacks and context.
[[axis|Axis(axis,input.rank)]] validates/normalizes the selected dimension.
.shape() returns extents; it does not copy tensor contents.

For E[32000,4096] and IDs[N], pass:
  axis=0, input_shape=[32000,4096], indices_shape=[N], output_shape=[N,4096]
  input_fn   read E at the worker's selected input coordinate
  indices_fn read the ID that selects that input row
  output_fn  store the returned values at the worker's output coordinate

[[callbacks|gather(callbacks)]] → [[impl|_gather_impl]] → elementwise → coordinate worker.
This route passes [[no-prefetch|has_prefetch=False]]; the direct TileTensor overload
elsewhere in that file has different prefetch setup.
The worker chooses when to invoke these callbacks. This wrapper contains no
weight download, host-to-device copy or output-buffer allocation.
"""),
    ]),
    ('gather_shape_fn', 1, [
        (None, """A second registration supplies SHAPE computation for the same operation.
[[shape-api|register_shape_function]] associates this helper with "mo.gather".
output_rank and axis are compile-time parameters; tensor views are arguments.
Some[TileTensorable] accepts a value implementing the TileTensorable trait.
[[tile-view|to_tile_tensor()]] exposes a tensor view for the shared shape helper.

[[shape-body|gather_shape]] computes:
  input dimensions before axis + indices dimensions + input dimensions after axis
  [32000,4096] with IDs shape [N], axis=0 → [N,4096]
  output_rank=2 → return IndexList[2] containing N and 4096

The result is dimension metadata, not the N*4096 embedding values.
For N=512 it returns [512,4096], without reading which 512 IDs were chosen.
The compiler can use this separate shape entry when needed; it is not an
extra numerical gather call for every token or every output element.
"""),
    ]),
]


def registration_listing(sources):
    return annotated_listing(
        sources, alias=ALIAS, notes=NOTES, intro=INTRO, links=LINKS,
        group='registration', anchor='mojo-gather-registration',
        label='Registered mo.gather: tensor accessors → gather callbacks',
        opening_cell=OPENING_CELL,
        inline_notes=AXIS_NOTES,
    )
