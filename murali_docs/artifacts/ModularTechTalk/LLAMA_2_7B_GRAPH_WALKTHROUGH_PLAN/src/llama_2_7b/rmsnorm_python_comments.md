<!-- rms-comment:construction -->
SOURCE · Who creates RMSNorm? Follow the one-device Llama path.
Llama 2 7B uses this checkout's shared Llama3 implementation.

[[pipeline|TextGenerationPipeline.__init__(...)]]
└─ self._pipeline_model = pipeline_model(...)
   └─ Llama3Model.__init__(...) → LlamaModelBase.__init__(...)
      └─ [[model-init|self.model = self.load_model(session)]]
         └─ load_model(...) → [[load-graphs|load_graphs(session)]]
            ├─ load checkpoint state + create model_config
            ├─ graph_specs(model_config)
            │  └─ [[single-device|_single_device_spec(model_config)]]
            │     ├─ single_model = Llama3(model_config)
            │     │  └─ Llama3.__init__(config)
            │     │     ├─ [[factory|create_norm = functools.partial(RMSNorm, ...)]]
            │     │     │  Stores constructor arguments for later calls:
            │     │     │    dim = config.hidden_size = 4096
            │     │     │    dtype = config.norm_dtype or config.dtype
            │     │     │    eps = config.rms_norm_eps
            │     │     │    multiply_before_cast = False
            │     │     │
            │     │     ├─ for each of 32 decoder blocks:
            │     │     │  └─ TransformerBlock(
            │     │     │       attention_norm=create_norm(),
            │     │     │       mlp_norm=create_norm(), ...)
            │     │     │     ├─ first create_norm() → RMSNorm(...) → __init__
            │     │     │     ├─ second create_norm() → RMSNorm(...) → __init__
            │     │     │     └─ [[block-fields|TransformerBlock stores these two objects]]
            │     │     │          self.input_layernorm = attention_norm
            │     │     │          self.post_attention_layernorm = mlp_norm
            │     │     └─ final norm=create_norm() → one more RMSNorm object
            │     ├─ _load_weights(single_model, state_dict)
            │     └─ return GraphSpec(single_model, "llama3", ...)
            └─ compile_and_init_graphs(session, specs)
               └─ tracing calls the objects: expand the __call__ comment below.

create_norm is a configured constructor, not a shared RMSNorm instance.
Each create_norm() creates a fresh object: 32 × 2 + 1 = 65 norm objects.
Each norm declares its own gamma Weight[4096].
NOTE · One shared object can serve all 65 sites if each graph call receives the correct one of the 65 gamma vectors.

RMSNorm(...)                       norm(x)
     │                                 │
     ▼                                 ▼
construct + run __init__            invoke that object's __call__
store Weight + scalar settings     record how symbolic x will be normalized

The Weight declaration describes a named tensor. Loading/binding supplies
its trained values. __init__ does not calculate normalized activations.
The single-device Llama factory explicitly passes multiply_before_cast=False,
even though the RMSNorm class defaults to True.

<!-- rms-comment:tracing -->
SOURCE · Who calls __call__? Graph tracing during pipeline initialization.
Continue from load_graphs(...) in the construction tree above.

[[compile-graphs|compile_and_init_graphs(session, specs)]]
└─ [[spec-trace|GraphSpec.trace()]]
   └─ single_model.trace(...) → [[llama-trace|Llama3.trace(...)]]
      └─ Graph("llama3", forward, input_types=...)
         ├─ activate this graph as Graph.current
         └─ [[graph-forward|forward(*self.inputs)]]  ← symbolic model inputs
            └─ self(tokens.tensor, KV, ...) → Transformer.__call__
               ├─ h = self.embed_tokens(tokens)
               └─ _process_hidden_states(h, ...)
                  ├─ for each layer: layer(..., h, ...)
                  │  └─ [[block|TransformerBlock.__call__(..., x, ...)]]
                  │     ├─ self.input_layernorm(x)
                  │     │  └─ RMSNorm.__call__(x) → ops.rms_norm(...)
                  │     ├─ self.self_attn(..., normalized_x, ...)
                  │     ├─ h = x + attn_out
                  │     ├─ self.post_attention_layernorm(h)
                  │     │  └─ RMSNorm.__call__(h) → ops.rms_norm(...)
                  │     └─ self.mlp(normalized_h) → return h + mlp
                  └─ _postprocess_logits(...) → logits_postprocess(...)
                     └─ [[final-norm|norm(last_h)]] → RMSNorm.__call__ → lm_head(...)

Inside every RMSNorm.__call__(x):
├─ check x.shape[-1] == weight.shape[0]  (4096 == 4096)
├─ weight.cast(x.dtype)                request gamma in x's dtype
├─ weight = weight.to(x.device)       use gamma on the same device as x
└─ ops.rms_norm(x, weight, eps, ...)   return symbolic Y

What happens in weight = weight.to(x.device)?

Read the three parts:
  x.device     = x's graph device, e.g. DeviceRef.GPU(0)
  weight.to(...) asks for a graph value for gamma on that device
  weight = ...  keeps the returned value for the following ops.rms_norm call

The guard "if x.device:" checks for device information; it is not an
"if GPU" test. A CPU target also has a DeviceRef.

Example: one norm, x[512,4096] is BF16 on GPU 0; gamma has 4096 BF16 values.

1 · WHILE TRACING — build symbolic tensor references

  self.weight declaration [4096], CPU
        │ self.weight.cast(x.dtype)
        ▼
  weight_before : TensorValue[4096], BF16, CPU
        │ weight_before.to(DeviceRef.GPU(0))
        ▼
  weight_after  : TensorValue[4096], BF16, GPU 0
        │
        └────► ops.rms_norm(x, weight_after, eps) ◄──── x[512,4096] on GPU 0
                       │
                       └─ symbolic Y[512,4096], GPU 0

The tensor being transferred is weight[4096]. The right-hand x[512,4096]
arrow above is a separate RMSNorm input, already assigned to GPU 0.
Both inputs are needed. The diagram below shows the intended data movement
when the compiled transfer runs:

  CPU gamma weights[4096]
           │
           │ weight.to(x.device) — transfers gamma
           ▼
  GPU 0 gamma weights[4096] ────────┐
                                    │
                                    ▼
                        ops.rms_norm(x, weight, eps)
                                    ▲
                                    │
  GPU 0 activations x[512,4096] ────┘
      already on GPU 0;
      this line does not transfer x

The Python variable "weight" now refers to weight_after. self.weight stays
the module's original Weight declaration. The assignment does not replace
self.weight or move x. Shape and dtype are preserved by .to(); the earlier
.cast(x.dtype) handles any dtype conversion.

Actual Python call chain:
[[tensor-to|TensorValue.to(device)]]
└─ [[transfer-to|ops.transfer_to(self, device)]]
   ├─ wrap the input + normalize the destination DeviceRef
   ├─ [[transfer-noop|same source/destination device?]] → return the existing tensor value
   └─ different device → insert a transfer graph op
      └─ return its result: same shape/dtype, destination device

At this point Python has recorded what must be transferred. This call itself
does not allocate the real gamma GPU buffer or copy its 4096 numerical values.

  Q&A · Does ops.transfer_to(self, device) allocate a GPU buffer?
        Does allocation happen during INIT or EXECUTE?

    A · ops.transfer_to(self, device) records a transfer in the graph.
    The Python call itself does not allocate a GPU buffer or copy the tensor's
    values. MAX compiles recorded operations into work that runs later.
    SOURCE · [[transfer-to|transfer_to.py: graph recording]]

    For your gamma weight, the stages are:

    Python graph construction
    └─ weight.to(GPU 0)
       └─ ops.transfer_to(weight, GPU 0)
          └─ Insert rmo.mo.transfer
             Result: symbolic weight[4096] assigned to GPU 0

    Compilation
    └─ Lower the transfer into:
       ├─ Destination-buffer allocation instructions
       └─ CPU → GPU copy instructions

    Compiled model runtime
    ├─ INIT — if the compiler can move this weight setup here
    │  ├─ Allocate GPU storage
    │  ├─ Copy gamma values into it
    │  └─ Retain GPU gamma for subsequent executions
    │
    └─ EXECUTE — for transfer work that must happen per execution
       ├─ Obtain destination storage according to the memory plan
       └─ Copy the values needed for this execution

    The recording happens in transfer_to.py. Compilation introduces
    destination storage through createOutputStorage(...).
    SOURCE · [[transfer-lower|MOGraphLowering::lower(MO::TransferOp)]]

    For an immutable gamma weight, allocation and copying can happen during
    compiled-model INIT, allowing later executions to reuse it. Here, INIT
    means initialization of the compiled model—not Python's RMSNorm.__init__().
    The compiler checks whether the work depends on execution inputs or
    externally mutable data before moving it into INIT.
    SOURCE · [[weight-hoist|ExecInvariantCodeMotionPass.cpp: lifting eligibility]]

    The ordinary runtime allocation path is:

    Generated allocation instruction
    └─ [[alloc-gamma|mgp_buffer_alloc(byte_size, dev_context)]]
       └─ dev_context.enqueue_create_buffer(...)
          └─ Obtain real device storage

    That implementation is in primitives.mojo. Copying values into that
    storage is a separate operation:
    [[copy-gamma|mgp_buffer_host_to_device(host_buf, dev_buf, dev_ctx)]].

    We cannot determine this particular model's final allocation phase from
    .to() alone. That requires inspecting its compiled INIT/EXECUTE program.
    Also, an execution-time copy does not necessarily imply a fresh GPU
    allocation every time; the compiler can plan storage reuse.

WHERE IS IT RECORDED, AND WHERE IS THE COPY CALLED?
SOURCE · Three stages below: recording, compilation, then runtime calls.
The compiler stages are successive transformations of the recorded graph;
they are not nested Python calls made by weight.to(...).

A · TRACE: insert a transfer operation in the active graph's MLIR block

RMSNorm.__call__(activation_x)
└─ weight = [[tensor-to|TensorValue.to(activation_x.device)]]
   └─ [[transfer-to|ops.transfer_to(weight, destination_device)]]
      │  This function names its first parameter "x".
      │  Here that local x is gamma[4096], not the activation[512,4096].
      ├─ graph = Graph.current
      ├─ in_chain = graph.always_ready_chain  (CPU → GPU branch)
      └─ [[transfer-add-op|graph._add_op(rmo.mo_transfer, result_type, chain_type, x, in_chain)]]
         │  result_type = BF16[4096] on GPU 0, in this example
         └─ [[transfer-insert|Graph._add_op_get_op_with_results(...)]]
            ├─ unwrap Python tensor/type wrappers to MLIR values/types
            ├─ ip = mlir.InsertionPoint(self._body)
            │  [[graph-body|self._body]] returns this Graph's current MLIR block.
            └─ with ip, _location(...):
               └─ [[transfer-build-call|results = op(*unwrapped_args, **unwrapped_kwargs)]]
                  │  op is rmo.mo_transfer here.
                  ├─ construct and INSERT rmo.mo.transfer at that insertion point
                  ├─ verify the inserted operation
                  └─ wrap its results; transfer_to returns result.tensor

The recorded item is a compiler IR operation, owned by the graph body:

  Graph.current
  └─ current MLIR block
     ├─ ...earlier operations producing the CPU gamma value...
     ├─ transfer operation
     │  ├─ input operand: CPU gamma value
     │  ├─ dependency operand: in_chain
     │  └─ result type: BF16[4096], GPU 0
     │          │ result tensor is returned as weight_after
     └─ RMSNorm operation consumes weight_after and activation_x

B · COMPILE: turn that IR operation into buffer and copy instructions

recorded rmo.mo.transfer
├─ [[transfer-legalize|LegalizeTransferOp::matchAndRewrite]] → MO::TransferOp (mo.transfer)
├─ [[transfer-lower|MOGraphLowering::lower(MO::TransferOp)]]
│  ├─ getBufferizedInput(...) → source buffer representation
│  ├─ createOutputStorage(...) → destination storage/allocation instructions
│  └─ lowerTransferImpl(...) → CPU-source branch
│     └─ [[transfer-buffer-builder|MGPBufferBuilder::bufferTransferFromHost(...)]]
│        ├─ create BufferHostToDeviceOp → explicit copy instruction
│        ├─ create SyncOp → copy-completion tracking
│        └─ create ExtendLifetimeOp → keep the source alive through completion
├─ eligible immutable-weight work can move to INIT
└─ [[transfer-emit|BufferHostToDeviceOp::emitMojo(...)]]
   └─ state.builder.call(...) emits the runtime primitive call:
      mgp_buffer_host_to_device(host_buf, dev_buf, dev_ctx)

Compilation emits instructions for allocation and copying. The generated
call runs later; emitMojo does not itself copy the trained gamma bytes.

C · RUNTIME: the generated copy call executes (CUDA example)

compiled INIT, or EXECUTE if the transfer remains there
└─ [[copy-gamma|mgp_buffer_host_to_device(host_buf, dev_buf, dev_ctx)]]
   │  host_buf = source gamma storage; dev_buf = allocated GPU destination
   └─ [[transfer-enqueue|dev_ctx.enqueue_copy(...device buffer..., ...host pointer...)]]
      └─ external_call("AsyncRT_DeviceContext_HtoD_async", ...)
         └─ [[transfer-binding|AsyncRT_DeviceContext_HtoD_async(ctx, dst, src)]]
            └─ ctx->enqueueCopyToDevice(*dst, src)
               └─ resolve destination pointer and byte size; CUDA dispatch
                  └─ [[transfer-cuda|CUDADeviceContext::enqueueCopyToDevice(dst, src, byteSize)]]
                     └─ [[transfer-cuda-call|cuMemcpyHtoDAsync_v2(dst, src, byteSize, stream_)]]
                        └─ CUDA driver submits the host → GPU copy on the stream

For BF16 gamma[4096], this copy's payload is 8192 bytes. The copy operation
does not transfer activation_x. Later RMSNorm work reads both GPU operands.
Work on the same device context is stream-ordered after the copy; the
compiler's completion/lifetime operations keep host storage alive until safe.
Enqueueing a copy does not itself establish that its destination is ready
for arbitrary host or other-stream use.

2 · COMPILE / INITIALIZE / EXECUTE — arrange actual buffer data

  trained gamma buffer in CPU memory
        │ compiled transfer: destination allocation + scheduled copy
        ▼
  gamma buffer in GPU 0 memory [4096]
        │ read by this norm's GPU work, together with X on GPU 0
        ▼
  write Y on GPU 0

For this BF16 example, gamma's payload is 4096 × 2 = 8192 bytes (8 KiB).
It is one vector reused across the 512 rows, not a [512,4096] gamma tensor.
[[copy-gamma|The host-to-device runtime primitive]] enqueues the actual buffer copy.
The compiled dependency schedule must make gamma available before its use.

Does this copy repeat for every token? The Python line alone cannot tell us.
[[weight-hoist|The compiler can move eligible immutable-weight setup into INIT]],
so later executions reuse the initialized GPU gamma. Request-dependent or
externally mutable data may require work during EXECUTE instead. The .to()
line specifies the destination; compilation decides the final schedule.

Same-device examples: CPU → CPU and GPU 0 → GPU 0 record no transfer.
GPU 0 → GPU 1 is a transfer to a different device, even though both are GPUs.

Example within a decoder block:
  x: TensorValue[512,4096] ──┐
  gamma: Weight[4096] ───────┼──► recorded RMSNorm op ──► Y[512,4096]
  eps + cast settings ──────┘

Symbolic tensors are prepared for compilation. The cast/placement and norm
describe graph work; this Python call does not reduce the 512 activation rows.
For one prompt with LAST_TOKEN logits, the final norm can receive only the
selected last row [1,4096]. The per-block norms process the full token rows.

Later, model.execute(...) runs compiled work on actual buffers. These Python
layer calls describe the graph during tracing; they are not repeated as a
Python layer-by-layer decoder loop for each generated token.

<!-- rms-comment:sharding -->
SOURCE · shard(devices) builds one RMSNorm view for each target device.
This implementation accepts only the REPLICATE strategy.

Multi-device caller (a separate branch from the one-device tree above):
graph_specs(model_config)
└─ _tensor_parallel_spec(model_config)
   └─ [[distributed-llama|DistributedLlama3(model_config)]]
      ├─ [[distributed-block|DistributedTransformerBlock.__init__(...)]]
      │  ├─ attention_norm.sharding_strategy = ShardingStrategy.replicate(n)
      │  ├─ attention_norm.shard(devices) → input_layernorm_shards
      │  ├─ mlp_norm.sharding_strategy = ShardingStrategy.replicate(n)
      │  └─ mlp_norm.shard(devices) → post_attention_layernorm_shards
      └─ [[distributed-final|DistributedTransformer.__init__(...)]]
         └─ norm.shard(devices) → norm_shards for the final norm

RMSNorm.shard(devices)
├─ require a configured sharding strategy
├─ [[weight-shard|self.weight.shard(devices)]] → device-specific Weight views
├─ for each weight_shard:
│  ├─ RMSNorm(same dim, dtype, eps, offset, cast setting) → __init__ again
│  ├─ sharded.weight = weight_shard  (replace its initial Weight declaration)
│  └─ append this norm object
└─ return the list of RMSNorm objects

Two-device example — intended weight placement:

                   original gamma [4096]
                     /             \
              replicate           replicate
                 /                     \
  norm_shards[0] : RMSNorm     norm_shards[1] : RMSNorm
  weight view → GPU 0         weight view → GPU 1
  gamma[0:4096]               gamma[0:4096]
  all 4096 scale values       all 4096 scale values

Both views refer back to the same original learned gamma. The replication
[[replicate-weight|strategy selects the entire weight tensor]]. It does not split gamma
into two vectors of length 2048. Each device can normalize rows using all
4096 channel scales for this norm site.

shard() creates Python objects and Weight views. When a view is used during
tracing, [[weight-view|Weight._mlir_value]] records the strategy and device placement;
compiled initialization/execution arranges the corresponding buffer data.
The method returns no normalized activations and submits no copy itself.
The ordinary one-device construction path does not need shard().

<!-- rms-comment:graph-op -->
SOURCE · What does ops.rms_norm(...) do?
It inserts one RMSNorm operation into the graph being built and returns
a TensorValue referring to that operation's result.

RMSNorm.__call__(x)
└─ [[graph-op|ops.rms_norm(input=x, weight=gamma, epsilon=eps, ...)]]
   ├─ wrap input and weight as TensorValue
   ├─ check input.shape[-1:] == weight.shape
   ├─ declare result type: same shape, dtype and device as input
   ├─ package epsilon/weight_offset as f32 scalar attributes
   ├─ package multiply_before_cast as a Boolean attribute
   └─ [[emit|Graph.current._add_op_generated(mo.ReduceRmsNormOp, ...)]]
      ├─ insert mo.reduce.rms_norm into the active graph
      └─ [0].tensor → symbolic output Y

The operation describes this row calculation (before dtype rounding):
  r = 1 / sqrt(mean(x[row, :] ** 2) + epsilon)
  Y[row, col] = x[row, col] * r * (gamma[col] + weight_offset)

Example: x = [[3,4]], gamma = [1,1], epsilon = 0, offset = 0
  mean squares = (9 + 16) / 2 = 12.5
  Y ≈ [[0.848528, 1.131371]]
These are explanatory numbers; graph construction returns a symbolic Y.

What happens afterward, for a preserved standalone norm:
compiled model execution
└─ [[standalone|ReduceRMSNorm.execute(...)]]  ← registered for mo.reduce.rms_norm
   └─ [[math|rowwise_normalization.rms_norm(...)]]
      └─ [[dispatch|rowwise.launch(...)]] → CPU workers or GPU kernel
         └─ read X/gamma → reduce each row → write actual Y values

The compiler can fuse an eligible add + norm instead; section 00 shows both
routes. ops.rms_norm itself records the operation and does not directly call
the Mojo kernel from Python at this point.

<!-- rms-comment:op-builder -->
SOURCE · What does this return statement do? Where is ReduceRmsNormOp?

  1 · RECORD one operation and return its symbolic output.

  Graph.current                 the graph currently being traced
  └─ [[rms-op-add|_add_op_generated(mo.ReduceRmsNormOp, ...)]]
     ├─ builder = OpBuilder(Block._from_cmlir(self._current_block).end)
     │  Choose the insertion point at the end of the active graph block.
     ├─ op = op_type(builder, location, *_to_mlir(args), **_to_mlir(kwargs))
     │  op_type is mo.ReduceRmsNormOp here. Convert graph wrappers to IR
     │  values/types, then construct and insert mo.reduce.rms_norm.
     ├─ self._verify_op(op) → check the constructed operation
     ├─ _set_output_param_decls(op, self._params) → symbolic-shape metadata
     └─ return [Value.from_mlir(result) for result in op.results]
        └─ [0] selects the operation's first and only output value
           └─ [[rms-op-result|.tensor]] checks/returns that value as a TensorValue

  [0] selects a graph result; it does not select the first row of Y.
  .tensor returns a symbolic reference, without reading Y's numerical data.

  2 · Read the arguments beside this comment.

  mo.ReduceRmsNormOp
    The operation class passed to the builder. Its IR name is mo.reduce.rms_norm.
  result=TensorType(dtype=input.dtype, shape=input.shape, device=input.device)
    Describe Y's type. For X[512,4096], BF16, GPU 0, Y has the same type.
    This TensorType declaration does not allocate Y's GPU buffer.
  input=input
    Connect the symbolic activation X as the first tensor operand.
  weight=weight
    Connect gamma[4096] as the second tensor operand, shared across rows.
  epsilon=_float32_attr(epsilon)
    Encode the stability constant as a rank-0 f32 compiler attribute.
  weight_offset=_float32_attr(weight_offset)
    Encode the constant added to gamma: 0 for the Llama configuration.
    [[rms-op-scalar|_float32_attr]] packages a scalar; it does not normalize X.
  multiply_before_cast=builtin.BoolAttr(multiply_before_cast)
    Encode the rounding-order setting: False casts the normalized input
    to the output dtype before multiplying by gamma; True multiplies first.
  output_param_decls=kgen.ParamDeclArrayAttr([])
    Start with an empty list of symbolic output-dimension declarations.
    [[rms-op-params|_set_output_param_decls]] can populate newly introduced dimension
    parameters. This is shape metadata, not a list of output buffers or weights.

  Recorded graph, illustrated with concrete shapes:

    X : BF16[512,4096], GPU 0 ──┐
                                ├─ mo.reduce.rms_norm ──► Y : BF16[512,4096], GPU 0
    gamma : BF16[4096], GPU 0 ──┘        │
                                       └─ attributes: epsilon, offset, cast order

  Python has connected symbolic tensors for compilation. Reading the actual
  X/gamma values, calculating RMSNorm, and writing Y happen in compiled work.

  3 · Where is mo.ReduceRmsNormOp defined?

  The import is: from max._core.dialects import mo
  mo is the compiler's operation-dialect module. The Python class is generated
  from the operation definition; follow these source files:

  [[rms-op-schema|GraphCompiler/include/GraphCompiler/MODialect/MOOps.td]]
  │  def MO_ReduceRMSNormOp : MO_TensorOp<"reduce.rms_norm", ...>
  │  Declares the two tensor operands, scalar attributes, one tensor result,
  │  and constraints such as matching input/output shapes and dtypes.
  └─ [[rms-op-build|GraphCompiler/BUILD.bazel · MODialectNanobindInc]]
     ├─ [[rms-op-generator|mlir_nanobind/tblgen/backends/nanobind.py · op_definition]]
     │  Converts the operation name reduce.rms_norm → ReduceRmsNormOp.
     │  Emits the Python binding for the C++ MO::ReduceRMSNormOp class.
     └─ generated GraphCompiler/MODialect/Nanobind/MOOps.cpp.inc
        └─ included by [[rms-op-binding|max/python/max/_core/max_license/modules/dialects/mo.cpp]]
           └─ [[rms-op-module|_core.cpp registers the mo submodule]]
              └─ Python can use max._core.dialects.mo.ReduceRmsNormOp

  4 · How does this connect to the Mojo calculation?

  Python binding: mo.ReduceRmsNormOp
  └─ records operation: mo.reduce.rms_norm
     └─ compiler resolves the preserved standalone operation's registration
        └─ [[standalone|reductions.mojo · @extensibility.register("mo.reduce.rms_norm")]]
           └─ Mojo struct ReduceRMSNorm.execute(...)
              └─ [[math|rowwise_normalization.rms_norm(...)]]
                 └─ row traversal → read X/gamma → calculate → write Y

  The Python operation class and Mojo implementation meet through the
  registered operation name. This return statement constructs the graph node;
  compilation selects the implementation. An eligible fusion can change that
  route, as shown in section 00.
