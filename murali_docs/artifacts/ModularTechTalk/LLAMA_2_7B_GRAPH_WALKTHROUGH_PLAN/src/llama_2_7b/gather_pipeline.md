<p><a href="embedding.html#step-2">← 02 · Emit gather</a> · <a href="embedding.html#embedding-graph">Symbolic input explanation</a> · <a href="gather.html">Gather coordinate mechanics</a></p>

**Yes, the startup call chain originates in `TextGenerationPipeline.__init__`.** The existing startup call reaches graph tracing, which calls `Embedding.__call__`. The exact graph insertion happens in `ops.gather()` → `Graph.current._add_op_generated(rmo.MoGatherOp, ...)`. A request subsequently executes the compiled model. [[pipeline-startup]] [[gather-build]] [[graph-op-build]]

<p class="embedding-scope"><b>SOURCE</b> · Single-device, unquantized Llama geometry: E = [32000,4096], IDs = [N], X = [N,4096]. BF16 is used below as an illustrative resolved dtype; startup still has to pass this revision’s encoding checks. CUDA illustrates the device backend. This is a source-ordered tree across build, startup, compilation and execution phases. IR, generated-code and assembly lines are abbreviated <b>schematics</b>, not captured Llama dumps or standalone compilable programs. Kernel symbols, fusion, vector widths and launch dimensions depend on compilation. Click the bracketed labels to inspect exact source.</p>

<h2 id="two-inputs">Two inputs meet during compilation</h2>

```text
MODEL DESCRIPTION                         IMPLEMENTATION LIBRARY
Python Embedding.__call__                 builtin_kernels/gather_scatter.mojo
          │ ops.gather(...)                         │ @register("mo.gather")
          ▼                                        ▼
RMO/MO graph operation                    packaged Gather.execute definition
          │                                        │
          └────────── compiler resolves ────────────┘
                      graph name → implementation
                                │
                    MAP → MOGG → MGP + Mojo code
                                │
                    specialized host/device binaries
                                │
                         MEF + initialized model
```

**P1 is this course’s name for the prepared package set.** The Mojo source supplies reusable implementation definitions; the Python model creates the tensor graph. `gather_scatter.mojo` does not first become an MO model graph. Its selected definitions enter the generated Mojo program, which has its own LIT → KGEN → LLVM compilation route. [[precompile]] [[map-dispatch]] [[jit]]

<h2 id="deep-call-tree">One deep call tree with stage representations</h2>

```text
LLAMA EMBEDDING GATHER — prepare → trace → compile → initialize → execute
│
├─ A · PREPARE THE MOJO PACKAGES                    [build/install phase]
│  └─ //max/python/max/_entrypoints:pipelines [[prod-packages]]
│     └─ mojo_deps = PROD_MOJOPKGS                 [P1 package set]
│        ├─ //max:builtin_kernels [[package-aliases]] [[builtin-build]]
│        │  └─ mojo_library(srcs=glob("**/*.mojo"), deps=[..., //max:nn, ...])
│        │     └─ precompile → builtin_kernels.mojoc [[precompile]]
│        │        └─ includes graph_compiler/builtin_kernels/gather_scatter.mojo
│        │           @extensibility.register("mo.gather") [[registered-gather]]
│        │           struct Gather:
│        │             @staticmethod
│        │             def execute[target, _trace_name, axis](
│        │                 output, input, indices, ctx) raises: ...
│        │           [registered wrapper; output argument comes first]
│        ├─ //max:nn → nn.mojoc [[nn-build]]
│        │  └─ nn/gather_scatter.mojo              [numerical gather helpers]
│        └─ packages + dependencies available on Mojo import paths
│           └─ resolveBinaryPackagePath(...) expects .mojoc [[resolve-package]]
│              [reusable code/types/registration; request IDs arrive later]
│
├─ B · BUILD THE MODEL GRAPH                       [Python startup]
│  └─ TextGenerationPipeline.__init__(...) [[pipeline-startup]]
│     ├─ InferenceSession(...)                     [compiler/runtime session]
│     └─ pipeline_model(...) → Llama3Model.__init__(...)
│        └─ LlamaModelBase.__init__ → load_model → load_graphs [[llama-load]]
│           ├─ _load_state_dict()                   [checkpoint → host values]
│           ├─ graph_specs → _single_device_spec [[single-model]]
│           │  ├─ single_model = Llama3(config)     [construct layers/Weights]
│           │  ├─ _load_weights(single_model, state_dict)
│           │  │  └─ bind "embed_tokens.weight" to E_host
│           │  └─ GraphSpec(single_model, input_types, weights=...)
│           └─ compile_and_init_graphs(session, specs) [[compile-init]]
│              │
│              ├─ B1 · spec.trace() [[spec-trace]]
│              │  └─ Llama3.trace(*input_types, ...) [[llama-trace]]
│              │     └─ Graph(name, forward, input_types=...)
│              │        ├─ typed input: IDs = int64[N] on target device
│              │        ├─ kernel declarations available to this graph
│              │        └─ forward(*graph.inputs) [[graph-forward]]
│              │           └─ Transformer.__call__(tokens, KV, ...) [[transformer-lookup]]
│              │              └─ self.embed_tokens(tokens)
│              │                 └─ Embedding.__call__(indices) [[embedding-call]]
│              │                    ├─ TensorValue(indices).to(device)
│              │                    │  [already-device input → same reference]
│              │                    ├─ TensorValue(self.weight).to(device)
│              │                    │  └─ Graph.add_weight(...) [[add-weight]]
│              │                    │     [named E_host reference + transfer]
│              │                    └─ ops.gather(weight, indices, axis=0)
│              │                       └─ gather.py:gather(...) [[gather-build]]
│              │                          ├─ infer output shape [N,4096]
│              │                          └─ Graph.current._add_op_generated(
│              │                               rmo.MoGatherOp,
│              │                               result=TensorType(...),
│              │                               input=weight, indices=indices,
│              │                               axis=IntegerAttr(..., 0))
│              │                             └─ INSERT OP HERE [[graph-op-build]]
│              │                                OpBuilder(active_block.end)
│              │                                → construct op → verify
│              │                                → return result TensorValue
│              │
│              │  RMO FRONTEND FORM — schematic [[rmo-syntax]]
│              │    %X = rmo.mo.gather(%E_gpu, %ids) [axis = 0]
│              │      : (!mo.tensor<[32000,4096], bf16>,
│              │         !mo.tensor<[N], si64>) -> !mo.tensor<[N,4096], bf16>
│              │    [references and types; no selected rows read here]
│              │
│              ├─ C · session.compile_reusing_mefs(traced_graph)
│              │  [fresh compilation below; compatible cache hits may reuse code]
│              │
│              │  ├─ C0 · InferenceSession.compile → compile_async [[session-compile]]
│              │  │  └─ _compile_module → self._impl.compile(MLIR capsule, ...) [[compile-capsule]]
│              │  │     └─ native InferenceSession::compile(...) [[native-compile]]
│              │  │        └─ Engine::Context::compileModel(...) [[compile-worker]]
│              │  │           └─ enqueue compiler work → compileModelSync
│              │  │              → CompiledModels::create / format frontend
│              │  │              → MOFContext::compileToBinary [[compile-frontend]]
│              │  │              → runGCPipeline: stages C1–C7 → serialize C8
│              │  │              [Python compile waits for the async result]
│              │  │
│              │  ├─ C1 · buildMoPipeline(...) [[mo-passes]]
│              │  │  ├─ reuse seeded declarations OR ImportPackages/VerifyKernels
│              │  │  ├─ LegalizeRMOOps: RMO frontend ops → MO ops
│              │  │  └─ shape processing / canonicalization / eligible folds
│              │  │     MO FORM — schematic
│              │  │       %X = mo.gather(%E_gpu, %ids) [axis = 0] : ...
│              │  │     [same row-selection rule; result shape [N,4096]]
│              │  │
│              │  ├─ C2 · MOToMAP: lowerOp(...) [[map-dispatch]]
│              │  │  ├─ getMojoKernelAdaptor(registry, op)
│              │  │  │  └─ resolve "mo.gather" for target [[resolve-kernel]]
│              │  │  │     → builtin_kernels.gather_scatter.Gather.execute
│              │  │  ├─ mapMOOpToKernelImplementation(...)
│              │  │  │  [map E/IDs/result/axis onto registered signature]
│              │  │  └─ lowerToOpaque(...) [[map-lower]]
│              │  │     [Gather has execute(); fused-tensor args become closures]
│              │  │     MAP FORM — schematic [[map-syntax]]
│              │  │       %X = map.iter.opaque inputs(%E, %ids) outputs(%out) {
│              │  │         %readE   = map.iter.prologue { map.load ... }
│              │  │         %readIDs = map.iter.prologue { map.load ... }
│              │  │         %writeX  = map.iter.epilogue { map.store ... }
│              │  │         map.call.opaque @...Gather[axis = 0 : index]
│              │  │           inputs(%readE, %readIDs) outputs(%writeX)
│              │  │           kernelName = "mo.gather"
│              │  │       }
│              │  │       [closures describe how values are loaded/stored]
│              │  │
│              │  ├─ C3 · buildMapPipeline(...) [[map-fusion]]
│              │  │  └─ FuseKernels → eligible load/store fusion → outline bodies
│              │  │     [surrounding ops may fuse; one MO op ≠ proven one launch]
│              │  │     [plain Llama: embedding output feeds RMSNorm and residual; no default embedding scale]
│              │  │     [conditional example: gather then scale → multiply in output writer; final scaled tensor still stored]
│              │  │
│              │  ├─ C4 · MAPToMOGG [[map-mogg]]
│              │  │  ├─ map.iter.opaque → mogg.routine
│              │  │  ├─ map.call.opaque → mogg.call.opaque
│              │  │  └─ tensor args → pointers + dynamic dims + device context
│              │  │     MOGG FORM — schematic
│              │  │       mogg.routine ... (%pE, %pIDs, %pX, %N, %ctx) {
│              │  │         %shape = mogg.shape.create ...
│              │  │         %view  = mogg.tensor.create ...
│              │  │         mogg.call.opaque @...Gather ...
│              │  │       }
│              │  │       [known 32000/4096; runtime N; reconstructed views]
│              │  │     buildMoggPipeline → ConformCallOperands / OutlineRoutines
│              │  │     [define callable interfaces] [[mogg-passes]]
│              │  │
│              │  ├─ C5 · MOGGToMGP → RoutineOp::lowerToAsync [[routine-lower]]
│              │  │  ├─ inputs → !mgp.buffer; allocate output storage
│              │  │  ├─ preserve readiness chains; supply N and device context
│              │  │  └─ form asynchronous routine containing the outlined call
│              │  │     MGP / MOGG MIXED FORM — schematic [[mgp-syntax]]
│              │  │       mgp.model @llama3 ... init (...) { ... }
│              │  │       execute (..., %ids: !mgp.buffer, ...) {
│              │  │         %X = mgp.buffer.alloc ...      // if materialized
│              │  │         mogg.routine.async (...) {
│              │  │           mogg.async.unpack ...
│              │  │           mogg.call @gather_stub(...)
│              │  │           mogg.async.ready ...
│              │  │           mogg.output ...
│              │  │         }
│              │  │       }
│              │  │       [MGP owns execution/storage; MOGG still owns stub code]
│              │  │
│              │  ├─ C6 · buildMgpPipeline(...) [[mgp-pipeline]]
│              │  │  ├─ ExecInvariantCodeMotion: eligible E setup → INIT
│              │  │  │  [gather depends on current IDs → remains in EXECUTE]
│              │  │  ├─ buffer reuse → memory planning → deferred allocation
│              │  │  ├─ LowerPrimitives / routine outlining / ABI preparation
│              │  │  ├─ SequenceFusion → compatible host routines grouped; GPU arithmetic/launches need separate inspection
│              │  │  └─ EmitMojo → CallOpaqueOp::emitMojo [[emit-gather]]
│              │  │     GENERATED MOJO CALL — schematic, params abbreviated
│              │  │       Gather.execute[
│              │  │           target="gpu", _trace_name=..., axis=0
│              │  │       ](X_output_view, E_input_view, IDs_input_view, ctx)
│              │  │       [this call references definitions supplied by P1]
│              │  │       [target is the device label; CUDA comes from ctx] [[target-inference]]
│              │  │
│              │  ├─ C7 · JitCompileKernels::compileMojoToBinary [[jit]]
│              │  │  ├─ parse emitted Mojo with imported package definitions
│              │  │  │  → LIT: parsed typed program / definitions
│              │  │  ├─ runGenerateLibraryPipeline → KGEN
│              │  │  │  → generative definitions / compile-time parameters
│              │  │  ├─ cache miss → runElaborationPipeline [[jit-miss]]
│              │  │  │  → specialize dtype, rank, target, closures, known dims
│              │  │  │  → compiled host launcher + generated GPU kernel bodies
│              │  │  │    ELABORATED COMPUTATION — semantic pseudocode
│              │  │  │      row = load_i64(IDs, t)
│              │  │  │      value_vector = E.load(row, j...j+W-1)
│              │  │  │      X.store(t, j...j+W-1, value_vector)
│              │  │  │    [N is dynamic; vector width W chosen by implementation]
│              │  │  └─ ObjectCompiler.emitArchive(...) [[jit-miss]]
│              │  │     ├─ KGEN/POP → LLVM dialect → LLVM IR [[llvm]]
│              │  │     │  SCALAR LLVM EQUIVALENT — schematic
│              │  │     │    %row = load i64, ptr %id_addr
│              │  │     │    %base = mul i64 %row, 4096
│              │  │     │    %off = add i64 %base, %j
│              │  │     │    %src = getelementptr i16, ptr %E, i64 %off
│              │  │     │    %v = load i16, ptr %src
│              │  │     │    store i16 %v, ptr %dst
│              │  │     │    [BF16 row copy; no floating-point multiply]
│              │  │     ├─ host target → CPU object code for launch/runtime glue
│              │  │     └─ CUDA target → PTX → cubin [[ptx]]
│              │  │        SCALAR PTX EQUIVALENT — schematic
│              │  │          ld.global.u64  row, [id_addr];
│              │  │          ... address arithmetic / thread bounds ...
│              │  │          ld.global.b16  value, [E_addr];
│              │  │          st.global.b16  [X_addr], value;
│              │  │        [actual instructions may use vectorized loads/stores]
│              │  │
│              │  └─ C8 · convertMGPToMEF(...) [[mef-serialize]]
│              │     ├─ prepare device-specific primitive names
│              │     └─ translateMLIRToMEF → binary model representation
│              │        MEF CONTENTS — conceptual inventory, not textual IR
│              │          INIT / EXECUTE invokables, operands, results,
│              │          readiness dependencies, attributes, code resources
│              │        [MEF describes the whole compiled model; not one .mojo]
│              │
│              └─ D · session.init_all(compiled, weights_registry=...) [[compile-init]]
│                 ├─ load executable resources / resolve compiled symbols [[load-code]]
│                 └─ initModel(...) → Model::setup(...) → INIT [[model-setup]]
│                    ├─ resolve "embed_tokens.weight" → actual host E buffer
│                    ├─ allocate GPU storage / schedule E copy when needed
│                    └─ retain initialized model state and readiness
│                       [reused by later prefill/decode executions]
│
└─ E · EXECUTE WITH A SCHEDULED BATCH               [runtime phase]
   ├─ _stage_ragged_token_inputs(...) [[stage-tokens]]
   │  └─ actual int64 IDs → target-device buffer; row offsets + KV inputs ready
   └─ LlamaModelBase.execute(model_inputs) [[llama-execute]]
      └─ self.model.execute(*model_inputs.buffers)
         └─ ModelHandle::executePreparedDeviceTensors(...) [[python-execute]]
            └─ executeFromDriver(...) [[driver-execute]]
               └─ ExecutableModel::execute(...) [[model-execute]]
                  └─ EXECUTE invokable → MEFExecutor::execute(...) [[mef-executor]]
                     ├─ AsyncValue dependencies determine ready work
                     └─ mgp_generic_execute(...) [[compiled-primitive]]
                        ├─ select compiled function pointer
                        ├─ run inline or enqueue work according to task policy
                        └─ compiled host stub                    [already binary]
                           └─ Gather.execute[...]                [source ancestry]
                              ├─ input_fn → E load closure
                              ├─ indices_fn → ID load closure
                              ├─ output_fn → X store closure
                              └─ nn.gather_scatter.gather(...) [[registered-gather]]
                                 └─ closure overload → _gather_impl[...] [[gather-no-prefetch]]
                                    [has_prefetch=False on this registered route]
                                    ├─ check shapes / choose SIMD width
                                    ├─ axis 0 of rank 2 → non-last-axis path
                                    └─ max.algorithm.elementwise(...) [[gather-impl]]
                                       └─ _elementwise_impl[target="gpu"] [[elementwise]]
                                          └─ _elementwise_impl_gpu(...) [[gpu-elementwise]]
                                             ├─ select GPU scheduling variant
                                             └─ ctx.enqueue_function(kernel,...)
                                                └─ driver enqueue binding [[enqueue]]
                                                   └─ CUDA enqueueFunctionExecDirect [[cuda-launch]]
                                                      └─ cuLaunchKernelEx(...) [[cuda-driver]]
                                                         │
                                                         └─ GPU KERNEL RUNS
                                                            [device execution boundary]
                                                            gather_elementwise_fn_wrapper [[gather-coordinates]]
                                                            ├─ output coordinate (t,j)
                                                            ├─ row = IDs[t]
                                                            ├─ input coordinate (row,j)
                                                            ├─ load E[row,j...]
                                                            └─ store X[t,j...]
                                                               → next model operations
```

<h2 id="insertion">The exact point where the gather enters the graph</h2>

The [full combined tree in section 0.0](embedding.html#embedding-call-stack) includes worked prologue, gather-plus-scale and projection-plus-residual examples, then follows their inputs, outputs, storage and fusion status through every later compiler stage. The scale example is conditional; ordinary Llama uses the unscaled embedding.

This is the call from `max/python/max/graph/ops/gather.py`. `Graph.current` is the graph already active inside the startup trace. `input` is E’s graph value; `indices` is the token input’s graph value. [[gather-build]]

```python
return Graph.current._add_op_generated(
    rmo.MoGatherOp,
    result=TensorType(input.dtype, output_shape, input.device),
    input=input,
    indices=indices,
    axis=builtin.IntegerAttr(builtin.IndexType(), axis),
    output_param_decls=kgen.ParamDeclArrayAttr([]),
)[0].tensor
```

Inside `_add_op_generated`, an `OpBuilder` points at the end of the current block. The operation constructor inserts the operation, `_verify_op` checks it, and `Value.from_mlir` wraps each result. `[0].tensor` above returns the gather’s symbolic result, which the subsequent transformer layers consume. [[graph-op-build]]

<h2 id="package-route">Which gather_scatter.mojo file does what?</h2>

| File | Role in this path |
|---|---|
| `graph_compiler/builtin_kernels/gather_scatter.mojo` | Registers `mo.gather` and provides `Gather.execute`. Converts fused tensor interfaces into load/store closures and calls the numerical helper. [[registered-gather]] |
| `nn/gather_scatter.mojo` | The closure-based `gather` overload calls `_gather_impl(has_prefetch=False)`, which forms the elementwise work. The separate TileTensor overload has a prefetch path; it is not the overload called by this wrapper. [[gather-no-prefetch]] [[gather-impl]] |
| `max/mojo/max/algorithm/functional.mojo` | Dispatches `elementwise` to the selected CPU, GPU or plugin implementation. [[elementwise]] |
| `max/mojo/max/algorithm/backend/gpu/elementwise.mojo` | Selects GPU scheduling/launch geometry and enqueues the compiled device function. The device body invokes the gather coordinate/load/store closure. [[gpu-elementwise]] |

The stack under “compiled host stub” shows **source ancestry**. Specialization and inlining can combine these functions in the binary; the diagram does not imply that every source function survives as a runtime stack frame. GPU work begins asynchronously after enqueue, rather than as a CPU function call. [[jit-miss]] [[cuda-launch]]

<h2 id="representations">What each representation owns</h2>

| Stage | Main contents | Meaning for this embedding |
|---|---|---|
| P1 / `.mojoc` | Prepared reusable Mojo definitions and registration metadata | Supplies `Gather.execute` and its dependencies. |
| RMO / MO | Tensor operations, attributes, shapes, devices | `X = gather(E, IDs, axis=0)`. |
| MAP | Kernel identity and input/output access regions | Represents E/ID readers and an X writer; permits eligible fusion. |
| MOGG | Pointer/dimension/context interfaces and code-generation operations | Describes the selected implementation call and its views. |
| MGP | Buffers, allocations, dependencies, INIT/EXECUTE structure | Plans E’s lifetime and current-call work; contains MOGG code until emission. |
| Generated Mojo / LIT / KGEN | Specialized program definitions, compile-time parameters and typed computations | Joins generated wrappers to P1 kernel code and elaborates host/device work. |
| LLVM / PTX / cubin | Lower-level code and target executable instructions | Implements address calculation, indexed reads and output stores. |
| MEF | Serialized compiled-model execution structure and resources | Makes the prepared model executable through GraphRT/AsyncRT. |

The LIT/KGEN rows above describe their contents rather than inventing a complete KGEN assembly listing. The actual elaborated IR needs a compiler dump for the selected configuration. The RMO and MAP source links also include repository test syntax; these tests were inspected, not executed here. [[rmo-syntax]] [[map-syntax]] [[mgp-syntax]] [[jit]]

<h2 id="execution-buffers">Actual buffers at execution</h2>

```values
Retained GPU E: [32000,4096], BF16 illustration → 250 MiB

Prefill example                        Single-request decode example
  IDs: [512] → 4096 bytes                 IDs: [1] → 8 bytes
  X: [512,4096] → 4 MiB                   X: [1,4096] → 8 KiB
       │                                      │
       └──── X[t,j] = E[IDs[t],j] ─────────────┘

Example IDs [1,15043,3186] select actual E rows 1, 15043 and 3186.
The selected E values exist in memory before the gather reads them.
The next model stage consumes the resulting activation.
```

These are logical payload sizes from dimensions and element sizes. Compiler fusion can alter materialized intermediate buffers, and caching/vectorization affect actual memory traffic. AsyncRT/GraphRT readiness governs host scheduling; device stream ordering and synchronization govern GPU completion. A host wrapper returning from enqueue does not establish that the GPU has finished. [[map-fusion]] [[mef-executor]] [[compiled-primitive]] [[cuda-launch]]

<p><a href="embedding.html#step-2">Return to 02 · Emit gather</a> · <a href="../map_to_mogg.html">Full MAP/MOGG lesson</a> · <a href="../mgp_plan.html">Memory planning</a> · <a href="../asyncrt_execution.html">AsyncRT execution</a></p>
