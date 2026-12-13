<p class="embedding-scope"><b>SOURCE</b> · Combined from 01.1–01.9, 02 / 02.1 and 03–05. One-device Llama 2 7B geometry through the shared Llama3 implementation; safetensors, ordinary unquantized E, CUDA backend. BF16 is an illustrative compatible dtype; serving must pass the revision’s encoding checks. This tree joins build, startup, compiler and execution phases. Compiled helper names show source ancestry; optimization can inline them. IR, generated-code and assembly examples are schematic, not captured dumps or standalone compilable programs.</p>

**Read from top to bottom.** The numbered links open the matching section below, including any enclosing cells. Short notes identify what each branch produces. E is the retained **[32000,4096]** trained table; IDs are the current **[N]** token input; X is the resulting **[N,4096]** activation. [[01.1]]

```text
LLAMA EMBEDDING — full combined call stack
│
├─ 0 · OBJECTS / VALUES USED THROUGHOUT THE TREE [[01.1]]
│  ├─ tokenizer vocabulary + policies
│  │  └─ text pieces / special-token rules → integer IDs; tokenizer owns text→ID mapping
│  ├─ trained embedding E
│  │  ├─ named dense tensor; row ID joins the tokenizer ID to its learned vector
│  │  ├─ 32000 rows × 4096 learned coordinates = 131,072,000 actual numbers
│  │  └─ two bytes/value → 262,144,000 bytes = 250 MiB complete payload
│  ├─ Weight declaration → name, shape, dtype, placement and encoding metadata
│  └─ concrete host/device buffer → pointer + ownership for the numerical payload
│     └─ one ID selects one complete row; no vocabulary-sized one-hot matrix multiply
│
├─ A · BUILD / INSTALL: prepare reusable Mojo implementation packages
│  └─ //max/python/max/_entrypoints:pipelines
│     └─ mojo_deps = PROD_MOJOPKGS                         → P1 package set [[02.1]]
│        ├─ //max:builtin_kernels
│        │  └─ mojo_library(..., deps=[..., //max:nn, ...])
│        │     └─ precompile → builtin_kernels.mojoc
│        │        └─ graph_compiler/builtin_kernels/gather_scatter.mojo
│        │           └─ @extensibility.register("mo.gather")
│        │              └─ Gather.execute(...)           → graph-name wrapper [[03]]
│        │                 └─ signature, abbreviated: execute[target,_trace_name,axis](
│        │                      output,input,indices,ctx) → output argument comes first
│        ├─ //max:nn → nn.mojoc
│        │  └─ nn/gather_scatter.mojo                     → numerical helpers [[04]]
│        └─ MojoRegistry::resolveBinaryPackagePath(...)
│           └─ find .mojoc definitions on import paths    → available for compilation [[02.1]]
│              └─ P1 supplies reusable code/types/registration; it carries no request IDs
│                 → Python creates the RMO/MO model graph; P1 supplies implementation definitions
│                 → those two inputs meet at kernel resolution and generated Mojo compilation
│
├─ B · PYTHON STARTUP: TextGenerationPipeline.__init__(...)
│  ├─ InferenceSession(...)                              → compiler/runtime session [[02.1]]
│  │
│  ├─ weight_paths = model_config.resolved_weight_paths()
│  │  ├─ local model directory → its checkpoint paths
│  │  └─ online repository → download_weight_files(...)
│  │     ├─ existing paths / all selected files cached → reuse local paths
│  │     └─ cache miss → hf_hub_download(...)
│  │        └─ checkpoint shards on SSD/HDD/filesystem   → serialized E values [[01.2]]
│  │           └─ model.embed_tokens.weight entry
│  │              └─ dtype + [32000,4096] + byte offsets → locates E in a shard [[01.2]]
│  │                 └─ illustrative shard: model-00001-of-00002.safetensors
│  │                    ├─ metadata header: tensor names, dtype, shape, data_offsets
│  │                    └─ binary payload: E byte range + other parameter byte ranges
│  │                       → actual filenames/shard count depend on selected checkpoint
│  │
│  │  Download/storage rules [[01.2]]
│  │  ├─ this loader supports .safetensors and .gguf; this tree follows safetensors
│  │  ├─ an HF repository may also have .bin files; that does not make them supported here
│  │  └─ selected downloads complete before opening; existing cache avoids repeat download
│  │
│  ├─ evaluate weights=load_weights(weight_paths)         [before pipeline_model(...)]
│  │  └─ weights_format(paths) → safetensors branch
│  │     └─ SafetensorWeights(paths) → SafetensorWeights.__init__(...)
│  │        ├─ inspect tensor keys; retain name → file index
│  │        └─ safe_open(filepath), CPU default
│  │           └─ SafeTensor::get → device->memmapFile(path)
│  │              └─ retain mapped file handles          → host-addressable file storage [[01.3]]
│  │                 ├─ OS page cache may already contain the checkpoint's pages
│  │                 ├─ mapping exposes a virtual-address range; pages become resident as needed
│  │                 └─ reading/copying accesses those pages; mapping is not the GPU transfer
│  │
│  ├─ evaluate adapter=weight_adapters.get(weights_format(weight_paths))
│  │  └─ Llama safetensors route selects convert_safetensor_state_dict [[01.3]]
│  │
│  └─ pipeline_model(..., weights=reader, adapter=...)
│     └─ Llama3Model.__init__ → LlamaModelBase.__init__
│        ├─ parent retains self.weights and self.adapter
│        └─ self.load_model(session)
│           └─ self.load_graphs(session)
│              │
│              ├─ self._load_state_dict()
│              │  └─ PipelineModelWithKVCache._load_state_dict()
│              │     └─ parse_state_dict_from_weights(...)
│              │        ├─ dict(weights.items())         → named views sharing file handles
│              │        └─ convert_safetensor_state_dict(...)
│              │           └─ _convert_safetensor_with_model_config(...)
│              │              └─ for each checkpoint parameter, including E
│              │                 ├─ model.embed_tokens.weight → embed_tokens.weight [[01.5]]
│              │                 ├─ value.data() → SafetensorWeights.data()
│              │                 │  ├─ self._load_tensor()
│              │                 │  │  ├─ locate tensor's file
│              │                 │  │  ├─ file_handle.get_buffer(self.name)
│              │                 │  │  │  └─ SafeTensor.getTensorMemory(info)
│              │                 │  │  │     └─ parentBuffer.createSubBuffer(
│              │                 │  │  │          8 + headerLength + data_offset,
│              │                 │  │  │          tensor_byte_size)
│              │                 │  │  └─ cache Buffer in _st_weight_map; return Buffer
│              │                 │  └─ WeightData(Buffer, name, dtype, shape)
│              │                 │     └─ host pointer → actual trained E values [[01.3]]
│              │                 │        ├─ immediate _load_tensor caller is SafetensorWeights.data()
│              │                 │        ├─ upstream caller is the adapter inside pipeline-model startup
│              │                 │        ├─ Buffer object retains access; its backing pages hold numbers
│              │                 │        └─ full mapped address range need not be resident all at once
│              │                 ├─ optional adapter dtype conversion → host buffer
│              │                 │  └─ conversion can allocate additional host storage
│              │                 └─ new_state_dict["embed_tokens.weight"] = WeightData
│              │                    └─ retained as self.state_dict [[01.5]]
│              │
│              ├─ model_config = self._create_model_config(state_dict)
│              ├─ self._init_distributed_runtime(session, model_config)
│              │
│              ├─ specs = self.graph_specs(model_config)
│              │  └─ self._single_device_spec(model_config)
│              │     ├─ single_model = Llama3(model_config)
│              │     │  └─ Llama3.__init__(config)         [embedding construction branch]
│              │     │     ├─ resolve embedding dtype / encoding / device
│              │     │     │  └─ vocab=32000, width=4096, encoding=None here [[01.4]]
│              │     │     │     ├─ dtype starts as config.dtype; device is config.devices[0]
│              │     │     │     ├─ GPTQ alternative chooses BF16 embedding with no embedding encoding
│              │     │     │     └─ configured embedding_output_dtype override applies afterward
│              │     │     ├─ embedding_layer = Embedding(...)
│              │     │     │  └─ Embedding.__init__(32000,4096,dtype,device,...)
│              │     │     │     ├─ Module.__init__()
│              │     │     │     │  └─ create _sublayers, _layer_weights,
│              │     │     │     │     _weight_values and _shared_weights registries
│              │     │     │     ├─ self.device = device
│              │     │     │     └─ self.weight = Weight("weight", dtype, ...)
│              │     │     │        ├─ Weight.__new__()   → declaration outside a graph
│              │     │     │        ├─ Weight.__init__()  → name/dtype/shape/device/flags [[01.4]]
│              │     │     │        │  ├─ name: "weight" initially; full name assigned by model association
│              │     │     │        │  ├─ dtype: declared representation; shape: (32000,4096)
│              │     │     │        │  ├─ device: intended placement; constructor does not copy E to GPU
│              │     │     │        │  ├─ quantization_encoding: optional packed representation metadata
│              │     │     │        │  ├─ align: required pointer byte alignment
│              │     │     │        │  ├─ sharding_strategy: optional distribution; one device here
│              │     │     │        │  ├─ _placeholder: forwarded into external-constant handling
│              │     │     │        │  └─ _has_alias: externally aliased storage affects placement/hoisting
│              │     │     │        │     → declaration only; checkpoint buffers supply all E values
│              │     │     │        └─ Module.__setattr__("weight", declaration)
│              │     │     │           └─ _layer_weights["weight"] = declaration [[01.5]]
│              │     │     └─ Transformer.__init__(..., embedding=embedding_layer)
│              │     │        ├─ Module.__init__()        → model registries
│              │     │        └─ self.embed_tokens = embedding
│              │     │           └─ Module.__setattr__("embed_tokens", embedding)
│              │     │              └─ _sublayers["embed_tokens"] = embedding
│              │     │                 → registered child + its Weight declaration [[01.5]]
│              │     │                 └─ single_model.embed_tokens.weight accesses the same declaration
│              │     │                    → _sublayers["embed_tokens"] + _layer_weights["weight"]
│              │     │                    → root _weight_values is still empty before _load_weights
│              │     │
│              │     ├─ _load_weights(single_model, self.state_dict)
│              │     │  └─ single_model.load_state_dict(state_dict, ...)
│              │     │     ├─ self._iter_named_weights() → traverse child / weight registries
│              │     │     │  └─ yields ("embed_tokens.weight", declaration, embedding_layer)
│              │     │     ├─ full_weight_name = "embed_tokens.weight"
│              │     │     ├─ data = state_dict[full_weight_name]
│              │     │     ├─ _array_from_weight_loader(...).data → E_host
│              │     │     ├─ validate dtype, shape and alignment
│              │     │     ├─ self._weight_values[full_weight_name] = data
│              │     │     │  └─ HOST VALUES ASSOCIATED HERE [[01.5]]
│              │     │     │     └─ self is the root single_model; data is the actual host Buffer
│              │     │     │        → dictionary retains the buffer reference, not 131 million Python scalars
│              │     │     └─ weight.name = full_weight_name → declaration's full name
│              │     │        ├─ module.state_dict() → concrete parameter values for initialization
│              │     │        ├─ module.raw_state_dict() → Weight declarations
│              │     │        └─ state_dict(auto_initialize=True) can zero missing values if requested
│              │     │           → this pretrained path supplies checkpoint values via _load_weights
│              │     │
│              │     ├─ Llama3.input_types → input_tree → ragged-batch input types
│              │     │  └─ tokens: int64["total_seq_len"] on target device
│              │     │     → symbolic input type; current token values arrive later [[01.6]]
│              │     │     ├─ rank=1, dtype=int64, device known; N=total active tokens in selected batch
│              │     │     ├─ symbolic contents are separate from a symbolic dimension
│              │     │     │  └─ even fixed shape [512] would receive its actual IDs only at execution
│              │     │     └─ row offsets and KV inputs accompany the packed token tensor
│              │     └─ GraphSpec(single_model, input_types, weights=single_model.state_dict())
│              │        └─ GraphSpec.weights_registry() → supplies named concrete buffers for init [[01.5]]
│              │
│              └─ compile_and_init_graphs(session, specs)
│                 │
│                 ├─ B1 · TRACE: spec.trace()
│                 │  └─ GraphSpec.trace → single_model.trace(...) → Llama3.trace(...)
│                 │     ├─ define forward(tokens, row_offsets, return_n_logits, *kv_inputs)
│                 │     └─ Graph(name, forward, input_types=...)
│                 │        ├─ create typed graph arguments / kernel declarations
│                 │        │  └─ Graph.inputs wraps IR arguments as Value objects
│                 │        │     └─ tokens.tensor is a TensorValue referencing that input, with no ID array
│                 │        ├─ with graph active: forward(*graph.inputs)
│                 │        │  ├─ reconstruct the KV input collection
│                 │        │  └─ self(tokens.tensor, kv_collection, ...)
│                 │        │     └─ Transformer.__call__(tokens, ...)
│                 │        │        ├─ h = self.embed_tokens(tokens)
│                 │        │        │  └─ Embedding.__call__(indices=%tokens) [[01.6]]
│                 │        │        │     ├─ TensorValue(indices).to(device)
│                 │        │        │     │  └─ reuse already-device graph input
│                 │        │        │     ├─ TensorValue(self.weight)
│                 │        │        │     │  └─ Weight._mlir_value → _add_weight_to_graph(weight)
│                 │        │        │     │     └─ Graph.add_weight(weight, force_initial_weight_on_host=True)
│                 │        │        │     │        │  force_initial_weight_on_host = not weight._has_alias
│                 │        │        │     │        │  → ordinary non-aliased E starts as an external CPU value
│                 │        │        │     │        ├─ same name + same object → reuse reference
│                 │        │        │     │        ├─ same name + different object → error
│                 │        │        │     │        └─ first registration
│                 │        │        │     │           ├─ CPU TensorType(dtype,[32000,4096])
│                 │        │        │     │           ├─ mo.constant_external(name,align,flags)
│                 │        │        │     │           │  └─ insert at graph-block start; alignment defaults to dtype
│                 │        │        │     │           ├─ graph._weights[name] = _GraphWeight(...)
│                 │        │        │     │           │  └─ retain declaration + original external reference
│                 │        │        │     │           └─ .to(weight.device) → record H→D transfer
│                 │        │        │     │              → external reference + placement [[01.6]]
│                 │        │        │     │              ├─ transfer placed after external reference
│                 │        │        │     │              ├─ same source/target device → reuse value
│                 │        │        │     │              └─ CPU↔device uses an always-ready chain
│                 │        │        │     │                 → eligible setup can move into INIT; no copy occurs now
│                 │        │        │     ├─ weight.to(device) → already placed; no extra transfer
│                 │        │        │     ├─ ops.gather(weight, indices, axis=0)
│                 │        │        │     │  └─ gather.py:gather(...) [[02]]
│                 │        │        │     │     ├─ validate axis / common device
│                 │        │        │     │     ├─ infer [] + [N] + [4096] → [N,4096]
│                 │        │        │     │     └─ Graph.current._add_op_generated(rmo.MoGatherOp,...)
│                 │        │        │     │        ├─ OpBuilder(active_block.end) → construct operation
│                 │        │        │     │        ├─ operands E/IDs; axis=0; typed result
│                 │        │        │     │        ├─ verify operation
│                 │        │        │     │        └─ [0].tensor → symbolic %X; INSERTED HERE [[02.1]]
│                 │        │        │     │           └─ one tensor-level gather encodes all X[t,j]=E[IDs[t],j]
│                 │        │        │     │              → dimensions/types/references recorded; rows not read yet
│                 │        │        │     │              └─ exact Python insertion arguments [[02.1]]:
│                 │        │        │     │                   return Graph.current._add_op_generated(
│                 │        │        │     │                       rmo.MoGatherOp,
│                 │        │        │     │                       result=TensorType(input.dtype, output_shape, input.device),
│                 │        │        │     │                       input=input,
│                 │        │        │     │                       indices=indices,
│                 │        │        │     │                       axis=builtin.IntegerAttr(builtin.IndexType(), axis),
│                 │        │        │     │                       output_param_decls=kgen.ParamDeclArrayAttr([]),
│                 │        │        │     │                   )[0].tensor
│                 │        │        │     │
│                 │        │        │     │  gather.py documentation example [reading note] [[02]]
│                 │        │        │     │  ├─ literal x=[[1,2],[3,4],[5,6]] and indices=[0,2]
│                 │        │        │     │  │  └─ ops.constant(...) for both → fixed result [[1,2],[5,6]]
│                 │        │        │     │  ├─ DeviceRef.CPU() makes that standalone example runnable
│                 │        │        │     │  └─ those lines are a docstring; Llama does not execute them
│                 │        │        │     │     → Llama E is a named external weight; IDs are a runtime input
│                 │        │        │     └─ if weight.quantization_encoding is not None
│                 │        │        │        └─ ops.dequantize(...) → optional graph branch
│                 │        │        │           [skipped in this unquantized route] [[05]]
│                 │        │        └─ _process_hidden_states(h=%X, ...) → rest of transformer
│                 │        └─ register graph outputs      → complete typed computation graph [[01.6]]
│                 │           ├─ schematic graph: external E_cpu → transfer → E_gpu
│                 │           │                                            │
│                 │           │                          %tokens ────────► gather → %X
│                 │           └─ RMO frontend form, schematic [[02.1]]
│                 │                %X = rmo.mo.gather(%E_gpu,%ids) [axis = 0]
│                 │                  : (!mo.tensor<[32000,4096],bf16>, !mo.tensor<[N],si64>)
│                 │                    -> !mo.tensor<[N,4096],bf16>
│                 │
│                 ├─ C · COMPILE: session.compile_reusing_mefs(traced_graph)
│                 │  ├─ compatible cached artifact → reuse; otherwise compile below [[02.1]]
│                 │  └─ InferenceSession.compile → compile_async
│                 │     └─ _compile_module → self._impl.compile(MLIR capsule,...)
│                 │        └─ native InferenceSession::compile
│                 │           └─ Engine::Context::compileModel
│                 │              └─ enqueue work → compileModelSync → CompiledModels::create
│                 │                 └─ format frontend → MOFContext::compileToBinary
│                 │                    └─ runGCPipeline   → transform traced graph [[02.1]]
│                 │                       │  Python compile waits for the async compilation result
│                 │                       │  → passes consume IR; they do not rerun Embedding.__init__/__call__
│                 │                       ├─ buildMoPipeline
│                 │                       │  ├─ seeded declarations OR ImportPackages/VerifyKernels
│                 │                       │  ├─ LegalizeRMOOps: RMO → MO
│                 │                       │  └─ shape processing / canonicalization / eligible folds
│                 │                       │     → external E + transfer survive constant-fold filtering [[01.7]]
│                 │                       │     └─ MO form, schematic: %X = mo.gather(%E_gpu,%ids) [axis=0] : ...
│                 │                       │        → same indexed row-selection rule; output [N,4096]
│                 │                       ├─ MOToMAP: lowerOp(...)
│                 │                       │  ├─ getMojoKernelAdaptor → resolve "mo.gather"
│                 │                       │  │  └─ P1 Gather.execute implementation [[03]]
│                 │                       │  ├─ mapMOOpToKernelImplementation(...)
│                 │                       │  └─ lowerToOpaque → map.iter.opaque / map.call.opaque
│                 │                       │     → E/ID readers + X writer closures [[02.1]]
│                 │                       │     └─ MAP form, schematic:
│                 │                       │          %X = map.iter.opaque inputs(%E,%ids) outputs(%out) {
│                 │                       │            %readE   = map.iter.prologue { map.load ... }
│                 │                       │            %readIDs = map.iter.prologue { map.load ... }
│                 │                       │            %writeX  = map.iter.epilogue { map.store ... }
│                 │                       │            map.call.opaque @...Gather[axis=0:index]
│                 │                       │              inputs(%readE,%readIDs) outputs(%writeX)
│                 │                       │              kernelName = "mo.gather"
│                 │                       │          }
│                 │                       │          → fused tensor interfaces describe loads/stores
│                 │                       ├─ buildMapPipeline → FuseKernels / outline bodies
│                 │                       │  └─ eligible fusion → materialization/launches may change [[01.7]]
│                 │                       ├─ MAPToMOGG → mogg.routine / mogg.call.opaque
│                 │                       │  └─ pointers + dimensions + device context
│                 │                       │     └─ MOGG form, schematic:
│                 │                       │          mogg.routine ... (%pE,%pIDs,%pX,%N,%ctx) {
│                 │                       │            %shape = mogg.shape.create ...
│                 │                       │            %view = mogg.tensor.create ...
│                 │                       │            mogg.call.opaque @...Gather ...
│                 │                       │          }
│                 │                       │          → known 32000/4096, dynamic N, reconstructed views
│                 │                       ├─ buildMoggPipeline → ConformCallOperands / OutlineRoutines
│                 │                       │  └─ define the selected implementation interface [[02.1]]
│                 │                       ├─ MOGGToMGP
│                 │                       │  ├─ lower(MO::ConstantExternalOp)
│                 │                       │  │  └─ byte size + name/alignment/flags → external-buffer lookup
│                 │                       │  ├─ lower(MO::TransferOp)
│                 │                       │  │  └─ createOutputStorage → bufferTransferFromHost
│                 │                       │  │     → device allocation / copy / source-lifetime dependency [[01.8]]
│                 │                       │  │     └─ mgp.buffer.host_to_device / BufferHostToDeviceOp
│                 │                       │  │        └─ emitMojo builds the runtime copy call
│                 │                       │  └─ RoutineOp::lowerToAsync
│                 │                       │     └─ buffers + output storage + readiness chains
│                 │                       │        → asynchronous routine / outlined call [[02.1]]
│                 │                       │        └─ mixed MGP/MOGG form, schematic:
│                 │                       │             mgp.model @llama3 ... init (...) { ... }
│                 │                       │             execute (...,%ids:!mgp.buffer,...) {
│                 │                       │               %X = mgp.buffer.alloc ...   // if materialized
│                 │                       │               mogg.routine.async (...) {
│                 │                       │                 mogg.async.unpack ...
│                 │                       │                 mogg.call @gather_stub(...)
│                 │                       │                 mogg.async.ready ...
│                 │                       │                 mogg.output ...
│                 │                       │               }
│                 │                       │             }
│                 │                       │             → MGP storage/execution + MOGG stub code until emission
│                 │                       ├─ buildMgpPipeline
│                 │                       │  ├─ ExecInvariantCodeMotionPass
│                 │                       │  │  ├─ eligible immutable E setup → INIT
│                 │                       │  │  └─ gather(current IDs) → EXECUTE
│                 │                       │  │     [hasAlias/effects/dependencies constrain hoisting] [[01.7]]
│                 │                       │  │     ├─ before: lookup → allocate E_gpu → H→D → gather(current IDs)
│                 │                       │  │     └─ after: INIT lookup/allocation/copy → retained E/readiness
│                 │                       │  │                EXECUTE current IDs + retained E → gather
│                 │                       │  ├─ buffer reuse → memory planning → deferred allocation
│                 │                       │  ├─ LowerPrimitives / routine outlining / ABI preparation
│                 │                       │  └─ EmitMojo → CallOpaqueOp::emitMojo
│                 │                       │     └─ generated Gather.execute[target="gpu",axis=0,...]
│                 │                       │        → references P1 definitions; CUDA selected by context [[02.1]]
│                 │                       │        └─ call syntax, schematic; parameters abbreviated:
│                 │                       │             Gather.execute[target="gpu",_trace_name=...,axis=0](
│                 │                       │                 X_output_view,E_input_view,IDs_input_view,ctx)
│                 │                       ├─ JitCompileKernels::compileMojoToBinary
│                 │                       │  ├─ parse emitted Mojo + imported definitions → LIT
│                 │                       │  │  └─ parsed program / definitions; model graph and P1 code meet
│                 │                       │  ├─ runGenerateLibraryPipeline → KGEN
│                 │                       │  │  └─ generative definitions / compile-time parameters
│                 │                       │  ├─ cache miss → runElaborationPipeline
│                 │                       │  │  └─ specialize dtype/rank/target/closures/known dimensions
│                 │                       │  │     ├─ produce host launcher + GPU kernel bodies
│                 │                       │  │     └─ elaborated computation, semantic pseudocode:
│                 │                       │  │          row = load_i64(IDs,t)
│                 │                       │  │          value_vector = E.load(row,j...j+W-1)
│                 │                       │  │          X.store(t,j...j+W-1,value_vector)
│                 │                       │  │          → N dynamic; implementation selects vector width W
│                 │                       │  └─ ObjectCompiler.emitArchive
│                 │                       │     └─ KGEN/POP → LLVM dialect → LLVM IR
│                 │                       │        ├─ host object code → runtime/launch glue
│                 │                       │        └─ CUDA PTX → cubin → device instructions [[02.1]]
│                 │                       │           ├─ scalar LLVM equivalent, schematic BF16 bit copy:
│                 │                       │           │    %row = load i64, ptr %id_addr
│                 │                       │           │    %base = mul i64 %row, 4096
│                 │                       │           │    %off = add i64 %base, %j
│                 │                       │           │    %src = getelementptr i16, ptr %E, i64 %off
│                 │                       │           │    %v = load i16, ptr %src
│                 │                       │           │    store i16 %v, ptr %dst
│                 │                       │           └─ scalar PTX equivalent, schematic:
│                 │                       │                ld.global.u64 row, [id_addr];
│                 │                       │                ... address arithmetic / thread bounds ...
│                 │                       │                ld.global.b16 value, [E_addr];
│                 │                       │                st.global.b16 [X_addr], value;
│                 │                       │                → actual code may vectorize loads/stores
│                 │                       │                → integer address work; no floating-point contraction
│                 │                       └─ convertMGPToMEF → translateMLIRToMEF
│                 │                          └─ INIT/EXECUTE plans + dependencies + code resources
│                 │                             → compiled whole-model artifact [[02.1]]
│                 │                             ├─ device-specific primitive names prepared for serialization
│                 │                             └─ invokables, operands, results, readiness, attributes, resources
│                 │                                → MEF is a binary model representation, not a single .mojo file
│                 │
│                 └─ D · INITIALIZE: session.init_all(compiled, weights_registry=weights)
│                    └─ native InferenceSession::loadAll(...)
│                       ├─ buildWeightsFromDict(...)
│                       │  └─ "embed_tokens.weight" → p_host + retained owner [[01.5]]
│                       │     ├─ native DLPack wrappers retain shared ownership
│                       │     └─ read-only NumPy path borrows a pointer; producer must remain alive
│                       └─ InferenceSession::load(...)
│                          └─ runtimeContext->initModel(model, registry)
│                             └─ AsyncRT CPU worker → createExecutableModel(...)
│                                ├─ load code resources / resolve compiled symbols [[02.1]]
│                                └─ Model::setup → initFn->invoke(initArgs,cpuDevice)
│                                   ├─ mgp_buffer_constant_external_cpu
│                                   │  └─ weights_registry_lookup_mojo_string
│                                   │     └─ pointer + alignment check → TensorBufferRef wrapper
│                                   │        → references existing E_host values [[01.7]]
│                                   │        └─ TensorBufferRef::createWithNonTrackedMemory(...)
│                                   │           → wraps existing numerical storage instead of inventing values
│                                   ├─ mgp_buffer_alloc → dev_context.enqueue_create_buffer
│                                   │  └─ device allocation → destination p_gpu for E [[01.8]]
│                                   ├─ mgp_buffer_host_to_device → dev_ctx.enqueue_copy
│                                   │  └─ AsyncRT_DeviceContext_HtoD_async
│                                   │     └─ CUDADeviceContext::enqueueCopyToDevice
│                                   │        └─ cuMemcpyHtoDAsync_v2(dst,src,byteSize,stream_)
│                                   │           → ACTUAL E HOST→GPU COPY ENQUEUED [[01.8]]
│                                   │           ├─ src = p_host: host RAM/system DRAM, commonly DDR
│                                   │           ├─ dst = p_gpu: discrete-GPU VRAM, typically HBM/GDDR
│                                   │           └─ two-byte E payload: 32000×4096×2 = 262,144,000 bytes
│                                   └─ retain setup outputs + readiness state
│                                      └─ source alive through copy; stream/dependencies order use
│                                         → E_device reused by later model executions [[01.8]] [[01.9]]
│                                         ├─ bufferTransferFromHost adds synchronization/lifetime dependency
│                                         ├─ native session awaits model initialization
│                                         ├─ enqueue return alone does not mean the GPU copy completed
│                                         └─ after completion, E_device contains the actual trained numbers
│
├─ E · EXECUTE: a request becomes part of a scheduled batch
│  ├─ prompt text → tokenizer → actual IDs               → IDs select trained E rows [[01.1]]
│  ├─ _stage_ragged_token_inputs(...)
│  │  └─ pack actual int64 IDs / row offsets → device token inputs; KV inputs accompany call [[01.6]]
│  └─ LlamaModelBase.execute(model_inputs)
│     └─ self.model.execute(*model_inputs.buffers)
│        └─ ModelHandle::executePreparedDeviceTensors
│           └─ executeFromDriver → ExecutableModel::execute
│              └─ EXECUTE invokable → MEFExecutor::execute
│                 ├─ AsyncValue dependencies → ready work
│                 └─ mgp_generic_execute
│                    ├─ select compiled function pointer; inline or enqueue by task policy
│                    └─ compiled host stub                [source ancestry below] [[02.1]]
│                       │  specialization/inlining can combine helper frames in the binary
│                       └─ Gather.execute(...)
│                          ├─ input_fn → E load closure
│                          ├─ indices_fn → ID load closure
│                          ├─ output_fn → X store closure
│                          └─ nn.gather_scatter.gather(...) [[03]]
│                             └─ closure overload → _gather_impl(has_prefetch=False)
│                                │  registered wrapper uses this overload
│                                │  → separate TileTensor overload has a prefetch path; not used here
│                                ├─ check shape / choose SIMD width
│                                ├─ axis 0, rank 2 → non-last-axis path
│                                └─ max.algorithm.elementwise
│                                   └─ _elementwise_impl[target="gpu"]
│                                      └─ _elementwise_impl_gpu → scheduling variant
│                                         └─ ctx.enqueue_function(kernel,...)
│                                            └─ AsyncRT_DeviceContext_enqueueFunctionDirect
│                                               └─ CUDA enqueueFunctionExecDirect
│                                                  └─ cuLaunchKernelEx(...) [[02.1]]
│                                                     └─ GPU WORK [asynchronous device boundary]
│                                                        └─ gather_elementwise_fn_wrapper
│                                                           ├─ output coordinate (t,j)
│                                                           ├─ row = IDs[t]
│                                                           ├─ input coordinate (row,j)
│                                                           ├─ load E[row,j...]
│                                                           └─ store X[t,j...] [[04]]
│                                                              → X[t,j] = E[IDs[t],j]
│                                                              → subsequent model operations
│                                                              → optional recorded dequantization if encoded [[05]]
│                                                              → full decoder eventually returns configured outputs
│                                                                 (for example logits), not only embedding X
│
│  Execution readiness [[02.1]]
│  ├─ GraphRT/AsyncRT dependencies govern host work becoming runnable
│  ├─ GPU stream ordering/synchronization governs device completion
│  └─ host launcher returning from enqueue does not prove the GPU kernel finished
│
└─ F · REUSE / LIFETIME                                  [resource summary across calls]
   ├─ checkpoint file persists in model directory / cache [[01.2]]
   ├─ E_host: loader/state/registry owners retain actual host storage
   │  └─ optional _maybe_release_host_weights() after initialization
   │     └─ MODULAR_MAX_RELEASE_HOST_WEIGHTS=1 path; default retains host references [[01.9]]
   │        ├─ supported GPU-model opt-in can release mappings / host references
   │        ├─ default host storage can coexist with retained GPU copy throughout serving
   │        └─ CPU execution uses host weights in place
   ├─ E_device [32000,4096] retained by initialized model → same trained table each call [[01.9]]
   ├─ invocation A: IDs=[1,15043,3186] → X rows E[1,:],E[15043,:],E[3186,:]
   ├─ invocation B: IDs=[29901] → X row E[29901,:]        → fresh IDs/activation, reused model [[01.6]]
   │  ├─ same compiled dynamic-input graph, subject to input/serving limits
   │  ├─ new token contents do not rerun Python embedding construction/tracing
   │  └─ IDs and X belong to current execution and its downstream work
   └─ two-byte, contiguous row-major illustration
      ├─ address(E[id,j]) = p_gpu + 2 × (id × 4096 + j)
      ├─ full E = 250 MiB; each selected row = 8 KiB
      ├─ N=512 prefill X = 4 MiB; N=1 decode X = 8 KiB   → logical payloads [[01.9]]
      ├─ int64 ID buffer: 512×8=4096 bytes prefill; 1×8=8 bytes single-request decode
      ├─ gather contraction MACs = 0; work is coordinate/address calculation + indexed reads/writes
      ├─ fusion can change materialized X / temporary storage and launch count
      ├─ caching/vectorization affect traffic; these sizes are not measured bandwidth or timings
      └─ encoded layouts use their own packed payload/scales; two-byte table arithmetic does not apply
```

The constructor, graph trace, compilation, INIT and repeated EXECUTE branches run at different points in the lifecycle. Numbered links lead to the original explanations and exact source references for these same branches. [[01]] [[02.1]]
