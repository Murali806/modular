<p class="embedding-scope"><b>SOURCE</b> · Combined from 01.1–01.9, 02 / 02.1 and 03–05. One-device Llama 2 7B geometry through the shared Llama3 implementation; safetensors, ordinary unquantized E, CUDA backend. BF16 is an illustrative compatible dtype; serving must pass the revision’s encoding checks. This tree joins build, startup, compiler and execution phases. Compiled helper names show source ancestry; optimization can inline them. IR, generated-code and assembly examples are schematic, not captured dumps or standalone compilable programs.</p>

**Read from top to bottom.** The numbered links open the matching section below, including any enclosing cells. Short notes identify what each branch produces. E is the retained **[32000,4096]** trained table; IDs are the current **[N]** token input; X is the resulting **[N,4096]** activation. [[01.1]]

**Source navigation:** Select the bold blue text at any parent call or leaf to open its source file at the exact line; hover to see the path and line. Numbered links open the detailed explanations. Schematic IR, assembly, arithmetic and memory examples link to their source basis, not a captured dump or measurement.

**Annotation key:** `IN` = values a call receives; `OUT` = returned result; `SET` = stored state or writes; `DO` = purpose; `WATCH` = a variable or distinction to follow in the source. Constructors use `SET` because `__init__` returns `None`. Compiler notes describe IR effects; runtime notes describe actual buffers and work. Signatures remain abbreviated.

```text
LLAMA EMBEDDING — full combined call stack
│
├─ 0 · OBJECTS / VALUES USED THROUGHOUT THE TREE [[01.1]]
│  WATCH: N = total active tokens in this batch; D = 4096; B = number of requests.
│  WATCH: single_model = Python Llama3 module; pipeline-model self.model = initialized engine Model.
│  WATCH: TensorValue = graph reference; Buffer = concrete storage; E_host/p_gpu are teaching labels.
│  WATCH: ctx in a Mojo kernel = DeviceContext; it is different from a request TextContext.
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
│        │     IN: package sources + dependency labels; SET: build target with imports needed by its definitions.
│        │     └─ precompile → builtin_kernels.mojoc
│        │        OUT: reusable compiled package definitions; model-specific specialization happens in branch C.
│        │        └─ graph_compiler/builtin_kernels/gather_scatter.mojo
│        │           └─ @extensibility.register("mo.gather")
│        │              SET: graph operation name → Gather implementation contract; registration supplies compiler lookup.
│        │              └─ Gather.execute(...)           → graph-name wrapper [[03]]
│        │                 └─ signature, abbreviated: execute[target,_trace_name,axis](
│        │                      output,input,indices,ctx) → output argument comes first
│        ├─ //max:nn → nn.mojoc
│        │  └─ nn/gather_scatter.mojo                     → numerical helpers [[04]]
│        └─ MojoRegistry::resolveBinaryPackagePath(...)
│           IN: requested package + configured search paths; OUT: resolved binary-package path or an error.
│           └─ find .mojoc definitions on import paths    → available for compilation [[02.1]]
│              └─ P1 supplies reusable code/types/registration; it carries no request IDs
│                 → Python creates the RMO/MO model graph; P1 supplies implementation definitions
│                 → those two inputs meet at kernel resolution and generated Mojo compilation
│
├─ B · PYTHON STARTUP: TextGenerationPipeline.__init__(...)
│  IN: pipeline_config, pipeline_model class, weight_adapters, tokenizer, memory_plan.
│  SET: serving objects; WATCH: model_config here is pipeline_config.model (MAXModelConfig).
│  ├─ InferenceSession(...)                              → compiler/runtime session [[02.1]]
│  │  IN: runtime devices + optional MEF import/export settings; SET: self.session.
│  │  DO: own the compiler/runtime context used to compile, initialize and execute models.
│  │
│  ├─ weight_paths = model_config.resolved_weight_paths()
│  │  IN: selected checkpoint filenames/repository/revision; OUT: list[Path] to local weight files.
│  │  WATCH: weight_paths are filenames; the actual tensor bytes are exposed by the loader below.
│  │  ├─ local model directory → its checkpoint paths
│  │  └─ online repository → download_weight_files(...)
│  │     IN: huggingface_model_id, filenames, revision, force_download; OUT: cached/downloaded local paths.
│  │     ├─ existing paths / all selected files cached → reuse local paths
│  │     └─ cache miss → hf_hub_download(...)
│  │        OUT: path for one requested file; the caller collects those paths before opening the weights.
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
│  │  IN: nonempty, existing paths; OUT: Weights reader selected by format.
│  │  DO: create the checkpoint-access object; pipeline_model receives that object as weights.
│  │  └─ weights_format(paths) → safetensors branch
│  │     └─ SafetensorWeights(paths) → SafetensorWeights.__init__(...)
│  │        SET: _filepaths, _tensors_to_file_idx, _st_file_handles and initially empty _st_weight_map.
│  │        WATCH: tensor-name → shard-index lookup and mapped-handle cache are separate from tensor-buffer cache.
│  │        ├─ inspect tensor keys; retain name → file index
│  │        └─ safe_open(filepath), CPU default
│  │           IN: one shard path; OUT: SafeTensor handle that exposes keys/metadata and named buffer access.
│  │           └─ SafeTensor::get → device->memmapFile(path) [Step1* · map whole shard]
│  │              DO: obtain backing file storage, parse the header, and retain metadata plus parentBuffer.
│  │              └─ retain mapped file handles          → host-addressable file storage [[01.3]]
│  │                 ├─ OS page cache may already contain the checkpoint's pages
│  │                 ├─ mapping exposes a virtual-address range; pages become resident as needed
│  │                 └─ reading/copying accesses those pages; mapping is not the GPU transfer
│  │
│  │  Retained reader / handle lookup [[01.3]]
│  │  weights: SafetensorWeights
│  │  │
│  │  ├─ _tensors_to_file_idx["model.embed_tokens.weight"]
│  │  │  └─ identifies the shard index
│  │  │
│  │  ├─ _filepaths[shard index]
│  │  │  └─ identifies the checkpoint file
│  │  │
│  │  ├─ _st_file_handles[filepath]
│  │  │  └─ SafeTensor handle                  ← access the retained object here
│  │  │     └─ get_buffer("model.embed_tokens.weight")
│  │  │        └─ E_host: Buffer               ← access the actual tensor data here
│  │  │
│  │  └─ _st_weight_map["model.embed_tokens.weight"]
│  │     └─ _load_tensor() caches that Buffer for subsequent tensor reads
│  │  WATCH: object lookup map; _st_weight_map starts empty and the adapter's value.data() fills it below.
│  │  WATCH: this Buffer exposes the host values; transfer into GPU E happens later. [[01.8]]
│  │
│  ├─ evaluate adapter=weight_adapters.get(weights_format(weight_paths))
│  │  OUT: format-specific name/dtype converter; .get can return None when no adapter is registered.
│  │  └─ Llama safetensors route selects convert_safetensor_state_dict [[01.3]]
│  │
│  └─ pipeline_model(..., weights=reader, adapter=...)
│     IN: session, devices, reader, adapter, KV settings and memory plan; OUT: self._pipeline_model.
│     WATCH: return_logits is ALL for echo, otherwise LAST_TOKEN; it controls whole-model outputs.
│     └─ Llama3Model.__init__ → LlamaModelBase.__init__
│        SET: pipeline-model state and self.model from load_model(session); this wraps the serving model.
│        WATCH: the Python Llama3 graph-building object is constructed later as single_model.
│        ├─ parent retains self.weights and self.adapter
│        └─ self.load_model(session)
│           OUT: initialized decoder engine Model, selected from load_graphs(session)[GraphRole.DECODER].
│           └─ self.load_graphs(session)
│              DO: orchestrate checkpoint adaptation, graph construction, compile/init and batch-processor wiring.
│              OUT: role → engine Model mapping; SET: self.compiled_modules retains compiled callables.
│              │
│              ├─ self._load_state_dict()
│              │  OUT/SET: adapted parameter mapping returned and retained as pipeline-model self.state_dict.
│              │  └─ PipelineModelWithKVCache._load_state_dict()
│              │     └─ parse_state_dict_from_weights(...)
│              │        IN: reader + adapter + configuration; OUT: dict[str, WeightData].
│              │        DO: invoke the adapter with named reader views; without one, call .data() for every named weight.
│              │        ├─ dict(weights.items())         → named views sharing file handles
│              │        │  WATCH: each value is a named Weights view; iterating names does not itself call value.data().
│              │        └─ convert_safetensor_state_dict(...)
│              │           └─ _convert_safetensor_with_model_config(...)
│              │              IN: checkpoint-name → reader-view mapping + HF/model settings; OUT: new_state_dict.
│              │              WATCH: safetensor_name is the old key; max_name is its model-facing key; cast_from/cast_to guide conversion.
│              │              └─ for each checkpoint parameter, including E
│              │                 ├─ model.embed_tokens.weight → embed_tokens.weight [[01.5]]
│              │                 ├─ value.data() → SafetensorWeights.data()
│              │                 │  IN: named view (self.name selects E); OUT: WeightData wrapping its Buffer and tensor metadata.
│              │                 │  ├─ self._load_tensor() [Step2* · reuse Step1* mapping]
│              │                 │  │  DO: reuse _st_weight_map[self._prefix], or locate the tensor through its retained shard handle from Step1*.
│              │                 │  │  OUT: concrete Buffer; WATCH: self.name, filepath and tensor. A repeated lookup reuses the cached object.
│              │                 │  │  ├─ locate tensor's file
│              │                 │  │  ├─ file_handle.get_buffer(self.name)
│              │                 │  │  │  IN: tensor name; OUT: shaped/dtyped Buffer view over that tensor's byte range in the mapped shard.
│              │                 │  │  │  └─ SafeTensor.getTensorMemory(info)
│              │                 │  │  │     IN: TensorInfo offsets and byte size; OUT: sub-buffer retaining the corresponding parent storage.
│              │                 │  │  │     WATCH: offsets are relative to payload start; 8 + headerLength skips the file header.
│              │                 │  │  │     └─ parentBuffer.createSubBuffer(
│              │                 │  │  │          8 + headerLength + data_offset,
│              │                 │  │  │          tensor_byte_size)
│              │                 │  │  └─ cache Buffer in _st_weight_map; return Buffer
│              │                 │  └─ WeightData(Buffer, name, dtype, shape)
│              │                 │     WATCH: .data holds the numerical Buffer; .dtype/.shape describe how to interpret its elements.
│              │                 │     └─ host pointer → actual trained E values [[01.3]]
│              │                 │        ├─ immediate _load_tensor caller is SafetensorWeights.data()
│              │                 │        ├─ upstream caller is the adapter inside pipeline-model startup
│              │                 │        ├─ Buffer object retains access; its backing pages hold numbers
│              │                 │        └─ full mapped address range need not be resident all at once
│              │                 ├─ optional adapter dtype conversion → host buffer
│              │                 │  WATCH: WeightData.astype(...) may change the representation before binding; use the resolved dtype.
│              │                 │  └─ conversion can allocate additional host storage
│              │                 └─ new_state_dict["embed_tokens.weight"] = WeightData
│              │                    WATCH: the dictionary key is the model lookup name; the wrapped checkpoint name can still be original.
│              │                    Step2* recap: Locate the tensor in its already-open shard, create a Buffer view over its bytes, and cache that view.
│              │                    NOTE: sub-buffer / Buffer view = the same mapped tensor slice here, before optional adapter dtype conversion.
│              │                    NOTE: retains slice address, byte size and parent mapping from Step1*; the Python Buffer adds shape/dtype.
│              │                    NOTE: shares existing trained bytes; Step2* creates no second mmap or tensor-payload copy.
│              │                    └─ retained as self.state_dict [[01.5]]
│              │
│              ├─ model_config = self._create_model_config(state_dict)
│              │  IN: load context + checkpoint metadata; OUT: finalized architecture settings (Llama3Config here).
│              │  WATCH: this model_config differs from the serving MAXModelConfig in TextGenerationPipeline.
│              ├─ self._init_distributed_runtime(session, model_config)
│              │  DO: shared distributed-runtime hook; the inherited implementation does nothing for this Llama route.
│              │
│              ├─ specs = self.graph_specs(model_config)
│              │  IN: finalized architecture config; OUT: {GraphRole.DECODER: GraphSpec}.
│              │  DO: select data-parallel, tensor-parallel or the single-device branch followed here.
│              │  └─ self._single_device_spec(model_config)
│              │     OUT: GraphSpec combining a constructed module, bound input types and its concrete weight registry.
│              │     ├─ single_model = Llama3(model_config)
│              │     │  └─ Llama3.__init__(config)         [embedding construction branch]
│              │     │     IN: model dimensions/dtype/devices and architecture policies; SET: Python layers and weight declarations.
│              │     │     WATCH: config.vocab_size=32000 and config.hidden_size=4096 determine E's two axes.
│              │     │     ├─ resolve embedding dtype / encoding / device
│              │     │     │  └─ vocab=32000, width=4096, encoding=None here [[01.4]]
│              │     │     │     ├─ dtype starts as config.dtype; device is config.devices[0]
│              │     │     │     ├─ GPTQ alternative chooses BF16 embedding with no embedding encoding
│              │     │     │     └─ configured embedding_output_dtype override applies afterward
│              │     │     ├─ embedding_layer = Embedding(...)
│              │     │     │  └─ Embedding.__init__(32000,4096,dtype,device,...)
│              │     │     │     IN: vocab_size, hidden_dim, dtype, DeviceRef, optional encoding/name; SET: self.device and self.weight.
│              │     │     │     ├─ Module.__init__()
│              │     │     │     │  WATCH: _sublayers tracks child modules; _layer_weights tracks declarations owned by this layer.
│              │     │     │     │  WATCH: _weight_values retains concrete arrays; _shared_weights tracks shared declarations.
│              │     │     │     │  └─ create _sublayers, _layer_weights,
│              │     │     │     │     _weight_values and _shared_weights registries
│              │     │     │     ├─ self.device = device
│              │     │     │     └─ self.weight = Weight("weight", dtype, ...)
│              │     │     │        ├─ Weight.__new__()   → declaration outside a graph
│              │     │     │        │  DO: create a declaration outside an active Graph; __init__ then records its metadata.
│              │     │     │        ├─ Weight.__init__()  → name/dtype/shape/device/flags [[01.4]]
│              │     │     │        │  SET: the fields listed below; __init__ returns None and establishes the declaration's contract.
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
│              │     │     │           IN: attribute name + Weight object; SET: attribute and layer registry used by named-weight traversal.
│              │     │     │           └─ _layer_weights["weight"] = declaration [[01.5]]
│              │     │     └─ Transformer.__init__(..., embedding=embedding_layer)
│              │     │        IN: constructed embedding and other model components; SET: transformer ownership of those layers.
│              │     │        ├─ Module.__init__()        → model registries
│              │     │        └─ self.embed_tokens = embedding
│              │     │           └─ Module.__setattr__("embed_tokens", embedding)
│              │     │              SET: parent→child association; this path supplies the embed_tokens prefix during name traversal.
│              │     │              └─ _sublayers["embed_tokens"] = embedding
│              │     │                 → registered child + its Weight declaration [[01.5]]
│              │     │                 └─ single_model.embed_tokens.weight accesses the same declaration
│              │     │                    → _sublayers["embed_tokens"] + _layer_weights["weight"]
│              │     │                    → root _weight_values is still empty before _load_weights
│              │     │
│              │     ├─ _load_weights(single_model, self.state_dict)
│              │     │  IN: Python module + adapted checkpoint mapping; SET: module parameter values through load_state_dict.
│              │     │  WATCH: override_quantization_encoding=True, weight_alignment=1, strict=False in this helper.
│              │     │  └─ single_model.load_state_dict(state_dict, ...)
│              │     │     DO: match declared full names to supplied arrays, validate each matched value, then retain it.
│              │     │     WATCH: strict=False relaxes missing/unused-key errors; supplied values still undergo validation.
│              │     │     ├─ self._iter_named_weights() → traverse child / weight registries
│              │     │     │  OUT: iterator of (full_name, Weight declaration, owning Module); hierarchical paths must be unique.
│              │     │     │  └─ yields ("embed_tokens.weight", declaration, embedding_layer)
│              │     │     ├─ full_weight_name = "embed_tokens.weight"
│              │     │     ├─ data = state_dict[full_weight_name]
│              │     │     ├─ _array_from_weight_loader(...).data → E_host
│              │     │     │  IN: Weight declaration + WeightData; OUT: validated loader data whose .data is the concrete array.
│              │     │     ├─ validate dtype, shape and alignment
│              │     │     ├─ self._weight_values[full_weight_name] = data
│              │     │     │  └─ HOST VALUES ASSOCIATED HERE [[01.5]]
│              │     │     │     └─ self is the root single_model; data is the actual host Buffer
│              │     │     │        → dictionary retains the buffer reference, not 131 million Python scalars
│              │     │     └─ weight.name = full_weight_name → declaration's full name
│              │     │        ├─ module.state_dict() → concrete parameter values for initialization
│              │     │        │  OUT: dict[str, DLPackArray]; here the loaded Buffer values are carried forward by reference.
│              │     │        ├─ module.raw_state_dict() → Weight declarations
│              │     │        │  OUT: dict[str, Weight]; useful when inspecting names/shapes/placement before numerical execution.
│              │     │        └─ state_dict(auto_initialize=True) can zero missing values if requested
│              │     │           → this pretrained path supplies checkpoint values via _load_weights
│              │     │
│              │     ├─ Llama3.input_types → input_tree → ragged-batch input types
│              │     │  WATCH: the actual spec calls input_tree(self.kv_params) and binds that tree's input types.
│              │     │  IN/OUT contract: tokens, input_row_offsets, return_n_logits, then flattened KV inputs (one device).
│              │     │  └─ tokens: int64["total_seq_len"] on target device
│              │     │     → symbolic input type; current token values arrive later [[01.6]]
│              │     │     ├─ rank=1, dtype=int64, device known; N=total active tokens in selected batch
│              │     │     ├─ symbolic contents are separate from a symbolic dimension
│              │     │     │  └─ even fixed shape [512] would receive its actual IDs only at execution
│              │     │     └─ row offsets and KV inputs accompany the packed token tensor
│              │     └─ GraphSpec(single_model, input_types, weights=single_model.state_dict())
│              │        WATCH: spec.module=single_model, spec.name="llama3", spec.input_types=bound tree, spec.weights=buffers.
│              │        DO: bundle what trace and init need; creating this spec does not itself run inference.
│              │        └─ GraphSpec.weights_registry() → supplies named concrete buffers for init [[01.5]]
│              │           OUT: explicitly supplied spec.weights, or module.state_dict() when no explicit registry is set.
│              │
│              └─ compile_and_init_graphs(session, specs)
│                 IN: role→GraphSpec mapping; OUT: role→CompiledCallable mapping, with initialized .engine_model.
│                 WATCH: traced_graph is IR; compiled is a CompiledModel; weights is the merged name→array registry.
│                 │
│                 ├─ B1 · TRACE: spec.trace()
│                 │  OUT: Graph; tracing runs Python graph-building calls against typed placeholder arguments.
│                 │  └─ GraphSpec.trace → single_model.trace(...) → Llama3.trace(...)
│                 │     IN: flattened input-type tree + graph name/extensions; OUT: graph returned by the Llama trace override.
│                 │     ├─ define forward(tokens, row_offsets, return_n_logits, *kv_inputs)
│                 │     │  WATCH: actual parameter name is input_row_offsets; all arguments here are graph Value wrappers.
│                 │     │  OUT: DecoderOutputs; return_n_logits controls the model's requested logit rows, not E's vocabulary size.
│                 │     └─ Graph(name, forward, input_types=...)
│                 │        IN: name, callable, tensor/buffer types; DO: create graph arguments and invoke forward to capture ops.
│                 │        ├─ create typed graph arguments / kernel declarations
│                 │        │  └─ Graph.inputs wraps IR arguments as Value objects
│                 │        │     OUT: typed argument wrappers in input order; .tensor accesses a tensor-typed symbolic argument.
│                 │        │     └─ tokens.tensor is a TensorValue referencing that input, with no ID array
│                 │        ├─ with graph active: forward(*graph.inputs)
│                 │        │  ├─ reconstruct the KV input collection
│                 │        │  │  DO: unflatten kv_inputs with self.kv_params; WATCH: kv_collections[0] is this device's KV bundle.
│                 │        │  └─ self(tokens.tensor, kv_collection, ...)
│                 │        │     └─ Transformer.__call__(tokens, ...)
│                 │        │        IN: symbolic tokens + KV bundle + logit/row-offset controls; OUT: whole-decoder symbolic outputs.
│                 │        │        WATCH: h is the evolving hidden activation; immediately after embedding it has shape [N,4096].
│                 │        │        ├─ h = self.embed_tokens(tokens)
│                 │        │        │  └─ Embedding.__call__(indices=%tokens) [[01.6]]
│                 │        │        │     IN: TensorValueLike indices [N]; OUT: result, a TensorValue [N,4096] on self.device.
│                 │        │        │     DO: record lookup operations during trace; the same Python object supplies its Weight declaration.
│                 │        │        │     ├─ TensorValue(indices).to(device)
│                 │        │        │     │  DO: normalize the graph-value wrapper and ensure its placement; this is graph construction.
│                 │        │        │     │  └─ reuse already-device graph input
│                 │        │        │     ├─ TensorValue(self.weight)
│                 │        │        │     │  DO: ask the declaration for its graph value; this triggers lazy registration in the active Graph.
│                 │        │        │     │  └─ Weight._mlir_value → _add_weight_to_graph(weight)
│                 │        │        │     │     WATCH: Graph.current must exist; helper returns Graph.add_weight(...), property exposes its IR value.
│                 │        │        │     │     └─ Graph.add_weight(weight, force_initial_weight_on_host=True)
│                 │        │        │     │        IN: declaration + initial-placement policy; OUT: TensorValue referencing E at the requested device.
│                 │        │        │     │        SET: graph._weights entry and external/transfer IR; the supplied trained buffer is bound during INIT.
│                 │        │        │     │        │  force_initial_weight_on_host = not weight._has_alias
│                 │        │        │     │        │  → ordinary non-aliased E starts as an external CPU value
│                 │        │        │     │        ├─ same name + same object → reuse reference
│                 │        │        │     │        ├─ same name + different object → error
│                 │        │        │     │        └─ first registration
│                 │        │        │     │           ├─ CPU TensorType(dtype,[32000,4096])
│                 │        │        │     │           ├─ mo.constant_external(name,align,flags)
│                 │        │        │     │           │  └─ insert at graph-block start; alignment defaults to dtype
│                 │        │        │     │           ├─ graph._weights[name] = _GraphWeight(...)
│                 │        │        │     │           │  WATCH: .weight is the declaration; .value keeps its original external reference (CPU in this route).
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
│                 │        │        │     │     IN: symbolic input=E[32000,4096], indices=IDs[N], axis=0; OUT: symbolic X[N,4096].
│                 │        │        │     │     WATCH: output_shape = input.shape[:axis] + indices.shape + input.shape[axis+1:].
│                 │        │        │     │     ├─ validate axis / common device
│                 │        │        │     │     ├─ infer [] + [N] + [4096] → [N,4096]
│                 │        │        │     │     └─ Graph.current._add_op_generated(rmo.MoGatherOp,...)
│                 │        │        │     │        IN: op class + typed operands/result/attributes; OUT: list[Value], whose [0].tensor is X.
│                 │        │        │     │        SET: one operation in _current_block; verifier failures report the offending op and arguments.
│                 │        │        │     │        ├─ OpBuilder(active_block.end) → construct operation
│                 │        │        │     │        │  WATCH: insertion point decides operation order; constructor operands become use-def links in IR.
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
│                 │        │        │           IN: encoding + gathered encoded result; OUT: decoded symbolic values for downstream layers.
│                 │        │        │           [skipped in this unquantized route] [[05]]
│                 │        │        └─ _process_hidden_states(h=%X, ...) → rest of transformer
│                 │        │           DO: continue the decoder layers/head path; X is an internal activation consumed by later graph ops.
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
│                 │  IN: Graph and extension settings; OUT: CompiledModel containing/referencing the compiled artifact.
│                 │  WATCH: compiled is not the initialized engine Model; weights_registry is supplied in branch D.
│                 │  ├─ compatible cached artifact → reuse; otherwise compile below [[02.1]]
│                 │  └─ InferenceSession.compile → compile_async
│                 │     DO: compile_async starts work and returns a CompiledModel handle; compile waits and propagates errors.
│                 │     └─ _compile_module → self._impl.compile(MLIR capsule,...)
│                 │        IN: module.mlir_module._CAPIPtr + extensions/options; OUT: asynchronous CompiledModels handle.
│                 │        WATCH: _COMPILATION_LOCK remains held until the completion callback releases it.
│                 │        └─ native InferenceSession::compile
│                 │           DO: translate Python binding inputs into a compiler request for the session runtime context.
│                 │           └─ Engine::Context::compileModel
│                 │              IN: CompilationRequest; OUT: AsyncValueRef<CompiledModels>, populated by CPU worker compilation.
│                 │              └─ enqueue work → compileModelSync → CompiledModels::create
│                 │                 └─ format frontend → MOFContext::compileToBinary
│                 │                    DO: process the selected frontend representation into serialized compiled-model bytes or an error.
│                 │                    └─ runGCPipeline   → transform traced graph [[02.1]]
│                 │                       IN: ModuleOp + GCPipelineOptions; SET: transformed IR; OUT: pass-manager success/failure.
│                 │                       WATCH: build*Pipeline functions below append passes to pm; pm.run(moduleOp) executes those passes.
│                 │                       │  Python compile waits for the async compilation result
│                 │                       │  → passes consume IR; they do not rerun Embedding.__init__/__call__
│                 │                       ├─ buildMoPipeline
│                 │                       │  DO: schedule package/kernel verification and frontend legalization/shape simplification for MO.
│                 │                       │  ├─ seeded declarations OR ImportPackages/VerifyKernels
│                 │                       │  ├─ LegalizeRMOOps: RMO → MO
│                 │                       │  └─ shape processing / canonicalization / eligible folds
│                 │                       │     → external E + transfer survive constant-fold filtering [[01.7]]
│                 │                       │     └─ MO form, schematic: %X = mo.gather(%E_gpu,%ids) [axis=0] : ...
│                 │                       │        → same indexed row-selection rule; output [N,4096]
│                 │                       ├─ MOToMAP: lowerOp(...)
│                 │                       │  IN: MO Operation + MojoRegistry; OUT: replacement operation/failure for the selected lowering.
│                 │                       │  WATCH: adaptor describes the selected kernel; mapping matches graph operands/results to its signature.
│                 │                       │  ├─ getMojoKernelAdaptor → resolve "mo.gather"
│                 │                       │  │  OUT: declaration adaptor exposing executeFunction and operand types from the registered implementation.
│                 │                       │  │  └─ P1 Gather.execute implementation [[03]]
│                 │                       │  ├─ mapMOOpToKernelImplementation(...)
│                 │                       │  │  OUT: operand/result mapping used to build load/store interfaces in the correct argument positions.
│                 │                       │  └─ lowerToOpaque → map.iter.opaque / map.call.opaque
│                 │                       │     DO: wrap this non-elementwise operator in a fusible iteration region around an opaque kernel call.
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
│                 │                       │  FUSION: YES, this stage schedules tensor-computation fusion; an eligible edge must still pass its legality checks.
│                 │                       │  IN: MAP iterators with reads, arithmetic, stores and use-def edges; OUT: legally combined iterators + surviving outputs.
│                 │                       │  EVIDENCE: SOURCE proves the passes/contracts; TEST below means checked-in test expectations, not a test run here.
│                 │                       │  WATCH: examples use full Llama dimensions; displayed coordinates are illustrative values, not checkpoint samples.
│                 │                       │  ├─ FuseKernels → ordered rounds until no MAP iterator is eliminated
│                 │                       │  │  ORDER: elementwise → views → prologue → reductions → epilogue → reshape epilogue → horizontal; then CSE.
│                 │                       │  │  OUT: numKernelsFused counts removed MAP iterators; it does not measure CUDA launches or imply one launch per iterator.
│                 │                       │  ├─ ordinary embedding: X = gather(E, IDs); X feeds RMSNorm and the residual
│                 │                       │  │  IN: E[32000,4096], IDs[N]; OUT: X[N,4096], with N=512 prefill or N=1 single-request decode.
│                 │                       │  │  FLOW: X → RMSNorm(X) → attention → attn_out; X also → X + attn_out.
│                 │                       │  │  FUSION HERE: no adjacent embedding scale when embedding_multiplier=1.0; unquantized E has no dequantize branch.
│                 │                       │  │  WATCH: FusedInputTensor/FusedOutputTensor names express capability; plain load/store closures are valid without any fusion.
│                 │                       │  │  RMSNorm reduces across 4096 channels; it is not a same-coordinate pointwise consumer of gather.
│                 │                       │  │  Gather's two live uses also fail the sole-use output-fusion check; these rules do not fold this edge into RMSNorm.
│                 │                       │  │  X must remain available for its residual use. A target-specific final allocation/launch count still needs a compile dump.
│                 │                       │  ├─ prologue fusion example → compute an input expression only at gathered coordinates
│                 │                       │  │  TEST mechanism: @add_gather moves Add into Gather's data prologue; @no_fuse_multi_use keeps a shared producer.
│                 │                       │  │  ILLUSTRATION: A,B[32000,4096], IDs[512] → Z[512,4096]; this extra A+B is not in ordinary Llama embedding.
│                 │                       │  │  BEFORE: C=A+B [32000,4096] is stored; Z[t,j]=C[IDs[t],j] reads that intermediate.
│                 │                       │  │  AFTER: readC(r,j)=A[r,j]+B[r,j]; Gather calls readC(IDs[t],j), then stores Z[t,j].
│                 │                       │  │  VALUES: IDs[0]=15043; A[15043,0:3]=[.25,-.5,1.5]; B[15043,0:3]=[.75,.5,-.5].
│                 │                       │  │          Z[0,0:3]=[1,0,1] both ways; the whole output remains [512,4096].
│                 │                       │  │  STORAGE: no full C buffer if this sole-use edge fuses; A/B and final Z still exist. Repeated IDs can repeat arithmetic.
│                 │                       │  ├─ epilogue fusion example → gather then scale by 2
│                 │                       │  │  CONDITIONAL: illustrate embedding_multiplier=2.0; ordinary Llama's default 1.0 does not emit this multiply.
│                 │                       │  │  IN: E[32000,4096], IDs[512], scalar 2; OUT: Y[512,4096]. Assume X has only the scale consumer.
│                 │                       │  │  BEFORE: gather stores X[t,j]=E[IDs[t],j]; separate multiply reads X[t,j] and stores Y[t,j]=2*X[t,j].
│                 │                       │  │  AFTER: Gather computes v=E[IDs[t],j]; its output epilogue performs store Y[t,j]=2*v directly.
│                 │                       │  │  VALUES: E[15043,0:3]=[.25,-.5,1.5] → Y[0,0:3]=[.5,-1,3]; token row selection is unchanged.
│                 │                       │  │  LEGALITY: fusible output contract, sole-use result, same block/device, valid index relation and effects; preserve dtype/casts.
│                 │                       │  │  STORAGE: eliminate X's 4 MiB BF16 buffer and its write+read boundary (8 MiB logical traffic at N=512).
│                 │                       │  │           At N=1: X is 8 KiB, boundary traffic 16 KiB. Final Y storage remains; these are not measured DRAM savings.
│                 │                       │  │  NEXT: use this conditional scale example to follow the later compiler stages; plain Llama continues to store X.
│                 │                       │  ├─ epilogue example in a later layer → output projection plus residual add
│                 │                       │  │  IN: A[512,4096], W_O[4096,4096], R[512,4096]; OUT: H=A*W_O.T+R [512,4096].
│                 │                       │  │  BEFORE: matmul stores P; add reloads P and R to store H. AFTER: epilogue stores H[t,j]=acc[t,j]+R[t,j].
│                 │                       │  │  VALUES: one completed dot product acc[t,j]=5 and R[t,j]=-1 → H[t,j]=4 in either form.
│                 │                       │  │  TEST: @matmul_add checks this mechanism with 8x8 tensors; Llama-size applicability remains conditional on its chosen kernel.
│                 │                       │  │  FUSION: can remove P's separate buffer/pointwise pass; R and H remain, and mixed precision may still require accumulation storage.
│                 │                       │  ├─ AllocateAccumulatingBuffers → OutlineStructuredKernelBodies
│                 │                       │  │  IN: fused regions; OUT: explicit final-store targets, needed accumulation buffers and callable structured bodies.
│                 │                       │  │  EXAMPLE: scale epilogue receives pY plus scalar 2; pX is unnecessary if no surviving use needs X.
│                 │                       │  │  WATCH: outlining creates a callable boundary; it is not an additional arithmetic fusion or a guaranteed new GPU launch.
│                 │                       │  └─ eligible fusion → materialization/launches may change [[01.7]]
│                 │                       │     VERIFY: compare mo-to-map with map-pre-mogg; inspect fusionInfo, loads/stores, external uses and surviving iterators.
│                 │                       │     Then inspect mogg-to-mgp / mgp for buffers and host routines; a device trace is needed for measured launch counts.
│                 │                       ├─ MAPToMOGG → mogg.routine / mogg.call.opaque
│                 │                       │  DO: express tensor interfaces as routines using pointers, runtime dimensions and reconstructed views.
│                 │                       │  FUSION: carry forward MAP's chosen reader/writer expressions; this conversion is not another FuseKernels round.
│                 │                       │  IN (scale example): E/IDs readers + writer(v,t,j)=store Y[t,j],2*v; OUT: pointer/shape/closure-based routine.
│                 │                       │  EXAMPLE: pE,pIDs,pY,N,ctx with captured 2; no pX argument for an eliminated X. N is still runtime data.
│                 │                       │  └─ pointers + dimensions + device context
│                 │                       │     └─ MOGG form, schematic:
│                 │                       │          mogg.routine ... (%pE,%pIDs,%pX,%N,%ctx) {
│                 │                       │            %shape = mogg.shape.create ...
│                 │                       │            %view = mogg.tensor.create ...
│                 │                       │            mogg.call.opaque @...Gather ...
│                 │                       │          }
│                 │                       │          → known 32000/4096, dynamic N, reconstructed views
│                 │                       ├─ buildMoggPipeline → ConformCallOperands / OutlineRoutines
│                 │                       │  DO: conform arguments to the chosen signature and isolate routines that code generation will emit.
│                 │                       │  IN: candidate routine + registered execute contract; OUT: correctly typed/ordered operands and outlined callable.
│                 │                       │  EXAMPLE: output=Y epilogue, input=E reader, indices=IDs reader, ctx; dtype/rank/axis are checked or specialized.
│                 │                       │  FUSION: conformance preserves real epilogue work; outlining packages it into a function without computing any request values.
│                 │                       │  ├─ selectUnfusedExecute → only an advertised overload with pass-through outputs
│                 │                       │  │  CHECK: supportsUnfusedExecute, no epilogue fusion, one-use pass-through outputs and no recomputed value.
│                 │                       │  │  EXAMPLE: writer(v)=store X,v may become plain output X when that overload exists; writer(v)=store Y,2*v must survive.
│                 │                       │  │  WATCH: the shown Gather declares fused reader/writer interfaces; do not assume that it advertises a plain-output overload.
│                 │                       │  └─ define the selected implementation interface [[02.1]]
│                 │                       ├─ MOGGToMGP
│                 │                       │  DO: turn tensor storage and routine execution into runtime buffers, dependencies and model regions.
│                 │                       │  IN: typed routine + tensor values; OUT: model INIT/EXECUTE regions, Buffer handles and readiness dependencies.
│                 │                       │  EXAMPLE: plain gather needs X[N,4096]; fused-scale example needs Y[N,4096], with no separate X allocation.
│                 │                       │  FUSION: storage follows surviving results; async-region construction preserves computation already selected by MAP.
│                 │                       │  ├─ lower(MO::ConstantExternalOp)
│                 │                       │  │  IN: tensor metadata + weight name; SET: runtime lookup of external bytes using that exact name.
│                 │                       │  │  └─ byte size + name/alignment/flags → external-buffer lookup
│                 │                       │  ├─ lower(MO::TransferOp)
│                 │                       │  │  IN: value and destination placement; SET: storage/copy operations plus the required ordering.
│                 │                       │  │  └─ createOutputStorage → bufferTransferFromHost
│                 │                       │  │     WATCH: destination storage holds E_device; dependency retains E_host until the copy can finish.
│                 │                       │  │     → device allocation / copy / source-lifetime dependency [[01.8]]
│                 │                       │  │     └─ mgp.buffer.host_to_device / BufferHostToDeviceOp
│                 │                       │  │        └─ emitMojo builds the runtime copy call
│                 │                       │  │           PHASES: lowering → code emission → later runtime execution (SOURCE; no measured GPU trace).
│                 │                       │  │           SAME TRANSFER: the earlier weight_tensor.to(weight.device) becomes these operations; no second E copy is added here.
│                 │                       │  │           ├─ 2 · LOWER: MO transfer → MGP buffer/copy/dependency operations
│                 │                       │  │           │  IN: E_host tensor value + target GPU placement; OUT: instructions describing E_device storage and readiness.
│                 │                       │  │           │  DO: generate the allocation/copy/dependency IR now; actual trained bytes do not move during lowering.
│                 │                       │  │           │  ├─ createOutputStorage(...)
│                 │                       │  │           │  │  DO: describe separate destination storage for the complete embedding table; this is not another host mmap view.
│                 │                       │  │           │  └─ bufferTransferFromHost(...)
│                 │                       │  │           │     ├─ BufferHostToDeviceOp::create(...)
│                 │                       │  │           │     │  IN: hostBuffer=E_host, otherBuffer=E_device, deviceContext=target GPU; OUT: copyChain.
│                 │                       │  │           │     └─ SyncOp + ExtendLifetimeOp retain E_host until completion
│                 │                       │  │           │        WATCH: syncChain guards source lifetime; return copyChain so same-context work can enqueue in stream order.
│                 │                       │  │           │        WHY: an enqueued transfer may still read the mapped host bytes; their owner must remain alive.
│                 │                       │  │           ├─ 3 · EMIT: BufferHostToDeviceOp::emitMojo(...)
│                 │                       │  │           │  IN: the MGP copy operation; DO: resolve its registered primitive and generate its callable implementation reference.
│                 │                       │  │           │  └─ state.builder.call(...) → generated mgp_buffer_host_to_device call
│                 │                       │  │           │     ARGS: host buffer + destination buffer + device context; device labels become specialization parameters.
│                 │                       │  │           │     OUT: generated runtime-call code. emitMojo writes that code; it does not execute the transfer now.
│                 │                       │  │           └─ 4 · RUN: execute generated initialization code
│                 │                       │  │              WHEN: after compilation/loading; ExecInvariantCodeMotionPass can place eligible immutable E setup in INIT.
│                 │                       │  │              READ: preview of D · INITIALIZE below; these runtime calls do not execute inside emitMojo.
│                 │                       │  │              ├─ mgp_buffer_alloc → allocate destination E_device
│                 │                       │  │              │  IN: table byte size + GPU context; OUT: owned GPU storage, ready to receive the trained values.
│                 │                       │  │              ├─ mgp_buffer_host_to_device(host_buf, dev_buf, dev_ctx)
│                 │                       │  │              │  IN: source E_host pointer + destination E_device buffer; DO: submit the actual byte copy.
│                 │                       │  │              │  └─ dev_ctx.enqueue_copy(...) → AsyncRT_DeviceContext_HtoD_async(...)
│                 │                       │  │              │     DO: bridge the Mojo call to the driver's device context and propagate enqueue errors.
│                 │                       │  │              │     └─ CUDADeviceContext::enqueueCopyToDevice(dst, src, byteSize)
│                 │                       │  │              │        └─ cuMemcpyHtoDAsync_v2(dst, src, byteSize, stream_)
│                 │                       │  │              │           src=p_host (host DRAM); dst=p_gpu (GPU memory); stream_=this device context's CUDA stream.
│                 │                       │  │              │           EXAMPLE: whole unsharded FP16/BF16 E[32000,4096] → 32000*4096*2 = 262,144,000 bytes = 250 MiB.
│                 │                       │  │              │           OUT: copy submission status; success alone does not establish GPU completion.
│                 │                       │  │              └─ completion dependency → source lifetime; retained E_device → later gather
│                 │                       │  │                 E_host remains valid until the copy completes; same-context stream ordering protects subsequent use.
│                 │                       │  │                 For eligible INIT setup, later requests reuse E_device and gather current IDs; no full-table copy per token.
│                 │                       │  │                 EXAMPLE IDs=[1,42,100] → X[3,4096] reads those three GPU rows. See transfer/reuse detail [[01.8]] [[01.9]]
│                 │                       │  └─ RoutineOp::lowerToAsync
│                 │                       │     DO: unpack runtime operands for the routine and publish output buffers/readiness through AsyncValues.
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
│                 │                       │  DO: schedule lifetime, storage, primitive and code-generation transformations on the execution plan.
│                 │                       │  ├─ ExecInvariantCodeMotionPass
│                 │                       │  │  WATCH: values depending only on immutable setup can be retained from INIT; request IDs vary per EXECUTE.
│                 │                       │  │  DO: move eligible work while preserving dependencies and alias/effect rules.
│                 │                       │  │  ├─ eligible immutable E setup → INIT
│                 │                       │  │  └─ gather(current IDs) → EXECUTE
│                 │                       │  │     [hasAlias/effects/dependencies constrain hoisting] [[01.7]]
│                 │                       │  │     ├─ before: lookup → allocate E_gpu → H→D → gather(current IDs)
│                 │                       │  │     └─ after: INIT lookup/allocation/copy → retained E/readiness
│                 │                       │  │                EXECUTE current IDs + retained E → gather
│                 │                       │  ├─ buffer reuse → memory planning → deferred allocation
│                 │                       │  │  IN: surviving buffers and last-use/dependency information; OUT: legal storage slots, sizes and allocation positions.
│                 │                       │  │  EXAMPLE: BF16 X or Y needs N*4096*2 bytes (4 MiB at N=512); immutable E remains 250 MiB.
│                 │                       │  │  FUSION: reusing a dead scratch allocation is storage reuse, not merging its arithmetic with another kernel.
│                 │                       │  │  WATCH: the residual still needs X in the plain path; a slot cannot be reused before all required consumers finish.
│                 │                       │  ├─ LowerPrimitives / routine outlining / ABI preparation
│                 │                       │  │  IN: runtime allocation/copy/execute operations; OUT: callable primitive implementations and explicit buffer/chain arguments.
│                 │                       │  │  EXAMPLE: allocation for Y yields its pointer/handle; gather's routine waits for E/IDs and a valid output destination.
│                 │                       │  ├─ SequenceFusion → group compatible asynchronous routines
│                 │                       │  │  FUSION: YES, later runtime-routine fusion; it combines eligible host work/dependencies, not automatically tensor arithmetic.
│                 │                       │  │  IN: AsyncRoutine regions + fusion/duplication flags + device contexts; OUT: topologically ordered combined regions.
│                 │                       │  │  SCHEMATIC BEFORE: R1(N) produces size metadata → R2(metadata,pE,pIDs,pY,ctx) invokes the launcher.
│                 │                       │  │            AFTER: one compatible routine computes metadata then invokes that same launcher; outward results remain available.
│                 │                       │  │  CHECK: canFuseIntoOther, canBeFusedInto, compatible used contexts and duplication policy; expensive parallel work is constrained.
│                 │                       │  │  WATCH: fewer AsyncRT invokables does not prove fewer GPU launches or removal of X/Y; inspect the routine's actual contents.
│                 │                       │  ├─ OutlineAsyncRoutines → MergeIdenticalFuncs
│                 │                       │  │  IN: grouped regions; OUT: callable stubs; identical bodies can share a symbol after argument/slot normalization.
│                 │                       │  │  EXAMPLE: equivalent layer stubs share code but still receive different pointers and run for each required layer invocation.
│                 │                       │  │  FUSION: this is outlining/code deduplication; it does not collapse all 32 layers into one mathematical layer.
│                 │                       │  └─ EmitMojo → CallOpaqueOp::emitMojo
│                 │                       │     IN: selected opaque-call declaration and conformed operands; SET: generated Mojo call text.
│                 │                       │     WATCH: target/axis specialize the implementation; runtime arguments provide views and DeviceContext.
│                 │                       │     EXAMPLE: plain writer stores X=v; fused-scale writer stores Y=2*v. Emitted closure code carries the selected expression.
│                 │                       │     FUSION: output code represents the chosen fusion; emission itself does not infer new gather/normalization fusion.
│                 │                       │     └─ generated Gather.execute[target="gpu",axis=0,...]
│                 │                       │        → references P1 definitions; CUDA selected by context [[02.1]]
│                 │                       │        └─ call syntax, schematic; parameters abbreviated:
│                 │                       │             Gather.execute[target="gpu",_trace_name=...,axis=0](
│                 │                       │                 X_output_view,E_input_view,IDs_input_view,ctx)
│                 │                       ├─ JitCompileKernels::compileMojoToBinary
│                 │                       │  IN: module with emitted code + kernelLibraryPaths; SET: compiled code resources for the model.
│                 │                       │  WATCH: targetInfo and compilation options determine which host/device implementations are built.
│                 │                       │  EXAMPLE: compilation receives reader/writer code and dtype/layout parameters, not today's token IDs or embedding row values.
│                 │                       │  ├─ parse emitted Mojo + imported definitions → LIT
│                 │                       │  │  └─ parsed program / definitions; model graph and P1 code meet
│                 │                       │  ├─ runGenerateLibraryPipeline → KGEN
│                 │                       │  │  DO: lower parsed library definitions into the compiler's generative representation.
│                 │                       │  │  └─ generative definitions / compile-time parameters
│                 │                       │  ├─ cache miss → runElaborationPipeline
│                 │                       │  │  DO: resolve compile-time parameters into specialized callable bodies before machine-code lowering.
│                 │                       │  │  IN: generic Gather + chosen closures/target/BF16/rank/axis; OUT: specialized host launcher and device computations.
│                 │                       │  │  FUSION: closure inlining can expose v=E[IDs[t],j]; store Y[t,j],2*v in the same body for the scale example.
│                 │                       │  │  Plain gather remains a load/store; inlining helper calls is not a new graph-level fusion decision.
│                 │                       │  │  └─ specialize dtype/rank/target/closures/known dimensions
│                 │                       │  │     ├─ produce host launcher + GPU kernel bodies
│                 │                       │  │     └─ elaborated computation, semantic pseudocode:
│                 │                       │  │          row = load_i64(IDs,t)
│                 │                       │  │          value_vector = E.load(row,j...j+W-1)
│                 │                       │  │          X.store(t,j...j+W-1,value_vector)
│                 │                       │  │          → N dynamic; implementation selects vector width W
│                 │                       │  └─ ObjectCompiler.emitArchive
│                 │                       │     IN: lowered Mojo module/options; OUT: archive BufferRef holding compiled code, or an error.
│                 │                       │     EXAMPLE: plain code performs indexed loads/stores; fused-scale code also performs the selected multiply before Y's store.
│                 │                       │     WATCH: backend vectorization/instruction optimization can change code shape; preserve the declared dtype/cast semantics.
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
│                 │                          IN: compiled MGP model/module; OUT: serialized MEF bytes used to construct the compiled artifact.
│                 │                          WATCH: external E is represented by lookup metadata; the weight registry supplies its trained values.
│                 │                          FUSION: serialization records the optimized plan/code; it does not introduce another tensor-fusion pass.
│                 │                          EXAMPLE: the scale case records its Y output/owners and compiled writer; an eliminated X has no standalone buffer/producer.
│                 │                          └─ INIT/EXECUTE plans + dependencies + code resources
│                 │                             → compiled whole-model artifact [[02.1]]
│                 │                             ├─ device-specific primitive names prepared for serialization
│                 │                             └─ invokables, operands, results, readiness, attributes, resources
│                 │                                → MEF is a binary model representation, not a single .mojo file
│                 │
│                 └─ D · INITIALIZE: session.init_all(compiled, weights_registry=weights)
│                    IN: CompiledModel + name→DLPackArray mapping; OUT: graph-name→initialized engine Model mapping.
│                    DO: validate expected weight names/placement and contiguity before native model initialization.
│                    FUSION: execute the compiled INIT plan; no new fusion choice. E is bound/transferred, while request-dependent gather stays in EXECUTE.
│                    └─ native InferenceSession::loadAll(...)
│                       IN: compiled-model handle + Python weight dictionary; OUT: one ModelHandle per model in MEF order.
│                       WATCH: handles share the weight registry and DLPack owners, while each retains its loaded model.
│                       ├─ buildWeightsFromDict(...)
│                       │  OUT: (WeightsRegistryRef, shared managed-tensor owners); names map to existing numerical pointers.
│                       │  WATCH: weightNames/weightPtrs establish the lookup; DLPack wrappers keep producer storage alive.
│                       │  └─ "embed_tokens.weight" → p_host + retained owner [[01.5]]
│                       │     ├─ native DLPack wrappers retain shared ownership
│                       │     └─ read-only NumPy path borrows a pointer; producer must remain alive
│                       └─ InferenceSession::load(...)
│                          DO: call initModel and await initialization with the Python GIL released; return its model handle.
│                          └─ runtimeContext->initModel(model, registry)
│                             IN: compiled M::Model + registry; OUT: AsyncValue holding the created ExecutableModel or failure.
│                             DO: schedule setup on an AsyncRT CPU worker with the required runtime thread-local context.
│                             └─ AsyncRT CPU worker → createExecutableModel(...)
│                                DO: combine loaded code/model description with setup state to create an executable runtime instance.
│                                ├─ load code resources / resolve compiled symbols [[02.1]]
│                                └─ Model::setup → initFn->invoke(initArgs,cpuDevice)
│                                   WATCH: initArgs carries the registry and mapped device contexts; results hold initialized runtime state.
│                                   SET: retained chain, model context and extraArgs needed by subsequent EXECUTE invocations.
│                                   ├─ mgp_buffer_constant_external_cpu
│                                   │  IN: registered name, byte size/alignment and registry; OUT: runtime buffer wrapper for E_host.
│                                   │  └─ weights_registry_lookup_mojo_string
│                                   │     IN: exact name "embed_tokens.weight"; OUT: previously registered pointer used by the buffer wrapper.
│                                   │     └─ pointer + alignment check → TensorBufferRef wrapper
│                                   │        → references existing E_host values [[01.7]]
│                                   │        └─ TensorBufferRef::createWithNonTrackedMemory(...)
│                                   │           → wraps existing numerical storage instead of inventing values
│                                   ├─ mgp_buffer_alloc → dev_context.enqueue_create_buffer
│                                   │  IN: allocation size and device context; OUT: owned device-buffer storage used as the copy destination.
│                                   │  └─ device allocation → destination p_gpu for E [[01.8]]
│                                   ├─ mgp_buffer_host_to_device → dev_ctx.enqueue_copy
│                                   │  IN: destination device buffer + source host address; SET: enqueue the transfer on the device context.
│                                   │  └─ AsyncRT_DeviceContext_HtoD_async
│                                   │     DO: bridge the Mojo runtime call into Driver::DeviceContext and report enqueue errors.
│                                   │     └─ CUDADeviceContext::enqueueCopyToDevice
│                                   │        IN: dst, src, byteSize; DO: select CUDA context and submit the copy using its stream_.
│                                   │        └─ cuMemcpyHtoDAsync_v2(dst,src,byteSize,stream_)
│                                   │           OUT: CUDA submission status; completion is established through the runtime/stream dependencies below.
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
│  FUSION: run the already-compiled readers/writers and runtime plan; AsyncRT readiness and CUDA submission do not rerun MAP fusion.
│  ├─ prompt text → tokenizer → actual IDs               → IDs select trained E rows [[01.1]]
│  ├─ _stage_ragged_token_inputs(...)
│  │  IN: context_batch; WATCH: total_seq_len=sum(active_length), batch_size=len(context_batch).
│  │  OUT: (device_tokens:int64[N], device_row_offsets:uint32[B+1], host_row_offsets:uint32[B+1]).
│  │  EXAMPLE: active lengths [3,2] → N=5 and offsets [0,3,5]; E is shared by all five token lookups.
│  │  └─ pack actual int64 IDs / row offsets → device token inputs; KV inputs accompany call [[01.6]]
│  └─ LlamaModelBase.execute(model_inputs)
│     IN: Llama3Inputs holding current buffers/KV state; OUT: ModelOutputs from batch_processor.process_outputs.
│     └─ self.model.execute(*model_inputs.buffers)
│        WATCH: argument order = tokens, input_row_offsets, return_n_logits, *signal_buffers, then KV leaves.
│        WATCH: signal_buffers is empty for this one-device route; KV leaves follow the declared input-tree order.
│        OUT: whole-model output buffers; the internal embedding activation is consumed inside this invocation.
│        └─ ModelHandle::executePreparedDeviceTensors
│           IN: runtimeCtx + prepared inputValues; OUT: Python Buffer wrappers from the driver execution results.
│           └─ executeFromDriver → ExecutableModel::execute
│              DO: assemble passedArgs = retained chain/context/registry/extraArgs + current input AsyncValues.
│              OUT (ExecutableModel::execute): result AsyncValues; dependencies govern when their values are ready.
│              └─ EXECUTE invokable → MEFExecutor::execute
│                 IN: invokable plan, arguments and result-register indices; SET: scheduling and result AsyncValues.
│                 WATCH: numOperandsNotReady gates a primitive; resultRegIndex identifies the graph output registers.
│                 ├─ AsyncValue dependencies → ready work
│                 │  WATCH: each dependency can resolve to a value or an error; readiness is also propagated to consumers.
│                 └─ mgp_generic_execute
│                    IN: operands, outResults and compiled-function attributes; SET: execute or queue the chosen host entry.
│                    WATCH: aSlot selects kernel state; bModuleIndex/cFunctionIndex select kernelPtr; eIsAsync guides scheduling.
│                    ├─ select compiled function pointer; inline or enqueue by task policy
│                    └─ compiled host stub                [source ancestry below] [[02.1]]
│                       │  specialization/inlining can combine helper frames in the binary
│                       └─ Gather.execute(...)
│                          IN: output=X view, input=E view, indices=IDs view, ctx; SET: values through the output interface.
│                          WATCH: target="gpu", axis=0 and dtype/rank information specialize this output-first entry point.
│                          ├─ input_fn → E load closure
│                          │  IN: coordinates + width/alignment parameters; OUT: SIMD vector of embedding values.
│                          │  PROLOGUE EXAMPLE: a fused A+B reader returns A[row,j]+B[row,j]; plain Llama returns E[row,j].
│                          ├─ indices_fn → ID load closure
│                          │  IN: token coordinate + width; OUT: SIMD of integer IDs; the lookup body requests width=1.
│                          ├─ output_fn → X store closure
│                          │  IN: output coordinate + value vector; SET: store through X's fused output interface.
│                          │  EPILOGUE EXAMPLE: scale case receives [.25,-.5,1.5] and writes [.5,-1,3] to Y; plain path stores the original vector to X.
│                          └─ nn.gather_scatter.gather(...) [[03]]
│                             IN: Axis(axis,input.rank), three shapes, reader/writer closures and context; DO: enter shared gather body.
│                             └─ closure overload → _gather_impl(has_prefetch=False)
│                                WATCH: input_shape=[32000,4096], indices_shape=[N], output_shape=[N,4096].
│                                DO: guard shapes, skip empty inputs and select vector width; writes occur through output_fn.
│                                WATCH: target_simd_width selects lanes for the target; has_prefetch=False skips the prefetch callback.
│                                │  registered wrapper uses this overload
│                                │  → separate TileTensor overload has a prefetch path; not used here
│                                ├─ check shape / choose SIMD width
│                                ├─ axis 0, rank 2 → non-last-axis path
│                                └─ max.algorithm.elementwise
│                                   IN: gather body closure + Coord(output_shape) + context; DO: cover all output coordinates.
│                                   WATCH: simd_width applies along contiguous channels; it is different from D=4096 or GPU thread count.
│                                   └─ _elementwise_impl[target="gpu"]
│                                      DO: dispatch the common elementwise interface to the GPU implementation selected by target.
│                                      └─ _elementwise_impl_gpu → scheduling variant
│                                         IN: func closure, shape=[N,4096], ctx; DO: choose launch geometry and per-thread coordinate work.
│                                         WATCH: shape and target hardware determine work partitioning; one token is not necessarily one thread.
│                                         └─ ctx.enqueue_function(kernel,...)
│                                            IN: specialized kernel and captured arguments; SET: marshal arguments and enqueue the device launch.
│                                            └─ AsyncRT_DeviceContext_enqueueFunctionDirect
│                                               IN: function, grid/block dimensions, sharedMemBytes, args/argSizes and ctx; OUT: enqueue status.
│                                               └─ CUDA enqueueFunctionExecDirect
│                                                  DO: submit the resolved device function and launch configuration through the CUDA context/stream.
│                                                  └─ cuLaunchKernelEx(...) [[02.1]]
│                                                     IN: CUDA launch configuration + function + argument pointers; OUT: submission status.
│                                                     WATCH: launch dimensions schedule work; the captured E/IDs/X views determine tensor addresses.
│                                                     FUSION: the driver launches the supplied compiled function; a CUDA graph launch can contain multiple kernels.
│                                                     └─ GPU WORK [asynchronous device boundary]
│                                                        └─ gather_elementwise_fn_wrapper
│                                                           IN: output coords plus captured shapes/closures/axis; SET: one SIMD slice through output_fn.
│                                                           WATCH: indices_index=(t); data_index=IDs[t]; data_indices=(row,j); data is the loaded value vector.
│                                                           WATCH: generic gather normalizes negative indices; valid Llama token IDs here are 0 through 31999.
│                                                           WATCH: error_index_ptr records CPU failures; GPU bounds validation uses a safe-build assertion.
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
   │     IN: initialized models; SET: optional model registry release, cleared host mappings and reader close.
   │     WATCH: other live owners can retain buffers; dropping a Python reference does not itself guarantee deallocation.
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
