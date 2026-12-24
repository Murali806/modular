<p id="q-call-stack"><strong>SOURCE · One complete reading path.</strong> Llama 2 7B dimensions through the shared <code>Llama3</code> implementation: one device, safetensors, ordinary unquantized BF16, no attention bias, no Q/K norm. Follow layer 7 as an example; each of the 32 decoder blocks has its own projection weights.</p>

**Read top to bottom:** installed implementations → checkpoint values and Python objects → symbolic graph → compiler / initialization → model execution → matmul launch and math → Q / KV consumers → reuse. These are lifecycle phases, not eight launches. Compiled function names show source ancestry; inlining can combine frames. GPU route and tile examples below are explanatory, not a measured launch trace.

**Annotation key:** `IN` = inputs; `OUT` = results; `SET` = stored state or writes; `DO` = work; `WHY` = purpose; `WATCH` = distinction to keep track of. Select a function name for source. Pink marks identify graph recording; amber marks identify buffers and ownership.

<nav class="qp-stack-nav" aria-label="Full Q projection call stack phases"><a href="#q-stack-build">A · Packages</a><a href="#q-stack-startup">B · Weights / objects</a><a href="#q-stack-trace">C · Graph</a><a href="#q-stack-compile">D · Compile / INIT</a><a href="#q-stack-execute">E · Execution</a><a href="#q-stack-math">F · Mojo / math</a><a href="#q-stack-consumers">G · Q / KV</a><a href="#q-stack-reuse">H · Reuse</a></nav>

<nav class="qp-stack-nav" aria-label="Q projection construction and tracing details"><a href="#q-mapped-weights">Mapped buffer variables</a><a href="#q-stacked-config">Where stacked_qkv comes from</a><a href="#q-object-construction">Construct the objects</a><a href="#q-normalized-input">RMSNorm → attention</a><a href="#q-external-weight">Register / place weights</a><a href="#q-concat-weights">Why concatenate Q/K/V?</a><a href="#q-matmul-recording">Insert and return the matmul op</a></nav>

<nav class="qp-stack-nav" aria-label="Q projection compiler transformations"><a href="#q-compile-mo">D1 · MO / rewrite</a><a href="#q-compile-map">D2 · MAP / accessors</a><a href="#q-compile-mogg">D3 · MOGG / typed calls</a><a href="#q-compile-mgp">D4 · MGP / dependencies</a><a href="#q-compile-codegen">D5 · Code / MEF</a><a href="#q-compile-init">D6 · INIT / buffers</a></nav>

<pre class="qp-tree qp-full-stack" tabindex="0" aria-label="Full Q projection lifecycle call stack">LLAMA Q PROJECTION — one connected lifecycle tree
│
│  D = 4096; Hq = Hkv = 32; Dh = 128; each head has 128 channels.
│  T = current packed token rows; R = requests; M=T, N=12288, K=4096 for joined QKV.
│  X[T,4096] is the preceding attention RMSNorm's OUTPUT, already normalized.
│  C[T,12288] = X @ <span class="qp-sky-highlight">Wstack</span>.T; Q = C[:,0:4096], before rotary position encoding.
│  WATCH: the architecture table names Q separately; this route computes Q/K/V together.
│  TensorValue = graph description; Weight = named declaration; Buffer = actual storage.
│
<span id="q-stack-build" class="qp-phase"></span>├─ [[prod-packages|A · BUILD / INSTALL: pipeline entry point → PROD_MOJOPKGS]]
│  IN: repository sources and build dependencies; OUT: reusable Mojo packages.
│  ├─ [[builtin-build|builtin_kernels.mojoc → graph_compiler/builtin_kernels/linalg.mojo]]
│  │  ├─ [[gpu-adapter|@extensibility.register("mo.matmul", type="gpu") → MatmulGPU]]
│  │  └─ [[cpu-adapter|@extensibility.register("mo.matmul", type="cpu") → MatmulCPU]]
│  │     WHY: one graph operation can select a device-specific implementation contract.
│  ├─ [[matmul-impl|linalg/matmul/__init__.mojo → shared matmul API and target dispatch]]
│  │  DO: make the numerical implementation available for later specialization.
│  └─ [[resolve-package|MojoRegistry::resolveBinaryPackagePath(...) → resolve imported package]]
│     WATCH: package code contains no request activations or trained WQ values.
│
<span id="q-stack-startup" class="qp-phase"></span>├─ [[pipeline-startup|B · STARTUP: TextGenerationPipeline.__init__(...)]]
│  IN: pipeline configuration, model class, weight adapter, tokenizer and memory plan.
│  SET: session and initialized pipeline-model state before requests use this model.
│  ├─ [[session-constructor|InferenceSession(devices=..., ...) → compiler/runtime session]]
│  ├─ [[paths|resolved_weight_paths() → local checkpoint shard paths]]
│  │  └─ [[weights-load|load_weights(paths) → SafetensorWeights(paths)]]
│  │     ├─ [[q-safe-open-cpu|safe_open(filepath) uses CPU device 0 when no device is supplied]]
│  │     │  └─ [[mapped-storage|SafeTensor::get(path, device) → device->memmapFile(path)]]
│  │     │     <span class="qp-buffer-note">SET: native SafeTensor.parentBuffer owns access to the mapped shard bytes on the host.</span>
│  │     │     The file is mapped here, before building the Python state_dict.
│  │     ├─ [[safetensor-index|self._tensors_to_file_idx[checkpoint_name] = shard_index]]
│  │     └─ [[q-file-handles|self._st_file_handles[filepath] = SafeTensor handle from safe_open(filepath)]]
│  │        EXAMPLE: checkpoint_name = "model.layers.7.self_attn.q_proj.weight".
│  │        That name selects a tensor's byte range; a shard may contain many tensors.
│  └─ [[llama-init|Llama3Model / LlamaModelBase.__init__ → load_model → load_graphs]]
<span id="q-mapped-weights" class="qp-phase"></span>│     ├─ [[pipeline-state-parser|state_dict = self._load_state_dict() → parse_state_dict_from_weights(...)]]
│     │  ├─ [[adapter-loop|adapter: convert_safetensor_state_dict → _convert_safetensor_with_model_config]]
│     │  │  IN: dict(weights.items()); values are per-name SafetensorWeights readers sharing file handles.
│     │  │  ├─ [[adapter|max_name = "layers.7.self_attn.q_proj.weight" after removing "model."]]
│     │  │  └─ [[q-adapter-buffer|new_state_dict[max_name] = value.data()]]
│     │  │     ├─ [[safetensors-data-call|SafetensorWeights.data(): tensor = self._load_tensor()]]
│     │  │     │  ├─ [[safetensor-file|filepath = self._filepaths[self._tensors_to_file_idx[self.name]]]]
│     │  │     │  └─ [[safetensor-cache|tensor = self._st_file_handles[filepath].get_buffer(self.name)]]
│     │  │     │     ├─ [[safetensor-memory|native getTensorMemory(info) → parentBuffer.createSubBuffer(...)]]
│     │  │     │     │  offset = 8 + headerLength + info.offsets.first; size = info.getSizeInBytes().
│     │  │     │     │  <span class="qp-buffer-note">subBuffer identifies WQ's 32 MiB range inside the full shard mapping.</span>
│     │  │     │     └─ [[q-buffer-wrapper|BufferStorage(buffer, TensorSpec(shape, dtype)) → Python Buffer]]
│     │  │     │        <span class="qp-buffer-note">tensor is this shaped host Buffer; _st_weight_map[self._prefix] caches it.</span>
│     │  │     └─ [[q-weight-data|return WeightData(tensor, self.name, tensor.dtype, Shape(tensor.shape))]]
│     │  │        <span class="qp-buffer-note">WeightData.data = tensor. This field carries the host buffer, not the dict key.</span>
│     │  └─ [[retain-state|LlamaModelBase._load_state_dict: self.state_dict = super()._load_state_dict()]]
│     │     Here self is the pipeline model; load_graphs' local state_dict references this dictionary.
│     │     <span class="qp-buffer-note">self.state_dict["layers.7.self_attn.q_proj.weight"].data → WQ_host Buffer.</span>
│     │     K and V are stored under their own checkpoint names. Each entry references its weight Buffer;
│     │     the underlying checkpoint file was memory-mapped earlier during loading.
│     │     [[adapter-cast|Conversion branch: weight_data.astype(...) can replace .data with converted host storage.]]
│     │     The direct mapping arrows assume checkpoint dtype already matches BF16, with no conversion.
│     │
<span id="q-stacked-config" class="qp-phase"></span>│     ├─ [[model-config-create|_create_model_config(state_dict) → _finalized_config(context, state_dict)]]
│     │  ├─ [[q-config-finalize|config = Llama3Config.initialize(...); config.finalize(..., state_dict=state_dict)]]
│     │  │  IN: model config supplies dimensions, dtype and devices; checkpoint keys reveal weight organization.
│     │  ├─ [[q-config-normalize|finalize normalizes optional language_model. / model. prefixes for inspection]]
│     │  └─ [[q-stack-config|config.stacked_qkv = "layers.0.self_attn.qkv_proj.weight" in normalized_state_dict]]
│     │     Separate q_proj.weight + k_proj.weight + v_proj.weight → False in this example.
│     │     One prejoined qkv_proj.weight → True. The source checks layer 0's key, not tensor contents.
│     │     This one config flag is passed to every layer; it is not chosen independently per token.
│     │     False still reaches one joined graph matmul in phase C.
│     │
<span id="q-object-construction" class="qp-phase"></span>│     ├─ [[single-model|graph_specs(model_config) → _single_device_spec(model_config)]]
│     │  IN: one device, data_parallel_degree=1; OUT: GraphSpec for the decoder.
│     │  ├─ [[q-single-create|single_model = Llama3(model_config) → Llama3.__init__(config)]]
│     │  │  ├─ [[q-rope-create|rope = create_rope_embedding(...) → rotary embedding helper shared by this model's layers]]
│     │  │  ├─ [[q-norm-factory|create_norm = partial(RMSNorm, 4096, norm_dtype, eps, multiply_before_cast=False)]]
│     │  │  ├─ [[q-linear-factory|linear_cls = partial(Linear, quant_config=None) for the ordinary BF16 path]]
│     │  │  ├─ [[q-mlp-factory|select mlp_cls from config.stacked_mlp: ordinary separate-weight MLP in this example]]
│     │  │  ├─ [[q-attention-factory|attention_cls = functools.partial(AttentionWithRope, ...)]]
│     │  │  │  Binds: stacked_qkv=config.stacked_qkv, scale, clip_qkv, has_bias, quant_config.
│     │  │  │  Here: stacked_qkv=False, has_bias=False, quant_config=None, clip_qkv=None.
│     │  │  │  partial stores constructor arguments; attention_cls(...) creates the object later.
│     │  │  ├─ [[q-layers-loop|layers = [TransformerBlock(...) for i in range(32)]]
│     │  │  │  Each iteration creates its own attention, MLP and two norm objects; example i=7:
│     │  │  │  ├─ [[q-create-attention|evaluate attention=attention_cls(...) before calling TransformerBlock.__init__]]
│     │  │  │  │  IN: num_attention_heads=32, num_key_value_heads=32, hidden_size=4096,
│     │  │  │  │      kv_params(head_dim=128, ...), dtype=BF16, rope, linear_cls, devices=[GPU(0)].
│     │  │  │  │  └─ [[q-attention-fields|AttentionWithRope.__init__(...) → initialize a new attention object]]
│     │  │  │  │     ├─ [[module-init|Module.__init__ creates registries: _sublayers, _layer_weights, _weight_values]]
│     │  │  │  │     ├─ [[q-attention-fields|retain self.rope, self.n_heads, self.kv_params, self.devices, self.stacked_qkv]]
│     │  │  │  │     │  rope is shared construction metadata; trained projection weights are per block.
│     │  │  │  │     ├─ [[qkv-create|q_weight_dim = 128*32 = 4096; kv_weight_dim = 128*32 = 4096]]
│     │  │  │  │     ├─ [[qkv-create|evaluate StackedLinear(in_dim=4096, out_dims=[4096,4096,4096], ...)]]
│     │  │  │  │     │  IN: names=["q_proj","k_proj","v_proj"], dtype=BF16, device=GPU(0),
│     │  │  │  │     │      stacked=stacked_qkv, has_bias=False, linear_cls, quant_config=None.
│     │  │  │  │     │  ├─ [[q-stacked-fields|StackedLinear.__init__: retain _names, _stacked, _out_dims, _in_dim, options]]
│     │  │  │  │     │  │  _names preserves Q → K → V order used later by concatenation.
│     │  │  │  │     │  ├─ [[q-stack-init|stacked=False → for name, out_dim in zip(names, out_dims, strict=True)]]
│     │  │  │  │     │  │  └─ [[q-children-setattr|child = linear_cls(...); setattr(self, name, child) — three iterations]]
│     │  │  │  │     │  │     ├─ [[q-linear-weight|Linear.__init__ creates Weight("weight", BF16, [4096,4096], GPU(0))]]
│     │  │  │  │     │  │     │  <span class="qp-buffer-note">A Weight declares name/shape/dtype/placement; trained values arrive via load_state_dict.</span>
│     │  │  │  │     │  │     └─ [[module-setattr|Module.__setattr__: child.weight → _layer_weights; child → parent's _sublayers]]
│     │  │  │  │     │  │        self.q_proj, self.k_proj, self.v_proj are distinct Linear objects.
│     │  │  │  │     │  └─ [[q-stack-single|stacked=True alternative → total_out=12288; self.weight=Weight[12288,4096]]]
│     │  │  │  │     │     No three Linear children on that branch; the checkpoint already supplies joined weights.
│     │  │  │  │     ├─ [[module-setattr|assign the returned StackedLinear object to self.qkv_proj (self = attention)]]
│     │  │  │  │     │  This retains the object and registers the qkv_proj submodule; no projection runs here.
│     │  │  │  │     └─ [[q-output-projection|self.o_proj = linear_cls(4096,4096,...) → separate attention-output projection]]
│     │  │  │  ├─ [[q-create-attention|evaluate mlp=mlp_cls(...), attention_norm=create_norm(), mlp_norm=create_norm()]]
│     │  │  │  │  The two RMSNorm objects declare separate gamma[4096] weights at separate norm sites.
│     │  │  │  └─ [[q-block-init|TransformerBlock.__init__(attention, mlp, attention_norm, mlp_norm, ...)]]
│     │  │  │     SET: self.self_attn=attention; self.mlp=mlp; self.input_layernorm=attention_norm;
│     │  │  │          self.post_attention_layernorm=mlp_norm; self.residual_multiplier=1.0 here.
│     │  │  │     These are references to the just-created objects, not new copies of attention.
│     │  │  └─ [[q-layer-list|super().__init__(...) → Transformer.__init__: self.layers = LayerList(layers) retains the 32 blocks]]
│     │  │     Object path for Q's declaration:
│     │  │       single_model.layers[7] → self_attn → qkv_proj → q_proj → weight
│     │  │     [[q-omit-name|Weight naming: _omit_module_attr_name = not self._stacked → omit qkv_proj for False.]]
│     │  │       Registry key = layers.7.self_attn.q_proj.weight (and equivalent K/V keys).
│     │  │       True alternative = layers.7.self_attn.qkv_proj.weight for the single joined declaration.
│     │  │
│     │  ├─ [[load-weight-helper|_load_weights(single_model, self.state_dict) → single_model.load_state_dict(...)]]
│     │  │  [[q-load-options|Options: override_quantization_encoding=True, weight_alignment=1, strict=False.]]
│     │  │  ├─ [[named-weights|_iter_named_weights yields full_weight_name, Weight declaration, owning child layer]]
│     │  │  │  Example full_weight_name = "layers.7.self_attn.q_proj.weight".
│     │  │  ├─ [[matched-data|data = state_dict.get(full_weight_name) → WeightData for that name]]
│     │  │  │  └─ [[loader-array|_array_from_weight_loader(weight, data, ...).data → raw host Buffer]]
│     │  │  │     Check shape/dtype/encoding and alignment; use the mapped view when no conversion is needed.
│     │  │  ├─ [[retain-weight|self._weight_values[full_weight_name] = data; here self is single_model]]
│     │  │  │  <span class="qp-buffer-note">single_model._weight_values[key] → the Buffer reached by pipeline_model.state_dict[key].data.</span>
│     │  │  │  The Weight declaration and actual Buffer are separate objects linked by the canonical key.
│     │  │  └─ [[q-weight-full-name|weight.name = full_weight_name → the same key will appear in mo.constant_external]]
│     │  │     <span class="qp-buffer-note">Dictionary assignment retains buffer access; it does not transfer WQ to GPU.</span>
│     │  └─ [[spec-constructor|GraphSpec(single_model, "llama3", input_types, weights=single_model.state_dict())]]
│     │     [[state-dict|state_dict() returns a new name → Buffer dictionary containing the already-loaded values.]]
│     │     Buffer chain (unchanged checkpoint dtype): mapped shard → WQ subBuffer → Python Buffer
│     │       → pipeline_model.state_dict[key].data → single_model._weight_values[key] → GraphSpec weights.
│     │     OUT: Python model objects + input types + concrete host weights; GPU initialization is phase D.
│     └─ [[compile-init-caller|load_graphs resumes: compile_and_init_graphs(session, specs) → phases C and D]]
│
<span id="q-stack-trace" class="qp-phase"></span>├─ [[spec-trace|C · TRACE: GraphSpec.trace → Llama3.trace → Graph(name, forward, input_types)]]
│  IN: typed token/offset/KV placeholders; OUT: symbolic decoder graph.
│  └─ [[graph-forward|forward(*graph.inputs) → Llama3 forward → Transformer.__call__]]
│     └─ [[transformer-process|h = self.embed_tokens(tokens) → self._process_hidden_states(h, KV, ..., offsets)]]
│        └─ [[q-trace-layer-loop|for idx, layer in enumerate(self.layers): h = layer(layer_idx, h, KV, freqs, offsets)]]
│           layer_idx = ops.constant(idx, uint32, CPU); choose idx=7 for this walkthrough.
│           For layer 7, incoming h is layer 6's output; all of these values are symbolic here.
<span id="q-normalized-input" class="qp-phase"></span>│           └─ [[q-block-call|TransformerBlock.__call__(layer_idx, x=h, kv_collection, freqs_cis, input_row_offsets)]]
│              self is block 7. x names its original input; X below names the norm result for clarity.
│              ├─ [[q-rms-call|evaluate self.input_layernorm(x) → RMSNorm.__call__(x) before calling attention]]
│              │  IN: symbolic x[T,4096] and this block's input_layernorm.weight gamma[4096].
│              │  ├─ [[q-rms-call|validate last dimension; weight = self.weight.cast(x.dtype); weight.to(x.device)]]
│              │  └─ [[q-rms-record|ops.rms_norm(x, weight, eps, weight_offset=0, multiply_before_cast=False) → X]]
│              │     OUT: symbolic normalized X[T,4096], BF16 on GPU(0) in this example.
│              │     <span class="qp-state-note">The norm op is recorded; symbolic tensors are prepared for compilation.</span>
│              │     Data flow: x ──→ RMSNorm ──→ X ──→ attention; x also supplies the residual below.
│              │     See <a href="rmsnorm.html#rmsnorm-call-stack">RMSNorm section 00</a> for the preceding operation's full tree.
│              ├─ [[block-attention|self.self_attn(layer_idx, X, kv_collection, freqs_cis=freqs_cis, input_row_offsets=offsets)]]
│              │  └─ [[q-attention-call|AttentionWithRope.__call__(...) — self is the AttentionWithRope object created in B]]
│              │     IN: X; layer_idx selects cache layer; KV describes cache views; freqs/offsets serve RoPE/attention.
│              │     ├─ [[q-attention-call|total_seq_len = x.shape[0] → symbolic T (512 when this prefill runs)]]
│              │     ├─ [[qkv-call|qkv = self.qkv_proj(x) → call the stored StackedLinear object with normalized X]]
│              │     │  X is AttentionWithRope's local x; qkv is its local name for the joined result C.
│              │     │  └─ [[stack-call|StackedLinear.__call__(x=X) — self now means that StackedLinear object]]
│              │     │     ├─ [[q-stack-place|first evaluate self.stacked_weight, then .to(x.device), to obtain w]]
│              │     │     │  ├─ stacked_weight property: _stacked=True → self.weight; <span class="qp-sky-highlight">[[stack-weight|False → _concat_child_weights()]]</span>
│              │     │     │  │  Here <span class="qp-sky-highlight">_stacked=False</span>, so continue with the three child declarations:
│              │     │     │  │  ├─ [[q-stack-children|weights = [self._child(n).weight for n in self._names]]]
│              │     │     │  │  │  <span class="qp-sky-highlight">[[q-child-get|_child(n)]]</span> = getattr(self,n) → q_proj, then k_proj, then v_proj.
│              │     │     │  │  │  The list holds three Weight references; child Linear.__call__ is not called.
│              │     │     │  │  └─ [[stack-concat|ops.concat(weights, axis=0) — default axis; clipping/quantization absent here]]
│              │     │     │  │     ├─ <span class="qp-sky-highlight">[[q-concat-args|vals]]</span> = [TensorValue(v) for v in original_vals] → wrap Q/K/V declarations
│              │     │     │  │     │  [[q-tensor-wrap|TensorValue(weight) reads weight._mlir_value; wrapping does not read the matrix entries.]]
<span id="q-external-weight" class="qp-phase"></span>│              │     │     │  │     │  └─ [[weight-register|Weight._mlir_value → _add_weight_to_graph(weight) → Graph.current.add_weight(weight)]]
│              │     │     │  │     │     Follow WQ once; WK and WV repeat this process with their own keys:
│              │     │     │  │     │     ├─ [[q-weight-alias-route|force_initial_weight_on_host = not weight._has_alias → True here]]
│              │     │     │  │     │     ├─ [[weight-dedup|lookup graph._weights[weight.name]: same name + same Weight → reuse external reference]]
│              │     │     │  │     │     │  A different Weight with that name raises; equal matrix values do not merge names.
│              │     │     │  │     │     │  Weight._mlir_value is cached; graph lookup also protects symbol identity.
│              │     │     │  │     │     ├─ [[q-graph-weight-type|first use: TensorType(BF16, [4096,4096], device=CPU)]]
│              │     │     │  │     │     ├─ [[q-graph-external|Graph.current._add_op(mo.constant_external, result=tensor_type, name=weight.name, ...)]]
│              │     │     │  │     │     │  <span class="qp-state-note">The op adds one symbolic result for WQ. Its name tells INIT which weight to look up.</span>
│              │     │     │  │     │     │  ├─ [[q-add-op|_add_op delegates to _add_op_get_op_with_results and returns only its result list]]
│              │     │     │  │     │     │  │  [[q-unwrap-op-args|Unwrap graph API types/values for the MLIR binding.]] The weight name stays a string argument.
│              │     │     │  │     │     │  ├─ [[q-graph-weight-ip|Use the supplied InsertionPoint.at_block_begin(self._graph_body)]]
│              │     │     │  │     │     │  │  [[q-insert-op|Invoke mo.constant_external inside that insertion point, then verify the new op when enabled.]]
│              │     │     │  │     │     │  │  Verification here checks the graph op. Registry lookup comes later, when the model initializes.
│              │     │     │  │     │     │  ├─ [[q-external-schema|The binding creates mo.constant.external in MLIR. Its result is a BF16 CPU tensor [4096,4096].]]
│              │     │     │  │     │     │  │  It has zero tensor operands and one result. Attributes identify its external data.
│              │     │     │  │     │     │  │    name  = "layers.7.self_attn.q_proj.weight"  → registry key
│              │     │     │  │     │     │  │    device = CPU(0)     → where the registry points in this example
│              │     │     │  │     │     │  │    align = 1           → host pointer needs only byte alignment
│              │     │     │  │     │     │  │    has_alias = False   → compiler can treat the values as fixed across invocations
│              │     │     │  │     │     │  │  The graph records that metadata. The checkpoint supplies the 32 MiB of BF16 values.
│              │     │     │  │     │     │  ├─ [[q-wrap-op-result|Wrap the MLIR result as a graph Value. [0] selects the one result, the whole symbolic tensor.]]
│              │     │     │  │     │     │  │  The transfer below uses this result as its input, creating a data edge in the graph.
│              │     │     │  │     │     │  │  Schematic IR with attributes abbreviated:
│              │     │     │  │     │     │  │    %wq_host = mo.constant.external [name="layers.7.self_attn.q_proj.weight", …]
│              │     │     │  │     │     │  │    %wq_gpu, %ready = rmo.mo.transfer(%wq_host, %root)  → BF16[4096,4096] on GPU(0)
│              │     │     │  │     │     │  └─ [[q-external-lowering|Later in D, lower the external constant to a buffer lookup with the same name, byte size and alignment.]]
│              │     │     │  │     │     │     [[spec-weights|GraphSpec supplies the name → Buffer entries.]] [[session-init-all|session.init_all passes them to INIT.]]
│              │     │     │  │     │     │     [[registry-lookup|The CPU primitive resolves the key, checks pointer alignment and wraps the address.]]
│              │     │     │  │     │     │     <span class="qp-buffer-note">For this unchanged BF16 checkpoint buffer, the address is WQ's byte range in the earlier mmap.</span>
│              │     │     │  │     │     │     TRACE: %wq_host ← named external op     INIT: registry[name] → mapped WQ bytes
│              │     │     │  │     │     ├─ [[weight-graph-cache|graph._weights[name] = _GraphWeight(weight, weight_tensor)]]
│              │     │     │  │     │     │  <span class="qp-buffer-note">This graph cache holds the declaration + symbolic CPU tensor, not the host Buffer dictionary.</span>
│              │     │     │  │     │     └─ [[weight-placement|initial_device != weight.device → weight_tensor = weight_tensor.to(weight.device)]]
│              │     │     │  │     │        Yes: .to(GPU(0)) occurs HERE, inside Graph.add_weight for each Q/K/V weight.
│              │     │     │  │     │        └─ [[q-tensor-to|TensorValue.to(device) → ops.transfer_to(self, device)]]
│              │     │     │  │     │           ├─ [[q-transfer-same|if source == destination: return x; otherwise construct a transfer node]]
│              │     │     │  │     │           ├─ [[transfer-chain|CPU → GPU uses in_chain = Graph.current.always_ready_chain]]
│              │     │     │  │     │           ├─ [[q-transfer-op|graph._add_op(rmo.mo_transfer, GPU TensorType, chain type, x, in_chain)]]
│              │     │     │  │     │           │  OUT: a symbolic BF16 GPU tensor of the same [4096,4096] shape.
│              │     │     │  │     │           │  Graph.add_weight places the transfer after its external-constant op.
│              │     │     │  │     │           │  The always-ready root permits hoisting. The tensor still depends on the transfer.
│              │     │     │  │     │           └─ Later in D, [[q-transfer-legalize|rmo.mo.transfer → mo.transfer]] → [[q-transfer-buffer-lower|createOutputStorage → host-to-device lowering]]
│              │     │     │  │     │              <span class="qp-state-note">Tracing records a move of one matrix. Compilation plans the storage and copy.</span>
│              │     │     │  │     │              [[alloc-primitive|mgp.buffer.alloc → mgp_buffer_alloc → device context allocates destination bytes]]
│              │     │     │  │     │              [[copy-primitive|mgp.buffer.host_to_device → copy from the mapped host buffer into the GPU destination]]
│              │     │     │  │     │              WQ, WK and WV each describe 4096 × 4096 × 2 = 32 MiB. Concat decides the joined size.
│              │     │     │  │     ├─ [[q-concat-args|check matching rank, other dimensions and device; axis_attr = integer 0]]
<span id="q-concat-weights" class="qp-phase"></span>│              │     │     │  │     └─ [[q-concat-op|Graph.current._add_op(rmo.concat, vals, axis=axis_attr)[0].tensor]] → <span class="qp-sky-highlight">Wstack</span>
│              │     │     │  │        OUT: symbolic <span class="qp-sky-highlight">Wstack</span>[12288,4096] on GPU(0). Axis 0 adds the row counts.
│              │     │     │  │        WHY: each projection uses the SAME X; concatenate their output-feature rows.
│              │     │     │  │          <span class="qp-sky-highlight">Wstack</span> = [ WQ rows 0:4096      ]    each row has 4096 input weights
│              │     │     │  │                   [ WK rows 4096:8192   ]    three distinct learned matrices
│              │     │     │  │                   [ WV rows 8192:12288  ]    preserved in Q → K → V order
│              │     │     │  │          X @ <span class="qp-sky-highlight">Wstack</span>.T = [ X@WQ.T | X@WK.T | X@WV.T ] = [ Q | K | V ].
│              │     │     │  │        One graph matmul expresses all three projections, with the same total dot products.
│              │     │     │  │        Axis 1 would produce [4096,12288] weights and the wrong input-feature dimension.
│              │     │     │  │        Tiny example: X=[2,3]; WQ rows=(1,0),(0,1); WK rows=(1,1),(1,-1); WV rows=(2,0),(0,2).
│              │     │     │  │          stack rows → [6,2]; X @ <span class="qp-sky-highlight">Wstack</span>.T = [2,3 | 5,-1 | 4,6]. No Q+K+V summation.
│              │     │     │  │        ├─ [[q-concat-legalize|Later in D, LowerConcat rewrites rmo.concat to mo.concat with the same axis and inputs.]]
│              │     │     │  │        ├─ [[q-concat-axis-zero|If the axis-0 pattern matches, mo.concat becomes mogg.concat.]]
│              │     │     │  │        │  This pattern checks for distinct, same-device inputs in the same block and other constraints.
│              │     │     │  │        │  [[q-concat-buffer-lower|MOGG lowering plans one output buffer and an mgp.buffer.concat guarded by the input chains.]]
│              │     │     │  │        │  [[q-concat-primitive|If that concat remains, the buffer primitive copies each input's bytes into the joined output in order.]]
│              │     │     │  │        │    Q_host → Q_gpu ─┐
│              │     │     │  │        │    K_host → K_gpu ─┼→ concat → [ Q | K | V ] in one 96 MiB GPU buffer
│              │     │     │  │        │    V_host → V_gpu ─┘
│              │     │     │  │        │  [[q-concat-fallback|A surviving mo.concat can instead use the registered Concat.execute → fused_concat implementation.]]
│              │     │     │  │        │  Example: output [4101,7] is WK[5,7] because K starts at row 4096.
│              │     │     │  │        └─ [[q-concat-slices|ConcatInPlacePass can replace the three allocations with slices of the joined output.]]
│              │     │     │  │           Requires suitable explicit allocations, distinct inputs and provably aligned slice offsets.
│              │     │     │  │           If the inputs are these three transfers, the rewrite redirects their destinations:
│              │     │     │  │              Q_host ── H→D ──→ GPU byte range [0 MiB, 32 MiB)
│              │     │     │  │              K_host ── H→D ──→ GPU byte range [32 MiB, 64 MiB)
│              │     │     │  │              V_host ── H→D ──→ GPU byte range [64 MiB, 96 MiB)
│              │     │     │  │           <span class="qp-buffer-note">One contiguous logical GPU buffer holds 12288 × 4096 × 2 = 96 MiB of BF16 weights.</span>
│              │     │     │  │           The slices share that allocation. The compiler removes the separate concat copy.
│              │     │     │  │           [[q-concat-pass-order|ConcatInPlacePass runs before INIT hoisting and memory planning.]]
│              │     │     │  │           SOURCE · This is a possible compiled plan. The final plan depends on the passes and layouts.
│              │     │     │  └─ [[q-stack-place|w = self.stacked_weight.to(x.device) → TensorValue.to → transfer_to]]
│              │     │     │     <span class="qp-sky-highlight">Wstack</span> and X are both GPU(0) here, so transfer_to returns the same symbolic value.
│              │     │     │     This is the SECOND placement site; each child was already placed inside Graph.add_weight.
│              │     │     ├─ [[linear-call|result = linear(x, w, quant_config=None, input_scale=None, weight_scale=None, weight_scale_2=None)]]
│              │     │     │  └─ [[linear-default|unquantized branch → ops.matmul(x, weight.T, out_dtype=None)]]
│              │     │     │     ├─ [[q-transpose-property|weight.T → TensorValue.transpose(-1,-2) → ops.transpose]]
│              │     │     │     │  └─ [[q-transpose-op|record rmo.MoTransposeOp with shape [4096,12288] and permutation [1,0]]]
│              │     │     │     │     A symbolic transpose is requested; lowering chooses a flag, view or layout preparation.
<span id="q-matmul-recording" class="qp-phase"></span>│              │     │     │     └─ [[graph-body|ops.matmul(lhs=X, rhs=w.T) → graph/ops/matmul.py]]
│              │     │     │        ├─ [[graph-body|lhs = TensorValue(lhs); rhs = TensorValue(rhs); assert_same_device(...)]]
│              │     │     │        │  IN: symbolic X[T,4096] and w.T[4096,12288]; both on GPU(0).
│              │     │     │        │  out_dtype=None → require equal input dtypes; choose out_dtype=BF16 here.
│              │     │     │        ├─ [[graph-emit|inferred = Graph.current._add_op_generated(rmo.MatmulOp, input_x=lhs, input_y=rhs)[0].tensor]]
│              │     │     │        │  └─ [[q-graph-generated|Graph._add_op_generated(...) — generic operation-insertion helper]]
│              │     │     │        │     ├─ [[graph-op-builder|location = _location(...); builder = OpBuilder(Block._from_cmlir(self._current_block).end)]]
│              │     │     │        │     │  Select the current graph block's end; location tracks Python source/profile information.
│              │     │     │        │     ├─ [[q-graph-convert|_to_mlir(args/kwargs) recursively converts TensorValue operands via .to_mlir()]]
│              │     │     │        │     │  <span class="qp-state-note">Pass IR value handles for X and w.T; no activation/weight payload is read here.</span>
│              │     │     │        │     ├─ [[q-graph-create|op = rmo.MatmulOp(builder, location, input_x=X_handle, input_y=WT_handle)]]
│              │     │     │        │     │  Generated binding constructs the rmo.matmul operation in the graph.
│              │     │     │        │     │  Shape rule for these rank-2 inputs: [T,K] @ [K,N] → [T,N]; K=4096, N=12288.
│              │     │     │        │     ├─ [[q-graph-verify-generated|self._verify_op(op) → verification helper; diagnostics become Python errors]]
│              │     │     │        │     └─ [[q-graph-results|_set_output_param_decls(...); return [Value.from_mlir(result) for result in op.results]]]
│              │     │     │        │        [0] selects the first operation result; .tensor exposes its TensorValue wrapper.
│              │     │     │        │        [0] does not select token 0. This result represents the entire [T,12288] tensor.
│              │     │     │        └─ [[q-matmul-output-type|result = inferred.to_mlir(); result.type = TensorType(out_dtype, inferred.shape, inferred.device)]]
│              │     │     │           Return TensorValue(result); the wrapper applies the caller's output dtype after shape inference.
│              │     │     │           OUT: C[T,12288], BF16 on GPU(0). out_dtype is not an argument to rmo.MatmulOp above.
│              │     │     │           <span class="qp-state-note">Records matrix multiplication; no token's 4096-term dot product runs during tracing.</span>
│              │     │     │           <span class="qp-buffer-note">C is a symbolic result, not an allocated output Buffer; compiled execution supplies storage in D/E.</span>
│              │     │     └─ [[q-stack-bias|bias = self.stacked_bias → None because _has_bias=False; skip adding bias]]
│              │     │        [[q-stack-return|return result → linear result C → StackedLinear result → AttentionWithRope local qkv.]]
│              │     │        All these Python result names refer to the same logical matmul output in this no-bias case.
│              │     └─ [[rope-call|continue AttentionWithRope: skip optional Q/K norm; record RoPE / split / KV store using qkv=C]]
│              │        ├─ [[rope-helper|ops.cast(freqs_cis, qkv.dtype).to(qkv.device); rope_split_store_ragged(...) → rotated Q]]
│              │        │  OUT: xq[T,4096] → reshape[T,32,128]; K/V are routed to the cache by the recorded consumer.
│              │        └─ [[q-attention-return|flash_attention_ragged → reshape[T,4096] → self.o_proj(attn_out) → return to block]]
│              │           The block receives the full attention output [T,4096], not the raw joined C[T,12288].
│              │           Phase G expands the consumer's runtime work; recording it here still runs no GPU kernel.
│              └─ [[q-block-residual|TransformerBlock resumes: h = x + attn_out; mlp = self.mlp(self.post_attention_layernorm(h)); return h + mlp]]
│                 Residual multiplier is 1.0 here. The original x and normalized X are distinct graph values.
│                 Symbolic branch: x ──────────────────→ add ←─ full attention(X); then norm → MLP → second add.
│                 The loop assigns returned h for the next block; decoder outputs eventually become Graph outputs.
│
<span id="q-stack-compile" class="qp-phase"></span>├─ [[session-compile|D · COMPILE / INIT: session.compile_reusing_mefs(traced_graph, ...)]]
│  IN: graph, target and compiler options; OUT: compiled executable or compatible cached MEF.
│  <span class="qp-state-note">Phase C supplied symbolic tensors prepared for compilation. D transforms their IR, then INIT prepares model state.</span>
│  IR = intermediate representation: typed operations, attributes, result handles and nested code regions.
│  A dialect supplies operation/type names; a pass walks and rewrites that representation on the host.
│  SOURCE · Diagrams below are schematic, based on linked passes; they are not a captured Llama IR dump.
│  Compatible cache hit → reuse compiled work; compile miss → follow D1–D5 below. Both reach D6.
│  ├─ [[q-compile-run|runGCPipeline → construct PassManager → pm.run(moduleOp)]]
│  │  [[q-compile-stages|gcPipelineImpl appends these passes in order; the pass manager runs them.]]
│  │
│  │  tensor math → accessor regions → typed implementation calls → buffer/dependency program
│  │       MO              MAP                  MOGG                       MGP
│  │
│  │  ┌────────────────────┐    ┌────────────────────┐    ┌────────────────────┐
│  │  │ MO: C = X @ W.T    │ →  │ MAP: call + store  │ →  │ MOGG: views + call │
│  │  │ shapes/dtype/device│    │ code for accessors │    │ pointers, T, ctx   │
│  │  └────────────────────┘    └────────────────────┘    └──────────┬─────────┘
│  │                                                                 ▼
│  │  MEF + compiled code  ←  emit / specialize  ←  MGP: buffers + ordering + INIT/EXECUTE
│  │  These are successive compiler views of the same work. Several dialects can coexist:
│  │  MOGG code bodies remain inside the buffer/dependency program until code emission.
│  │
<span id="q-compile-mo" class="qp-phase"></span>│  │  ├─ [[compiler-rmo|D1 · buildMoPipeline: normalize and optimize the tensor math (RMO → MO)]]
│  │  │  ├─ [[compiler-import|ImportPackages / VerifyKernels: load implementation declarations from Mojo packages]]
│  │  │  │  The registry describes each kernel's name, parameters and input/output contract.
│  │  │  │  For this route, mo.matmul on GPU has the MatmulGPU implementation from phase A.
│  │  │  ├─ [[q-legalize-matmul|LegalizeRMOOps → LowerMatmul::matchAndRewrite(rmo.matmul, rewriter)]]
│  │  │  │  ├─ inspect lhs/rhs ranks and shapes; introduce reshape/broadcast when needed
│  │  │  │  │  Here both operands are rank 2: X[T,4096], WT[4096,12288]. No batch broadcast needed.
│  │  │  │  ├─ fullRank == 2 → create MO::MatmulOp; higher rank → MO::BatchMatmulOp
│  │  │  │  │  The new output type retains the requested BF16 dtype and has shape [T,12288].
│  │  │  │  └─ [[q-replace-matmul|rewriter.replaceAllUsesWith(op, matmul) → reconnect every consumer to the new result]]
│  │  │  │     Before: (X, WT) → <span class="qp-dialect-prefix">rmo</span>.matmul → %c_old → RoPE/split/KV
│  │  │  │     After:  (X, WT) → <span class="qp-dialect-prefix">mo</span>.matmul  → %c_new → RoPE/split/KV
│  │  │  │     Note: notice RMO → MO change, rmo.matmul is the general graph operation.
│  │  │  │     It can express cases such as vector inputs and batch broadcasting. Here, both inputs
│  │  │  │     are already 2D, so the compiler can use the more specific mo.matmul directly.
│  │  │  │     %c is an IR result handle. Rewiring its uses edits the graph; it copies no C values.
│  │  │  │     Cleanup removes dead/redundant operations. This is how an operation is transformed,
│  │  │  │     not a Python call to MatmulGPU.execute while the pass walks the graph.
│  │  │  │     [[q-test-rmo-matmul|SOURCE · repository test specifies this rank-2 RMO → MO rewrite; not executed here.]]
│  │  │  ├─ [[q-shape-pipeline|Shape inference / propagation: solve shape expressions and constraints]]
│  │  │  │  [T,K] @ [K,N] → [T,N]; K=4096, N=12288; T may remain a runtime dimension.
│  │  │  │  T=512 is our example invocation. It does not mean the whole model is compiled only for 512.
│  │  │  │  Knowing shapes/dtypes permits planning without reading the current token activations.
│  │  │  └─ [[q-layout-pipeline|Symbolic optimization, constant folding when enabled, layout inference and pattern fusion]]
│  │  │     Simplify graph expressions; common-subexpression elimination can share identical work.
│  │  │     A recognized legal subgraph can be replaced with a registered composite operation.
│  │  │     Here we follow the surviving mo.matmul; a different fused operation follows its own contract.
│  │  │     Possible lowered weight form: B=<span class="qp-sky-highlight">Wstack</span>[12288,4096], transpose_b=True.
│  │  │     Another form exposes WT[4096,12288]. Read the shape/layout and transpose flag together.
│  │  │     Constant folding may evaluate eligible constant subgraphs; request-dependent X stays symbolic.
│  │  │
<span id="q-compile-map" class="qp-phase"></span>│  │  ├─ [[q-map-worklist|D2 · MOToMAP → buildMapPipeline: expose accessors around the implementation]]
│  │  │  ├─ walk MO operations → collect a worklist → lowerOp(op, registry)
│  │  │  │  └─ [[q-map-adaptor|getMojoKernelAdaptor → mapMOOpToKernelImplementation → lowerToOpaque]]
│  │  │  │     Match the operation/device to its registered execute signature; map inputs and outputs.
│  │  │  │     [[gpu-adapter|MatmulGPU: c is _FusedComputeOutputTensor; a and b are plain InputTensor.]]
│  │  │  │     The output supports an accessor body. This adapter does not take fused X/W readers.
│  │  │  │     ├─ SOURCE · why the compiler keeps this input boundary
│  │  │  │     │  └─ [[q-input-fusion-contract|lowerToOpaque: inputFusible[idx] = arg.isFusedTensorType()]]
│  │  │  │     │     Plain A/B → pass tensor arguments through; no input accessor body is created.
│  │  │  │     │     Fused input type → buildLoadPrologue(index → load → yield), when supported.
│  │  │  │     │     The compiler has a prologue mechanism; this registered signature does not opt in.
│  │  │  │     ├─ SOURCE · follow A/B into the matrix-multiply implementation
│  │  │  │     │  ├─ MatmulGPU.execute → a.to_tile_tensor() / b.to_tile_tensor() → matmul(...)
│  │  │  │     │  │  These views provide storage, shape and layout; no A/B compute callback is passed.
│  │  │  │     │  └─ [[q-shared-tiles|Example backend: stage A/B tiles in circular shared memory]] → [[q-k-loop|iterate K tiles]]
│  │  │  │     │     Input storage → tile loads → shared tiles → matrix multiply / accumulation.
│  │  │  │     │     Inference: an arbitrary fused reader needs an invocation point in this load path,
│  │  │  │     │     plus a policy for staging and reusing its results. Changing the type alone is insufficient.
│  │  │  │     ├─ SOURCE · output fusion already has an explicit callback path
│  │  │  │     │  ├─ [[q-adapter-compute|has_epilogue_fusion + compute lambda → pass output_compute_fn]]
│  │  │  │     │  └─ [[q-adapter-store|otherwise, with epilogue fusion → pass epilogue_fn for the result store]]
│  │  │  │     │     Example if legal: completed matmul value → multiply by 2 → store Z.
│  │  │  │     │     The callback receives an output coordinate and computed value. No fused flag → plain path.
│  │  │  │     │     Supporting the callback does not promise that every following operation can fuse.
│  │  │  │     ├─ Engineering inference · why RMSNorm input fusion requires more coordination
│  │  │  │     │  Example: A[t,k] = H[t,k] * gamma[k] / sqrt(mean(H[t,:]^2) + eps).
│  │  │  │     │  Each output A[t,k] needs a reduction across all 4096 features of H's row.
│  │  │  │     │  Plain-input route, schematic:
│  │  │  │     │    H + gamma → RMSNorm → A storage → matmul(A, W.T) → C
│  │  │  │     │                                  ├─ output-column tile 0 reads A's row tiles
│  │  │  │     │                                  └─ output-column tile 1 reuses the same A row
│  │  │  │     │  A naive fused reader could repeat the row reduction for multiple output tiles.
│  │  │  │     │  A specialized fused kernel must arrange reduction, synchronization and reuse.
│  │  │  │     │  A simple elementwise input transform is easier, but still needs a supported load hook.
│  │  │  │     └─ Verdict: an implemented interface choice / capability limit in this MatmulGPU route.
│  │  │  │        The reviewed source does not document the original design rationale or establish a bug.
│  │  │  │        The coordination explanation above is inference, not a measured fusion benchmark.
│  │  │  │        Other registered or specialized kernels can expose different fusion contracts.
│  │  │  ├─ [[q-map-call|Create map.iter.opaque containing map.call.opaque for MatmulGPU]]
│  │  │  │  "Opaque" keeps the matrix-multiply algorithm in the library; MAP does not expand its K loop.
│  │  │  │  Source-derived region sketch; function/type syntax abbreviated:
│  │  │  │
│  │  │  │    map.iter.opaque: inputs X, B; result C
│  │  │  │    ├─ input body arguments: A, B               ← ordinary tensor inputs
│  │  │  │    ├─ output body argument: C                  ← logical destination
│  │  │  │    ├─ map.iter.epilogue(value, index; captures C)
│  │  │  │    │  └─ map.store C[index] = value             ← code for writing a result
│  │  │  │    └─ map.call.opaque @MatmulGPU(... A, B ... output epilogue ...)
│  │  │  │
│  │  │  │    A, B ──→ library matmul ──→ (index, value) ──→ output region ──→ C
│  │  │  │
│  │  │  │  [[q-map-epilogue|buildStoreEpilogue creates the region arguments and map.store operation.]]
│  │  │  │  A region is a nested IR body. Its block arguments describe the future callback's inputs.
│  │  │  │  <span class="qp-state-note">Creating map.store records a future write; the compiler is not storing token results yet.</span>
│  │  │  │  [[q-map-prologue|For a fused-input contract, buildLoadPrologue creates index → load → yield code.]]
│  │  │  │  That generic read-accessor path is used by other contracts; A/B here remain plain inputs.
│  │  │  ├─ [[map-fusion|FuseKernels: combine eligible producer/consumer code around accessors]]
│  │  │  │  Teaching example only: matmul → multiply result by 2 → store Z.
│  │  │  │    Before: matmul ─→ store C ─→ read C / multiply by 2 ─→ store Z
│  │  │  │    If legal to fuse: matmul ─→ epilogue(value * 2) ─→ store Z
│  │  │  │  Avoid the intermediate C write/read when the contract and remaining uses permit it.
│  │  │  │  A live consumer of raw C can still require that value/storage to be preserved.
│  │  │  │  [[q-map-repeat|Run elementwise/view/prologue/reduction/epilogue/horizontal fusion rounds until none fuse.]]
│  │  │  │  Joining QKV weights, output fusion, and fused RoPE/split/KV store are separate decisions.
│  │  │  │  Our graph has no attention bias. A following RoPE op does not establish matmul+RoPE fusion.
│  │  │  └─ [[q-map-stores|After fusion: AllocateAccumulatingBuffers → RaiseBackContiguousViews → outline bodies]]
│  │  │     Give output epilogues store targets; mixed-precision cases can also need accumulation storage.
│  │  │     Here "allocate" builds IR for storage requirements. Actual GPU allocation happens at runtime.
│  │  │     Cleanup deduplicates captures and moves eligible view metadata out of repeated element work.
│  │  │
<span id="q-compile-mogg" class="qp-phase"></span>│  │  ├─ [[map-mogg|D3 · MAPToMOGG → buildMoggPipeline: turn regions into typed implementation calls]]
│  │  │  ├─ [[q-map-routine|IterOpaqueOp::lowerToMOGG → create mogg.routine and rebuild its body]]
│  │  │  │  [[q-map-pointers|Tensor inputs/outputs become pointer arguments; add unique dynamic dimensions and context.]]
│  │  │  │  MOGG body interface, schematic: (pX, pB, pC, T, ctx).
│  │  │  │    pX + shape[T,4096] + dtype/layout ────→ input view A
│  │  │  │    pB + shape[12288,4096] + dtype/layout → input view B, for the transposed-B form
│  │  │  │    pC + shape[T,12288] + dtype/layout ───→ output view / epilogue C
│  │  │  │  mogg.shape.create + mogg.tensor.create reconstruct these typed views in the generated body.
│  │  │  │  <span class="qp-buffer-note">A pointer argument is future access to storage; view construction does not allocate the matrix.</span>
│  │  │  │  T is passed once if it is dynamic and shared by X/C. Static dimensions live in the type/shape.
│  │  │  ├─ [[q-map-call-mogg|map.call.opaque → mogg.call.opaque; carry parameters, operands, contexts and epilogue flag]]
│  │  │  │  Map each old region value to its new MOGG value so loads, stores and calls remain connected.
│  │  │  │  A pass-through store alone does not set has_epilogue_fusion; the epilogue must recompute a value.
│  │  │  │  Eventual call, schematic: MatmulGPU.execute[transpose_b, packed_b=False,
│  │  │  │                                  has_epilogue_fusion, target, trace](C, A, B, ctx).
│  │  │  │    [parameters] specialize code: flags, target kind, trace label.
│  │  │  │    (arguments) provide runtime views/context; BF16 and rank=2 are part of the tensor types.
│  │  │  │  The routine's pointer order and execute's output-first argument order serve different interfaces.
│  │  │  ├─ [[q-conform-call|ConformCallOperands → check/map operands against the registered execute contract]]
│  │  │  │  Create trait/scalar/tuple wrappers where required; reconcile mutable/read-only views.
│  │  │  │  Plain-output overload selection is conditional on kernel support and pass-through epilogues.
│  │  │  │  This prepares the call's argument types; it does not choose a CUDA block size.
│  │  │  └─ [[q-outline-routine|OutlineRoutines → move the routine body into a module-level mogg.func stub]]
│  │  │     The routine keeps its tensor interface and calls the stub with pointers/dimensions/context.
│  │  │     "Outline" means extract a callable body. No kernel has been submitted to the GPU yet.
│  │  │
<span id="q-compile-mgp" class="qp-phase"></span>│  │  ├─ [[mgp-pipeline|D4 · MOGGToMGP → buildMgpPipeline: make storage, ordering and lifetimes explicit]]
│  │  │  ├─ [[q-mgp-lower|RoutineOp::lowerToAsync → gather input buffers, create output storage and an async routine]]
│  │  │  │  ├─ [[q-mgp-guard|getGuardChain joins the chains guarding operands with the incoming execution chain]]
│  │  │  │  │  The graph already says matmul reads RMSNorm's X and the initialized weight operand.
│  │  │  │  │  Lowering makes those prerequisites explicit; no user-supplied Python dependency list is needed.
│  │  │  │  ├─ [[q-mgp-storage|createOutputStorage → createOutputTensorSpecs → createBuffer]]
│  │  │  │  │  [[q-mgp-shape|C's spec carries dtype, dimensions and byte size; dynamic T supplies runtime size arithmetic.]]
│  │  │  │  │  BF16 C bytes = T * 12288 * 2; at T=512, 12,582,912 bytes = 12 MiB.
│  │  │  │  │  <span class="qp-buffer-note">This creates allocation IR. The runtime later supplies C storage before the kernel can write it.</span>
│  │  │  │  └─ [[q-mgp-output|Pass X/B as inputs and C as output; associate the result with the routine's outgoing chain]]
│  │  │  │     Buffer handles become pointer arguments to the outlined stub; dimensions/context follow.
│  │  │  │     A chain carries ordering/readiness, separate from the handle identifying the bytes.
│  │  │  │
│  │  │  │    DATA / STORAGE                                    REQUIRED ORDER
│  │  │  │    X buffer [T,4096] ──────┐                         producer of X ──┐
│  │  │  │    B buffer [12288,4096] ──┼─→ matmul → writes C     weight setup ───┼─→ submit matmul → ordered C consumer
│  │  │  │    C buffer [T,12288] ─────┘                         C allocation ───┘
│  │  │  │
│  │  │  │  Same GPU queue: write X → matmul reads X/writes C → consumer reads C in device order.
│  │  │  │  A host routine can finish enqueueing before those GPU writes complete.
│  │  │  │  Cross-queue/device or host consumers need the appropriate wait/sync edges as well.
│  │  │  │  [[q-mgp-copy-order|Concrete copy example: bufferTransferFromHost returns copyChain for same-context ordering;]]
│  │  │  │  it also builds Sync + ExtendLifetime so host source bytes survive until the copy completes.
│  │  │  │  Thus an ordering chain must not be read as "the CPU waited for all GPU work to finish."
│  │  │  ├─ [[hoist|ExecInvariantCodeMotion: move eligible request-independent setup from EXECUTE into INIT]]
│  │  │  │    INIT once:    external WQ/WK/WV → placement / eligible preparation → retained state
│  │  │  │    EXECUTE each: current X + retained weight operand → current C → RoPE / split / KV
│  │  │  │  A weight-only join/layout preparation can be reused when it meets the hoisting rules.
│  │  │  │  X depends on current tokens; the matmul result cannot be precomputed during INIT.
│  │  │  │  Source alone does not establish whether this weight join is folded on CPU or executed on GPU.
│  │  │  └─ [[q-mgp-memory|SimpleBufferReuse → DynamicMemoryPlanning → DeferAllocs; then lower runtime primitives]]
│  │  │     Hoisting runs before reuse, because reusing storage can obstruct moving setup to INIT.
│  │  │     Reuse only compatible storage whose previous uses permit it; place allocations near their needs.
│  │  │     <span class="qp-buffer-note">C gets caller-provided storage. MatmulGPU's to_tile_tensor view does not allocate that storage.</span>
│  │  │     Device-graph/dependency passes and routine grouping further organize the executable schedule.
│  │  │     Grouping host submissions does not by itself fuse their GPU numerical kernels.
│  │  │
<span id="q-compile-codegen" class="qp-phase"></span>│  │  └─ [[q-emit-pass|D5 · Final part of buildMgpPipeline → EmitMojo; then JitCompileKernels and MEF serialization]]
│  │     ├─ [[q-emit-call|CallOpaqueOp::emitMojo: resolve implementation symbol, infer parameters, emit output-first call]]
│  │     │  Generated glue reconstructs views/accessors and calls MatmulGPU.execute(C, A, B, ctx).
│  │     │  The implementation comes from imported Mojo definitions; the compiler supplies specialization/glue.
│  │     ├─ [[q-jit-parse|JitCompileKernels: parse generated Mojo → library generation / elaboration → target code]]
│  │     │  [[jit-library|KGEN specializes the selected implementation and generated accessor code.]]
│  │     │  Compile-time flags choose branches; runtime shape tests can remain in the generated host code.
│  │     │  The matmul library's GPU target/shape dispatch in F determines the applicable numerical path.
│  │     │  Host code submits work; target device code implements loads, dot products and stores.
│  │     │  KGEN / LLVM / target backend produce executable code; inlining can combine source call frames.
│  │     ├─ [[mef-serialize|convertMGPToMEF → serialize invokables, operands, dependencies, attributes and code resources]]
│  │     │  Compiled model = executable schedule + code resources + model-state requirements.
│  │     │  The external weight registry still supplies WQ/WK/WV bytes; current X arrives during execution.
│  │     └─ [[q-compile-dumps|To verify an actual compile: pipeline supports named intermediate dumps when enabled]]
│  │        mo-pre-map → mo-to-map → map-pre-mogg → map-to-mogg → mogg-pre-mgp → mogg-to-mgp → mgp.
│  │        Inspect those for exact fused sites, transpose/layout choice, storage reuse and INIT placement.
│  │        This page explains the source pipeline; it does not claim those choices were measured here.
│  │
<span id="q-compile-init" class="qp-phase"></span>│  └─ [[session-init-all|D6 · session.init_all(compiled, weights_registry=...) → initialized model]]
│     The passes above created a program. INIT now executes its model-setup portion.
│     ├─ [[registry-build|buildWeightsFromDict → named retained host Buffers]]
│     │  EXAMPLE: layers.7.self_attn.q_proj.weight → the trained WQ payload.
│     ├─ [[registry-lookup|INIT: external-constant lookup obtains the matching host tensor]]
│     ├─ [[alloc-primitive|mgp_buffer_alloc → device buffer allocation when required]]
│     │  <span class="qp-buffer-note">GPU weight storage is distinct from the original memory-mapped checkpoint range.</span>
│     ├─ [[copy-primitive|mgp_buffer_host_to_device → queued host-to-device transfer]]
│     │  └─ [[cuda-copy|CUDADeviceContext::enqueueCopyToDevice → asynchronous driver copy]]
│     │     Lifetime: retain the host source through copy completion; device users follow readiness ordering.
│     │     BF16 logical payload: WQ=32 MiB; WQ+WK+WV=96 MiB for this layer, before extra layouts/scratch.
│     └─ [[model-setup|retain initialized weight state and readiness for repeated execution]]
│        WATCH: graph-chosen preparation may have multiple steps; 96 MiB is not a claim of one copy call.
│
<span id="q-stack-execute" class="qp-phase"></span>├─ [[llama-execute|E · EXECUTE: LlamaModelBase.execute(model_inputs) → self.model.execute(*buffers)]]
│  IN: current IDs, row offsets, KV views and model state; OUT: whole-decoder outputs.
│  └─ [[python-execute|ModelHandle::executePreparedDeviceTensors → executeFromDriver]]
│     └─ [[model-execute|ExecutableModel::execute → EXECUTE invokable → MEFExecutor::execute]]
│        └─ [[compiled-primitive|ready compiled work → mgp_generic_execute → host entry]]
│           Earlier embedding and attention RMSNorm produce X for this projection.
│           <span class="qp-buffer-note">X stays on the device between GPU operators; each Python source call is not a CPU round trip.</span>
│           └─ [[gpu-adapter|MatmulGPU.execute(c, a, b, ctx) — one compiled joined QKV operation]]
│              IN: c=destination C, a=normalized X, b=weight operand, ctx=device queue interface.
│              DO: select matmul overload and pass tensor views / optional output callbacks.
│              ├─ [[q-adapter-compute|has_epilogue_fusion AND c has compute fusion → output_compute_fn]]
│              │  Callback transforms values; the chosen kernel's output writer stores the result.
│              ├─ [[q-adapter-store|has_epilogue_fusion with store-style callback → epilogue_fn]]
│              │  Calls c._lambda_store; the generated store body decides fused computation and destination.
│              └─ [[q-adapter-plain|otherwise → matmul(c_view, a_view, b_view, ctx) without extra callback]]
│                 Views come from to_tile_tensor[.int64](): pointer + shape/stride interface.
│                 .int64 is an index type; the BF16 tensor elements do not become int64.
│                 <span class="qp-buffer-note">Passing these views/captures passes access to buffers, not all matrix values by value.</span>
│
│  <strong><em>Phase F is part of the execution started in Phase E.</em></strong>
│  E reaches MatmulGPU.execute; F expands its host dispatch, GPU launch and device math.
│  A successful enqueue can return before C is completely written; consumers still need ordering.
│
<span id="q-stack-math" class="qp-phase"></span>├─ [[matmul-impl|F · MATMUL BODY: linalg.matmul → _matmul_impl(c,a,b,callbacks,ctx)]]
│  DO: verify rank/layout contract; skip empty output; select the target's implementation.
│  ├─ [[q-cpu-dispatch|CPU specialization → cpu.matmul overload / worker implementation]]
│  │  Same logical dot products; host-accessible operands and a different execution backend.
│  └─ [[gpu-dispatch|GPU specialization → _matmul_gpu → _matmul_gpu_impl]]
│     IN: dimensions, dtype/layout, target information and selected output-fusion contract.
│     ├─ [[vendor-forced|forced MODULE_USE_VENDOR_BLAS → vendor path, when configured]]
│     │  <strong>Mojo still manages execution, but the vendor library performs the main GPU matrix multiplication.</strong>
│     │
│     │  For your NVIDIA BF16 example, the route is:
│     │
│     │  Mojo: _vendor_dispatch()
│     │  └─ Mojo: vendor/matmul.mojo → vendor/blas.mojo
│     │     └─ cuBLAS: cublasGemmEx(...)
│     │        ├─ GPU reads existing X and W device buffers
│     │        ├─ GPU computes C = X @ W.T
│     │        └─ Optional Mojo GPU pass processes C afterward
│     │
│     │  The wrapper supplies device pointers, dimensions, transpose flags, and the execution stream
│     │  to cuBLAS. cuBLAS launches its GPU implementation.
│     │
│     │  Two details are explained in the updated, source-linked phase F:
│     │  • MODULE_USE_VENDOR_BLAS=True selects this branch at compilation, bypassing the later Mojo GEMM implementations.
│     │  • An optional output callback runs in a <strong>separate Mojo elementwise pass</strong> after vendor GEMM.
│     │    This wrapper does not fuse that callback into cuBLAS.
│     │
│     │  SOURCE · this is a compile-time Boolean define; the default at this check is False.
│     │  True → return _vendor_dispatch(); skip the later SM100/SM90/generic selection below.
│     │  This check reads a compiler define, not a per-request switch or a direct environment lookup.
│     │  └─ [[q-vendor-dispatch|_vendor_dispatch selects the overload matching the output callback contract]]
│     │     ├─ [[q-vendor-wrapper|vendor/matmul.mojo: matmul(c,a,b,[callback],ctx) → vendor_matmul(...)]]
│     │     │  This wrapper is Mojo code executing on the host. C is already caller-allocated.
│     │     │  Pass TileTensor views + c_row_major=True + transpose_b to vendor/blas.mojo.
│     │     │  No Python tensor loop or CPU copy of X/W is introduced by this call.
│     │     ├─ [[q-vendor-backend|vendor/blas.mojo: _resolve_backend[AUTOMATIC, a.dtype]()]]
│     │     │  ├─ NVIDIA BF16/FP16/FP32 here → CUBLAS
│     │     │  ├─ NVIDIA float8 / packed uint8 route → CUBLASLT (subject to its dtype/layout contract)
│     │     │  └─ AMD float32 → ROCBLAS; other AMD dtypes → HIPBLASLT
│     │     │     Follow our NVIDIA BF16 QKV example: M=T, N=12288, K=4096.
│     │     ├─ [[q-vendor-handle|push device context; obtain/reuse the vendor library handle]]
│     │     │  └─ [[q-vendor-stream|cublasSetStream(handle, ctx.stream()) associates it with this execution stream]]
│     │     │     A handle is library state; it does not own the trained W values.
│     │     ├─ [[q-vendor-gemm|_cublas_matmul → cublasGemmEx(handle, flags, sizes, pointers, strides, ...)]]
│     │     │  IN: A=X[T,4096], B=Wstack[12288,4096], transpose_b=True; C[T,12288].
│     │     │  Pass existing device addresses a.ptr, b.ptr, c.ptr; alpha=1, beta=0.
│     │     │  Math: C = alpha * X @ Wstack.T + beta * C_old = X @ Wstack.T.
│     │     │  Row-major adaptation swaps A/B and M/N for cuBLAS's column-major interface.
│     │     │  This is an argument/layout reinterpretation, not a physical transpose copy.
│     │     │  BOUNDARY · the native cuBLAS library selects/submits its own GPU GEMM implementation.
│     │     │  Mojo manages the call; this branch does not run the later Mojo SM90/SM100 GEMM body.
│     │     │  GPU: read X + W → accumulate dot products → write C on the associated stream.
│     │     │  The host library call returning does not imply all GPU writes have completed.
│     │     └─ SOURCE · what happens to an optional Mojo output callback?
│     │        ├─ no callback: vendor GEMM writes C; wrapper returns
│     │        ├─ [[q-vendor-epilogue|store callback: vendor GEMM → Mojo elementwise epilogue_wrapper]]
│     │        │  Read each raw C chunk → epilogue_fn(coords, value) → callback stores final output.
│     │        └─ [[q-vendor-compute|compute callback: vendor GEMM → apply_compute_fn_in_place]]
│     │           Read C chunk → compute_fn(coords, value) → write transformed chunk back to C.
│     │           These are follow-up Mojo GPU passes, ordered after GEMM on this context's stream.
│     │           An arbitrary Mojo callback is not embedded inside the cuBLAS GEMM by this wrapper.
│     │           Thus an output-fusion contract need not mean one physical GPU kernel on this route.
│     │
│     │  Dataflow: Mojo host wrapper → vendor API → vendor GPU GEMM → C_device
│     │                                                           └─ optional Mojo GPU output pass
│     │  With the define False, normal dispatch continues. A [[q-vendor-fallback|later guarded vendor fallback]] also exists.
│     │  Selecting vendor BLAS changes the implementation, while retaining the graph's matmul contract.
│     ├─ [[sm100|Blackwell tcgen05 target → SM100 dispatch]]
│     │  SOURCE · comptime ctx.target._has_blackwell_tcgen05(): select a target capability family.
│     │  tcgen05 names fifth-generation Tensor Core instructions; SM100 names the GPU architecture family.
│     │  └─ [[q-sm100-impl|return matmul_dispatch_sm100 → _matmul_dispatch_sm100_impl]]
│     │     ├─ BF16/FP8 with M=1 or N=1 → internal dispatch_gemv; outer GEMV branch is never reached
│     │     ├─ normal BF16 QKV: transpose_b=True; N*sizeof(C) and K*sizeof(A) divisible by 16
│     │     │  Example: N=12288, K=4096, 2-byte BF16 → 24576 and 8192 bytes: both pass.
│     │     │  └─ [[q-sm100-bf16|matmul_dispatch_sm100_bf16: small-shape table → heuristic/outlier configs → default config]]
│     │     │     Config selects tile sizes, pipeline stages and scheduling for this M/N/K.
│     │     │     └─ [[q-sm100-launch|blackwell_matmul_tma_umma_warp_specialized → ctx.enqueue_function[kernel](...)]]
│     │     │        HOST: form tensor-map descriptors and launch arguments from A/B/C views.
│     │     │        GPU: stage tiles → Tensor Core matrix multiply/accumulate → output/epilogue.
│     │     └─ [[q-sm100-fallback|unhandled case → internal vendor fallback (normal configuration)]]
│     │        This dispatch owns its fallbacks; it does not report a miss to the outer generic branch.
│     │        A fallback-disabled configuration has separate guards/errors. Architecture selection alone
│     │        does not prove which kernel executes; dtype, layout, shape and defines still matter.
│     ├─ [[sm90|H100 record → try SM90 dispatch; return if it handles this case]]
│     │  SOURCE · comptime ctx.default_device_info == H100 selects this Hopper-specific dispatcher.
│     │  └─ status = matmul_dispatch_sm90(...): 1 means launched; 0 means this route declined
│     │     ├─ [[q-sm90-constraints|check matching A/B dtype (BF16, FP32 or e4m3fn FP8), transpose_b and static N/K]]
│     │     │  K byte alignment: FP8 requires a multiple of 16; BF16/FP32 require a multiple of 4.
│     │     │  QKV BF16 with K=4096 gives 8192 bytes, so this gate passes when N/K are static.
│     │     ├─ [[q-sm90-decode|BF16/FP32 and M=1 → DISPATCH_MISS, allowing the later fast GEMV route]]
│     │     ├─ [[q-sm90-bf16|otherwise choose a tuning-table entry or a supported fallback configuration]]
│     │     │  N/K narrow the choices; runtime M selects the appropriate row/tile configuration.
│     │     │  └─ warp_specialize_gemm_with_multicasting → launch [[q-sm90-kernel|HopperMatmulSM90Kernel]]
│     │     │     Producer work stages A/B tiles; consumer work performs matrix accumulation.
│     │     │     For the aligned QKV example, TMA supplies tiles and WGMMA performs Tensor Core work.
│     │     └─ HIT → outer function returns; MISS → continue to generic checks below.
│     │        This status reports dispatch acceptance, not that asynchronous GPU work has finished.
│     ├─ [[q-generic-gate|eligible remaining case → generic multistage GEMM selection]]
│     │  SOURCE · reached only if an earlier branch did not return. Generic still has eligibility gates.
│     │  ├─ compile time: supported dtype, accelerator, non-Apple target, use_tensor_core, static N/K
│     │  │  Here NVIDIA A/B/C must each be BF16 or FP32; AMD has its own dtype/target rules.
│     │  ├─ [[q-generic-conditions|runtime multi_gemm_cond, simplified for this NVIDIA case]]
│     │  │  M > 1; N % 128 == 0 (or H100 BF16 with N % 8 == 0); K % 32 == 0 and K >= 128.
│     │  │  Example: M=512, N=12288, K=4096 passes; M=1 fails and continues toward GEMV.
│     │  │  Passing these checks matters only when SM100/SM90 or another earlier path has not handled it.
│     │  └─ [[q-generic-config|choose MatmulConfig → multistage_gemm → _multistage_gemm_runtime_impl]]
│     │     NVIDIA: try applicable A100 tuning entries, then select_config among compiled configurations.
│     │     AMD: separate shape/tile rules can select specialized kernels before generic selection.
│     │     Multistage means overlapping tile loads with computation through buffered pipeline stages:
│     │       load next A/B tiles → wait for ready tiles → matrix accumulate → reuse buffer slots.
│     │     Tile sizes, number of stages and split-K are configuration choices, not changes to X @ W.T.
│     │     These are Mojo GPU implementations. Their launch and K-loop are expanded just below.
│     │  WATCH: CPU, H100, Blackwell, AMD and other paths have their own tuning/guards.
│     ├─ [[gemv|later m==1 or n==1 gate → GEMV, only if earlier branches did not return]]
│     │  One-request decode has M=1; batching R requests can make M=R. Decode does not guarantee this branch.
│     └─ [[launch|Expand ONE eligible route: _multistage_gemm_runtime_impl]]
│        This is the generic route's source walkthrough, not a claim that H100 selects it here.
│        ├─ [[q-split-k|runtime_config.num_k_partitions > 1 → allocate workspace and launch split-K / reduction]]
│        │  Partition K across blocks, combine partial sums, then complete the output.
│        │  <span class="qp-buffer-note">Scratch allocation belongs to this route; it is separate from caller-supplied C.</span>
│        └─ [[q-runtime-enqueue|ordinary no-split-K route → ctx.enqueue_function[gemm_kernel_type](c,a,b,...)]]
│           SET: grid_dim, block_dim, shared_mem_bytes from the selected MatmulConfig.
│           Callback variants also forward their captured output callback in host_args.
│           ├─ [[enqueue|device-context launch → CUDA enqueueFunctionExecDirect / driver launch]]
│           │  Host prepares arguments; the device executes after the required queue/dependency ordering.
│           └─ [[gpu-kernel|GPU: multistage_gemm_kernel → _multistage_gemm_kernel_impl]]
│              ├─ [[q-block-coordinates|block indices / optional swizzle → output tile (block_m, block_n)]]
│              │  Tile covers BM token rows and BN output columns; warps cooperate inside the tile.
│              │  EXAMPLE ONLY: choose BM=128, BN=128, BK=32 and one K partition.
│              │    M=512, N=12288 → ceil(M/BM)×ceil(N/BN)=4×96=384 output tiles.
│              │    block_m=0, block_n=1 → C[0:128,128:256], in Q's column region.
│              │    Source may swizzle launch indices; 384 is tile arithmetic, not measured residency.
│              ├─ [[q-shared-tiles|prepare circular shared-memory stages for A and B tiles]]
│              │  <span class="qp-buffer-note">A/B global buffers → staged shared tiles → per-thread fragments.</span>
│              │  Reuse loaded values across multiple output dot products in the tile.
│              ├─ [[accumulator|get_accum_type + zero accumulator fragments → FP32 for this BF16 route]]
│              ├─ [[mma|multistage_mma → load fragments and issue cooperative tensor-core MMA]]
│              │  └─ [[q-k-loop|for k_tile_id in range(num_iters): advance along the reduction dimension]]
│              │     With the illustrative BK=32 and no warp-K partition: 4096/32=128 K tiles.
│              │     Each tile adds another partial matrix product; stage count is a buffering choice.
│              │     WATCH: covering output tiles once still requires the full K reduction inside each tile.
│              │     The gather grid-stride cap formula does not size this matmul launch.
│              └─ [[store|map accumulated fragments to C coordinates; apply selected output handling]]
│                 Plain route: cast to output dtype and store; fused routes use their selected callback.
│                 Bounds checks protect partial edge tiles; one GPU thread can own several fragment values.
│                 <span class="qp-buffer-note">SET: C[T,12288] contains joined Q/K/V features; X and trained W are read-only here.</span>
│
│  One Q value, independent of which valid backend computes it:
│    Q[5,130] = sum over k=0..4095 of X[5,k] * WQ[130,k].
│    Synthetic X prefix=[1,2,3,4], WQ row prefix=[0.5,1,-1,2], other products=0:
│      Q[5,130] = 0.5 + 2 - 3 + 8 = 7.5.
│    This is C[5,130]. In dense BF16 C, offset=(5*12288+130)*2=123140 bytes.
│    WATCH: row stride is 12288 in C, even though Q's logical width is 4096.
│
<span id="q-stack-consumers" class="qp-phase"></span>├─ [[rope-call|G · NEXT CONSUMER: AttentionWithRope's recorded RoPE / split / KV-store stage]]
│  C rows: [ Q:0…4095 | K:4096…8191 | V:8192…12287 ].
│  IN: C, row offsets, rotary frequencies, layer index and this execution's paged KV views.
│  └─ [[rope-helper|rope_split_store_ragged(qkv=C, input_row_offsets, freqs_cis, kv_collection, layer_idx, ...)]]
│     GRAPH TIME: declares the consumer operation and result; runtime executes its compiled implementation.
│     ├─ [[rope-kernel|rope_split_store_paged_ragged reads C and writes rotated Q / cached K,V]]
│     │  ├─ [[q-rope-position|row offsets find request + local token; cache length supplies the position prefix]]
│     │  │  EXAMPLE: offsets=[0,512], cached prefix=0, row 5 → position 5.
│     │  │  Decode: offsets=[0,1], cached prefix=512, row 0 → position 512.
│     │  │  WATCH: projection uses current X rows; context length enters position/cache handling here.
│     │  ├─ [[q-rope-q|Q region → rotary transform → xq_flat[T,4096]]
│     │  │  <span class="qp-buffer-note">A consumer output buffer holds rotated Q; Q is not stored in the persistent KV cache.</span>
│     │  └─ [[q-rope-kv|K region → rotate and write K cache; V region → write V cache]]
│     │     <span class="qp-buffer-note">KV updates use the layer/request/page metadata; qkv matmul itself does not update KV.</span>
│     ├─ [[q-head-reshape|reshape rotated Q to xq[T,32,128]]
│     │  Feature 130 corresponds to head=130//128=1, within-head channel=2.
│     │  WATCH: this indexing example does not claim the pre-RoPE value 7.5 survives rotation unchanged.
│     └─ [[flash-call|flash_attention_ragged(xq, kv_collection, layer_idx, offsets, ...)]]
│        OUT: per-head attention results → reshape[T,4096] → output projection o_proj.
│        Q projection creates queries; attention subsequently compares them with cached keys.
│
<span id="q-stack-reuse" class="qp-phase"></span>└─ [[model-execute|H · REUSE / LIFETIME: the next invocation uses the initialized model again]]
   ├─ [[host-release|weight owners / optional _maybe_release_host_weights after initialization]]
   │  WQ/WK/WV device values persist for model use; host-release policy has its own ownership checks.
   │  No weight-training update occurs during this projection.
   ├─ [[buffer-planning|X, C and rotated-Q allocations can be reused after their consumers finish]]
   │  <span class="qp-buffer-note">Logical values differ each invocation even when the runtime reuses an allocation address.</span>
   │  C must remain readable until the RoPE/KV-store consumer has finished using it.
   └─ [[llama-execute|prefill T=512 → next one-request decode T=1; same W, new X and C]]
      C logical BF16 payload: 512×12288×2 = 12 MiB → 1×12288×2 = 24 KiB.
      X and logical Q each: 4 MiB → 8 KiB. These exclude padding, scratch and retained KV.
      R active decode requests generally supply R current rows; KV history can be much longer.</pre>

<div class="qp-buffer-map">
<strong>Who holds and touches the data? · ordinary materialized route</strong>
<pre class="qp-tree" tabindex="0" aria-label="Q projection buffer ownership">Checkpoint shards → host W buffers → initialization → persistent W_device
                                                        │ read
GPU RMSNorm → X_device ──read──→ QKV matmul ──write──→ C_device [T,12288]
                                                        │ read
                                               RoPE / split / store
                                                ├─ write → rotated Q → attention
                                                └─ write → K/V cache → attention

Compiler/runtime supplies graph-result storage and its safe reuse plan.
The selected matmul route may additionally allocate scratch space.
Function arguments carry buffer views; enqueue does not copy all these tensors.</pre>
</div>

Open the focused details below: [01 · Startup](#q-startup), [02 · Graph](#q-trace), [03 · Compile](#q-compile), [04 · Execute](#q-runtime), [05 · Buffers](#q-buffers). The [Python / Mojo implementation guide](q_projection_algo_py_mojo.html) places source beside comments; [RMSNorm section 00](rmsnorm.html#rmsnorm-call-stack) explains the producer of X.
