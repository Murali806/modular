<p id="q-call-stack"><strong>SOURCE · One complete reading path.</strong> Llama 2 7B dimensions through the shared <code>Llama3</code> implementation: one device, safetensors, ordinary unquantized BF16, no attention bias, no Q/K norm. Follow layer 7 as an example; each of the 32 decoder blocks has its own projection weights.</p>

**Read top to bottom:** installed implementations → checkpoint values and Python objects → symbolic graph → compiler / initialization → model execution → matmul launch and math → Q / KV consumers → reuse. These are lifecycle phases, not eight launches. Compiled function names show source ancestry; inlining can combine frames. GPU route and tile examples below are explanatory, not a measured launch trace.

**Annotation key:** `IN` = inputs; `OUT` = results; `SET` = stored state or writes; `DO` = work; `WHY` = purpose; `WATCH` = distinction to keep track of. Select a function name for source. Pink marks identify graph recording; amber marks identify buffers and ownership.

<nav class="qp-stack-nav" aria-label="Full Q projection call stack phases"><a href="#q-stack-build">A · Packages</a><a href="#q-stack-startup">B · Weights / objects</a><a href="#q-stack-trace">C · Graph</a><a href="#q-stack-compile">D · Compile / INIT</a><a href="#q-stack-execute">E · Execution</a><a href="#q-stack-math">F · Mojo / math</a><a href="#q-stack-consumers">G · Q / KV</a><a href="#q-stack-reuse">H · Reuse</a></nav>

<nav class="qp-stack-nav" aria-label="Q projection construction and tracing details"><a href="#q-mapped-weights">Mapped buffer variables</a><a href="#q-stacked-config">Where stacked_qkv comes from</a><a href="#q-object-construction">Construct the objects</a><a href="#q-normalized-input">RMSNorm → attention</a><a href="#q-external-weight">Register / place weights</a><a href="#q-concat-weights">Why concatenate Q/K/V?</a><a href="#q-matmul-recording">Insert and return the matmul op</a></nav>

<pre class="qp-tree qp-full-stack" tabindex="0" aria-label="Full Q projection lifecycle call stack">LLAMA Q PROJECTION — one connected lifecycle tree
│
│  D = 4096; Hq = Hkv = 32; Dh = 128; each head has 128 channels.
│  T = current packed token rows; R = requests; M=T, N=12288, K=4096 for joined QKV.
│  X[T,4096] is the preceding attention RMSNorm's OUTPUT, already normalized.
│  C[T,12288] = X @ Wstack.T; Q = C[:,0:4096], before rotary position encoding.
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
│     │     K and V have their own keys and Buffer views; this dictionary does not call mmap.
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
│              │     │     │  ├─ [[stack-weight|stacked_weight property: _stacked=True → self.weight; False → _concat_child_weights()]]
│              │     │     │  │  Here _stacked=False, so continue with the three child declarations:
│              │     │     │  │  ├─ [[q-stack-children|weights = [self._child(n).weight for n in self._names]]]
│              │     │     │  │  │  [[q-child-get|_child(n) = getattr(self,n) → q_proj, then k_proj, then v_proj.]]
│              │     │     │  │  │  The list holds three Weight references; child Linear.__call__ is not called.
│              │     │     │  │  └─ [[stack-concat|ops.concat(weights, axis=0) — default axis; clipping/quantization absent here]]
│              │     │     │  │     ├─ [[q-concat-args|vals = [TensorValue(v) for v in original_vals] → wrap Q/K/V declarations]]
│              │     │     │  │     │  [[q-tensor-wrap|TensorValue(weight) reads weight._mlir_value; wrapping does not read the matrix entries.]]
<span id="q-external-weight" class="qp-phase"></span>│              │     │     │  │     │  └─ [[weight-register|Weight._mlir_value → _add_weight_to_graph(weight) → Graph.current.add_weight(weight)]]
│              │     │     │  │     │     Follow WQ once; WK and WV repeat this process with their own keys:
│              │     │     │  │     │     ├─ [[q-weight-alias-route|force_initial_weight_on_host = not weight._has_alias → True here]]
│              │     │     │  │     │     ├─ [[weight-dedup|lookup graph._weights[weight.name]: same name + same Weight → reuse external reference]]
│              │     │     │  │     │     │  A different Weight with that name raises; equal matrix values do not merge names.
│              │     │     │  │     │     │  Weight._mlir_value is cached; graph lookup also protects symbol identity.
│              │     │     │  │     │     ├─ [[q-graph-weight-type|first use: TensorType(BF16, [4096,4096], device=CPU)]]
│              │     │     │  │     │     ├─ [[q-graph-external|Graph.current._add_op(mo.constant_external, result=tensor_type, name=weight.name, ...)]]
│              │     │     │  │     │     │  name="layers.7.self_attn.q_proj.weight"; align=1 from the loader; alias=False.
│              │     │     │  │     │     │  [[q-graph-weight-ip|InsertionPoint.at_block_begin(self._graph_body) puts the external reference near the start.]]
│              │     │     │  │     │     │  <span class="qp-state-note">This op declares a named external tensor; the graph does not embed WQ's 32 MiB of numbers.</span>
│              │     │     │  │     │     │  Registry association at INIT: this name → GraphSpec weights[name] → WQ_host.
│              │     │     │  │     │     │  "constant" means a fixed model input; "external" means values come from that registry.
│              │     │     │  │     │     ├─ [[weight-graph-cache|graph._weights[name] = _GraphWeight(weight, weight_tensor)]]
│              │     │     │  │     │     │  <span class="qp-buffer-note">This graph cache holds the declaration + symbolic CPU tensor, not the host Buffer dictionary.</span>
│              │     │     │  │     │     └─ [[weight-placement|initial_device != weight.device → weight_tensor = weight_tensor.to(weight.device)]]
│              │     │     │  │     │        Yes: .to(GPU(0)) occurs HERE, inside Graph.add_weight for each Q/K/V weight.
│              │     │     │  │     │        └─ [[q-tensor-to|TensorValue.to(device) → ops.transfer_to(self, device)]]
│              │     │     │  │     │           ├─ [[q-transfer-same|if source == destination: return x; otherwise construct a transfer node]]
│              │     │     │  │     │           ├─ [[transfer-chain|CPU → GPU uses in_chain = Graph.current.always_ready_chain]]
│              │     │     │  │     │           └─ [[q-transfer-op|graph._add_op(rmo.mo_transfer, GPU TensorType, chain type, x, in_chain)]]
│              │     │     │  │     │              OUT: a symbolic BF16 GPU tensor of the same [4096,4096] shape.
│              │     │     │  │     │              Graph.add_weight places the transfer after its external-constant op.
│              │     │     │  │     │              <span class="qp-state-note">Records placement now; compiled INIT performs eligible allocation/copy later in D.</span>
│              │     │     │  │     │              The always-ready root permits hoisting; the output still depends on the transfer.
│              │     │     │  │     ├─ [[q-concat-args|check matching rank, other dimensions and device; axis_attr = integer 0]]
<span id="q-concat-weights" class="qp-phase"></span>│              │     │     │  │     └─ [[q-concat-op|Graph.current._add_op(rmo.concat, vals, axis=axis_attr)[0].tensor → Wstack]]
│              │     │     │  │        OUT: symbolic Wstack[12288,4096] on the common device.
│              │     │     │  │        WHY: each projection uses the SAME X; concatenate their output-feature rows.
│              │     │     │  │          Wstack = [ WQ rows 0:4096      ]    each row has 4096 input weights
│              │     │     │  │                   [ WK rows 4096:8192   ]    three distinct learned matrices
│              │     │     │  │                   [ WV rows 8192:12288  ]    preserved in Q → K → V order
│              │     │     │  │          X @ Wstack.T = [ X@WQ.T | X@WK.T | X@WV.T ] = [ Q | K | V ].
│              │     │     │  │        One graph matmul expresses all three projections, with the same total dot products.
│              │     │     │  │        Axis 1 would produce [4096,12288] weights and the wrong input-feature dimension.
│              │     │     │  │        Tiny example: X=[2,3]; WQ rows=(1,0),(0,1); WK rows=(1,1),(1,-1); WV rows=(2,0),(0,2).
│              │     │     │  │          stack rows → [6,2]; X @ Wstack.T = [2,3 | 5,-1 | 4,6]. No Q+K+V summation.
│              │     │     │  │        <span class="qp-state-note">concat records how weights join; it does not concatenate trained arrays in Python per token.</span>
│              │     │     │  │        Compiled preparation/hoisting decides when and where joined storage is formed (phase D).
│              │     │     │  └─ [[q-stack-place|w = returned_Wstack.to(x.device) → TensorValue.to → transfer_to]]
│              │     │     │     Wstack and X are both GPU(0) here: return the same symbolic value; no new transfer node.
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
│  ├─ [[compiler-rmo|Compile miss: legalize rmo.matmul; infer/propagate shapes, types and layouts]]
│  │  ├─ [[map-lower|MOToMAP: select the surviving operation's implementation iterator]]
│  │  │  Joined dimensions: M=T, N=12288, K=4096. K is the reduction axis, not the key tensor.
│  │  │  GPU contract is mo.matmul → MatmulGPU; the CPU contract selects MatmulCPU.
│  │  ├─ [[map-fusion|MAP passes: fuse eligible expressions, allocate stores and outline bodies]]
│  │  │  WATCH: three concepts differ: joining QKV weights; matmul output fusion; fused RoPE/split/store.
│  │  │  A joined matmul followed by a fused RoPE op does not prove both run in the same kernel.
│  │  ├─ [[map-mogg|MAPToMOGG / ConformCallOperands: specialize implementation arguments]]
│  │  │  SCHEMATIC: MatmulGPU.execute[transpose_b, packed_b=False, has_epilogue_fusion, target, trace](C,A,B,ctx).
│  │  │  One possible layout: A=X[T,4096], B=Wstack[12288,4096], transpose_b=True.
│  │  │  Another representation can expose B as [4096,12288]; follow the compiled layout and flag together.
│  │  ├─ [[mgp-pipeline|MOGGToMGP / buildMgpPipeline: buffers, ready dependencies and executable routines]]
│  │  │  ├─ [[hoist|ExecInvariantCodeMotion: eligible immutable weight preparation → INIT]]
│  │  │  │  DO: reuse weight placement/join/layout preparation across requests when hoisted.
│  │  │  │  WATCH: source alone does not establish whether the join is folded on CPU or performed on GPU in INIT.
│  │  │  └─ [[buffer-planning|buffer reuse and memory planning: provide activation/result storage]]
│  │  │     <span class="qp-buffer-note">C storage is provided by compiled allocation/reuse logic before MatmulGPU writes it.</span>
│  │  │     The matmul adapter receives C; constructing its TileTensor view does not allocate C.
│  │  ├─ [[emit-gather|CallOpaqueOp::emitMojo → generated host calls and specialized arguments]]
│  │  │  └─ [[jit-library|JIT specialization / KGEN / LLVM → host code and target device kernels]]
│  │  │     WATCH: callable names here are source ancestry, not a promise of separate machine-code stack frames.
│  │  └─ [[mef-serialize|convertMGPToMEF → INIT/EXECUTE schedule, dependencies and code resources]]
│  │     Trained weights still come from the supplied registry; runtime X arrives from preceding decoder work.
│  └─ [[session-init-all|session.init_all(compiled, weights_registry=...) → initialized model]]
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
│     ├─ [[sm100|Blackwell tcgen05 target → SM100 dispatch]]
│     ├─ [[sm90|H100 record → try SM90 dispatch; return if it handles this case]]
│     ├─ [[q-generic-gate|eligible remaining case → generic multistage GEMM selection]]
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
