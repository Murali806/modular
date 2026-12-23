**SOURCE · One complete reading path.** Llama 2 7B geometry through the shared `Llama3` implementation: one device, safetensors, ordinary floating-point RMSNorm, and `LAST_TOKEN` logits. Each of 32 blocks owns two norms; the model owns one final norm. These **65 modules have separate trained gamma vectors**. Fusion can change the number of emitted kernels.

[Class and object diagram · Python → graph → Mojo ↗](rmsnorm_algo_py_mojo.html)

**Read top to bottom:** packages → model objects and trained values → symbolic graph → compiler / initialization → repeated execution → per-row Mojo math → buffer lifetimes. These phases happen at different times. Compiled helper names show source ancestry; inlining may remove individual frames. IR and arithmetic examples are schematic, not captured compiler output or GPU measurements.

**Annotation key:** `IN` = arguments; `OUT` = result; `SET` = stored state / writes; `DO` = purpose; `WHY` = reason; `WATCH` = variable worth following. Constructors use `SET` because `__init__` returns `None`. Select **bold blue function names** for exact source lines; numbered links open steps 01–05 below. [[embedding]]

**Mojo reading path:** the combined walkthrough covers registered wrappers [[wrapperfile]] → RMSNorm arithmetic [[mathfile]] → shared Row/cache [[rowfile]] → GPU execution [[gpufile]]. Separate guides cover CPU workers [[cpufile]] and the two-output residual fusion [[residualfile]]; its [[fused-subkernel|block subkernel]] opens in the source explorer.

```text
LLAMA RMSNorm — full combined call stack
│
│  D = 4096 channels; T = current packed token rows; B = requests in this batch.
│  Per-block RMSNorm: X[T,4096] + gamma[4096] → Y[T,4096].
│  B=1 examples: prefill T=512; next decode T=1; final selected-row norm T=B=1.
│  gamma = this norm's learned scale; epsilon = configured stability constant.
│  TensorValue = symbolic graph value; Buffer = actual numerical storage.
│  ctx = host DeviceContext; ctx_p = per-row reduction context, not TextContext.
│
[[at:build]]├─ [[prod-packages|A · BUILD / INSTALL: //max/python/max/_entrypoints:pipelines → PROD_MOJOPKGS]]
│  IN: repository Mojo sources and Bazel dependencies; OUT: installed P1 packages.
│  WHY: prepare reusable implementations before specializing one model graph.
│  ├─ [[builtin-build|//max:builtin_kernels → builtin_kernels.mojoc]]
│  │  ├─ [[norm-register|reductions.mojo → @extensibility.register("mo.reduce.rms_norm")]]
│  │  │  SET: operation name → ReduceRMSNorm implementation contract.
│  │  │  WATCH: the decorator registers code; it does not normalize any tensor.
│  │  └─ [[norm-body|rowwise_normalization.mojo → rms_norm[...] numerical body]]
│  │     DO: describe load → square/reduce → inverse RMS → scale/write.
│  ├─ [[row-launch|//max:algorithm → algorithm.rowwise and CPU/GPU schedulers]]
│  │  DO: assign each row's work to participants and join their partial sums.
│  └─ [[resolve-package|MojoRegistry::resolveBinaryPackagePath(...)]]
│     IN: package/import search paths; OUT: resolved .mojoc or an error.
│     WATCH: P1 carries reusable code and types; gamma's trained bytes come from the checkpoint.
│
[[at:startup]]├─ [[pipeline-startup|B · STARTUP: TextGenerationPipeline.__init__(...)]]
│  IN: pipeline_config, pipeline_model, weight_adapters, tokenizer, memory_plan.
│  SET: session and pipeline-model objects; this runs before request execution.
│  ├─ [[session-constructor|InferenceSession(devices=..., ...) → S1]]
│  │  SET: compiler/runtime context used by compile, initialize and execute.
│  ├─ [[paths|model_config.resolved_weight_paths()]]
│  │  OUT: local checkpoint paths, downloading selected missing files when needed.
│  │  └─ [[weights-load|load_weights(weight_paths) → SafetensorWeights(paths)]]
│  │     OUT: checkpoint reader passed into pipeline_model(..., weights=reader).
│  │     ├─ [[mapped-storage|safe_open(path) → SafeTensor::get → device->memmapFile(path)]]
│  │     │  SET: mapped shard + metadata/handles; actual learned numbers remain in its payload.
│  │     └─ [[safetensor-index|_tensors_to_file_idx + _filepaths + _st_file_handles]]
│  │        DO: locate a named tensor's shard and reuse its retained handle.
│  │        EXAMPLE key: model.layers.0.input_layernorm.weight, shape [4096].
│  └─ [[llama-init|pipeline_model(...) → Llama3Model / LlamaModelBase.__init__(...)]]
│     └─ [[llama-load|self.load_model(session) → self.load_graphs(session)]]
│        IN: session and retained checkpoint reader; OUT: initialized decoder engine Model.
│        ├─ [[pipeline-state-parser|self._load_state_dict() → parse_state_dict_from_weights(...)]]
│        │  OUT/SET: pipeline-model self.state_dict, keyed by model parameter name.
│        │  └─ [[adapter-loop|convert_safetensor_state_dict → _convert_safetensor_with_model_config]]
│        │     DO: adapt names, call value.data(), and apply any configured dtype conversion.
│        │     ├─ [[adapter|model.layers.i.input_layernorm.weight → layers.i.input_layernorm.weight]]
│        │     │  OUT: attention-entry gamma for layer i; i ranges from 0 through 31.
│        │     ├─ [[adapter|model.layers.i.post_attention_layernorm.weight → layers.i.post_attention_layernorm.weight]]
│        │     │  OUT: a different gamma for the same layer's FFN-entry norm.
│        │     ├─ [[adapter|model.norm.weight → norm.weight]]
│        │     │  OUT: the final norm's own gamma; total = 32 × 2 + 1 vectors.
│        │     └─ [[safetensors-data-call|value.data() → SafetensorWeights.data() → _load_tensor()]]
│        │        ├─ [[safetensor-buffer|file_handle.get_buffer(self.name) → shaped Buffer view]]
│        │        │  IN: checkpoint key; OUT: this gamma's 4096 actual numbers, via mapped bytes.
│        │        ├─ [[safetensor-memory|SafeTensor.getTensorMemory → parentBuffer.createSubBuffer(offset, size)]]
│        │        │  WATCH: a retained slice of the existing mapping; this step does not copy to GPU.
│        │        └─ [[safetensor-cache|cache Buffer in _st_weight_map; wrap it as WeightData]]
│        │           OUT: .data = concrete Buffer; .shape/.dtype explain its representation.
│        │           WATCH: an optional adapter cast can allocate new host storage.
│        │
│        ├─ [[model-config-create|self._create_model_config(state_dict) → _finalized_config(...)]]
│        │  └─ [[norm-config|Llama3Config.initialize(...) → config.finalize(...)]]
│        │     ├─ [[norm-epsilon|rms_norm_eps = huggingface_config.rms_norm_eps]]
│        │     │  WHY: the selected checkpoint supplies epsilon; do not replace it with a tutorial default.
│        │     └─ [[norm-dtype|norm_dtype ← layers.0.input_layernorm.weight dtype, when present]]
│        │        WATCH: create_norm uses config.norm_dtype or config.dtype.
│        │
│        ├─ [[single-model|self.graph_specs(model_config) → self._single_device_spec(model_config)]]
│        │  ├─ [[norm-factory|single_model = Llama3(model_config) → create_norm = partial(RMSNorm, ...)]] [[factory]]
│        │  │  IN: hidden_size=4096, resolved norm dtype, checkpoint epsilon.
│        │  │  SET: multiply_before_cast=False; weight_offset keeps its default 0.0.
│        │  │  WHY: use the Llama cast-then-scale convention, even though RMSNorm's class default is True.
│        │  │  ├─ [[norm-attention|for each layer: attention_norm=create_norm()]] [[factory]]
│        │  │  ├─ [[norm-mlp|for each layer: mlp_norm=create_norm()]]
│        │  │  ├─ [[norm-final|one final norm=create_norm()]]
│        │  │  └─ [[norm-init|each create_norm() calls RMSNorm.__init__(dim=4096, dtype, eps, ...)]] [[01]]
│        │  │     ├─ [[module-init|Module.__init__() → initialize layer / weight registries]]
│        │  │     ├─ [[norm-weight|self.weight = Weight("weight", dtype, [4096], device=DeviceRef.CPU())]]
│        │  │     │  SET: gamma declaration: name, shape, dtype, initial placement.
│        │  │     │  WATCH: this creates metadata; it neither invents gamma values nor copies to GPU.
│        │  │     ├─ [[norm-init|retain dim, dtype, eps, weight_offset and multiply_before_cast]]
│        │  │     │  WHY: later __call__ needs these policies when recording the graph operation.
│        │  │     └─ [[block-names|TransformerBlock retains input_layernorm / post_attention_layernorm]]
│        │  │        WATCH: module nesting gives weights full names such as layers.0.input_layernorm.weight.
│        │  ├─ [[load-weight-helper|_load_weights(single_model, self.state_dict) → module.load_state_dict(...)]]
│        │  │  IN: declarations + adapted checkpoint values; DO: validate and associate matching names.
│        │  │  └─ [[retain-weight|self._weight_values[full_weight_name] = data]]
│        │  │     SET: actual host gamma Buffer retained here; weight.name becomes its full model name.
│        │  │     EXAMPLE: layers.0.input_layernorm.weight → Buffer[4096], not 4096 Python scalars.
│        │  └─ [[spec-weights|GraphSpec(single_model, input_types, weights=single_model.state_dict())]]
│        │     OUT: module + symbolic input types + name→concrete-buffer registry.
│        │     WATCH: constructing this spec does not execute RMSNorm on token activations.
│        └─ [[compile-init|compile_and_init_graphs(session, specs) → phases C and D]]
│           OUT: role→CompiledCallable; its engine_model becomes pipeline-model self.model.
│           [[state-summary]]
│
[[at:trace]]├─ [[spec-trace|C · TRACE: GraphSpec.trace() → single_model.trace(...) → Llama3.trace(...)]]
│  IN: types for tokens, row offsets, requested logits and KV inputs.
│  OUT: a recorded decoder Graph; no request's activation numbers are calculated here.
│  ├─ [[graph-forward|Graph(name, forward, input_types=...) → forward(*graph.inputs)]]
│  │  DO: call the Python model with typed TensorValue placeholders.
│  │  WATCH: a placeholder says “read this execution input later”; it is not an array of zero tokens.
│  │  └─ [[transformer-process|Transformer.__call__ → embedding → _process_hidden_states(h, ...)]]
│  │     WATCH: embedding produces symbolic h[T,4096]; every layer consumes that shape.
│  │     ├─ [[layers-loop|for idx, layer in enumerate(self.layers): h = layer(..., h, ...)]]
│  │     │  └─ [[block-call|TransformerBlock.__call__(layer_idx, x, kv_collection, freqs_cis, row_offsets)]]
│  │     │     IN: x[T,4096] and attention metadata; OUT: next hidden state [T,4096].
│  │     │     ├─ [[block-attention|self.input_layernorm(x) → RMSNorm.__call__(x) → self.self_attn(...)]]
│  │     │     │  DO: normalize the attention input with gamma_attn_i; keep x for the residual.
│  │     │     ├─ [[block-add|h = x + attn_out]]
│  │     │     │  OUT: residual sum [T,4096]; this is the next norm's input.
│  │     │     ├─ [[block-mlp|self.post_attention_layernorm(h) → RMSNorm.__call__(h) → self.mlp(...)]]
│  │     │     │  DO: normalize the FFN input with gamma_ffn_i; keep h for the next addition.
│  │     │     └─ [[block-result|return h + mlp]]
│  │     │        OUT: next layer's [T,4096]; each norm reduces channels within a token row.
│  │     └─ [[postprocess|_postprocess_logits(...) → logits_postprocess(h, ..., norm=self.norm)]]
│  │        ├─ [[final-gather|last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)]]
│  │        │  EXAMPLE: one 512-token prompt, offsets [0,512] → pick row 511 → last_h[1,4096].
│  │        ├─ [[final-call|norm(last_h) → RMSNorm.__call__ → lm_head(...) → float32 logits]]
│  │        │  IN: B selected rows + gamma_final[4096]; OUT from norm: [B,4096].
│  │        │  WATCH: ordinary B=1 prefill final norm handles ONE row, not all 512.
│  │        └─ [[final-all|ALL / VARIABLE logits or normalized hidden-state options add other norm uses]]
│  │           WATCH: “65 modules” is separate from trace-time call count under extra output options.
│  │
│  └─ [[norm-call|At every norm call above: RMSNorm.__call__(x) — shared graph-building template]] [[01]]
│     IN: symbolic x[T,4096] + this object's Weight declaration and scalar policies.
│     OUT: symbolic Y[T,4096], same dtype/device as x; no numeric reduction yet.
│     ├─ [[norm-check|check x.shape[-1] == self.weight.shape[0]]
│     │  WHY: one gamma scale per channel; 4096 must match 4096, otherwise raise ValueError.
│     ├─ [[norm-cast|weight = self.weight.cast(x.dtype)]]
│     │  DO: obtain a graph value for gamma and record any required dtype conversion.
│     │  └─ [[weight-register|Weight._mlir_value → _add_weight_to_graph → Graph.add_weight(...)]]
│     │     ├─ [[weight-dedup|first registration → mo.constant_external(name); later uses reuse that weight]]
│     │     │  OUT: named external tensor reference [4096] on CPU for this declaration.
│     │     │  WATCH: the trained Buffer is supplied by the weights registry during INIT.
│     │     └─ [[norm-cast|cast the gamma graph value to x.dtype, if necessary]]
│     │        EXAMPLE: an FP32 declaration can feed BF16 activation through a recorded cast.
│     ├─ [[norm-transfer|if x.device: weight = weight.to(x.device)]]
│     │  DO: record placement/transfer after that cast; actual bytes move during execution of setup.
│     │  WATCH: gamma's declaration starts on CPU even for a GPU model. This line places its use.
│     │  CPU→CPU needs no device copy; immutable GPU gamma setup can move to INIT in phase D.
│     └─ [[norm-op-call|ops.rms_norm(x, weight, self.eps, weight_offset=0, multiply_before_cast=False)]]
│        [[scalar-settings]]
│        ├─ [[norm-op|graph/ops/rms_norm.py:rms_norm(...) → wrap input / weight as TensorValue]]
│        ├─ [[norm-op-check|check input.shape[-1:] == weight.shape]]
│        │  WHY: graph-level API also enforces the 1-D scale contract for direct callers.
│        ├─ [[norm-attrs|_float32_attr(epsilon / weight_offset) + BoolAttr(multiply_before_cast)]]
│        │  SET: scalar operation attributes; these are compile-time policies, not token buffers.
│        └─ [[norm-op-emit|Graph.current._add_op_generated(mo.ReduceRmsNormOp, ...) → result[0].tensor]]
│           SET: operand references, output type, epsilon/offset/cast attributes in the active graph.
│           SCHEMATIC: %Y = mo.reduce.rms_norm(%X, %gamma_device)
│                      {epsilon=checkpoint_eps, weight_offset=0, multiply_before_cast=false}
│                      [T,4096], [4096] → [T,4096]
│           WATCH: recording an op tells the compiler what to run; __call__ does not read all X values.
│           [[symbolic-ready]]
│
[[at:compiler]]├─ [[session-compile|D · COMPILE / INIT: session.compile_reusing_mefs(traced_graph, ...)]]
│  IN: model graph + imported P1 implementations; OUT: CompiledModel, reusing a compatible MEF if available.
│  WATCH: Python __init__ and __call__ have already built the model/graph. Compiler passes transform IR.
│  ├─ [[compiler-pipeline|compile miss → graph compiler pipeline: MO → MAP → MOGG → MGP / generated Mojo]]
│  │  ├─ [[mo-passes|buildMoPipeline: import/verify definitions, legalize RMO forms, infer shapes/layouts]]
│  │  │  DO: preserve D=4096, dtype/device and epsilon/rounding policy through graph rewrites.
│  │  │  └─ [[pattern-pass|if opts.usePatterns: PatternFusion → eligible RMSNormResidualAddPattern]] [[fusion]]
│  │  │     IN: a norm whose input is AddOp(a,b); this is a real source-defined fusion option.
│  │  │     ├─ [[norm-fusion|match two add operands; reject direct inner RMSNorm; require consistent devices]]
│  │  │     │  Llama EXAMPLE: h = x + attn_out; n = RMSNorm(h, gamma_ffn_i).
│  │  │     │  Before: x[T,4096] + attn_out[T,4096] → h[T,4096] → norm → n[T,4096].
│  │  │     │  After:  (n, h) = mo.composite.rms_norm_residual_add(x, attn_out, gamma_ffn_i).
│  │  │     │  WHY two outputs? FFN consumes n; the following residual addition still needs h.
│  │  │     ├─ [[norm-fusion-replace|replace norm result with output; replace add users with intermediate]]
│  │  │     │  WATCH: fusion does not erase a live residual. The sum remains available to its consumers.
│  │  │     └─ [[norm-fusion-registry|registered RMSNormResidualAdd.execute(output, residual_output, input, residual_input, gamma, ctx)]]
│  │  │        ├─ [[norm-fusion-gpu|GPU branch → state_space.rms_norm_fused_residual(...)]] [[residualfile]]
│  │  │        │  └─ [[fused-gpu|_rms_norm_fused_residual_impl → rms_norm_fused_residual_gpu]]
│  │  │        │     └─ [[fused-enqueue|enqueue _FusedResidualBlockKernel with four captured accessors]]
│  │  │        │        └─ [[fused-kernel|GPU: write h=input+residual to residual_output and shared memory; barrier]]
│  │  │        │           └─ [[fused-subkernel|_rms_norm_gpu_block_subkernel → squares/reduction → gamma → write n]]
│  │  │        │              Both h and n remain available; ordinary graph route keeps dropout_p=0.
│  │  │        └─ [[norm-fusion-cpu|CPU branch → _rms_norm_fused_residual_cpu_entry(...)]] [[residualfile]]
│  │  │           WATCH: this branch has a different body from standalone ReduceRMSNorm in E/F.
│  │  │           EVIDENCE: matching code exists; a captured compiled graph is needed to confirm each fused site.
│  │  │           The first attention norm follows embedding; it does not directly have this add→norm pattern.
│  │  ├─ [[map-lower|MOToMAP: lower the surviving graph operation to its implementation iterator]]
│  │  │  OUT, schematic: map.iter.opaque for mo.reduce.rms_norm, or the selected composite operation.
│  │  ├─ [[map-fusion|buildMapPipeline → FuseKernels → allocate stores / outline bodies]]
│  │  │  DO: combine eligible input/output expressions with kernel readers/writers.
│  │  │  WATCH: FusedInputTensor/FusedOutputTensor permit this; their types alone do not prove fusion happened.
│  │  │  A surviving residual use can require storage even when a producer is fused into a reader.
│  │  ├─ [[map-mogg|MAPToMOGG: iterator → routine containing a specialized implementation call]]
│  │  │  OUT, schematic: mogg.call_opaque → ReduceRMSNorm.execute[dtype, rank=2, target, eps, 0, False].
│  │  │  WATCH: [parameters] specialize the body; (arguments) carry views/context at runtime.
│  │  ├─ [[mgp-pipeline|MOGGToMGP / buildMgpPipeline: explicit buffers, dependencies and executable routines]]
│  │  │  ├─ [[hoist|ExecInvariantCodeMotion: eligible immutable gamma lookup/cast/transfer → INIT]]
│  │  │  │  WHY: reuse trained scales on every request; current X and its statistics stay in EXECUTE.
│  │  │  └─ [[buffer-planning|buffer reuse + memory planning → activation/output storage]]
│  │  │     WATCH: graph use lifetimes determine safe reuse; RMSNorm's output argument does not promise in-place X overwrite.
│  │  ├─ [[emit-opaque|EmitMojo → generate implementation calls; JitCompileKernels → specialize / elaborate]]
│  │  │  DO: combine imported definitions with graph-chosen types, closures and constants.
│  │  │  SCHEMATIC: ReduceRMSNorm.execute[...](Y_view, X_view, gamma_view, ctx).
│  │  │  └─ [[llvm|KGEN / LLVM lowering → host machine code and target-specific device code]]
│  │  │     WHY: square/reduce/rsqrt/map becomes executable work; actual instructions depend on target/options.
│  │  └─ [[mef-serialize|convertMGPToMEF → executable schedule, code resources and model state layout]]
│  │     WATCH: MEF describes executable work; the checkpoint weight registry supplies gamma's values.
│  │
│  └─ [[session-init-all|session.init_all(compiled, weights_registry=merged_spec_weights) → M1]]
│     IN: compiled model and concrete host Buffers; OUT: initialized engine Model(s).
│     ├─ [[registry-build|buildWeightsFromDict → named external buffers available to INIT]]
│     │  EXAMPLE lookup: layers.0.input_layernorm.weight → that vector's actual Buffer.
│     ├─ [[registry-lookup|mgp_buffer_constant_external_cpu → access the named host gamma]]
│     │  WATCH: declaration, graph symbol and buffer-registry key meet at this lookup.
│     ├─ [[buffer-builder|GPU setup: cast if needed → device allocation / host_to_device → retained gamma_device]]
│     │  ├─ [[copy-emission|BufferHostToDeviceOp::emitMojo → mgp_buffer_host_to_device call]]
│     │  │  COMPILE: emit the copy call. This compiler method does not itself transfer trained values.
│     │  └─ [[copy-primitive|INIT execution: mgp_buffer_host_to_device → driver enqueueCopyToDevice]]
│     │     SET: GPU memory receives this gamma's values; source lifetime extends until copy completion.
│     │     EXAMPLE: two-byte gamma payload = 4096 × 2 = 8192 bytes; FP32 payload = 16384 bytes.
│     │     WATCH: a prior dtype cast can change transfer size; use the initialized representation.
│     └─ [[model-setup|model setup completes; initialized weights are ready for repeated execution]]
│        WATCH: eligible setup is paid during initialization; it is not a mandatory copy at every norm call.
│
[[at:runtime]]├─ [[pipeline-execute|E · REQUEST EXECUTION: selected batch → TextGenerationPipeline → pipeline-model.execute(...)]]
│  IN: current tokens, row offsets, logit controls and retained KV buffers.
│  OUT: whole-decoder outputs; RMSNorm activations are internal graph values.
│  └─ [[llama-execute|LlamaModelBase.execute(model_inputs) → self.model.execute(*model_inputs.buffers)]]
│     └─ [[python-execute|ModelHandle::executePreparedDeviceTensors → executeFromDriver]]
│        └─ [[model-execute|ExecutableModel::execute → EXECUTE invokable → MEFExecutor::execute]] [[asyncrt]]
│           IN: retained model state + this invocation's inputs; OUT: result AsyncValues.
│           WATCH: dependencies gate host work; GPU stream ordering/synchronization governs device completion.
│           └─ [[compiled-primitive|mgp_generic_execute → ready compiled host entry]]
│              DO: select the function pointer and run/queue it under the runtime policy.
│              WATCH: this invokes compiled work. Python RMSNorm.__init__/__call__ are not repeated per token.
│              └─ [[norm-execute|Standalone norm ancestry: ReduceRMSNorm.execute[...](output, input, gamma, ctx)]] [[02]] [[wrapperfile]]
│                 IN: output=Y view [T,4096], input=X view [T,4096], gamma view [4096], DeviceContext.
│                 SET: output's numerical elements; no returned TensorValue from this Mojo entry.
│                 WATCH: fused composite sites use D's alternative entry instead.
│                 ├─ [[norm-execute-check|if output.shape() != input.shape(): raise Error(...)]]
│                 │  WHY: normalization preserves all rows and channels.
│                 ├─ [[norm-shape|Separate compiler shape entry: reduce_rms_norm_shape(input, gamma)]]
│                 │  OUT: input shape; asserts matching dtypes and rank-1 gamma.
│                 │  WATCH: this is not a numeric runtime call inside execute; it supports shape reasoning.
│                 ├─ [[norm-load|input_fn[width, alignment](coords) → input._lambda_load(...)]]
│                 │  IN: row/channel coordinates; OUT: SIMD[dtype,width] loaded values or fused producer values.
│                 │  WHY a callback? The math body can read a buffer or an eligible fused expression through one interface.
│                 ├─ [[norm-store|output_fn[width, alignment](coords, val) → output._lambda_store(...)]]
│                 │  IN: coordinates and result SIMD; SET: output or its fused epilogue's stores.
│                 │  WATCH: {var input}/{var output} copy-capture the tensor interface, not the entire tensor payload.
│                 │  These are compiled Mojo closures; there is no Python callback for every element.
│                 ├─ [[norm-static|rms_cols = input.static_spec.shape_tuple[rank - 1]]]
│                 │  WATCH: preserve the statically known 4096 instead of unnecessarily making it runtime-only.
│                 │  ├─ [[norm-width|known width → rms_norm(..., ComptimeInt[4096](), gamma_view, ctx)]]
│                 │  │  WHY: the Row implementation can decide at compile time whether its input strip fits in registers.
│                 │  └─ [[norm-dynamic-width|unknown width → rms_norm(..., Int(input.shape()[rank-1]), gamma_view, ctx)]]
│                 │     WATCH: general fallback remains valid; no static-width cache guarantee.
│                 └─ [[norm-gamma-view|gamma.to_tile_tensor[.int64]() → rank-1 scale view for phase F]]
│                    DO: adapt the pointer/layout view; .int64 selects index type, not gamma's element dtype.
│                    WATCH: no new host→GPU copy occurs here.
│
[[execution-handoff]]
│
[[at:math]]├─ [[norm-body|F · NUMERICAL BODY: builtin_kernels.rowwise_normalization.rms_norm[...]]] [[mathfile]]
│  IN: input_fn, output_fn, shape=[T,4096], axis_size=4096, gamma view, context.
│  PARAMETERS: dtype, rank=2, target, epsilon, weight_offset=0, multiply_before_cast=False, reduce_dim=1.
│  WHY split body from scheduler? One definition supplies the math; target-specific code distributes rows/columns.
│  ├─ [[norm-accum|accum = get_accum_type[dtype](); assert floating accumulator and valid flat rank]]
│  │  └─ [[get-accum|BF16 / default FP16 → FP32 accumulation]]
│  │     WHY: square and accumulate with more range/precision than the stored activation dtype.
│  │     WATCH: accumulation precision is separate from gamma's stored dtype and Y's final dtype.
│  ├─ [[norm-pick-width|rowwise.pick_simd_width[ReduceSum[accum,1], target, 64, dtype, accum]()]]
│  │  └─ [[row-width|choose target-aware SIMD width; cap GPU reduction-state storage when needed]]
│  │     OUT: W values per participant operation. W is neither 4096 nor the GPU thread count.
│  └─ [[norm-launch|rowwise.launch[axis=1, simd_width=W, target, num_phases=2, dtype_size, ...](body, shape, context)]]
│     WATCH: two logical phases = one reduction then one map; this does not mean two GPU launches.
│     ├─ [[row-launch|dispatch the supplied body to CPU or GPU according to target]] [[rowwise]] [[rowfile]]
│     │  ├─ [[row-cpu|CPU: algorithm.cpu.rowwise.launch(...)]] [[cpufile]]
│     │  │  └─ [[row-cpu-worker|ordinary inner-axis route: partition rows between workers; invoke body per row]]
│     │  │     DO: SIMD chunks + local reduction/finalization; gamma and activations are host-accessible.
│     │  └─ [[row-gpu|GPU: algorithm.gpu.rowwise.launch(...)]] [[gpufile]]
│     │     IN: row width/count, target SIMD capabilities and DeviceContext.
│     │     DO: test launch guards; select a warp/block arrangement for ordinary D=4096 rows.
│     │     WATCH: row count differs between 512-row prefill and one-row decode; no universal block size is promised.
│     │     Split-axis code also exists for much wider rows; D=4096 does not meet its current large-row byte gate.
│     │     EXAMPLE: NVIDIA, BF16, W=8, warp_cap=8, ordinary D=4096 → block tier.
│     │       Warp cutoff=32×8×8=2048 < 4096; standard block has 256 threads.
│     │       H100 record (132 SMs): G=min(T,132×32); T=512 → G=512; T=1 → G=1.
│     │       Each thread owns two 8-value strips; this is a row-reduction launch policy.
│     │     └─ [[row-gpu-enqueue|selected launcher → ctx.enqueue_function(kernel, grid_dim=..., block_dim=...)]]
│     │        EXAMPLE source link shows the block route; the chosen warp route has its own launcher.
│     │        └─ [[enqueue|AsyncRT_DeviceContext_enqueueFunctionDirect → device backend]]
│     │           └─ [[cuda-driver|CUDA example: enqueueFunctionExecDirect → cuLaunchKernelEx(...)]]
│     │              OUT: submission status; execution is asynchronous. Other targets use their own backend.
│     │
│     │  Submitted standalone kernel later invokes the captured body:
│     │  ├─ [[gpu-block-entry|_BlockKernel.__call__: row_idx=block_idx.x, advance by grid_dim.x]]
│     │  │  D=4096 example: block 5 cooperates on row 5; body[params](Coord(5,0), ctx_p).
│     │  │  T=512,G=512: one row visit/block; all 256 threads contribute to that row's sum.
│     │  └─ [[gpu-warp-entry|_WarpKernel.__call__: row_idx=block_base+warp_id(), guard row_idx<T]]
│     │     Alternative accepted shapes/targets: one warp owns a row; four warps/block.
│     │     Both entries call the body below; building a closure alone does not execute it.
│     │
│     └─ [[row-callback|During CPU/GPU work: body[params](row_coords, mut ctx_p)]]
│        IN: this token row's coordinates and reduction context chosen by the scheduler.
│        WATCH: callbacks/Row methods may be inlined; the tree follows their source definitions.
│        ├─ [[row-load|load[width, alignment](idx) → input_fn(idx.coord)]]
│        │  OUT: X[t,j ... j+width-1] or corresponding fused input values.
│        ├─ [[row-create|Row[params, accum, dtype, reduce_dim=1, rank=2, is_cached=True](..., load)]]
│        │  SET: row coordinates, axis size, context and eligible cached input strips.
│        │  ├─ [[row-cache|_fuse guard: GPU + non-split tier + last axis + positive static width]]
│        │  │  ALSO: width divisible by W and per-participant cached bytes ≤ 256.
│        │  │  WHY: keep a manageable strip in registers for both reduction and output mapping.
│        │  │  WATCH: is_cached=True requests this optimization; the remaining guards decide eligibility.
│        │  │  Row._fuse is local input caching; MO residual-add fusion and MAP graph fusion are separate decisions.
│        │  │  This local Row cache lasts for this norm operation; it is unrelated to the attention KV cache.
│        │  └─ [[row-participant|participant strip: pos = participant × W + chunk × _PSTRIDE]]
│        │     _PSTRIDE = participants_per_row × W; each tile covers W consecutive channels.
│        │     ILLUSTRATION, not a measured launch: P=256, W=8, D=4096 → 2 chunks per participant.
│        │       participant 0:   channels [0..7]       and [2048..2055]
│        │       participant 255: channels [2040..2047] and [4088..4095]
│        │       256 × 8 × 2 = 4096 channels; two-byte strip = 32 bytes per participant.
│        │
│        ├─ [[row-sum-call|ssq = row.reduce[ReduceSum[accum, params.simd_width]](square, load).acc]] [[03]]
│        │  ├─ [[row-square|square(tile, idx): tile_accum = tile.cast[accum](); return tile_accum * tile_accum]]
│        │  │  WHY cast before squaring? Preserve the intended accumulator precision in the product too.
│        │  ├─ [[sum-state|ReduceSum: start acc=0; accumulate squared SIMD tiles]]
│        │  │  SET: partial sum(s), not yet the statistic for the entire row.
│        │  └─ [[row-reduce|Row.reduce: cached _row_regs OR streaming input_fn → pjoin(state, ctx)]]
│        │     └─ [[row-join|pjoin: target-specific finalization / cooperative join]]
│        │        CPU: reduce SIMD state; GPU: selected warp/block participants combine their partials.
│        │        OUT: complete row statistic usable by every participant; never normalize with only one thread's sum.
│        │        MATH: ssq[t] = Σ(j=0..4095) X[t,j]²; each token row has its own sum.
│        │
│        ├─ [[row-inverse|inv_rms = rsqrt(ssq / axis_size_accum + epsilon.cast[accum]())]] [[04]]
│        │  IN: full-row ssq, axis_size_accum=4096, epsilon; OUT: reciprocal RMS for that row.
│        │  WHY epsilon? Stabilize normalization when the mean square is very small or zero.
│        │  WATCH: RMSNorm divides by root-mean-SQUARE; it does not subtract the mean of X.
│        │  inv_rms is carried in a SIMD representation; .slice[width]() gives each write the right width.
│        │
│        └─ [[row-map|row.elementwise(write, load) → emit the normalized row]] [[05]]
│           ├─ [[row-elementwise|reuse the cached input strip, or reload through input_fn when caching is ineligible]]
│           │  WHY: both the squares and the final normalized values need X. Caching can avoid a second input read.
│           └─ [[row-write|write(tile, idx) → compute output values and call output_fn]]
│              ├─ [[row-gamma|col = idx.coord[reduce_dim]; g_stride = 1 for Llama's last-axis reduction]]
│              │  DO: strided_load from gamma.ptr_at_offset(Coord(col)).
│              │  EXAMPLE: a tile beginning at channel 24 reads gamma[24], gamma[25], ... .
│              │  WATCH: gamma is indexed by channel j, not by token t; all rows reuse this norm's vector.
│              ├─ [[row-normed|normed = tile.cast[accum]() * inv_rms.slice[width]()]]
│              │  OUT: normalized values in accumulator precision, before learned channel scaling.
│              ├─ [[row-cast-first|Llama: result = normed.cast[dtype]() * (g_raw + weight_offset.cast[dtype]())]]
│              │  SET: cast normalized X first; then scale in dtype. Here weight_offset=0.
│              ├─ [[row-cast-last|alternate True branch: result = (normed * gamma_with_offset_in_accum).cast[dtype]()]]
│              │  WATCH: this branch exists in shared code; Llama's factory selects False.
│              │  WHY retain the distinction? Rounding before vs after gamma multiplication can change low-precision results.
│              └─ [[norm-store|output_fn(idx.coord, result) → output._lambda_store(...)]]
│                 SET: Y[t,j ...], or an eligible output epilogue. gamma is read-only.
│                 OUT: complete Y[T,4096]; subsequent attention / FFN / LM-head work consumes it.
│
│  Full-width arithmetic example (synthetic values, not checkpoint contents):
│    X[t,:] = [3,4,3,4,...,3,4]     2048 pairs = 4096 channels
│    gamma  = [2,1,1,1,...,1]       4096 channel scales
│    ssq = 2048 × (9+16) = 51200; mean square = 51200/4096 = 12.5
│    with illustrative epsilon=1e-6: inv_rms ≈ 0.2828427012
│    real-arithmetic Y[t,0] ≈ 3 × inv_rms × 2 = 1.6970562
│                    Y[t,1] ≈ 4 × inv_rms × 1 = 1.1313708
│    Actual low-precision output follows the explicit cast-then-scale steps above.
│    Every other token row computes its OWN ssq/inv_rms and reuses the SAME gamma vector.
│
[[at:reuse]]└─ [[host-release|G · OUTPUT / REUSE / LIFETIME — what survives the operation?]]
   ├─ [[model-setup|initialized model keeps trained gamma resources for subsequent requests]]
   │  DO: reuse the same 65 vectors across prefill/decode; constructor/tracing are startup activities.
   │  WATCH: code is shared across norms; gamma values are separate per layer and norm position.
   ├─ [[host-release|_maybe_release_host_weights(...) after initialization, when explicitly configured]]
   │  DO: release eligible host references/mappings; other owners and pending copies still govern lifetime.
   │  Default host storage can coexist with the retained GPU representation.
   ├─ [[row-type|Row registers, partial sums and inv_rms are operation-local working state]]
   │  WATCH: ssq[T] and inv_rms[T] in the equations do not require two stored global arrays.
   │  └─ [[row-sync|shared row staging, when used, requires Row._row_sync() at the correct scope]]
   │     Warp-owned row → syncwarp; block-owned row → block barrier.
   │     WHY: different rows can occupy different warps in one block; a whole-block wait is not always valid.
   │     WATCH: this is a staging helper contract; the ordinary register-cache path does not call shared staging.
   ├─ [[buffer-planning|X / Y / residual buffers follow graph use lifetimes]]
   │  KEEP: x until its residual add; keep h until h+mlp. Norm output feeds the next projection.
   │  Fusion/reuse changes materialization and physical traffic; do not assume X is overwritten in place.
   │  Two-byte logical payloads: prefill X or Y = 512×4096×2 = 4 MiB each.
   │                             one-row decode X or Y = 1×4096×2 = 8 KiB each.
   │                             one gamma = 8 KiB; all 65 gamma vectors = 520 KiB.
   │  These are payload examples, excluding allocator overhead, casts, caching and any fused buffers.
   └─ [[mef-executor|dependency / stream completion permits safe downstream use and eventual reuse]]
      WATCH: an enqueue call returning does not mean GPU arithmetic finished.
      Next invocation: fresh activation rows, new row statistics, same retained trained gamma values.
```

**Continue at the source steps:** graph emission [[01]], wrapper / static width [[02]], sum of squares [[03]], inverse RMS [[04]], gamma / output [[05]]. The precision and indexing microscope expands the statements used above. [[microscope]]
