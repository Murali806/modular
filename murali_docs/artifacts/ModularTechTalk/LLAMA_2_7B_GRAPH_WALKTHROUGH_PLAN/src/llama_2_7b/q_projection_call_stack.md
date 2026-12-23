<p id="q-call-stack"><strong>SOURCE · One complete reading path.</strong> Llama 2 7B dimensions through the shared <code>Llama3</code> implementation: one device, safetensors, ordinary unquantized BF16, no attention bias, no Q/K norm. Follow layer 7 as an example; each of the 32 decoder blocks has its own projection weights.</p>

**Read top to bottom:** installed implementations → checkpoint values and Python objects → symbolic graph → compiler / initialization → model execution → matmul launch and math → Q / KV consumers → reuse. These are lifecycle phases, not eight launches. Compiled function names show source ancestry; inlining can combine frames. GPU route and tile examples below are explanatory, not a measured launch trace.

**Annotation key:** `IN` = inputs; `OUT` = results; `SET` = stored state or writes; `DO` = work; `WHY` = purpose; `WATCH` = distinction to keep track of. Select a function name for source. Pink marks identify graph recording; amber marks identify buffers and ownership.

<nav class="qp-stack-nav" aria-label="Full Q projection call stack phases"><a href="#q-stack-build">A · Packages</a><a href="#q-stack-startup">B · Weights / objects</a><a href="#q-stack-trace">C · Graph</a><a href="#q-stack-compile">D · Compile / INIT</a><a href="#q-stack-execute">E · Execution</a><a href="#q-stack-math">F · Mojo / math</a><a href="#q-stack-consumers">G · Q / KV</a><a href="#q-stack-reuse">H · Reuse</a></nav>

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
│  │     ├─ [[mapped-storage|safe_open → SafeTensor::get → device->memmapFile(path)]]
│  │     │  <span class="qp-buffer-note">SET: host mapping of shard bytes; this is not GPU memory.</span>
│  │     └─ [[safetensor-index|retain name → shard index and opened file handles]]
│  │        EXAMPLE: model.layers.7.self_attn.q_proj.weight → one [4096,4096] tensor.
│  │        WATCH: a shard can hold many tensors; q_proj is a layer object, not a shard handle.
│  └─ [[llama-init|Llama3Model / LlamaModelBase.__init__ → load_model → load_graphs]]
│     ├─ [[pipeline-state-parser|_load_state_dict → parse_state_dict_from_weights(...)]]
│     │  └─ [[adapter-loop|convert_safetensor_state_dict → adapt names and materialize WeightData]]
│     │     ├─ [[adapter|model.layers.7.self_attn.q_proj.weight → layers.7.self_attn.q_proj.weight]]
│     │     │  K and V receive corresponding k_proj / v_proj names.
│     │     └─ [[safetensors-data-call|value.data() → _load_tensor() → get_buffer(name)]]
│     │        └─ [[safetensor-memory|getTensorMemory → parentBuffer.createSubBuffer(offset, size)]]
│     │           <span class="qp-buffer-note">OUT: shaped host Buffer views of WQ, WK and WV; mapping owners retain bytes.</span>
│     │           BF16 example: each 4096×4096 matrix = 33,554,432 bytes = 32 MiB.
│     │           A configured conversion can allocate new host storage; it changes this representation.
│     ├─ [[model-config-create|_create_model_config(state_dict) → finalized Llama3Config]]
│     │  └─ [[q-stack-config|stacked_qkv = presence of layers.0.self_attn.qkv_proj.weight]]
│     │     Ordinary separate Q/K/V checkpoint → False; a prejoined checkpoint can select True.
│     │     WATCH: False describes stored weight organization, not three required runtime matmuls.
│     └─ [[single-model|graph_specs → _single_device_spec → Llama3(config)]]
│        ├─ [[q-create-attention|create each TransformerBlock(attention=AttentionWithRope(...), ...)]]
│        │  IN: hidden_size=4096, query/KV heads=32, head_dim=128, dtype, device.
│        │  └─ [[qkv-create|self.qkv_proj = StackedLinear(in_dim=4096, out_dims=[4096,4096,4096], ...)]]
│        │     SET: names=[q_proj,k_proj,v_proj], stacked=config.stacked_qkv, has_bias=False here.
│        │     ├─ [[q-stack-init|stacked=False: construct three Linear child objects]]
│        │     │  ├─ [[q-linear-weight|each Linear owns Weight(name="weight", shape=[out_dim,in_dim], dtype, device)]]
│        │     │  │  <span class="qp-buffer-note">Declarations describe WQ/WK/WV; construction does not allocate trained GPU payloads.</span>
│        │     │  └─ [[q-omit-name|_omit_module_attr_name omits the qkv_proj container from child weight names]]
│        │     │     Object access: layer.self_attn.qkv_proj.q_proj.weight.
│        │     │     Registry key: layers.7.self_attn.q_proj.weight — no extra qkv_proj component.
│        │     └─ [[q-stack-single|stacked=True: one Weight[12288,4096] instead of three children]]
│        │        Registry key then includes self_attn.qkv_proj.weight.
│        ├─ [[load-weight-helper|_load_weights(single_model, state_dict) → Module.load_state_dict(...)]]
│        │  ├─ [[named-weights|walk module/weight declarations and match full checkpoint names]]
│        │  └─ [[retain-weight|self._weight_values[full_weight_name] = data]]
│        │     <span class="qp-buffer-note">SET: concrete host weight Buffers associated with declarations; no per-token Python list of weights.</span>
│        └─ [[spec-constructor|GraphSpec(module, input_types, weights=module.state_dict())]]
│           OUT: model objects + symbolic input types + named concrete weights for initialization.
│           └─ [[compile-init-caller|compile_and_init_graphs(session, specs) → phases C and D]]
│
<span id="q-stack-trace" class="qp-phase"></span>├─ [[spec-trace|C · TRACE: GraphSpec.trace → Llama3.trace → Graph(name, forward, input_types)]]
│  IN: typed token/offset/KV placeholders; OUT: symbolic decoder graph.
│  └─ [[graph-forward|forward(*graph.inputs) → Llama3 forward → Transformer.__call__]]
│     └─ [[transformer-process|embedding → _process_hidden_states → iterate decoder layers]]
│        └─ [[block-attention|TransformerBlock: self.self_attn(..., self.input_layernorm(x), ...)]]
│           IN to attention: symbolic normalized X[T,4096]. Original x stays live for the residual.
│           └─ [[qkv-call|AttentionWithRope.__call__: qkv = self.qkv_proj(X)]]
│              └─ [[stack-call|StackedLinear.__call__(X)]]
│                 ├─ [[stack-weight|self.stacked_weight → existing joined Weight OR _concat_child_weights()]]
│                 │  ├─ [[q-stack-children|read child weights in names order: Q, K, V]]
│                 │  │  └─ [[weight-register|Weight._mlir_value → _add_weight_to_graph → Graph.add_weight]]
│                 │  │     ├─ [[weight-dedup|register mo.constant_external(name); reuse an already registered weight]]
│                 │  │     │  DO: refer to a named tensor whose values the registry supplies at INIT.
│                 │  │     └─ [[weight-placement|record transfer/placement to the declaration's target device]]
│                 │  │        <span class="qp-state-note">This records graph operations; symbolic tensors are prepared for compilation.</span>
│                 │  └─ [[stack-concat|ops.concat([WQ, WK, WV]) → Wstack[12288,4096]]]
│                 │     Axis 0 joins OUTPUT-feature rows; each row still has K=4096 input weights.
│                 │     rows 0:4096 = Q; 4096:8192 = K; 8192:12288 = V.
│                 │     WATCH: the Python property records concat; trained arrays are not concatenated in Python per token.
│                 ├─ [[q-stack-place|w = self.stacked_weight.to(X.device)]]
│                 │  Same-device values can be reused; a graph placement request is not an immediate Python copy.
│                 └─ [[linear-call|linear(X, w, quant_config=None, ...)]]
│                    └─ [[linear-default|ops.matmul(X, w.T, out_dtype=out_dtype)]]
│                       IN: X[T,4096] and logical w.T[4096,12288].
│                       WATCH: .T specifies an operand view; lowering chooses flags/layout/preparation.
│                       └─ [[graph-body|graph/ops/matmul.py: wrap inputs; check device and dtype]]
│                          └─ [[graph-emit|Graph.current._add_op_generated(rmo.MatmulOp, input_x=X, input_y=w.T)]]
│                             OUT: TensorValue C[T,12288], BF16 in this example.
│                             <span class="qp-state-note">Records matrix multiplication; no token's 4096-term dot product runs during tracing.</span>
│                             The no-bias branch returns C directly to AttentionWithRope.
│                             C then feeds the symbolic RoPE/split/KV-store stage in phase G.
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
