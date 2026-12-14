"""Source-grounded lessons: stage context is separate from reusable operations.

Source needles identify unchanged pinned files, never generated Mojo examples.
Shapes use {T}/{S} for the one-request prefill/decode teaching routes.
"""


def step(title, detail, alias, needle, work, occurrence=1):
    return dict(title=title, detail=detail, alias=alias, needle=needle, work=work,
                occurrence=occurrence)


def lesson(title, purpose, inputs, output, equation, diagram, steps, notes, related=()):
    return dict(title=title, purpose=purpose, inputs=inputs, output=output,
                equation=equation, diagram=diagram, steps=steps, notes=notes,
                related=list(related))


STAGES = [
    dict(id='00_tokenizer', title='00 · Tokenizer', shape='text → (T,) token IDs',
         operations=[('TextTokenizer', 'tokenizer')], math='embedding', qa='tokenizer',
         equation='IDs = tokenizer.encode(text); T = number of IDs',
         context='The tokenizer chooses IDs from checkpoint assets. 512 is an example prompt length, not a fixed text-to-token ratio. Decode normally feeds the previously sampled ID directly; it does not tokenize the whole conversation again.'),
    dict(id='01_embedding', title='01 · Embedding', shape='(T,) → (T,4096)',
         operations=[('Embedding','embedding'),('mo.gather','gather'),('builtin_kernels/gather_scatter','gather'),('nn/gather_scatter','gather'),('CPU/GPU indexed loads','elementwise')], math='embedding',qa='embedding',
         equation='X[t,j] = E[IDs[t],j]; E.shape = (32000,4096)',
         context='One lookup returns a 4096-channel row. E is retained model data; X belongs to the current call. There is no dot product across vocabulary rows. Encoded embeddings explicitly add dequantization after gathering.'),
    dict(id='02_attention_norm', title='02 · Pre-attention RMSNorm ×32', shape='(T,4096) → (T,4096)',
         operations=[('RMSNorm','rmsnorm'),('mo.reduce.rms_norm','rmsnorm'),('rowwise_normalization','rmsnorm'),('algorithm.rowwise','rowwise')],math='norm1',qa='norm1',
         equation='N[t,j] = X[t,j] γattn[j] / sqrt(Σk X[t,k]² / 4096 + ε)',
         context='Normalize across channels of each current token independently. Keep X available for the later attention residual. Each of the 32 layers has its own attention gamma. The implementation reduces squares; it does not subtract a mean.'),
    dict(id='03_qkv', title='03 · Joined Q/K/V projection ×32', shape='(T,4096) → (T,12288)',
         operations=[('StackedLinear','weight_join'),('linear','linear'),('mo.matmul','matmul'),('linalg.matmul','matmul'),('device dispatch','matmul_dispatch')],math='q',qa='q',
         equation='QKV = N @ concat_rows(WQ,WK,WV).T; MACs = T × 4096 × 12288',
         context='The ordinary unquantized graph joins three (4096,4096) checkpoint weights into one (12288,4096) projection weight. Q, K and V remain distinct 4096-column regions. stacked_qkv=False describes checkpoint storage; it does not force three matmul calls.'),
    dict(id='04_rope_store', title='04 · RoPE, split and cache write ×32',shape='(T,12288) → Q′(T,32,128) + K′/V cache writes',
         operations=[('mo.rope_split_store.ragged.paged','rope_split_store'),('nn/rope_split_store','rope_split_store'),('rotary helpers','rope'),('ragged request/position lookup','ragged_offsets'),('KV views and stores','kv_address')],math='rope',qa='rope',
         equation='Q′,K′ = rotate(Q,K,absolute_position); cache[layer,p] ← K′,V',
         context='This operation splits the joined QKV regions while rotating Q/K and storing K/V. Only Q is an explicit transient output. Past K/V stay in request-assigned pages. V is copied without RoPE. Attention reads the same layer views after these writes.'),
    dict(id='05_attention',title='05 · Cached causal attention ×32',shape='Q′(T,32,128) + K′/V(S,32,128) → (T,32,128)',
         operations=[('mo.mha.ragged.paged','cached_attention'),('cache adapter','kv_address'),('nn/kv_cache_ragged','cached_attention'),('CPU/GPU MHA','attention_dispatch'),('QKᵀ','qk'),('causal online softmax','causal_softmax'),('P·V','pv')],math='qk',qa='softmax',
         equation='O = softmax_causal(Q′K′ᵀ / sqrt(128)) V',
         context='Prefill has 512 current query rows and 512 key positions; causal visibility grows from 1 to 512. The first decode has one query and 513 key positions after its new K/V append. Fused attention computes tiles and online statistics rather than requiring full score/probability buffers.'),
    dict(id='06_o_residual',title='06 · O projection and attention residual ×32',shape='(T,4096) → (T,4096)',
         operations=[('Linear','linear'),('matmul','matmul'),('mo.add','residual_add'),('elementwise','elementwise')],math='o',qa='add1',
         equation='R = X + flatten_heads(O) @ WO.T; MACs = T × 4096²',
         context='The 32 head outputs cover 32×128=4096 channels. WO mixes heads into the hidden width. Add the preserved pre-attention X, then retain R until the FFN residual. A logical add is not proof of an independent GPU launch.'),
    dict(id='07_ffn_norm',title='07 · Pre-FFN RMSNorm ×32',shape='(T,4096) → (T,4096)',
         operations=[('RMSNorm with γffn','rmsnorm'),('rowwise reduction/map','rowwise')],math='norm2',qa='norm2',
         equation='Nffn[t,j] = R[t,j] γffn[j] / sqrt(Σk R[t,k]² / 4096 + ε)',
         context='The code is shared with pre-attention normalization, but its input is the attention residual R and its gamma is the layer’s second norm weight. R stays available for the final layer residual.'),
    dict(id='08_gate_up',title='08 · Gate/up, SiLU and product ×32',shape='(T,4096) → (T,22016) → (T,11008)',
         operations=[('joined gate/up weights','weight_join'),('matmul','matmul'),('split','split'),('SiLU(gate)','silu'),('× up','gate_product')],math='gate',qa='swiglu',
         equation='[G,U] = Nffn @ concat_rows(Wgate,Wup).T; Z = (G / (1+exp(−G))) × U',
         context='The ordinary MLP guard joins gate/up when neither a weight encoding nor quantization config is present. Split at channel 11008. SiLU applies to gate, and its result multiplies up. The two projections cost 2T×4096×11008 MACs; SiLU/product add elementwise work.'),
    dict(id='09_down_residual',title='09 · Down projection and FFN residual ×32',shape='(T,11008) → (T,4096)',
         operations=[('Linear','linear'),('matmul','matmul'),('mo.add','residual_add'),('elementwise','elementwise')],math='down',qa='add2',
         equation='Xnext = R + Z @ Wdown.T; MACs = T × 11008 × 4096',
         context='Wdown is stored as (4096,11008); its contraction traverses all 11008 intermediate channels. Add R from before the FFN norm. Repeat stages 02–09 for the next layer, retaining distinct K/V slices and weights for each layer.'),
    dict(id='10_tail_norm',title='10 · Last-row selection and final norm',shape='(T,4096) → (B,4096); B=1 in this view',
         operations=[('offsets[1:] − 1','last_row'),('gather','gather'),('final RMSNorm','rmsnorm')],math='gather',qa='gather',
         equation='last[b,j] = H[offsets[b+1]−1,j]; final = RMSNorm(last,γfinal)',
         context='Select each request’s final current row before final norm/head. A 512-token prefill therefore ordinarily produces one vocabulary logit row per request. Optional additional/all-logit output changes this behavior; it is a separate branch in logits_postprocess.'),
    dict(id='11_lm_head',title='11 · Untied LM head and logits cast',shape='(B,4096) → (B,32000) FP32',
         operations=[('lm_head.weight','lm_head'),('Linear','linear'),('matmul','matmul'),('FP32 cast','cast')],math='head',qa='head',
         equation='logits[b,v] = Σk final[b,k] Whead[v,k]; MACs = B × 4096 × 32000',
         context='Ordinary Llama 2 uses a separate output weight; embedding tying happens only when configuration requests it. The head consumes B selected rows even during prefill. Cast the projected logits to float32 before passing them to the sampling graph.'),
    dict(id='12_sampling',title='12 · Sampling',shape='(B,32000) logits + policy → (B,1) IDs',
         operations=[('TopKSampler','sampling'),('sampler.fused_token_sampling','sampling'),('nn.topk','sampling_policy'),('CPU/GPU sampling','sampling_policy')],math='sample',qa='sample',
         equation='next_id[b] ~ policy(logits[b,:],temperature,top_k,top_p,min_p,seed)',
         context='Sampling is a separate compiled graph using the session/device, not a mandatory CPU operation. The CPU max_k==1 branch is argmax; GPU dispatch reaches a fused logits sampler. The chosen ID becomes the next decoder input; its K/V does not exist until that forward runs.'),
]


OPS = {}

OPS['tokenizer'] = lesson('Tokenizer: assets → checked IDs',
 'Keep text processing, token IDs and numerical kernels distinct.',
 [('Prompt','text / supplied IDs','request input'),('Tokenizer','checkpoint vocabulary/config','TextTokenizer delegate')],
 ('IDs','({T},)','current request / CPU'),
 'T = len(encode(text)); valid_id ∈ [0,token_id_bound)',
 'checkpoint tokenizer assets → AutoTokenizer delegate\ntext → sanitation / special-token policy → encode → checked IDs\nIDs → request row packing → embedding gather',[
 step('Load the delegate','TextTokenizer loads tokenizer assets from model_path with the supplied revision, trust policy and maximum length. This constructor is Python; Transformers owns the external tokenizer implementation.','kernel_tokenizer','self.delegate = AutoTokenizer.from_pretrained(','delegate retains vocabulary/config; no hidden-state buffer'),
 step('Accept text or supplied IDs','TextTokenizer.encode branches on string versus an already tokenized sequence. Text passes through _checked_text_ids; supplied IDs use checked_token_ids. The text-ID range check runs when the delegate vocabulary can exceed the model embedding row count.','kernel_tokenizer','async def encode(','choose text encoding or validate existing IDs',occurrence=2),
 step('Encode text','_encode_text calls the delegate on sanitized text with the requested special-token policy. Read its executor/lock handling below the call.','kernel_tokenizer','return self.delegate.encode(','variable-length ID array; no fixed 512-token conversion'),
 step('Enforce prompt length','After encoding, exceeding max_length raises PromptTooLongError. Only accepted IDs proceed to numerical input preparation.','kernel_tokenizer','raise PromptTooLongError(','accepted IDs ready; rejected prompt has no model execution')],
 'BOUNDARY: the repository calls Transformers/tokenizer assets; it does not implement the tokenizer algorithm in a Llama Mojo kernel. The 32000 vocabulary describes this model; prompt length depends on text and special tokens.',['embedding','ragged_offsets'])

OPS['embedding'] = lesson('Embedding: IDs select weight rows',
 'Read 4096 values for each ID; do not multiply by a vocabulary-sized one-hot matrix.',
 [('IDs','({T},)','current call'),('E','(32000,4096)','retained model weight')],
 ('X','({T},4096)','current activation'),
 'X[t,j] = E[IDs[t],j]; MACs = 0; row-major address = (ID×4096+j)×element_bytes',
 'IDs[t] ── index ──► E[row=IDs[t], 0…4095]\n                        │ indexed reads\n                        ▼\n                    X[t,0…4095]',[
 step('Resolve embedding weight','Startup loads trained values from checkpoint storage into host buffers, declares and traces the parameter, then initializes the compiled model and its device copy. Inference reuses E with current token IDs.','llama_embedding','class Embedding(','checkpoint → host buffer → retained device E'),
 step('Emit gather','The Python call emits gather(weight, indices, axis=0). It records a graph operation rather than immediately executing all device loads.','llama_embedding','result = ops.gather(weight, indices, axis=0)','graph result X({T},4096)'),
 step('Bind the registered implementation','The mo.gather registration bridges graph tensor arguments to the numerical gather machinery.','reg_gather_scatter','@extensibility.register("mo.gather")','indexed input/output tensor contracts'),
 step('Read and write selected channels','The numerical gather maps output coordinates to selected embedding coordinates, dispatching through elementwise CPU/GPU mapping.','llama_gather','def gather[','X receives E[ID,j]; no channel reduction'),
 step('Handle encoded embeddings explicitly','The Python branch adds dequantization only when the embedding weight has an encoding. Packed payload size and scales belong to that encoding, not to the ordinary table.','llama_embedding','if self.weight.quantization_encoding','unquantized X or explicitly dequantized X')],
 'At two-byte E elements the table is 32000×4096×2 = 250 MiB. X is 4 MiB for T=512, 8 KiB for T=1. These are analytical payloads, excluding layouts/scales. The originally supplied INT4/HVX example is not this MAX unquantized route.', ['gather','elementwise'])

OPS['gather'] = lesson('Gather: output coordinate → indexed input coordinate',
 'The same implementation selects embedding rows and final hidden rows.',
 [('Input','(R,4096)','E or final H'),('Indices','({T},) or (B,)','current index tensor')],
 ('Output','selected rows × 4096','current call'),
 'out[t,j] = input[indices[t],j]; contraction MACs = 0',
 'output(t,j) → index tensor[t] → input(indices[t],j)\n                                  │ SIMD load / bounds\n                                  └────────► output(t,j)',[
 step('Register gather','The graph name mo.gather identifies Gather, not an attention or matmul operation. Shape/index contracts are enforced at this boundary.','reg_gather_scatter','@extensibility.register("mo.gather")','graph op bound to indexed access'),
 step('Build the registered load/store callbacks','Gather.execute defines input_fn, indices_fn and output_fn over its fused tensor contracts. Compile-time width/alignment parameters preserve vectorized access and compiler-selected reader/writer expressions.','reg_gather_scatter','        def input_fn[','callbacks retain input/index/output access'),
 step('Select the callback overload','The registered wrapper supplies callbacks directly. This overload passes has_prefetch=False to _gather_impl; the separate TileTensor overload has its own conditional prefetch path.','llama_gather','        has_prefetch=False,','graph callback path selected; software prefetch disabled'),
 step('Check output shape','gather_guards checks axis placement and that indices replace the gathered input axis in the output shape. This is ONNX Gather semantics.','llama_gather','def gather_guards(','axis 0: output rows equal number of indices'),
 step('Map coordinates','The elementwise wrapper converts the output position to an indices position and input position. Normalize supported negative indices before reading the chosen row.','llama_gather','def gather_elementwise_fn_wrapper[','input row changes; channel coordinate stays j')],
 'Embedding has output (T,4096); the tail has output (B,4096). Neither computes a vocabulary dot product. A gather in the logical graph can be folded/fused or require copying depending on access/compilation; source registration alone does not establish a launch count.', ['embedding','last_row','elementwise'])

OPS['rmsnorm'] = lesson('RMSNorm: reduce squares → inverse RMS → gamma scale',
 'One 4096-channel row supplies a scalar statistic used by every output channel.',
 [('X','({T},4096)','current activation'),('γ','(4096,)','layer/model norm weight')],
 ('Y','({T},4096)','current normalized activation'),
 's=Σk=0…4095 X[t,k]²; inv=rsqrt(s/4096+ε); Y[t,j]=X[t,j]×inv×(γ[j]+weight_offset)',
 'row X[t,0…4095] → cast to accum → squares → ReduceSum → s\n                                                  │ /4096 + ε\n                                                  ▼\nγ[0…4095] + X row ─────────────────────────────► inv_rms → Y row',[
 step('Emit the norm graph operation','RMSNorm carries the learned gamma, epsilon and multiply/cast policy into the graph. Norms at different stages share code but not gamma values.','norm','class RMSNorm(','X + γ + ε available'),
 step('Validate and preserve static width','ReduceRMSNorm checks input/output equality, builds fused load/store closures and passes ComptimeInt[rms_cols] when width is known. Dynamic width uses Int instead.','reg_reductions','struct ReduceRMSNorm:','rank/width contract: 4096 channels'),
 step('Reduce all squares','rowwise_normalization.rms_norm casts input tiles to get_accum_type[dtype], squares them, and reduces with ReduceSum. All 4096 channels participate.','reg_rowwise_normalization','var ssq = row.reduce[','sum-of-squares scalar ready; Y still pending'),
 step('Compute inverse RMS','rsqrt(ssq/axis_size_accum + epsilon) yields a broadcastable statistic. The algorithm does not compute or subtract the row mean.','reg_rowwise_normalization','var inv_rms = rsqrt(','inv_rms ready for every channel'),
 step('Load gamma and emit output','The write closure loads gamma at the reduced axis and applies weight_offset plus multiply_before_cast ordering. Read both cast branches; low-precision rounding differs.','reg_rowwise_normalization','comptime if multiply_before_cast:','Y[t,j] written; input/residual lifetime depends on graph uses')],
 'The ordinary Llama formula uses weight_offset=0 and its resolved epsilon. 64 layer norms plus one final norm use this family. Static row width enables an eligible cached row path; it does not guarantee measured DRAM traffic. Final norm consumes B rows, not all T prefill rows.', ['rowwise','residual_add','cast'])

OPS['rowwise'] = lesson('Rowwise: map participants → reduce state → replay row',
 'Separate numerical body logic from CPU/GPU row scheduling.',
 [('Row','4096 channels','norm body'),('ReduceSum state','accumulator dtype','participant-local state')],
 ('Reduced state / mapped row','scalar statistic + 4096 channels','row execution'),
 'partial[p]=Σ assigned X²; s=join(partial[p]); every output uses the same complete s',
 'row coordinates + width + body\n        ├─ CPU: row tasks / SIMD chunks\n        └─ GPU: warp / block / split-axis tier\n                lane chunks → join states → broadcast → map/write',[
 step('Choose SIMD width','pick_simd_width depends on reduction state, target and input/accumulator types. SIMD width counts scalar values per lane, not independent GPU threads.','llama_rowwise','def pick_simd_width[','participant stride and SIMD width selected'),
 step('Select launch tier','launch selects the CPU or GPU row mapper from shape, axis size and context parameters. A row can use warp, block or partitioned geometry according to its guards.','llama_rowwise','def launch[','rows assigned to appropriate scheduling tier'),
 step('Create Row','Row retains row coordinates, load closure, axis size and context. is_cached is an eligibility request, with static/layout/tier guards determining actual caching.','llama_rowwise','struct Row[','row strip view + reduction context'),
 step('Reduce participant states','Each participant accumulates its assigned chunks. CPU/GPU backends join states; GPU uses shuffle/shared mechanisms depending on tier and state size.','llama_rowwise','def reduce[','complete row state broadcast; no per-token cross-row norm'),
 step('Replay and map','The elementwise phase uses the row and the reduced statistic. Cached strips can be reused; otherwise values stream again. Shared staging needs the matching row-local synchronization scope.','llama_rowwise','def elementwise[','normalized output row complete')],
 'NVIDIA warp width is 32; AMD varies by compilation target. Do not derive a universal block size from D=4096. Row-local syncwarp versus block barrier matters when several rows share a block. The source contains cache and staging guards; follow the selected ContextParams.', ['rmsnorm','elementwise'])

OPS['weight_join'] = lesson('Weight joining: storage names → one projection',
 'Join Q/K/V and eligible gate/up weights without changing their mathematics.',
 [('Child weights','3×(4096,4096) or 2×(11008,4096)','model weights'),('X','({T},4096)','current input')],
 ('Joined projection','({T},12288) or ({T},22016)','logical projection output'),
 '[Q,K,V]=X@concat_rows(WQ,WK,WV).T; [G,U]=X@concat_rows(Wgate,Wup).T',
 'WQ ─┐                    Wgate ─┐\nWK ─┼─ concat rows        Wup ───┴─ concat rows\nWV ─┘  (12288,4096)                (22016,4096)\n         │ X @ W.T                   │ X @ W.T\n         ▼                           ▼\n    [Q | K | V]                  [gate | up]',[
 step('Resolve checkpoint storage','StackedLinear supports an already stacked weight or child Linear weights with checkpoint-compatible names. Unstacked children omit the parent attribute from their external names.','llama_stacked','class StackedLinear(','separate WQ/WK/WV or pre-stacked W'),
 step('Concatenate child weights','_concat_child_weights collects/transforms children and concatenates along output rows. Ordinary QKV has total output width 12288.','llama_stacked','def _concat_child_weights(','joined Wqkv shape (12288,4096)'),
 step('Emit one linear call','__call__ passes the stacked weight to linear. The joined output is consumed by the following RoPE/split/store operation.','llama_stacked','def __call__(self, x: TensorValue)','QKV({T},12288); distinct logical column regions'),
 step('Test the MLP guard','MLP._can_used_fused_mlp permits the joined gate/up graph when weight encoding and quantization config are absent. Other resolved paths can emit separate projections.','linear','def _can_used_fused_mlp','eligible unquantized gate/up join'),
 step('Split joined gate/up output','The MLP splits gate_out and up_out from a 22016-channel result, then computes SiLU(gate)×up. This graph grouping is distinct from backend launch fusion.','linear','gate_out, up_out = ops.split(','gate [0…11007] + up [11008…22015]')],
 'Weight joining does not reduce MACs: QKV remains 3T×4096², gate/up remains 2T×4096×11008. Constant handling/initialization may prepare joined weights; these sources alone do not fix when a concrete allocation occurs. P1 contains code; model weights are separate data.', ['linear','matmul','split','rope_split_store'])

OPS['linear'] = lesson('Linear: stored W(out,in) → X @ W.T',
 'Connect Python layer metadata to the registered matmul contract.',
 [('X','(M,K)','current activation'),('W','(N,K)','retained model weight')],
 ('Y','(M,N)','current projection'),
 'Y[m,n] = Σk X[m,k] W[n,k]; MACs = M×N×K',
 'Linear weight (N,K) + input (M,K)\n                 │ ordinary linear\n                 ▼\n          mo.matmul(X,Wᵀ) → registered wrapper → linalg → target body\n                 │ optional graph epilogue / encoded branch\n                 ▼\n                 Y(M,N)',[
 step('Declare weight and configuration','Linear owns a graph weight with in/out dimensions and resolved dtype/device/encoding options. Ordinary Llama projections have no bias.','linear','class Linear(','weight shape (N,K), input shape (M,K)'),
 step('Call the helper','The linear helper distinguishes ordinary weights from encoded/quantized paths before choosing the corresponding graph operations.','linear','def linear(','ordinary or encoded projection contract'),
 step('Record matmul','The ordinary graph uses matmul with the weight transpose. Transpose describes indexing; it does not imply a copied transposed weight buffer on every call.','linear','ops.matmul(','matmul result Y(M,N) recorded'),
 step('Bind layout and output functions','MatmulGPU passes TileTensor views and optional epilogue/compute closures to linalg. The CPU wrapper has its own fusion/scratch contracts.','reg_linalg','struct MatmulGPU','typed X/W/Y views plus optional output closure'),
 step('Execute selected projection','linalg._matmul_impl dispatches CPU/GPU numerical implementation. Shapes, target and precision policies determine specialization.','llama_matmul','def _matmul_impl[','complete K contraction; Y ready')],
 'Actual pairs (N,K): QKV (12288,4096), O (4096,4096), gate/up (22016,4096), down (4096,11008), head (32000,4096). M=T for block projections and M=B for the normal last-row head.', ['matmul','matmul_dispatch','weight_join'])

OPS['matmul'] = lesson('Matmul: complete K reduction with tiled reuse',
 'Follow one output while preserving the actual model matrix extents.',
 [('A','(M,K)','current activation'),('B=W.T','(K,N)','retained weight view')],
 ('C','(M,N)','projection output'),
 'C[m,n] = Σk=0…K−1 A[m,k] B[k,n]; 1 MAC = multiply+accumulate; FLOPs ≈ 2×MACs',
 'global A tile ─┐\n               ├─ shared/staged tile → MMA/SIMD → register accumulator\nglobal B tile ─┘         ↑ next K tile                │\n                  reuse/producer-consumer sync        ▼\n                                          epilogue → output C tile',[
 step('Select the wrapper ABI','MatmulGPU exposes rank-2 inputs and a fused-compute output contract. It rejects packed_b on GPU; CPU packing has a separate wrapper path.','reg_linalg','struct MatmulGPU','A(M,K), B(K,N), C(M,N) views'),
 step('Choose output behavior','The wrapper distinguishes ordinary output, store epilogue fusion, and a compute-output lambda. It forwards the relevant closure to linalg.','reg_linalg','comptime has_compute_lambda =','epilogue/compute closure or direct output'),
 step('Dispatch numerical work','_matmul_impl selects CPU/GPU with transpose and precision parameters. The dimensions alone are insufficient to choose a unique backend.','llama_matmul','def _matmul_impl[','target implementation selected by guards'),
 step('Stage and reduce K tiles','The generic multistage GPU body stages operands in a circular shared pipeline. MMA fragments accumulate across all K tiles, with masks for partial edges. This is one selectable body, not a universal backend.','llama_gemm_multistage','def multistage_mma[','partial accumulator → complete K sum; staged tiles reused'),
 step('Write the epilogue','The wrapper’s store/compute closure determines how the accumulator reaches C and whether eligible following arithmetic is incorporated.','reg_linalg','def epilogue_fn[','C[m,n] written after full reduction')],
 'For QKV, M=512/1, N=12288, K=4096. A bounded displayed tile is a viewport into these dimensions. The actual chosen BM/BN/BK, accumulator type, workspace and grid need specialization evidence. FP32 GPU inputs may permit TF32 under the shared default; CPU FP32 follows its own implementation.', ['matmul_dispatch','elementwise','linear'])

OPS['matmul_dispatch'] = lesson('Projection dispatch: guards → accepted implementation',
 'Explain selection order before reading an architecture-specific MMA body.',
 [('Contract','M/N/K + dtype + transpose + fusion','compiled/runtime shape'),('Target','CPU / NVIDIA / AMD / Apple','compilation target')],
 ('Implementation','accepted matmul/GEMV/vendor path','specialized host/device code'),
 'QKV: (M,N,K)=(T,12288,4096); gate/up: (T,22016,4096); decode M=1 only for B=1',
 '_matmul_impl\n ├─ CPU → _matmul_cpu_dispatch → features / GEMV / packed tiles\n └─ GPU → early Apple/vendor/SM100/SM90 handlers\n           → compatible multistage geometry\n           → later M==1 or N==1 GEMV gate\n           → supported fallback',[
 step('Separate CPU/GPU entry','The shared entry picks a target implementation with dtype, transpose and precision contracts intact.','llama_matmul','def _matmul_impl[','target entry; no blanket decode→GEMV rule'),
 step('Inspect CPU selection','_matmul_cpu_dispatch considers CPU features, shapes, packing and supported Apple/library paths. Scratch/packing changes traffic without changing the dot-product equation.','llama_matmul_cpu_impl','def _matmul_cpu_dispatch[','CPU accepted body / required scratch'),
 step('Honor early GPU handlers','_matmul_gpu_impl contains target-specific and vendor gates before its later generic fallback. SM100 and accepted SM90 routes can handle small M.','llama_matmul_gpu','def _matmul_gpu_impl[','early handler accepted or continue'),
 step('Test multistage geometry','multi_gemm_cond includes dimensions/alignment and target conditions. A100 tuned configurations further match supported shapes/types.','llama_matmul_gpu','var multi_gemm_cond =','supported tiled MMA candidate'),
 step('Reach later GEMV only if needed','The M==1 or N==1 branch is later in this dispatch. Batched decode M=B can exceed one; preceding handlers may already have returned.','llama_matmul_gpu','if n == 1 or m == 1:','GEMV candidate only after preceding handlers')],
 'The companion source map lists Ampere, Hopper, Blackwell, AMD, Apple, vendor and CPU files. A package input list means availability, not selection. Follow the acceptance result and actual return order; record compilation target and specialization before asserting a concrete kernel.', ['matmul','linear'])

OPS['rope_split_store'] = lesson('RoPE/split/store: query output + cache side effects',
 'One flat QKV read supplies three regions with different destinations.',
 [('QKV','({T},12288)','current joined projection'),('Offsets/frequencies','(B+1,) / position table','current metadata / retained table'),('KV pages','[blocks,2,32,128,32,128]','runtime-owned pool; page=128 teaching route')],
 ('Q′ + K′/V','Q′({T},4096); append {T} positions per layer','Q transient / K,V retained'),
 'p=C[b]+t; Q′=RoPE(Q,p); Kcache[layer,p]=RoPE(K,p); Vcache[layer,p]=V',
 'QKV row [Q 0…4095 | K 4096…8191 | V 8192…12287]\n             │              │                 │\n          rotate         rotate             unchanged\n             ▼              ▼                 ▼\n         Q′ scratch      K page            V page\n                            └── request retention ──┘',[
 step('Emit custom operation contract','rope_split_store_ragged validates shape/dtype/device parameters and names the paged custom operation with mutable cache operands.','kernels','def rope_split_store_ragged(','joined QKV + cache/offset operands bound'),
 step('Get this layer’s K/V views','rope_split_store_paged_ragged gets key and value views from the same collection, then calls the ragged implementation.','rope_kernel','def rope_split_store_paged_ragged[','layer-specific borrowed K/V views'),
 step('Locate request and absolute position','The inner function hoists get_batch_from_row_offsets once before the Q/K/V branch. local t is global row minus the request start; p is old cache length plus t.','rope_kernel','var bi: Int = get_batch_from_row_offsets(','request b, local t, absolute cache position p'),
 step('Rotate Q and store transient output','col<q_dim selects Q. Non-interleaved safetensors halves are gathered, interleaved for complex math, then scattered into Q output.','rope_kernel','if col < q_dim:','Q′ scratch populated; cache prefix retained'),
 step('Rotate K and retain its new row','The K branch computes head/channel within K and stores the rotated pair through the layer cache view.','rope_kernel','if col < qk_offset:','new K′[layer,p,head,depth] written'),
 step('Copy V without rotation','The V region subtracts qk_offset and stores the original values at the same absolute position. No RoPE applies to V.','rope_kernel','# V region: store directly','new V row retained; Q′ ready for attention')],
 'The actual ordinary caller emits this operation after StackedLinear. The older cache-aware fused-QKV matmul registration is a separate available route. Mutability belongs to K/V storage; Q output and cache ownership are distinct. CPU/GPU elementwise dispatch chooses participants and vector width.', ['rope','ragged_offsets','kv_address','cached_attention'])

OPS['rope'] = lesson('RoPE: pair layout → complex multiply → correct channels',
 'Read the actual pairing convention before applying the rotation formula.',
 [('Q/K head','128 channels / 64 pairs','current head row'),('Frequency','cos/sin at absolute position p','retained freqs_cis')],
 ('Q′/K′ head','128 channels','transient Q or cached K'),
 '[a′,b′]=[a cosθ−b sinθ, a sinθ+b cosθ]; θ=p×10000^(−2i/128)',
 'safetensors channels: [a0…a63 | b0…b63]\n                     pair i and i+64\n                              │ interleave\n                    [a,b] × [cosθ,sinθ]\n                              │ complex SIMD multiplication\n                     deinterleave → original channel positions',[
 step('Find the safetensors partner','get_safetensors_idx maps the processed rotary index into real and imaginary halves. For head width 128, the half offset is 64.','llama_fused_rope','def get_safetensors_idx(','pair in head: (i,i+64), i=0…63'),
 step('Gather and interleave halves','The non-interleaved RoPE branch loads half-width slices and interleaves them before rope_value. It preserves the checkpoint’s channel convention.','rope_kernel','# Non-interleaved: gather re/im halves','working SIMD [a0,b0,a1,b1,…]'),
 step('Compute the complex product','rope_value casts to freq_dtype, deinterleaves values and coefficients, multiplies ComplexSIMD values, then reinterleaves/casts.','llama_fused_rope','def rope_value[','a cos−b sin; a sin+b cos'),
 step('Scatter to the destination','Q stores back into its two output halves; K stores into cache pair positions. The output/cache dtype casts are explicit in the caller.','rope_kernel','var res = rope_value(val, freq)','rotated pair reaches matching channels'),
 step('Keep V unchanged','The V branch is a direct store. It does not consume the rotary frequency table.','rope_kernel','# V region: store directly','V retained with original channel values')],
 'The angle is the Llama 2 mathematical reference; the executable kernel receives freqs_cis rather than recomputing exponentiation for each pair. Pair-norm preservation holds in real arithmetic; finite-precision casts can round. GGUF interleaved layouts follow a different input pairing branch.', ['rope_split_store','kv_address','cast'])

OPS['ragged_offsets'] = lesson('Ragged offsets: global row → request → absolute position',
 'A packed row index is neither a cache position nor a request ID.',
 [('Offsets','(B+1,) uint32','current packed-batch metadata'),('Lengths','(B,)','old cached lengths')],
 ('b,t,p','request, local row, absolute position','metadata for load/store/mask'),
 'offsets[b] ≤ global_row < offsets[b+1]; t=global_row−offsets[b]; p=C[b]+t',
 'offsets = [0, Q0, Q0+Q1, …, T]\n             request 0 | request 1 | …\nglobal row ── binary search ─► b ─► local t ─► p=C[b]+t\n                                               │\n                                      page lookup / causal mask',[
 step('Validate row range','get_batch_from_row_offsets asserts flat rank one and tok_idx within [0,last_offset). Offsets describe current rows, not historical cached rows.','llama_ragged_utils','def get_batch_from_row_offsets(','global row belongs to the packed active batch'),
 step('Binary search request boundaries','The search keeps low/high boundary indices, chooses their midpoint and compares tok_idx to offsets[mid]. It returns low as the containing request.','llama_ragged_utils','while low + 1 != high:','request b satisfies offsets[b]≤row<offsets[b+1]'),
 step('Compute local row','get_batch_and_token_idx_from_row_offsets subtracts the request’s starting offset. A later request starts at local row zero, irrespective of global row.','llama_ragged_utils','def get_batch_and_token_idx_from_row_offsets(','local t = global_row−offsets[b]'),
 step('Compute absolute position','RoPE/store adds old cache length to local t. Decode after 512 stored tokens uses p=512 for its sole current row.','rope_kernel','var cache_pos = k_cache.cache_length(bi) + ti','prefill p=0…511; first decode p=512'),
 step('Select last current row for logits','logits_postprocess uses offsets[1:]−1 to choose one final hidden row per request after all decoder layers.','transformer','last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)','B hidden rows ready for final norm/head')],
 'Single request: offsets=[0,512] at prefill; [0,1] at decode, while C=512 at decode. Multi-request offsets are monotonic prefix sums of current lengths. The kernel relies on caller metadata and the cache manager’s valid assignments.', ['kv_address','last_row','cached_attention'])

OPS['kv_address'] = lesson('KV cache: logical token → assigned page → byte address',
 'Explain the pool, views, retained prefix and page-capacity rounding separately.',
 [('Pool','[blocks,2,32,128,32,128]','runtime owning buffer; page size 128 here'),('Lookup/lengths','request→physical blocks / valid lengths','cache manager metadata')],
 ('K/V layer views','[{S},32,128] logical keys/values','borrowed view; prefix retained'),
 'lp=p//128; slot=p%128; block=LUT[b,lp]; packed offset=((((block×2+kind)×32+layer)×128+slot)×32+head)×128+channel',
 'request b, token p\n   ├─ logical page p//128 ─► LUT[b,page] ─► physical block\n   └─ slot p%128                              │\n                           [K/V][layer][slot][head][channel]\n                            runtime pool owns bytes; views borrow',[
 step('Define the 6D collection','PagedKVCacheCollection defines [blocks,2,num_layers,page_size,num_heads,head_size] and raw-pointer-backed views. External runtime keepalives retain buffers.','kv_types','struct PagedKVCacheCollection[','owning pool distinct from typed borrowed collection'),
 step('Obtain K or V for one layer','get_key_cache and get_value_cache select kind 0/1 and the chosen layer through _get_cache. The views share the same backing pool.','kv_types','return self._get_cache[0](layer_idx)','K layer view and V layer view; ownership stays external', occurrence=2),
 step('Resolve the request page','PagedKVCache row_idx maps logical token positions through its lookup table. Follow the paged method, not a continuous-cache overload with the same name.','kv_types','struct PagedKVCache[','p=512: logical page 4, slot 0'),
 step('Store current K/V','The RoPE/store caller writes the new K/V to the selected request/layer/head/position. Past prefix values remain retained.','rope_kernel','k_cache.store(','new row initialized; no recompute of earlier K/V'),
 step('Read retained layer views','The attention adapter gets the same layer K/V views and combines them with valid lengths and masks. Capacity beyond valid length is not an attended token.','ragged_kernel','def _flash_attention_dispatch[','read positions 0…{S}−1 subject to causal mask')],
 'Packed unquantized formula shown; page_stride padding changes the block stride. At 2-byte KV: 2×32×32×128×2=524288 B/token =0.5 MiB. 512 tokens use 256 MiB payload/4 pages. Token 513 requires 5 assigned pages (640 slots, 320 MiB capacity), but assigning a pool page need not call an allocator. Scales, lookup metadata, padding and sharing are additional.', ['ragged_offsets','rope_split_store','cached_attention'])

OPS['cached_attention'] = lesson('Paged attention: ABI → layer views → fused attention',
 'Follow cache reads and causal semantics across Python, wrapper and backend.',
 [('Q′','({T},32,128)','current transient query'),('K′/V','({S},32,128) logical','retained layer pages'),('Lengths/offsets','current + cached','request metadata')],
 ('Context','({T},32,128)','current attention output'),
 'context[t,h,j] = Σs≤C+t softmax_s(Q′[t,h,:]·K′[s,h,:]/√128) V[s,h,j]',
 'Python custom op → registered paged wrapper → flat-buffer adapter\n                                               │ typed collection\n                                               ▼\n                         layer K/V + offsets/lengths + mask\n                                               │ CPU/GPU dispatch\n                                               ▼\n                           tiled QK → online softmax → PV → context',[
 step('Emit the paged custom operation','flash_attention_ragged carries Q, KV cache input symbols, layer and valid-length/dispatch metadata into the graph. Llama’s head ratio is 32/32=1.','kernels','def flash_attention_ragged(','Q + layer/cache metadata bound'),
 step('Register the paged ABI','Struct_mha_ragged_paged_scalar_args names the operation family and flat operand contract. Registration is implementation availability.','reg_attention','struct Struct_mha_ragged_paged_scalar_args','paged MHA operand/result ABI'),
 step('Adapt flat operands','_execute_mha_ragged_paged_scalar_args builds typed views/metadata from supplied buffers and parameters before numerical attention.','reg_kernels','def _execute_mha_ragged_paged_scalar_args[','typed collection and dispatch inputs'),
 step('Get layer K/V and choose mask','generic_flash_attention_kv_cache_ragged dispatches masks and uses the selected layer’s K/V through _flash_attention_dispatch.','ragged_kernel','def generic_flash_attention_kv_cache_ragged[','layer views + causal/valid-length semantics'),
 step('Select CPU/GPU numerical body','_launch_flash_attention_with_mask routes to CPU or GPU attention with all relevant shape/dtype/cache parameters.','ragged_kernel','def _launch_flash_attention_with_mask[','QK/softmax/PV tiles produce context; cache stays retained')],
 'SOURCE: conceptual score shapes are (32,512,512) for initial prefill and (32,1,513) for first decode. These do not imply allocated full score/probability tensors. Future and invalid keys must be masked. Target-specific partition/combine workspace is extra to KV payload.', ['attention_dispatch','qk','causal_softmax','pv','kv_address'])

OPS['attention_dispatch'] = lesson('Attention dispatch: target, mask and lengths choose work',
 'The same 128-wide heads can reach different prefill/decode backends.',
 [('Attention contract','H=Hkv=32, d=128, Q={T}, S={S}','model/cache geometry'),('Target/mask','device, dtype, valid-length safety','selection gates')],
 ('Selected MHA','tiled implementation / optional partition combine','compiled target work'),
 'prefill visible pairs/head = 512×513/2; first decode visible pairs/head = 513',
 'typed cache attention\n ├─ CPU → CPU MHA\n └─ GPU dispatch\n     ├─ NVIDIA generic / accepted SM90 / accepted SM100 FA4\n     ├─ AMD prefill / decode / streaming / other guarded paths\n     └─ Apple enabled prefill / decode / fallback\n             │ optional partitions\n             └─ partial outputs + statistics → correct combine',[
 step('Separate CPU from GPU','The cache adapter selects CPU MHA or GPU dispatch at the target boundary, not by assuming sampling/attention must run on a host.','ragged_kernel','def _launch_flash_attention_with_mask[','target-specific attention entry'),
 step('Apply GPU dispatch gates','flash_attention_dispatch evaluates target, dtype, mask/valid-length compatibility and configuration before a selected implementation.','mha','def flash_attention_dispatch[','accepted candidate or fallback'),
 step('Check FA4 eligibility','fa4_route is guarded by SM10x capability and supported mask/dtype/ragged constraints. A 128-wide Llama head does not enter the separate 256/512 deep-head carveout.','mha','comptime fa4_route =','FA4 route only when its full guards pass'),
 step('Coordinate selected FA4 warp roles','The SM100 kernel coordinates loading, QK/PV MMA, online softmax and correction with shared/tensor memory and barriers. Separate role files cooperate inside the selected kernel.','llama_attn_sm100','struct SM100MHA2Q[','load → MMA → softmax → MMA → correction; synchronized stages'),
 step('Combine partitioned results correctly','Selected FA4 split-K stores locally normalized partial outputs and log2-LSE. Combine weights each partial using exp2(lse_r−global_lse). Other backends may use different contracts.','llama_attn_sm100_combine','def fa4_splitk_combine[','partition-normalized outputs merged with matching statistics')],
 'No universal partition count or tile size follows from model dimensions. FA4 computes its own relevant partition geometry. Generic decode heuristics are available but do not describe every selected backend. Distinguish intra-kernel GPU barriers from host AsyncRT readiness.', ['cached_attention','causal_softmax','pv'])

OPS['qk'] = lesson('Attention QKᵀ: 128 products per query/key pair',
 'Compute a score for one head and token pair before masking/normalization.',
 [('Q′ head','({T},128)','current query rows'),('K′ head','({S},128)','cached keys including new keys')],
 ('Score tiles','({T},{S}) per head, mathematical view','fused temporary fragments'),
 'score[t,s] = Σj=0…127 Q′[t,j] K′[s,j] / √128',
 'one query row: 128 channels ─┐\n                            ├─ 128-term dot → scale → score(t,s)\none cached key: 128 channels ┘                         │\n                                              mask / online softmax',[
 step('Resolve paged keys','The cache attention dispatcher gets the chosen layer’s keys. Key s refers to an absolute token position, resolved through assigned pages.','ragged_kernel','def _flash_attention_dispatch[','Q′({T},128) + logical K′({S},128) for one head'),
 step('Dispatch the attention body','The GPU MHA entry chooses a supported body; a selected FA4 path stages Q/K for its MMA warp.','mha','def flash_attention_dispatch[','Q and K tile operands staged by selected backend'),
 step('Compute QK fragments','fa4_mma is one explicit implementation of the QK/PV matrix instruction stages. All 128 channel products contribute to a Llama score.','llama_attn_sm100_mma','def fa4_mma[','128-term contraction accumulator; score tile ready'),
 step('Scale and normalize','The softmax stage applies scale/mask semantics to the score fragments. exp2-based implementations fold a log2(e) conversion into the score scale.','llama_attn_sm100_softmax','def fa4_softmax[','scaled/masked scores become online softmax state')],
 'Analytical useful causal QK MACs/layer: H×128×visible_pairs. Prefill: 32×128×512×513/2=537919488; decode at S=513: 32×128×513=2101248. Issued tile work can include masked lanes; useful MACs are not a measured tensor-core instruction count.', ['causal_softmax','pv','kv_address'])

OPS['causal_softmax'] = lesson('Causal online softmax: update m, l and output state',
 'Keep a stable row normalizer while streaming key tiles.',
 [('Scores','({T},{S}) per head mathematical','score tile fragments'),('Running state','m, l, o[128]','query-row accumulator')],
 ('P / normalized context','conceptual probabilities + 128-channel context','tile-local probabilities / final output'),
 'm′=max(m,max(score_tile)); α=exp(m−m′); Ptile=exp(score_tile−m′); l′=αl+ΣPtile; o′=αo+Ptile@V',
 'score tile → apply causal/valid mask → tile maximum\n                                       │\nold m,l,o ── rescale α ───────────────► m′, l′, o′\n                                       │ repeat key tiles\n                                       ▼\n                              final context = o/l',[
 step('Apply visibility','The mask family carries causal and valid-length rules. At query local row t, valid keys are 0…C+t; unused page capacity is masked out.','llama_mask','trait MHAMask','future/invalid scores excluded'),
 step('Update stable statistics','The generic softmax helpers update running maximum and denominator for MMA fragments. Subtracting the maximum stabilizes exponentials.','llama_softmax','def _online_softmax_iter_for_mma_output','new maximum rescales old denominator'),
 step('Generate tile probabilities','A selected FA4 softmax warp operates in its exp2 domain and shares probability/statistic state with cooperating roles. The natural-exp formula above is the mathematical reference.','llama_attn_sm100_softmax','def fa4_softmax[','tile probabilities ready; full P matrix not required'),
 step('Correct old output state','When the maximum changes, existing output contributions must be rescaled consistently with the denominator before adding the new PV tile.','llama_attn_sm100_correct','def fa4_correction[','old o/l rescaled; new tile contribution merged'),
 step('Normalize or combine partitions','Final output division uses the complete normalizer. Selected FA4 split-K partials instead expose local normalized outputs with log2-LSE for a separate combine.','llama_attn_sm100_combine','def fa4_splitk_combine[','global normalized context complete')],
 'FA4 stored partial contract: o_r=local numerator/l_r; lse_r=log2(l_r)+m_r (m_r in scaled base-2 domain). global_lse=max(lse)+log2(Σexp2(lse−max)); O=Σexp2(lse_r−global_lse)×o_r. Do not feed stored log2-LSE into natural-exp formulas unchanged. Fully masked row handling is backend-specific; caller masks/lengths matter.', ['cached_attention','attention_dispatch','pv'])

OPS['pv'] = lesson('Attention P·V: accumulate weighted cached values',
 'The score normalizer and value accumulator must stay in the same scale.',
 [('P tile','query rows × key tile','online softmax output'),('V head','({S},128)','retained cached values')],
 ('Context head','({T},128)','current query output'),
 'context[t,j]=Σs≤C+t P[t,s] V[s,j]; P is normalized over visible keys',
 'probabilities for key tile ─┐\n                           ├─ PV MMA → add/rescale numerator o[128]\ncached V key tile ──────────┘                       │ all key tiles\n                                                  ▼\n                                               o/l output',[
 step('Resolve the same layer’s V','Cache dispatch obtains the value view alongside its key view. Values are not rotary-transformed.','ragged_kernel','def _flash_attention_dispatch[','V({S},32,128) retained and valid'),
 step('Consume tile probabilities','The selected MHA body hands softmax probabilities to its PV matrix stage. No full H×Q×S probability allocation is implied.','llama_attn_sm100_mma','def fa4_mma[','tile P × tile V produces output fragment'),
 step('Preserve online scaling','Correction rescales previous output contributions when softmax statistics change, then normalizes the final result according to that backend’s contract.','llama_attn_sm100_correct','def fa4_correction[','consistent numerator/denominator across key tiles'),
 step('Merge selected split-K partials','A partitioned FA4 path combines local normalized outputs by their LSE-derived weights. Plain summation of local outputs is incorrect.','llama_attn_sm100_combine','def fa4_splitk_combine[','global context ({T},32,128) ready')],
 'Useful PV MACs equal useful QK MACs: H×d×visible_pairs. Together they are 2×H×d×visible_pairs per layer. Flattening 32×128 head/channel outputs gives 4096 channels for WO; it does not perform another dot product. Backend workspace and real KV rereads require specialization/measurement.', ['qk','causal_softmax','cached_attention','matmul'])

OPS['elementwise'] = lesson('Elementwise: scalar/SIMD arithmetic + tensor mapping',
 'A tiny arithmetic body gets its parallelism and memory access from a separate mapper.',
 [('Operands','matching/broadcast coordinates','current tensors / fused closures'),('Operation','SIMD function','registered arithmetic')],
 ('Result','same logical coordinates','output tensor or fused store'),
 'out[coord] = operation(load_inputs(coord)); SIMD width values per participant',
 'registered Add/Mul/Silu/Cast body\n            │ composed with input/output tensor closures\n            ▼\nCPU/GPU elementwise mapper → coordinates / SIMD / tail masks\n            │\n            └─ loads → arithmetic → output store',[
 step('Define arithmetic independent of launch','ElementwiseBinaryOp expresses a scalar/SIMD binary function; unary and mixed-dtype traits describe the other families.','llama_elementwise_abi','trait ElementwiseBinaryOp:','arithmetic function contract'),
 step('Register the operation','The Add registration implements lhs+rhs for SIMD values. It is a function usable by the compiler, not a fixed grid/block launcher.','reg_elementwise','@extensibility.register("mo.add")','registered SIMD operation body'),
 step('Map tensor coordinates','max.algorithm.functional.elementwise chooses CPU/GPU scheduling for a closure and a coordinate shape. Memory alignment and vector tails belong to this mapper/access contract.','llama_functional','def elementwise[','participants assigned output coordinates'),
 step('Compose eligible fusion','The graph compiler’s kernel fusion combines compatible input/output arithmetic and access. A producer epilogue can compute following elementwise work before its final store.','fusion','FuseKernels','eligible expression composed with tensor access'),
 step('Store through the selected contract','MatmulGPU supplies epilogue/compute output closures; a standalone elementwise path instead writes its mapped tensor output.','reg_linalg','def epilogue_fn[','fused final store or standalone mapped store')],
 'No fixed “one kernel per mo.add/mo.mul/mo.silu” inference is valid. Dependences, mutable accesses, dtype and supported fusion contracts constrain composition. SIMD element count and GPU lane count are different dimensions. Preserve residual source values for every remaining graph use.', ['residual_add','silu','gate_product','cast','matmul'])

OPS['residual_add'] = lesson('Residual add: preserved hidden row + sublayer result',
 'The skip buffer must survive until all of its users have read it.',
 [('Skip','({T},4096)','preserved X or R'),('Branch','({T},4096)','attention-O or FFN-down output')],
 ('New hidden','({T},4096)','current layer output'),
 'attention: R=X+Oproj; FFN: Xnext=R+Down(Z); 4096 adds per current row',
 'preserved X ─────────────────► (+) ─► R\nattention → WO ──────────────►  │\n                               └─ preserve R ──► (+) ─► next X\nFFN norm → gate/up → down ─────────────────────►  │',[
 step('Locate the residual graph','The Transformer block invokes the attention and MLP around their respective norm/residual operations. Read caller order before selecting the skip buffer.','transformer','class TransformerBlock','X is attention skip; R is FFN skip'),
 step('Register Add','The mo.add SIMD body returns lhs+rhs. There is no contraction across channels or tokens.','reg_elementwise','@extensibility.register("mo.add")','one sum for each of {T}×4096 coordinates'),
 step('Keep storage semantics separate','The file also has a TileTensor overload that updates lhs in place. That overload’s presence does not prove the compiled Llama graph aliases a particular residual buffer.','reg_elementwise','struct Add(ElementwiseBinaryOp):','graph lifetimes/access contract controls buffer reuse'),
 step('Fuse only eligible access','Compiler fusion can include the residual load/add in a producer epilogue, but must preserve dependency and mutation semantics.','fusion','FuseKernels','skip read + branch output combined before eligible final store'),
 step('Produce the next hidden row','The resulting 4096-channel tensor is R or next X. Retained K/V pages are separate and unaffected by the hidden residual update.','llama_elementwise_abi','trait ElementwiseBinaryOp:','new hidden ready; cache retained')],
 'Analytical standalone traffic at two-byte activations is 3×T×4096×2 bytes for two reads and one write (12 MiB at T=512). Fusion/reuse can change physical traffic. This is elementwise addition, not a matrix-contraction MAC count.', ['elementwise','rmsnorm','matmul'])

OPS['split'] = lesson('Split: joined gate/up channels → two consumers',
 'Explain logical slicing and the standalone copying implementation separately.',
 [('Joined','({T},22016)','gate/up matmul output')],
 ('Gate / Up','2×({T},11008)','logical branch values'),
 'G[t,j]=Joined[t,j]; U[t,j]=Joined[t,11008+j], j=0…11007',
 'Joined row [ gate: 0…11007 | up: 11008…22015 ]\n                      │ channel cut\n                ┌─────┴─────┐\n             gate          up\n              SiLU ── × ───┘',[
 step('Emit gate/up split','The MLP splits the joined matmul result into gate_out and up_out along the final channel dimension.','linear','gate_out, up_out = ops.split(','two logical (T,11008) results'),
 step('Bind the split graph wrapper','builtin gather_scatter registers the split operation and supplies output tensor contracts.','reg_gather_scatter','"mo.split"','joined input and tuple of output views'),
 step('Validate non-split axes','nn.split validates that non-split dimensions agree. Output extents cover the input split axis.','llama_split','def split[','T rows preserved; channel regions assigned'),
 step('Map to the owning output','The standalone implementation routes each input coordinate to the matching output tuple member and adjusted channel coordinate. Splitting the last axis falls back to scalar stores in this body.','llama_split','def split[','j<11008 → G; otherwise → U[j−11008]'),
 step('Account for compiler rewriting','Compatible access/fusion can avoid standalone split copies. Distinguish the graph’s two values from a measured allocation or launch sequence.','fusion','FuseKernels','G→SiLU and U→product consumers wired')],
 'Q/K/V in this route are split inside RoPE/split/store, with different cache side effects; do not insert a separate nn.split launch between QKV and that operation. This standalone split family primarily explains the gate/up graph here.', ['weight_join','silu','gate_product','rope_split_store'])

OPS['silu'] = lesson('SiLU: apply sigmoid to gate, then multiply gate',
 'The gate’s sign and magnitude shape the FFN branch before multiplication by up.',
 [('Gate','({T},11008)','joined projection gate region')],
 ('Activated gate','({T},11008)','logical/fused intermediate'),
 'SiLU(g)=g×sigmoid(g)=g/(1+exp(−g)); this is elementwise',
 'gate channel g → cast to accumulator → sigmoid(g)\n                         │                     │\n                         └──────── multiply ───┘\n                                      │ cast to output dtype\n                                      ▼\n                                SiLU(g) → × up',[
 step('Choose gate as the activation input','The MLP applies SiLU to the gate output, not to the up projection. Its product uses the untouched up branch.','linear','gate_out, up_out = ops.split(','G active; U retained for product'),
 step('Register SiLU','The mo.silu registration forwards the SIMD operand to nn.activations.silu. It supplies arithmetic usable by tensor fusion.','reg_elementwise','@extensibility.register("mo.silu")','SIMD SiLU operation registered'),
 step('Compute in accumulator type','silu asserts a floating-point input, casts to get_accum_type[dtype], evaluates x×sigmoid(x), and casts back. Read the source’s exact sigmoid implementation below.','llama_activations','def silu[','accumulator arithmetic → returned input dtype'),
 step('Feed the gate product','The resulting value is multiplied with U at the same token/channel coordinate. Eligible fusion can keep the intermediate out of a separate tensor buffer.','reg_elementwise','@extensibility.register("mo.mul")','Z[t,j]=SiLU(G[t,j])×U[t,j]')],
 'SiLU/product has T×11008 scalar outputs per layer. Exponential/sigmoid, division and multiplies are separate arithmetic from the two gate/up matmul MAC counts. Avoid assigning the same FLOP cost to transcendental functions and basic multiply/add.', ['gate_product','elementwise','cast'])

OPS['gate_product'] = lesson('Gate product: activated gate × up',
 'SwiGLU is two projections with asymmetric roles, followed by an elementwise product.',
 [('SiLU(G)','({T},11008)','activated gate'),('U','({T},11008)','up branch')],
 ('Z','({T},11008)','down-projection input'),
 'Z[t,j] = SiLU(G[t,j]) × U[t,j]; multiplies = T×11008',
 'Nffn ─► Wgate ─► G ─► SiLU ─┐\n                            ├─ × ─► Z(T,11008) ─► Wdown\nNffn ─► Wup ──────────► U ───┘',[
 step('Produce two branches','Eligible MLP joins projection weights, then splits the output into logical gate and up branches.','linear','gate_out, up_out = ops.split(','G and U aligned by token/channel'),
 step('Activate gate only','The mo.silu body calls the activation helper; U supplies the other multiplicand unchanged.','reg_elementwise','@extensibility.register("mo.silu")','SiLU(G) + U operands'),
 step('Multiply matching coordinates','The mo.mul registration returns lhs×rhs for scalar/SIMD values. The tensor mapper or fusion supplies coordinates.','reg_elementwise','@extensibility.register("mo.mul")','Z[t,j] computed; no reduction over j'),
 step('Feed down projection','Linear maps 11008 Z channels back to 4096 hidden channels via Wdown. Its K reduction is distinct from this product.','linear','def linear(','Z is (T,11008) input to down matmul')],
 'This product is T×11008 independent multiplies, not an extra T×11008×4096 projection. Separate graph values may compile into fused load/store arithmetic. Do not assume an allocated SiLU tensor and product tensor without the compiled memory plan.', ['silu','split','elementwise','linear'])

OPS['last_row'] = lesson('Last-row selection: one hidden row per request',
 'Reduce head work before final norm and vocabulary projection.',
 [('H','({T},4096)','last decoder layer output'),('Offsets','(B+1,)','current request row boundaries')],
 ('Last hidden','(B,4096)','final norm/head input'),
 'index[b]=offsets[b+1]−1; last[b,j]=H[index[b],j]',
 'H current rows ──────────────────┐\noffsets[1:]−1 → final row IDs ────┼─ gather → last(B,4096)\n                                 └─ norm → head → FP32 logits',[
 step('Reach the decoder tail','logits_postprocess receives final h and row offsets after all layers; optional extra-logit policies are explicit arguments.','transformer','def logits_postprocess(','H({T},4096) complete'),
 step('Select final current indices','The ordinary last_h gather indexes offsets[1:]−1. For prefill [0,512] this gives index 511; for decode [0,1] it gives index 0.','transformer','last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)','B final current row indices'),
 step('Gather channels','The same indexed load implementation used for embedding copies/loads the selected hidden rows, preserving all 4096 channels.','llama_gather','def gather[','last(B,4096) ready'),
 step('Norm then head','The next expression computes lm_head(norm(last_h)), then casts to float32. The normal path does not apply the head to all 512 prefill rows.','transformer','last_logits = ops.cast(lm_head(norm(last_h)), DType.float32)','B logits rows produced'),
 step('Inspect optional alternatives','The same function has additional/all-logit branches that select more rows. Their costs differ from normal next-token generation.','transformer','def logits_postprocess(','default last-row path distinguished from optional extra logits')],
 'B=1 in this guide’s prefill/decode view. In ragged batches, B is request count, while T is total current rows. Head MACs are B×4096×32000 on the ordinary path. Final norm gamma is a separate model weight.', ['gather','ragged_offsets','rmsnorm','lm_head'])

OPS['lm_head'] = lesson('LM head: untied 32000×4096 output weight',
 'One selected hidden row produces one logit for each vocabulary item.',
 [('Final norm row','(B,4096)','current selected hidden'),('Whead','(32000,4096)','separate retained weight')],
 ('Logits','(B,32000)','current output for sampling'),
 'logit[b,v]=Σk=0…4095 final[b,k] Whead[v,k]; B=1 → 131072000 MACs',
 'last hidden ─► final RMSNorm ─► 4096-channel row\n                                      │ dot with each of 32000 weight rows\n                                      ▼\n                             32000 logits → FP32 cast → sampler',[
 step('Resolve tying policy','The shared Llama implementation ties output to embeddings only inside config.tie_word_embeddings. Ordinary Llama 2 has untied head weights.','llama','if config.tie_word_embeddings:','E and Whead are separate retained weights'),
 step('Select hidden rows first','The normal tail gathers one last current row per request before normalization and projection.','transformer','last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)','B×4096 input, including prefill'),
 step('Project to vocabulary','Linear emits the same matmul family with N=32000 and K=4096. B controls M.','linear','def linear(','32000 independent 4096-term logits per request'),
 step('Cast logits for sampling','logits_postprocess casts projected logits to DType.float32. This output is handed to a separately compiled sampler graph.','transformer','last_logits = ops.cast(lm_head(norm(last_h)), DType.float32)','FP32 logits(B,32000) ready')],
 'At 2-byte weight elements Whead is 250 MiB, independently of E’s 250 MiB. FP32 logits for B=1 are 128000 bytes=125 KiB; they are generated runtime data, not embedded HTML assets. A model-weight dtype and the final logit dtype need not be identical.', ['linear','matmul','cast','sampling'])

OPS['cast'] = lesson('Cast: explicit dtype conversion at the operation boundary',
 'Track storage dtype, accumulator dtype and returned dtype separately.',
 [('Input','({T},D) or (B,32000)','source storage dtype')],
 ('Converted output','same logical shape','requested output dtype'),
 'y[coord]=cast_out_dtype(x[coord]); values may round, shape/coordinate stays the same',
 'load source dtype → arithmetic/accumulator dtype → result cast → store dtype\n      ↑ weight/input                   ↑ norms/SiLU           ↑ FP32 logits',[
 step('Locate the explicit output cast','The Llama tail casts head output to float32 after norm/projection. This is independent of weight storage.','transformer','last_logits = ops.cast(lm_head(norm(last_h)), DType.float32)','same B×32000 logits coordinates; FP32 output'),
 step('Register mixed-dtype arithmetic','mo.cast uses ElementwiseUnaryMixedOp, with compile-time input/output dtype and SIMD width.','reg_elementwise','@extensibility.register("mo.cast")','conversion contract input→out_dtype'),
 step('Convert SIMD values','The body calls x.cast[out_dtype](). Fusion may move the conversion into a load/store/epilogue when semantics permit.','reg_elementwise','return x.cast[out_dtype]()','converted values ready at same coordinates'),
 step('Respect norm cast ordering','RMSNorm’s multiply_before_cast controls whether gamma multiplication happens before or after the normalized value returns to input dtype.','reg_rowwise_normalization','comptime if multiply_before_cast:','finite-precision order preserved'),
 step('Respect cache casts','RoPE/store uses explicit saturating casts where applicable for its Q and cache result dtype contracts. Do not assume cache dtype equals all model weight dtypes.','rope_kernel','cast_saturating[q_out_dtype]','correct Q/cache destination dtype')],
 'A cast is not a quantization package-preparation step. Encoded weights require their format/scales/zero-point contracts. FP32 graph inputs also do not alone prove IEEE FP32 GPU multiply: shared matmul has a TF32 precision policy.', ['rmsnorm','silu','matmul','sampling'])

OPS['sampling'] = lesson('Sampler graph: logits + request policy → next IDs',
 'Keep decoder computation and sampling model execution distinct.',
 [('Logits','(B,32000) FP32','decoder output'),('Policy','per-request tensors / optional penalties','sampling input state')],
 ('Next IDs','(B,1)','current output / next decoder input'),
 'next_id ~ sampling_policy(logits, temperature, top_k, top_p, min_p, seed)',
 'decoder M1 → logits(B,32000)\n                     │ sampler graph + policy tensors\n                     ▼\n        registered sampler → CPU/GPU numerical path\n                     ▼\n                next IDs → request update → next decoder call',[
 step('Construct TopKSampler','TopKSampler constructs and loads its own graph with output policy/configuration. It shares the supplied InferenceSession, not the decoder graph definition.','sampler','class TopKSampler(','separate initialized sampling model'),
 step('Emit fused custom sampling','topk_fused_sampling supplies logits and policy tensors to the registered sampler operation. Optional preprocessing policies have additional graph operations.','kernels','def topk_fused_sampling(','logits + per-request policy operands'),
 step('Bind the registered ABI','Struct_fused_token_sampling registers sampler.fused_token_sampling and CPU/GPU dispatch behavior with output indices.','reg_kernels','struct Struct_fused_token_sampling:','sampler operands mapped to typed tensors'),
 step('Select numerical implementation','nn.topk has CPU and GPU implementations. CPU max_k==1 chooses argmax; the ordinary GPU path forwards logits to the fused common sampler.','llama_topk','def fused_token_sampling_gpu[','selected token sampling implementation'),
 step('Return tokens for next decode','The sampler output IDs are consumed by serving/pipeline orchestration. Their new K/V rows are created only on the following model forward.','sampler','class TopKSampler(','next ID ready; cache still holds previous processed tokens')],
 'Sampling is not a matrix-contraction MAC stage. Optional penalties, vocabulary bitmasks and distribution output are distinct policies with extra state/operations. Source availability does not enable them. The architecture math link uses a labelled greedy generated probe, not the full stochastic MAX implementation.', ['sampling_policy','lm_head','elementwise'])

OPS['sampling_policy'] = lesson('Fused sampling: temperature, filters, rejection and RNG',
 'Explain the logical probability policy and the source’s fused implementation.',
 [('Logits','(B,32000)','FP32 decoder output'),('Policy/seed','per-request values','request sampling state')],
 ('Token ID','(B,1)','sampled or greedy output'),
 'p_i=softmax(logit_i/temperature); filter by top-k/top-p/min-p; sample retained mass',
 'logits → temperature / stable softmax statistics\n                         │ candidate filtering + seeded RNG\n                         ▼\n              pivot/rejection loop + cooperative reductions\n                         │ accepted candidate\n                         ▼\n                       token ID',[
 step('Inspect the CPU greedy branch','The registered wrapper’s CPU branch selects argmax when max_k==1; otherwise it calls fused_token_sampling_cpu. General CPU top-k limits are separate from the GPU policy.','reg_kernels','if max_k == 1:','CPU greedy or general sampling branch'),
 step('Forward GPU policy tensors','_topk_topp_sampling_fi invokes topk_topp_sampling_from_prob with from_logits=True, temperature/min-p/top-p/top-k/seed inputs.','llama_topk','topk_topp_sampling_from_prob[dtype, out_idx_type, from_logits=True](','policy scalars/tensors bound to fused logits sampler'),
 step('Choose the common sampler route','The sampling module dispatcher selects topk_fi for the ordinary non-distribution-emitting route. A distribution output request adds its own SM90+ cluster gate.','llama_sampling_exports','def topk_topp_sampling_from_prob[','ordinary topk_fi path selected under its guards'),
 step('Run dual-pivot rejection sampling','topk_fi computes relevant logits statistics and candidate masses within its sampling algorithm. It fuses temperature/softmax/min-p rather than materializing a full probability matrix.','llama_topk_fi','def topk_topp_sampling_from_prob[','candidate set/mass updated until accepted token'),
 step('Coordinate reductions when selected','coop_row supplies workspace and synchronization for cross-block row cooperation in applicable launch geometries. Do not confuse this with host AsyncRT dependency readiness.','llama_sampling_coop','def coop_row_words(','row-cooperative state joined; token output complete')],
 'Top-p keeps high-probability mass until its threshold; min-p is relative to the maximum probability. The logical sorted-distribution description is not proof that the GPU fully sorts/materializes 32000 probabilities. Exact acceptance loops/RNG consumption and CPU limits are in the complete source; GPU timing/traffic is unmeasured.', ['sampling','causal_softmax','elementwise'])
