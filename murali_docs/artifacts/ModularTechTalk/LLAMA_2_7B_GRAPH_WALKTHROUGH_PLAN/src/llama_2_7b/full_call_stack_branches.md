<!-- branch:block-trace-tail -->
├─ [[transformer|h = x + attn_out|TransformerBlock resumes · h = x + attn_out]]
│  The original x is still a graph operand. h[T,4096] is the attention residual result.
│  ├─ [[transformer|self.post_attention_layernorm(h)|self.post_attention_layernorm(h) → RMSNorm.__call__(h) → A[T,4096]]]
│  │  self now means this block's second RMSNorm object; gamma is layers.7.post_attention_layernorm.weight.
│  │  Same graph contract as the first norm; a different named gamma and input value.
│  ├─ [[linear|def _can_used_fused_mlp|self.mlp(A) → MLP.__call__ → _can_used_fused_mlp()]]
│  │  ├─ [[linear|if not self._can_used_fused_mlp():|Ordinary BF16/no-quantization example → joined gate/up route]]
│  │  │  Separate fallback: gate_proj(A) and up_proj(A) have separate matmul expressions.
│  │  ├─ [[linear|def _concat_or_max_gate_up_weights|_concat_or_max_gate_up_weights()]]
│  │  │  ├─ wrap gate_proj.weight and up_proj.weight as TensorValue
│  │  │  │  Graph.add_weight uses layers.7.mlp.gate_proj.weight and layers.7.mlp.up_proj.weight.
│  │  │  │  Each external reference has the same Buffer/name association already traced for WQ.
│  │  │  └─ ops.concat(axis=0) → Wjoined[22016,4096]
│  │  │     Stored rows 0…11007 are gate; rows 11008…22015 are up.
│  │  ├─ [[linear|self._concat_or_max_gate_up_weights(),|linear(A,Wjoined) → ops.matmul(A,Wjoined.T) → J[T,22016]]]
│  │  │  Same normalized A multiplies both weight sets in one graph matmul.
│  │  ├─ [[linear|gate_out, up_out = ops.split|ops.split(J,[11008,11008],axis=1) → G[T,11008], U[T,11008]]]
│  │  │  These are graph results/accesses. Lowering decides whether storage is shared or materialized.
│  │  ├─ [[linear|gate_out = self.activation_function(gate_out)|activation_function(G) → SiLU(G); multiply by U → Z[T,11008]]]
│  │  │  Z[t,f] = (G[t,f] × sigmoid(G[t,f])) × U[t,f]. No reduction in this multiply.
│  │  └─ [[linear|return self.down_proj(gate_out * up_out)|self.down_proj(Z) → linear → ops.matmul(Z,Wdown.T)]]
│  │     Wdown[4096,11008]; Z[T,11008] × Wdown.T[11008,4096] → D[T,4096].
│  └─ [[transformer|return h + mlp|return h + mlp → next block's hidden state]]
│     h stays live across this MLP branch. This sum is the FFN residual.

<!-- branch:logits-trace -->
├─ [[transformer|last_h = ops.gather|_postprocess_logits / logits_postprocess · LAST_TOKEN route after layer 31]]
│  ├─ input_row_offsets[1:] − 1 → last current token index of each request
│  │  [0,512] → [511]; [0,3,5] → [2,4].
│  ├─ ops.gather(h,indices,axis=0) → last_h[B,4096]
│  ├─ norm(last_h) → final RMSNorm with its separate norm.weight[4096]
│  └─ [[transformer|last_logits = ops.cast|lm_head(norm(last_h)) → cast to FP32 → logits[B,32000]]]
│     Whead is [32000,4096]. It is untied from embed_tokens.weight in this example.
│     LAST_TOKEN, ALL and VARIABLE are separate return policies; this tree follows LAST_TOKEN.

<!-- branch:decoder-execute-tail -->
├─ Continue this same decoder layer after the paged attention kernel
│  ├─ [[attention|attn_out = ops.reshape(|Merge head/channel axes · [512,32,128] → [512,4096]]]
│  │  O[301,2,0] becomes merged[301,256]. There is no addition of different heads.
│  ├─ [[reg_linalg|struct MatmulGPU|Output projection · MatmulGPU.execute(Cout, merged, WO, ctx)]]
│  │  M=512, N=4096, K=4096. WO[4096,4096] has its own registry Buffer and INIT placement.
│  │  └─ [[llama_matmul|def _matmul_impl[|linalg.matmul → _matmul_impl → _matmul_gpu → _matmul_gpu_impl]]
│  │     ├─ target/tuning/configuration selection for these dimensions
│  │     │  The illustrative BM=BN128, BK32 route covers grid=(32,4,1), 128 blocks.
│  │     └─ [[llama_matmul_gpu|def _multistage_gemm_runtime_impl[|Generic route: _multistage_gemm_runtime_impl → ctx.enqueue_function[gemm_kernel_type]]]
│  │        ├─ GPU entry: multistage_gemm_kernel → _multistage_gemm_kernel_impl
│  │        ├─ each block uses 128 K chunks and four warp output regions, as expanded for QKV
│  │        └─ Cout[301,100] = Σ merged[301,k] × WO[100,k], k=0…4095
│  │           Store Cout[512,4096] in device storage; a fused output callback may combine the next add.
│  ├─ [[transformer|h = x + attn_out|Attention residual · compiled x + Cout → h[512,4096]]]
│  │  ├─ [[reg_elementwise|struct Add(ElementwiseBinaryOp)|Standalone body: Add → a+b at each coordinate(t,d)]]
│  │  │  h[t,d] = x[t,d] + Cout[t,d]; no sum across channels.
│  │  └─ [[llama_elementwise_gpu|struct _GridStrideKernel[|Standalone host path: generated foreach → elementwise → ctx.enqueue_function(k)]]
│  │     k is _GridStrideKernel carrying the generated add callback.
│  │     GPU threads load both operands and store h through the output accessor.
│  │     If this add is fused into an epilogue or residual-norm kernel, that kernel performs the store.
│  ├─ [[reg_reductions|struct ReduceRMSNorm:|Post-attention norm · ReduceRMSNorm.execute(Y,h,gamma_ffn,ctx)]]
│  │  gamma_ffn = layers.7.post_attention_layernorm.weight; Y is the MLP's input A.
│  │  └─ [[reg_rowwise_normalization|def rms_norm[|rms_norm → rowwise.launch(body,shape,ctx) → selected GPU rowwise launcher]]
│  │     ├─ ctx.enqueue_function(selected _BlockKernel / _WarpKernel / eligible rowwise route)
│  │     │  Selection follows the same guards shown in the first norm's full subtree.
│  │     └─ body(row): square → ReduceSum/pjoin → rsqrt(ssq/4096+eps) → gamma scaling → output_fn store
│  │        Gamma indexed by channel is reused for every row. Retain h for the FFN residual.
│  ├─ [[reg_linalg|struct MatmulGPU|Joined gate/up · MatmulGPU.execute(J,A,Wjoined,ctx)]]
│  │  M=512, N=22016, K=4096; Wjoined[22016,4096] is the joined 172 MiB weight payload.
│  │  ├─ [[llama_matmul_gpu|def _matmul_gpu_impl[|linalg.matmul → _matmul_impl → _matmul_gpu_impl]]
│  │  │  Table/configuration selection uses this new M,N,K; do not reuse a captured QKV launch blindly.
│  │  └─ [[llama_matmul_gpu|def _multistage_gemm_runtime_impl[|Selected generic route → _multistage_gemm_runtime_impl]]
│  │     ├─ choose multistage_gemm_kernel / _epilogue_fn / _compute_fn from the output contract
│  │     └─ ctx.enqueue_function[gemm_kernel_type](...,grid_dim,block_dim,shared_mem_bytes)
│  │        Illustrative grid=(172,4,1) → 688 blocks; block_dim=(128,1,1) → four warps.
│  │        └─ [[llama_gemm_multistage|def _multistage_gemm_kernel_impl[|GPU: selected entry → _multistage_gemm_kernel_impl]]
│  │           ├─ block_swizzle → logical output rectangle; warp_id → one 64×64 quadrant
│  │           │  Track rows256…383, gate columns384…511. G[301,500] belongs to warp1.
│  │           ├─ external_memory(.SHARED) → four A slots plus four stored-weight slots
│  │           │  4×[(128×32)+(128×32)]×2 = 64 KiB/block. Shared by this block's 128 threads.
│  │           ├─ stack_allocation(.LOCAL).fill(0) → thread-private FP32 accumulator fragments
│  │           ├─ [[llama_gemm_multistage|def multistage_mma[|multistage_mma · each chunk j adds 32 feature products]]
│  │           │  ├─ _copy_tile_to_sram(Aj,Wj) → async_copy_commit_group()
│  │           │  ├─ async_copy_wait_group → barrier() → shared tiles safe for participating warps
│  │           │  ├─ TensorCore.load_a / load_b → register fragments → _mma → TensorCore.mma
│  │           │  └─ advance global K views; wrap circular shared slots only after protected reads
│  │           │     128 chunks ×32 terms =4096 terms per finished gate or up value.
│  │           └─ copy_local_to_shared → barrier → copy_sram_to_dram, or selected fused output callback
│  │              J[:,0:11008] = G; J[:,11008:22016] = U. J stays on device.
│  ├─ [[linear|gate_out, up_out = ops.split|Up output · U is J[:,11008:22016] from that same enqueue]]
│  │  G[301,500] = J[301,500]; U[301,500] = J[301,11508].
│  │  Gate column tiles0…85; up column tiles86…171. Each output reduces all 4096 features.
│  ├─ [[llama_activations|def silu[|SiLU(gate) × up · generated elementwise arithmetic]]
│  │  ├─ [[reg_elementwise|@extensibility.register("mo.mul")|Scalar/SIMD body: silu_g = g/(1+exp(-g)); z = silu_g*u]]
│  │  │  Use the implementation's accumulation/cast order; this equation describes the mathematical result.
│  │  └─ [[llama_elementwise_gpu|struct _GridStrideKernel[|Standalone generated route → elementwise → ctx.enqueue_function(k), k=_GridStrideKernel]]
│  │     └─ GPU callback at(t,f): load G/U → SiLU → multiply → output accessor store Z[t,f]
│  │        Z[301,500] pairs G[301,500] and U[301,500]. No other FFN feature enters that value.
│  │        Legal fusion can remove a materialization/launch; the MatmulGPU inputs still require their ABI.
│  ├─ [[reg_linalg|struct MatmulGPU|Down projection · MatmulGPU.execute(D,Z,Wdown,ctx)]]
│  │  Z[512,11008] × Wdown.T[11008,4096] → D[512,4096]. Wdown BF16 payload=86 MiB.
│  │  └─ [[llama_matmul_gpu|def _multistage_gemm_runtime_impl[|Target/config dispatch → selected GEMM enqueue]]
│  │     ├─ illustrative BM=BN128, BK32: grid=(32,4,1); K chunks=11008/32=344
│  │     └─ GPU pipeline: stage → wait/barrier → load fragments → MMA → repeat → store D
│  │        D[301,100] = Σ Z[301,k] × Wdown[100,k], k=0…11007.
│  │        Same private accumulators survive all344 chunks; shared slots are repeatedly reused.
│  └─ [[transformer|return h + mlp|FFN residual · compiled h + D → next layer input[512,4096]]]
│     ├─ elementwise/epilogue/fused-norm path preserves both required operands and their lifetimes
│     └─ standalone path: generated foreach → ctx.enqueue_function(k) → GPU add/store
│        The next layer uses its own gamma/WQ/WK/WV/MLP parameters and KV layer selector.
│        Layers0…31 follow this dependency pattern; no host readback is needed between them.

<!-- branch:tail-execute -->
├─ Final decoder output → LAST_TOKEN tail → logits
│  ├─ [[transformer|last_h = ops.gather|Last active row · Gather(axis=0) reads h[offsets[b+1]−1,:]]]
│  │  [0,512] selects511; packed[0,3,5] selects2 and4. Output[B,4096].
│  │  └─ [[reg_gather_scatter|@extensibility.register("mo.gather")|Materialized route: Gather.execute → nn.gather_scatter.gather → elementwise launcher]]
│  │     └─ ctx.enqueue_function(k) → gather callback → last_h[b,d] = h[indices[b],d]
│  │        This selects an activation row, not a KV-cache entry. Fusion can change the physical materialization.
│  ├─ [[reg_reductions|struct ReduceRMSNorm:|Final norm · ReduceRMSNorm.execute(norm_last,last_h,gamma_final,ctx)]]
│  │  norm.weight[4096] is separate from every decoder layer's gamma. One request means one row here.
│  │  └─ [[reg_rowwise_normalization|def rms_norm[|rms_norm → rowwise launch → ctx.enqueue_function(selected kernel)]]
│  │     └─ reduce4096 squares → inverse RMS → channel gamma → store norm_last[1,4096]
│  └─ [[reg_linalg|struct MatmulGPU|Vocabulary head · MatmulGPU / selected small-row matmul implementation]]
│     norm_last[1,4096] × Whead.T[4096,32000] → logits[1,32000].
│     ├─ named lm_head.weight[32000,4096], 250 MiB BF16, already prepared during INIT
│     ├─ [[llama_matmul_gpu|def _matmul_gpu_impl[|Dispatcher examines M=1,N=32000,K=4096]]
│     │  Earlier hardware/vendor paths can return; a later vector gate can select GEMV.
│     │  Kernel/block/grid come from the chosen implementation; QKV's512-row grid does not apply.
│     └─ selected host launcher → selected GPU entry → dot products → output/cast store
│        logits[0,v] = Σ norm_last[0,k] × Whead[v,k].
│        FP32 result[1,32000] is128000 bytes; the sampler reads the device logits.

<!-- branch:sampler-execute -->
├─ [[sampling_processor|class FusedSamplingProcessor|Sampling · FusedSamplingProcessor executes its initialized sampler graph]]
│  ├─ logits plus temperature/top_k/top_p/min_p/seeds and configured policy inputs
│  └─ [[llama_topk|def fused_token_sampling_gpu|Struct_fused_token_sampling.execute → fused_token_sampling_gpu]]
│     └─ [[llama_topk_fi|def topk_topp_sampling_from_prob|topk_topp_sampling_from_prob(..., from_logits=True)]]
│        ├─ A100 common route: coop_size=1; ctx.enqueue_create_buffer[.int32](1) → scratch storage
│        ├─ vec_size=gcd(8,32000)=8; block_size follows the source's host choice
│        └─ launch_kernel → ctx.enqueue_function[kernel](...)
│           kernel = TopKTopPSamplingFromProbKernel[...]; one block per sampled row for coop_size=1.
│           └─ GPU kernel: row statistics / filtering / candidate mass / RNG or greedy policy
│              Threads cooperate on one vocabulary row using the selected reduction/synchronization path.
│              Store selected token ID into generated_tokens_device; host reading happens below.

<!-- branch:host-copy -->
├─ Selected generated tokens → tracked host readback
│  ├─ [[pipeline|sampler_device = self._sampler_device|sampler_device = self._sampler_device]]
│  ├─ [[pipeline|generated_tokens_device = sampling_processor.generated_tokens|generated_tokens_device = sampling_processor.generated_tokens]]
│  ├─ [[pipeline|generated_tokens_host = Buffer(|generated_tokens_host = Buffer(shape=generated_tokens_device.shape, dtype=generated_tokens_device.dtype, device=sampler_device, usage=Usage.STAGING)]]
│  │  Host staging associated with the sampler device; this is the destination for the host-readable IDs.
│  ├─ [[pipeline|generated_tokens_host.inplace_copy_from|generated_tokens_host.inplace_copy_from(generated_tokens_device)]]
│  │  Accelerator route submits DEVICE → HOST copy. It can return while the copy is pending.
│  └─ [[pipeline|generated_tokens_host.to_numpy()|generated_tokens_np = generated_tokens_host.to_numpy()]]
│     Tracked host read waits for pending copy use. Now host response code can read the IDs.

<!-- branch:rope-q -->
├─ Q callback branch · apply RoPE and store only the current output coordinates
│  ├─ [[rope_kernel|var hdi = col % head_size|hdi = col % 128; freq_pos = get_freq_pos(hdi,global_token_idx,cache_pos)]]
│  │  This ragged route returns cache_pos. For token row301 with prefix0, frequency row=301.
│  ├─ [[rope_kernel|comptime if interleaved:|Interleaved specialization: qkv.load[W] and freqs_cis.load[W] → adjacent pairs]]
│  │  The specialization is chosen at compile time. One callback handles W channels.
│  ├─ [[rope_kernel|var head_start = col - hdi|Split-half specialization: head_start = col−hdi]]
│  │  ├─ [[llama_rope_math|def get_safetensors_idx(|get_safetensors_idx(hdi,128) → (hdi//2, hdi//2+64)]]
│  │  │  For col256, hdi0: read head2 channels0…3 and64…67 when W=8.
│  │  ├─ qkv.load[W/2](row,head_start+re_idx) and qkv.load[W/2](row,head_start+im_idx)
│  │  │  These are two short vectors read from the same full QKV row.
│  │  └─ val_re.interleave(val_im) → re,im pairs expected by rope_value
│  ├─ [[llama_fused_rope|def rope_value[|rope_value(val,freq)]]
│  │  ├─ val.cast[freq_dtype]().deinterleave() → x_re,x_im
│  │  ├─ freq.deinterleave() → f_re,f_im (cosine,sine for these pairs)
│  │  ├─ ComplexSIMD(x_re,x_im) * ComplexSIMD(f_re,f_im)
│  │  │  re′ = x_re*cos−x_im*sin; im′ = x_re*sin+x_im*cos.
│  │  └─ interleave results and cast back to the input dtype
│  └─ [[rope_kernel|var res = rope_value(val, freq)|Split-half store: deinterleave → cast_saturating → two q_output.store calls]]
│     Write re′/im′ back to their head-local halves. Interleaved mode performs one W-wide store.
│     Q retains its packed token row and is not written into persistent KV storage.

<!-- branch:rope-k -->
├─ K callback branch · same pair rotation, a different destination
│  ├─ [[rope_kernel|var kv_col = col - q_dim|kv_col = col−4096; (hi,di)=divmod(kv_col,128)]]
│  │  Example col4352 → kv_col256 → head2, di0.
│  ├─ [[rope_kernel|var k_head_base = q_dim + Int(hi) * head_size|Split-half mode: k_head_base = 4096 + hi*128]]
│  │  get_safetensors_idx(di,128) → re/im offsets0 and64 for this example.
│  │  qkv columns4352 and4416 hold the first pair for head2; they are still in joined QKV storage.
│  ├─ qkv.load matching vectors → interleave → freqs_cis.load(cache_pos,di) → rope_value
│  │  The Q and K rotations use the same coefficients for the same position/head channel.
│  └─ [[rope_kernel|var roped = rope_value(val, freq)|roped.deinterleave() → k_cache.store(bi,hi,cache_pos,re_idx/ im_idx,values)]]
│     The cache view already selected K (kv_idx=0) and layer7 before GPU launch.
│     The store maps cache_pos through this request's page table; it does not append a new allocation.

<!-- branch:rope-v -->
├─ V callback branch · read and store without cosine/sine rotation
│  ├─ [[rope_kernel|var v_col = col - qk_offset|qkv.load[W](row,col); v_col=col−8192; (hi,di)=divmod(v_col,128)]]
│  └─ [[rope_kernel|var cl = v_cache.value().cache_length(bi)|cl = v_cache.value().cache_length(bi); position=ti+cl]]
│     cast_saturating[kv_type](val) → v_cache.value().store(bi,hi,position,di,val).
│     This view selects V (kv_idx=1) in the same pool and layer; K and V have separate address offsets.

<!-- branch:cache-store -->
├─ Common paged-cache store · turn logical token position into an address
│  ├─ [[kv_types|KVCache block_idx resolved to sentinel/unassigned LUT entry|PagedKVCache.store → divmod(tok_idx,page_size) → logical page and slot]]
│  │  P=128 and tok_idx301 → logical page2, slot45. LUT[bi,2]=5 → physical page5.
│  ├─ check physical page, head, channel and token-slot bounds
│  │  The view pointer/strides already include this layer and the K/V selector.
│  ├─ blocks.store((physical_page,slot,head,channel),val) → TileTensor store path
│  └─ [[heads_pointer|def unsafe_store[|layout offset → pointer.unsafe_store → write the existing GPU allocation]]
│     Pointer arithmetic respects page_stride. A view contains access metadata, not copied cache values.
│     The callback has no GEMM-style block reduction/barrier. Device dependencies order the later attention read.
