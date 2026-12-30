<p class="q-scope">SOURCE · stages 08–10 · QK scores, causal mask/online softmax, and weighted values/head merge inside one fused paged-attention operation. Llama 2 7B uses 32 query heads and 32 KV heads, each with 128 channels. The detailed GPU branch below is NVIDIA FA2 prefill, applicable to the ordinary supported A100 BF16 case; hardware selection is shown explicitly. Numerical BM64/BN128/BK32 tiles are teaching choices, not a measured launch.</p>

<!-- section:call-stack|00 · Full call stack · Python → compiler → scores → softmax → weighted values → head merge -->

<pre class="study-tree" tabindex="0">
Stages 08 + 09 + 10 · one fused paged-attention path
│  Per head: Q[T,128] × K[L,128].T → scores[T,L]; scale = 1/sqrt(128).
│  L = old prefix length + this request's new-token count.
│
├─ A · CONSTRUCT: Llama3 → TransformerBlock → AttentionWithRope
│  ├─ keep n_heads=32, KV heads=32, head_dim=128, mask variant and KV parameters
│  └─ [[attn-scale|self.scale = sqrt(1.0 / self.kv_params.head_dim)]]
│     Scale ≈ 0.08838834765; this is a scalar setting, not a learned weight.
│
├─ B · TRACE: GraphSpec.trace → Transformer → layer.self_attn(...)
│  ├─ QKV projection → RoPE/split/store → reshape rotated Q to [T,32,128]
│  │  K/V now have a graph dependency through the cache operation.
│  └─ [[flash-call|flash_attention_ragged(kv_params, xq, KV, layer_idx, offsets, mask, scale, ...)]]
│     └─ [[attn-python|max.nn.kernels.flash_attention_ragged]]
│        ├─ check tensor ranks/dtypes and required attention dispatch metadata
│        ├─ choose op_name="mo.mha.ragged.paged" for the ordinary route
│        ├─ [[attn-values|operands = Q, offsets, cache leaves, layer_idx, FP32 scale, dispatch metadata]]
│        └─ [[attn-record|ops.inplace_custom(op_name, out_types=[TensorType(..., input.shape, ...)])]]
│           OUT: attention result [T,32,128], after QK + mask/softmax + PV.
│           <span class="study-symbolic">Symbolic tensors are prepared for compilation.</span>
│           There is no separate Python ops.matmul(Q,K.T) node on this fused route.
│
├─ C · COMPILE / INIT
│  ├─ [[attn-register|resolve "mo.mha.ragged.paged" → Struct_mha_ragged_paged_scalar_args.execute]]
│  ├─ [[q-map-adaptor|MO → MAP: preserve the custom call and its tensor contracts]]
│  ├─ [[q-map-call-mogg|MAP → MOGG: build typed implementation calls and tensor views]]
│  ├─ [[q-mgp-memory|MGP: plan output storage, cache dependencies and lifetimes]]
│  │  A logical scores[T,L] in the maths does not require a full score allocation.
│  └─ [[q-jit-parse|compile the selected Mojo specializations]]
│     BF16, head_dim, mask and target affect code; lengths/page mappings remain runtime inputs.
│
├─ D · EXECUTE: model.execute → decoder layer → compiled paged attention call
│  └─ [[attn-register|Struct_mha_ragged_paged_scalar_args.execute]]
│     └─ [[attn-wrapper|_execute_mha_ragged_paged_scalar_args]]
│        ├─ unmarshal decode dispatch metadata; build PagedKVCacheCollection views
│        └─ [[attn-ragged|generic_flash_attention_kv_cache_ragged]]
│           └─ [[attn-mask-dispatch|_flash_attention_dispatch]]
│              ├─ get this layer's K and V views; construct the selected mask
│              └─ [[attn-launch-mask|_launch_flash_attention_with_mask]]
│                 ├─ empty input → return; CPU target → CPU attention implementation
│                 └─ GPU → flash_attention (imported as gpu_flash_attention)
│                    └─ [[attn-cache-gpu|_flash_attention_kv_cache → flash_attention_dispatch]]
│                       ├─ [[attn-dispatch|inspect target, dtype, head depth, prefill/decode, configuration]]
│                       ├─ eligible SM100 → SM100 dispatch; eligible SM90 → SM90 dispatch
│                       ├─ decode → decode-specific traversal / optional partition reduction
│                       └─ supported NVIDIA FA2 prefill branch (A100 example)
│                          ├─ [[attn-fa2-launch|BM=config.block_m(); kernel=mha[...]]]
│                          │  grid=(ceildiv(max_prompt_len,BM), num_heads, batch_size)
│                          │  block=(config.num_threads(),1,1); shared bytes from config.
│                          │  This is an attention grid; QKV projection's GEMM grid is separate.
│                          └─ ctx.enqueue_function[kernel](Q, K_view, V_view, output, ...)
│                             │  HOST submits work; GPU subsequently runs the entry below.
│                             └─ [[attn-fa2-entry|GPU: mha → mha_single_batch]]
│                                ├─ resolve request, head, query tile and prefix start_pos
│                                │  Example: request0, head2, prefix0; watch query301.
│                                ├─ [[attn-state-init|initialize output_reg_tile=0, rowmax=−∞, rowsum=0 for the ordinary no-sink route]]
│                                │  <span class="study-buffer">Q/K/V staging is shared by the block; score/output fragments and row statistics are distributed among threads.</span>
│                                ├─ loop_over_kvcache: visit BN key positions at a time
│                                │  ├─ [[attn-skip-tile|FULL_MASK tile → return from this tile callback; continue the outer traversal]]
│                                │  │  For query tile256…319, a key tile384…511 is wholly future.
│                                │  ├─ [[cache-load|K/V paged views resolve this request's page and token-slot addresses]]
│                                │  ├─ 08 · SCORE TILE
│                                │  │  ├─ [[attn-score-reset|clear p_reg_tile for this key tile; retain output_reg_tile/rowmax/rowsum]]
│                                │  │  ├─ stage Q/K channels → async-copy wait → barrier
│                                │  │  └─ [[attn-qk-mma|multistage_mma[..., transpose_b=True](p_reg_tile, Q, K, ...)]]
│                                │  │     Sum 128 head channels → one score per query/key pair.
│                                │  │     Illustrative BK32: four channel chunks contribute to the SAME score tile.
│                                │  ├─ 09 · SCALE + CAUSAL MASK
│                                │  │  └─ [[attn-qk-scale|_apply_mask: scale QK fragments and form query/key coordinates]]
│                                │  │     ├─ scale_log2e = (1/sqrt(128))*log2(e) for ordinary CausalMask
│                                │  │     ├─ score_row_with_start_pos = query_row + prefix_length
│                                │  │     ├─ [[causal-select|CausalMask.mask: keep each lane when query_position ≥ key_position]]
│                                │  │     │  Query301, prefix0: keys0…301 visible; keys302…511 hidden.
│                                │  │     └─ [[mask-value|hidden lanes use MASK_VALUE=−2^100; tail bounds are checked separately]]
│                                │  │        Whole safe tiles can take the unmasked branch; partial tiles test lanes.
│                                │  ├─ 09 · ONLINE SOFTMAX + CORRECTION OF PREVIOUS OUTPUT
│                                │  │  └─ [[attn-online|_online_softmax_iter_for_mma_output(..., use_exp2=True)]]
│                                │  │     ├─ [[online-max|reduce row maximum across fragments/lanes, and warps when needed]]
│                                │  │     │  m_new = max(m_old, maximum of this tile's scaled scores)
│                                │  │     ├─ [[online-correct|correction = exp2(m_old−m_new); replace p_reg_tile by exp2(score−m_new)]]
│                                │  │     │  p_reg_tile now holds unnormalized weights E, not final probabilities P.
│                                │  │     ├─ [[online-sum|reduce the current E values to one sum per query row]]
│                                │  │     ├─ [[online-output|output_reg_tile *= correction → rescale all previous weighted-V contributions]]
│                                │  │     └─ [[online-state|rowsum = correction*old_rowsum + sum(E); retain m_new]]
│                                │  │        Example: tile1 raises the natural-log maximum 0→ln2;
│                                │  │        correction=1/2 rescales BOTH old rowsum and old output.
│                                │  └─ 10 · WEIGHTED VALUES FOR THIS SAME KEY TILE
│                                │     ├─ [[attn-v-load|load V rows → async_copy_commit_group → wait/barrier before MMA reads]]
│                                │     │  E[:,j] multiplies unrotated V[j,:] at the same key position.
│                                │     ├─ [[attn-pv-shared|num_warps_n > 1: _copy_frag_to_smem stages E for cooperating warps]]
│                                │     │  └─ [[attn-pv-mma-shared|multistage_mma[..., transpose_b=False](output_reg_tile, p_smem_iter, v_smem_iter, ...)]]
│                                │     └─ [[attn-pv-local|otherwise: TileTensorIter keeps E's existing register fragments as the left operand]]
│                                │        └─ [[attn-pv-mma-local|multistage_mma[..., transpose_b=False](output_reg_tile, p_reg_iter, v_smem_iter, ...)]]
│                                │           Both routes ADD E[BM,BN] × V[BN,128] to the rescaled output.
│                                │           Reduce BN KEY POSITIONS here; QK reduced 128 CHANNELS.
│                                ├─ after ALL relevant key tiles: [[attn-normalize|output_reg_tile /= rowsum]]
│                                │  O[i,d] = Σ exp(s[i,j]−m_final)*V[j,d] / Σ exp(s[i,j]−m_final)
│                                │  One denominator per query; all 128 value channels share it.
│                                └─ [[attn-store|store this query/head output into the attention result [T,32,128]]]
│                                   BF16 path: register→shared staging → barrier → bounded shared→global store.
│                                   No full scores/probabilities matrix needs to be written to global memory.
│
└─ E · HEAD MERGE — after the fused attention result is available
   └─ [[attn-merge|AttentionWithRope: reshape [T,32,128] → [T,4096]]]
      Column = head*128 + channel; head2/channel0 → column256.
      O[301,2,0] becomes merged[301,256]; this merges axes without summing heads.
      The following self.o_proj(...) is stage11, outside this combined 08–10 lesson.
</pre>

<!-- section:shapes|01 · QK changes which axis? · compare it with QKV projection -->

| Operation | Input feature axis reduced | Output columns represent | Result, per head where applicable |
|---|---|---|---|
| QKV projection | 4096 hidden features | Learned Q/K/V features | `[T,12288]` |
| QK scores | 128 head channels | Key-token positions | `[T,L]` |
| Probability × V | L key-token positions | Value channels | `[T,128]` |

<pre class="study-diagram" tabindex="0">
One head, initial prefill:
Q [512,128] × K.T [128,512] → conceptual S [512,512]
    queries      keys                       query-to-key comparisons

One head, first decode:
Q [1,128] × K.T [128,513] → conceptual S [1,513]
  new query   old 512 keys + new key

All 32 heads: same equations, independent head coordinates.
</pre>

SOURCE · [[attn-ragged|ragged attention contract]] · [[attn-qk-mma|QK multiplication]]. The `.T` here describes the maths; the kernel's `transpose_b=True` interprets K tiles appropriately.

<!-- section:memory|02 · Where are the scores stored? -->

<pre class="study-diagram" tabindex="0">
GPU global memory           shared memory / registers              global memory
Q + paged K/V ──────────► input tiles
                             │ Q×K.T
                             ▼
                         score fragments
                             │ scale → mask → exp → row reductions
                             ▼
                         weighted V + running state ──────────► final attention output
</pre>

`p_reg_tile` changes meaning during execution: first QK scores, then exponentiated weights relative to the running row maximum. It is not a complete, normalized probability matrix in global memory. The final normalization uses the accumulated row sum.

SOURCE · [[attn-online|online update]] · [[attn-normalize|final normalization]]. Hardware branches and split attention partitions can use other scratch buffers; this diagram describes the selected FA2 prefill body. See [the combined 08–10 math + source guide](qk_algo_py_mojo.html#mask), including [the same 512-token worked row](qk_algo_py_mojo.html#worked-row).

<!-- section:combined|03 · How stages 08, 09 and 10 share one implementation -->

| Architecture stage | Mathematical result | What this fused GPU body retains |
|---|---|---|
| 08 · QK scores | `S[512,512]` per head | The current `p_reg_tile` score fragments |
| 09 · Causal mask + softmax | `P[512,512]` per head | Exponentials for the current key tile, plus `rowmax` and `rowsum` |
| 10 · Weighted values + merge | `O[512,32,128] → [512,4096]` | Running `output_reg_tile`; final normalized head vectors |

<pre class="study-diagram" tabindex="0">
One Python op: mo.mha.ragged.paged
  │ Q + cache views + offsets + scale + mask
  ▼
Host adapter → choose attention config → enqueue mha
  ▼
GPU: keep a query tile and running (rowmax, rowsum, output)
  └─ next K/V tile → QK → scale/mask → online update → E×V
                       ▲                                  │
                       └──────── repeat key tiles ─────────┘
  ▼
Final division → store [512,32,128] → merge head axes → [512,4096]
</pre>

SOURCE · [[attn-record|one recorded operation and its output type]] · [[attn-fa2-body|one selected GPU body]] · [[attn-merge|head reshape]]. The architecture table names three mathematical stages; this selected route does not enqueue three separate kernels for them. Other targets and partitioned/decode routes can add different kernels or scratch storage.

Read [06 · mask](qk_algo_py_mojo.html#mask), [07 · online state](qk_algo_py_mojo.html#online), [08 · weighted values](qk_algo_py_mojo.html#weighted-values), [09 · full-size worked row](qk_algo_py_mojo.html#worked-row), and [10 · head merge](qk_algo_py_mojo.html#head-merge) in the combined implementation guide.
