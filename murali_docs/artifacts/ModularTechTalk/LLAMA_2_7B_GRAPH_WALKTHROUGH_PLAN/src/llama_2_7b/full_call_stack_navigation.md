<!-- comment:lifecycle-map -->

SOURCE · The lifecycle number identifies **when** the work happens. The model-stage number in the jump menu identifies **which operation** you want to inspect. A decimal, such as 01.1, is a substep of that lifecycle phase.

<pre class="diagram">
00 Build / install
   ↓
01 Startup · registry, tokenizer, Python model objects and named weights
   ├─ 02 Trace   · record symbolic operations and dependency edges
   ├─ 03 Compile· lower operations, plan storage, emit code and MEF
   └─ 04 Init    · bind weights and prepare retained model resources
   ↓
05 Request · tokenize / prepare IDs, offsets and KV metadata
   └─ 06 Execute · scheduler → compiled decoder → sampler
         └─ 07 Host result · copy/read generated IDs → response handoff
               └─ 08 Next step · feed the generated ID back if unfinished
</pre>

The tree keeps its original caller/owner relationships. Startup owns trace/compile/INIT; the request owns runtime execution and response handling. Each renamed heading has a **Comment · Original guide heading** retaining its earlier wording.

Lettered cross-references inside retained explanations still refer to their individual stage guides. Use lifecycle numbers 00–08 to navigate this combined page.

<!-- comment:example-scope -->

SOURCE · Use these assumptions when following the numerical examples. Branches labelled **ALTERNATIVE** remain available beside the selected explanation.

| Watch | Example followed here |
|---|---|
| Model | One-device BF16 Llama 2 7B; 32 decoder layers; hidden width 4096; 32 Q/KV heads × 128 channels |
| Request | One 512-token prefill with an initially empty prefix, unless a local packed-batch example explicitly gives different offsets |
| GEMM hardware | A100 / SM80; the generic multistage route is expanded as a teaching path |
| QKV tile | BM=128, BN=128, BK=32; warp tile 64×64; four stages; split-K=1 |
| Norm | Standalone ReduceRMSNorm first; residual/norm fusion is a conditional compiler choice |
| RoPE / KV | Illustrated elementwise grid-stride route; rotation layout follows the model’s interleaving setting |
| Attention | Supported NVIDIA FA2 **prefill** branch for the A100 example |
| Tail | Last-token logits for one request; the head’s selected kernel remains conditional on its dispatcher |

These are source-based teaching paths. The page retains CPU, H100, Blackwell, vendor and fused variants with their own guards. A real A100 run can use a tuning-table entry before generic configuration scoring; the displayed teaching tiles are not a captured launch.

<!-- comment:norm -->

SOURCE · Start with `ReduceRMSNorm.execute(output,input,gamma,ctx)` → rowwise host dispatch → the selected GPU row kernel. Each row reduces 4096 squared values, computes inverse RMS and scales by that norm object’s gamma.

| Branch in the retained tree | How to read it |
|---|---|
| Standalone norm | The numerical path followed first |
| H100 record with 132 SMs | A separate target-specific launch example; its SM count belongs to H100 |
| A100 GEMM examples elsewhere | Their launch choices do not set the rowwise norm launch |
| Fused residual + norm | Follow only when the compiler selects that fused operation |

The gamma and input differ at the pre-attention, pre-FFN and final model sites. The same class does not imply the same gamma Buffer.

<!-- comment:qkv -->

SOURCE · Worked hardware: **A100 / SM80**. Worked inputs: `X[512,4096]`, stored `Wstack[12288,4096]`; logical multiplication uses `Wstack.T[4096,12288]`.

<pre class="diagram">
_matmul_gpu_impl
├─ Forced vendor?       False in this generic-GEMM example
├─ SM100 / Blackwell?   different hardware branch
├─ SM90 / H100?         different hardware branch
├─ A100 tuning lookup   may select a configuration in an actual execution
└─ Generic multistage   branch expanded for this worked calculation
   BM=BN=128, BK=32, WM=WN=64, stages=4, split-K=1
   grid=(96,4,1), 384 blocks; 4 warps / block; 128 threads / block
</pre>

If an earlier branch handles the operation, its return bypasses the later generic branch. Here the generic branch explains chunks, shared slots and warp accumulator fragments. Keep the displayed geometry attached to that teaching configuration.

<!-- comment:rope -->

SOURCE · Follow `Struct_rope_split_store_ragged_paged.execute` → elementwise host dispatch → illustrated `_GridStrideKernel` → `rope_split_store_fn`.

| Region of one QKV row | Work performed |
|---|---|
| Q: columns 0…4095 | Rotate pairs; store Q output |
| K: columns 4096…8191 | Rotate pairs; write the selected layer’s K cache |
| V: columns 8192…12287 | Write the selected layer’s V cache |

The retained launch calculation uses teaching width `W=8` and the source-derived A100 default of 256 threads, with the source’s grid cap still applicable. The compiled specialization determines the actual width and traversal. Interleaved and split-half rotation follow the configured layout; they use the same positional rotation principle.

<!-- comment:attention -->

SOURCE · The attention example follows the **supported NVIDIA FA2 prefill branch on A100**, with Q `[512,32,128]` and this request’s cached K/V positions.

<pre class="diagram">
host adapter / dispatcher
   └─ enqueue selected mha specialization
      └─ GPU: mha_single_batch
         ├─ compute QK score tile
         ├─ apply causal positions and update online softmax
         └─ accumulate weighted V → normalize → store attention output
</pre>

Stages 08, 09 and 10 describe parts of this attention operation. A later one-token decode invocation has different query/cache dimensions and can select a different attention specialization.

<!-- comment:ffn -->

SOURCE · These are illustrative grids using BM=BN=128 and split-K=1. Each dispatcher still uses the actual matrix dimensions.

| Projection | M | N | K | Output grid for this tile |
|---|---:|---:|---:|---|
| Joined QKV | 512 | 12288 | 4096 | `(96,4,1)` |
| Joined gate/up | 512 | 22016 | 4096 | `(172,4,1)` |
| Down | 512 | 4096 | 11008 | `(32,4,1)` |

Gate and up share the joined projection’s output. SiLU(gate) × up feeds the down projection. A tuning-table entry or another eligible dispatch branch can choose different tiles. Conditional fused output arithmetic is labelled at the branch that discusses it.

<!-- comment:head -->

SOURCE · After the last-row gather and final RMSNorm, one request presents a `[1,4096]` input and `Whead[32000,4096]` to the head. Its dimensions are `M=1, N=32000, K=4096`.

<pre class="diagram">
head dispatcher
├─ earlier eligible vendor / hardware / GEMM branch → return if handled
└─ later m==1 gate, if reached
   └─ GEMV dispatch → selected kernel → vocabulary scores
      └─ required graph cast → FP32 logits → sampler
</pre>

The GEMV subtree is conditional. QKV’s prefill grid does not describe this one-row head operation.

<!-- comment:decode-cycle -->

SOURCE · Same request, ordinary one-token generation, 512 prompt tokens, initially empty cache, generation continuing. Each column below is **one complete decoder invocation**, followed by sampling.

| Watch variable | Prefill | Decode 1 | Decode 2 |
|---|---|---|---|
| Current input | 512 prompt token IDs | First generated token ID | Second generated token ID |
| Input rows `T` | 512 | 1 | 1 |
| Packed row offsets | `[0,512]` | `[0,1]` | `[0,1]` |
| Prefix length before execution | 0 | 512 | 513 |
| Positions used for new Q/K rotation | 0…511 | 512 | 513 |
| New K/V positions written at each layer | 0…511 | 512 | 513 |
| Valid KV length after execution | 512 | 513 | 514 |
| Sampled result | First generated token | Second generated token | Third generated token |

These lengths count valid cached positions for this request; allocated cache-page capacity can be larger.

<pre class="diagram">
HOST · prepare current input IDs / offsets / cache metadata
   ↓
COMPILED DECODER · embedding → all 32 decoder layers → final norm / head
   │  Every layer reads its own weights and its own K/V cache slice.
   │  Retain old K/V positions; compute and append K/V for current input rows.
   ↓
SAMPLER · choose one next token ID
   ├─ tracked copy → HOST reads ID → prepares / streams the response
   └─ if unfinished: that ID becomes the next decoder input

Prefill:  input prompt[0…511] → write cache[0…511] → sample token at position 512
Decode 1: input token[512]   → write cache[512]   → sample token at position 513
Decode 2: input token[513]   → write cache[513]   → sample token at position 514
</pre>

**A sampled token gets its K/V entries when the next decoder invocation consumes it.** Sampling itself does not append that token’s K/V.

| Retained across ordinary invocations | Prepared or updated for this invocation |
|---|---|
| Loaded model configuration and compiled decoder/sampler models | Current token IDs, offsets and control metadata |
| Initialized device weights and gamma Buffers | Current activations and selected runtime kernel launches |
| This request’s existing per-layer KV state | New K/V stores, valid lengths and page metadata as required |

For the already-loaded compatible graph, an ordinary next-token invocation reuses the compiled model and initialized weights. It does not repeat checkpoint loading or Python graph tracing for every token. The smaller query length can lead to different runtime kernel choices.

SOURCE · [[pipeline|def _execute(|decoder and sampler invocation]] · [[pipeline|generated_tokens_host.to_numpy()|host-visible token ID]] · [[pipeline|self._kv_manager.step(ctx)|update cache-manager state after updating the contexts]].

<p><a href="#stage-06">Return to RoPE / KV stores</a> · <a href="#stage-22">Return to sampling</a> · <a href="#lifecycle-phase-next-step">Return to next-step handoff</a></p>
