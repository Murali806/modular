@@ contract | Which dimensions change from Llama, and why
These are checkpoint dimensions. The number3072 describes the residual stream. It does not force the concatenated attention-head width to 3072.

```text
                                 Llama 2 7B       MiniMax M2.7
Decoder blocks                       32                 62
Residual / embedding width         4096               3072
Vocabulary                        32000             200064
Q heads × head channels          32×128             48×128
KV heads × head channels         32×128              8×128
Q / K / V output widths      4096/4096/4096       6144/1024/1024
Joined QKV width                  12288               8192
Q/K gamma                             —          6144 /1024
RoPE rotated channels/head           128                 64
FFN                             one dense       8 of 256 experts
Each expert intermediate              —               1536
```

Q/K normalization is additional learned scaling/reduction. The graph still has Q,K,V and output projections, rather than two extra Q/K projection matrices. Source: [[attention|self.q_norm = Weight|Q gamma declaration]], [[attention|self.q_proj = linear_cls|projection declarations]], [[block|def _get_mlp|expert construction]].

@@ scenario | Keep global rows, local rows and expert rows separate
All diagrams use the same512-token example. Request R3 belongs to DP rank3. Its local row5 is global batch row197 before splitting, because192+5=197.

```text
CPU batch:   R0[64] R1[64] R2[64] R3[64] R4[64] R5[64] R6[64] R7[64]
global row:   0…63 64…127    …    192…255    …               448…511
                                    │ split complete requests
GPU rank3:                       H[64,3072]
                                  local row5
                                      │ router selects8 experts
                ┌────────┬────────┬───┴────┬─────── … ────────┐
expert row:   e2 row a  e35 row b e68 row c …                e233 row h
                └────────┴────────┴───┬────┴───────────────────┘
                          weighted return to rank3,row5
```

`row a/b/c` above are packed receive-row indices, not global positions197 or local position5. `src_info` retains the origin needed to return the values. A real batch may place several requests on one rank or none on another;64 per rank is our deliberate illustration.

@@ objects | Three different objects named “model”
```text
MiniMaxM2Model                 Python serving / loading wrapper
├─ state_dict                checkpoint-backed data and names
├─ model_config              dimensions, quantization, parallelism
├─ graph_specs()             creates/traces MiniMaxM2 below
├─ ep_comm_initializer       owns EP runtime setup
└─ model                     compiled engine Model

MiniMaxM2                    Python Module used while tracing
├─ embed_tokens              VocabParallelEmbedding
├─ rope                      MiniMaxM2RotaryEmbedding
├─ ep_manager                shared EPBatchManager
├─ layers[0…61]              MiniMaxM2TransformerBlock
│  ├─ self_attn / self_attn_shards[0…7]
│  │  ├─ q_proj, k_proj, v_proj, o_proj
│  │  ├─ q_norm[6144], k_norm[1024]
│  │  └─ rope, kv_params, n_heads, scale, layer_idx
│  ├─ input_layernorm / shards[0…7]
│  ├─ post_attention_layernorm / shards[0…7]
│  └─ mlp / mlp_shards[0…7]
│     ├─ gate.gate_score + correction bias
│     └─ experts[0…255] → each owns gate/up/down + scales
├─ norm / norm_shards[0…7]   separate final gamma
└─ lm_head                  ColumnParallelLinear

engine Model                 compiled program + retained resources
└─ execute(Buffer,…)        invokes MEF, host routines and GPU entries
```

Python `self` changes at every method call: in `MiniMaxM2.__call__`, it is the whole NN model; in attention it is one attention shard; in `SigmoidTopKRouter.__call__`, it is the gate object. None of these Python objects is passed whole to a Mojo GPU kernel. Source: [[model|class MiniMaxM2Model|wrapper]], [[block|class MiniMaxM2(Distributed|NN model]], [[attention|class MiniMaxM2Attention|attention]].

@@ load | Follow one expert weight from checkpoint to device use
```text
Safetensors file (mapped host bytes)
  model.layers.7.block_sparse_moe.experts.35.w1.weight
                     │ name adapter
                     ▼
state_dict["layers.7.mlp.experts.35.gate_proj.weight"]
  WeightData → host Buffer / backing data
                     │ Module.load_state_dict
                     ▼
Weight declaration: shape[1536,3072], dtypeFP8, shard owner rank1
                     │ during trace
                     ▼
mo.constant_external(name=...) → slice/placement/stack preparation
                     │ compiled INIT
                     ▼
rank1 device expert weights + FP32 scale tensor
                     │ grouped GEMM, expert_ids selects expert35
                     ▼
GPU loads the proper expert's weight tiles and block scales
```

The checkpoint data and Weight declaration are related by name. The external op is the graph's reference to that association. The later kernel receives device views/pointers. It does not open a safetensors file, perform a name lookup in a Python dictionary or receive an mmap object as a GPU argument.

Expert35 is local expert3 on rank1 under contiguous32-expert ownership. Layer7 expert35 and layer8 expert35 have different learned weights and full names. Source: [[weights|MINIMAX_M2_SAFETENSOR_MAP|name mapping]], [[model|nn_model.load_state_dict|load association]], [[moe_fp8|def _local_ep_compute|expert compute inputs]].

@@ ep-init | Weight memory, cache memory and EP buffers are separate
```text
GPU rank r
┌────────────────────────────────────────────────────────────┐
│ Model resources                                             │
│   vocabulary shard; attention replicas; 32 expert sets/layer │
│   gamma vectors; scales; positional coefficients            │
├────────────────────────────────────────────────────────────┤
│ KV-cache pool                                               │
│   persistent K,V for local requests across 62 layers         │
├────────────────────────────────────────────────────────────┤
│ EP communication                                            │
│   send/receive payloads, src_info, counters, offsets         │
├────────────────────────────────────────────────────────────┤
│ Invocation activations / scratch                            │
│   H, Q, attention output, routed rows, GEMM temporary        │
└────────────────────────────────────────────────────────────┘
                  GPU kernel launch
           ┌───────────────────────────────┐
           │ per-CTA shared memory         │
           │ thread registers / SM100 TMEM │
           └───────────────────────────────┘
```

Shared-memory staging is a small per-block working area. It is not where all expert weights reside. EP peer buffers live in device/peer-accessible memory and are managed by the communication runtime. Source: [[ep_manager|def ep_init|EP initialization]], [[gemm|shared_mem_bytes=smem_size|per-launch shared bytes]].

@@ trace-weights | Why add mo.constant_external, and what .to(device) means here
```text
Python Weight(name,shape,dtype,device)
    │ TensorValue(weight) asks for weight._mlir_value
    ▼
Graph.add_weight
    ├─ already registered → return compatible symbolic reference
    └─ first registration
       ├─ mo.constant_external → symbolic CPU tensor
       ├─ graph._weights[name] → declaration + tensor handle
       └─ .to(target device) → mo.transfer → symbolic GPU tensor

GraphSpec.weights[name] → actual Buffer       [runtime registry]
              │ compiler INIT lookup + preparation
              ▼
 device storage → later kernel operand      [runtime payload]
```

`align=1` says the loader supplies only that alignment guarantee for the external value. `alias=False` participates in external-tensor aliasing semantics. Neither number tells you how many bytes a GPU allocation contains. The dtype and shape determine the tensor footprint; planning determines the actual allocations/copies.

Changing graph IR result `%w_cpu` into a placed `%w_gpu` does not synchronously copy trained values in the Python tracing call. Source: [[l_graph|def add_weight|Graph.add_weight]], [[l_graph_transfer|def transfer_to|transfer_to]], [[l_mogg_mgp|LogicalResult MOGraphLowering::lower(MO::TransferOp|transfer lowering]].

@@ trace-embed | Why vocab-parallel embedding uses an allreduce
Take token ID25011 and hidden channel d=100.

```text
Rank   vocabulary interval     local index      partial[t,100]
 0         0…25007               masked          0
 1     25008…50015                 3              E[25011,100]
 2     50016…75023               masked          0
 …             …                   …             0
 7    175056…200063              masked          0

SUM across ranks → E[25011,100] on every rank
```

The safe index for a masked token is selected before gather, then its gathered values are zeroed. This prevents out-of-range reads. A token row's3072 channels are copied from its embedding vector; there is no multiplication against another vector. After the collective, DP splitting assigns complete request row ranges to attention ranks.

Source: [[embedding|def _per_device_call|mask/gather path]], [[embedding|return self.allreduce|collective]].

@@ trace-layer | One decoder block, with both residuals visible
```text
H[64,3072] ─────────────────────────────────────────┐
  │                                                │ first residual
  └→ RMSNorm(gamma_pre)                             │
       └→ QKV matmul + cache store                  │
            ├→ Q RMSNorm → partial RoPE             │
            └→ K cache RMSNorm → partial RoPE       │
                   └→ GQA with unchanged V          │
                        └→ O projection ───────────+→ H1
                                                     │
H1 ─────────────────────────────────────────────────┐│
  └→ RMSNorm(gamma_moe)                              ││ second residual
       └→ router → EP dispatch → experts → combine ─+→ H2
```

H and H1 remain live until their corresponding additions consume them. In-place reuse of their storage would be illegal while those residual users still need the original values. The compiler reasons about these lifetimes when planning activation buffers.

@@ trace-qkv | Wstack is tall in storage, wide after transpose
```text
STORED Wstack[8192,3072]                 LOGICAL Wstack.T[3072,8192]
              3072 input features                      output features
           ┌────────────────────┐       ┌──────────────┬──────┬──────┐
6144 Q rows│ WQ[6144,3072]       │       │   Q:6144     │K:1024│V:1024│
           ├────────────────────┤       │              │      │      │3072
1024 K rows│ WK[1024,3072]       │       │              │      │      │input
           ├────────────────────┤       └──────────────┴──────┴──────┘
1024 V rows│ WV[1024,3072]       │
           └────────────────────┘

X[64,3072] × Wstack.T[3072,8192]
          = [ Q[64,6144] | K[64,1024] | V[64,1024] ]
```

Why concatenate? All three projections use the same normalized X. Joining output-feature rows expresses their dot products together and permits a shared implementation. The operation is not `Q+K+V`. Output callbacks can route K/V into the cache while Q goes to its own result.

FP8 byte counts (scales excluded): Q18MiB +K3MiB +V3MiB =24MiB joined weights. X BF16 for64 tokens is384KiB. The conceptual joined BF16 output is1MiB if materialized; this API may use scratch plus a mapped epilogue rather than expose it as a graph output.

@@ trace-qnorm | Q normalization is across all 48 heads
For token t=5, let c=128h+d. Compute one statistic from6144 Q coordinates, then use the appropriate gamma coordinate for every head/channel.

```text
Q token5: [ head0:128 | head1:128 | … | head47:128 ]
          └────────────────6144 values──────────────┘
                              │
           mean_sq = Σ(c=0…6143) Q[5,c]² /6144
           inv_rms = 1/sqrt(mean_sq+0.000001)
                              │ shared scalar for this token
           Qhat[5,c] = Q[5,c] × inv_rms × gamma_Q[c]

head13,channel7 → c=13×128+7=1671 → gamma_Q[1671]
```

Another token has another statistic. This is RMSNorm, so there is no subtraction of the row mean. The selected cast/multiply order affects finite-precision results; the equation here states the real-valued normalization. Source: [[attention|def _apply_q_rms_norm|flatten and RMSNorm]].

@@ trace-knorm | K normalization accesses existing cache locations
```text
QKV epilogue writes current K → paged storage
           │
cache row for(token t, layer7): 8 heads ×128 =1024 values
           │ sum of squares across all 1024
           ▼
scale each coordinate by inv_rms and gamma_K[hk×128+d]
           │
write back the SAME logical K row
           │
partial RoPE rotates its first 64 channels per head
           │
attention reads the finished K
```

For head2/channel7, gamma index=263. The mean square still uses all 1024 values, not only head2. Prior cached positions were processed on earlier invocations; the current input rows describe the new entries to normalize. The device chain makes the in-place sequence explicit.

@@ trace-rope | Partial RoPE pairing and position: a numerical watch
For each head, only 64 channels are rotated. The first 32 pair with the next32. The remaining64 pass through.

```text
channel d:  0…31            32…63           64…127
            real half      imaginary half  unchanged
pair j:     x[j]        ↔  x[j+32]

ν_j = 5000000^(−2j/64)                 j=0…31
θ_j = position × ν_j
y[j]    = x[j] cosθ_j − x[j+32] sinθ_j
y[j+32] = x[j] sinθ_j + x[j+32] cosθ_j
y[d]    = x[d]                         d=64…127
```

For j=0, ν=1. At position0 rotation is identity. At position5 and illustrative pair(2,3), y0=2cos5−3sin5 and y32=2sin5+3cos5. Q and K use the same positional coefficients but their own vector values. V is not rotated.

The source's partial, non-interleaved branch explicitly uses a prefix. Some general comments in the shared implementation discuss a trailing/interleaved variant; the executed `has_nope_prefix` branch controls this MiniMax example. Source: [[rope|def _compute_inv_freqs|32 inverse frequencies]], [[qk_rope|comptime has_nope_prefix|prefix branch]], [[qk_rope|def rope_q_proj|Q pairing helper]].

@@ trace-attn | Why GQA has 48 query outputs but only 8 cached heads
```text
Q heads      KV head used       own softmax/output for each Q head
 0…5             0             O0,O1,O2,O3,O4,O5
 6…11            1             O6,…,O11
12…17            2             O12,…,O17   ← follow hq13
18…23            3             …
24…29            4
30…35            5
36…41            6
42…47            7

hq13: Q[64,128] × K_head2.T[128,64] → scores[64,64]
                               softmax along key positions
                      probabilities[64,64] × V_head2[64,128]
                                      → O_head13[64,128]
```

Sharing K/V does not make the six query heads equal. They have different Q vectors and therefore different scores. Causal token row5 can read positions0…5, not6…63. Source: [[attention|attn_out = flash_attention_ragged|causal call]], [[config|def calculate_attention_multiplier|1/sqrt128 scaling]].

@@ trace-router | Selection scores differ from combination weights
```text
hidden[3072] → Wgate[256,3072] → logits[256]
                                      │ sigmoid
                                      ▼
                              original scores s[e]
                              /                  \
                    s[e]+bias[e]                 s[e]
                         │                         │
                     select top8              gather selected scores
                         └──────── IDs ────────────┤
                                             normalize over 8
                                                  ▼
                                        weights[8], sum=1
```

A positive correction bias can help an expert enter the top8; that bias is not added to its mixture coefficient. This is why reading just the selection score gives the wrong final MoE math. One expert group means all 256 are considered together in this configuration.

Source: [[router|scores = ops.sigmoid|score computation]], [[router|return moe_router_group_limited|selection parameters]].

@@ trace-dispatch | Route one token to eight example experts
IDs below are illustrative, not outputs obtained from model inference.

```text
source=(rank3,token5)
slot   expert   destination rank   local expert
 0        2            0                 2
 1       35            1                 3
 2       68            2                 4
 3      101            3                 5
 4      134            4                 6
 5      167            5                 7
 6      200            6                 8
 7      233            7                 9

send token vector U[5,0:3072] + metadata/scales to these owners
expert weights already live on their owner; send activations, not weights
```

This chosen example happens to hit each rank once. General top8 IDs may hit one rank multiple times. Across the whole batch512×8=4096 assignments. Dividing by8 ranks gives512 average received rows/rank, and dividing by256 experts gives16 average rows/expert; routing can be highly uneven.

@@ trace-experts | Each selected expert is its own SwiGLU network
```text
U_e[m_e,3072]
  ├── × Wgate_e.T[3072,1536] → G[m_e,1536] → SiLU ──┐
  └── × Wup_e.T  [3072,1536] → Up[m_e,1536] ────────×→ Z[m_e,1536]
                                                        │
                                × Wdown_e.T[1536,3072] ─┘
                                                        ▼
                                               D_e[m_e,3072]

SiLU(g) = g/(1+exp(−g))
Z[t,j] = SiLU(G[t,j]) × Up[t,j]
D[t,d] = Σ(j=0…1535) Z[t,j] Wdown[d,j]
```

Joining gate/up rows gives Wgu[3072,3072], not a change to the equation. Packed rows for expert35 multiply expert35's matrices. Expert36 uses another segment and its own matrices. FP8 scales restore the intended numeric magnitude before accumulation; expert routing weights are applied at the later combine, not mistaken for quantization scales.

Source: [[moe_fp8|def _local_ep_compute|local expert compute]], [[strategy||quantization strategy]].

@@ trace-combine | All eight results contribute to the same output coordinate
Keep the token(rank3,row5) and one channel d fixed. Choose synthetic scores and expert outputs to see the weighted sum clearly.

```text
selected sigmoid score    .9  .8  .7  .6  .5  .4  .3  .2   sum=4.4
expert output at d         10  20  30  40  50  60  70  80
unnormalized product       9   16  21  24  25  24  21  16   sum=156

MoE[5,d] = 156/4.4 = 35.454545…
H2[5,d]  = H1[5,d] +35.454545…
```

There are3072 independent such coordinate sums per token. Each term is already a complete expert-network result. This reduction is along the8 routes; it is not the3072-term inner product inside a GEMM. Floating-point kernels can round differently from this exact arithmetic illustration.

@@ trace-tail | Why gather happens twice near the end
```text
GPU0 local H[64,3072] → select last row63 → [1,3072] ─┐
GPU1 local H[64,3072] → select last row63 → [1,3072] ─┤
                         …                         ├→ allgather rows
GPU7 local H[64,3072] → select last row63 → [1,3072] ─┘
                                                      [8,3072] per GPU
                                                            │ final norm
          ┌───────────────────────────────┬─────────────────┘
          ▼                               ▼                  …
GPU0 head → [8,25008]         GPU1 head → [8,25008]             GPU7
          └───────────────────────────────┴───────────────────┘
                               allgather columns
                                    [8,200064]
```

First gather selects token rows; first allgather collects different requests. Head allgather joins different vocabulary ranges for the same8 requests. These axes and purposes are different. Source: [[block|last_token_per_dev =|tail]], [[l_linear|return ops.allgather(linear_outs|head column allgather]].

@@ compile-entry | What graph structure does the compiler receive?
The graph combines tensor data edges with side-effect/device chains. Not every edge is a Python call, so this reader is explicitly a lifecycle, call and dependency tree.

```text
tokens ─→ embedding/mask ─→ collective ─→ DP split ─→ H per rank
                                                  │
weight registry ─→ constants/transfers ────────────┤
cache leaves ─────────── mutable side effects ─────┤
EP buffers ───────────── communication effects ────┤
                                                  ▼
           [norm → QKV → Q/K norm → RoPE → GQA → O → residual
                   → norm → router → EP/experts/combine → residual] ×62
                                                  │
                               gather → norm → head → logits
```

Shapes constrain each node. Device references constrain placement. Chains order effects on shared buffers. The compiler can transform the representation while preserving this observable computation.

@@ compile-mo | RMO result and MO result can have the same shape
```text
before: X[64,6144], WO.T[6144,3072]
                    │
                rmo.matmul → %old : [64,3072] → residual add

after:  X[64,6144], WO.T[6144,3072]
                    │
                 mo.matmul → %new : [64,3072] → residual add
```

Both result types describe64×3072 values. `%old` and `%new` are different SSA/IR handles because different operations define them. Replacing uses updates the residual add to consume `%new`. The transformation neither copies an activation matrix nor invokes a GPU matmul during compilation.

RMO supports general rank/broadcast cases. Once this case has 2D operands, the specific MO operation can represent it. Source: [[l_q_rmo_legalize||RMO legalization]].

@@ compile-map | Same computation, increasingly concrete representation
```text
MO     H2 = H1 + MoE_out                   [T,3072] tensor math
         ↓
MAP    for(t,d): load H1[t,d], MoE_out[t,d]; add; output accessor
         ↓
MOGG   typed callable, captured input views and store callback
         ↓
MGP    output storage + shapes + contexts + dependency/lifetime program
         ↓
MEF    ready host routine → selected kernel → device stores H2
```

MAP exposes how output coordinates access inputs, allowing compatible computation to move into a prologue/epilogue. It cannot legally drop residual H1 or read MoE output before combine is ready. A custom EP operation carries more than elementwise math: it also carries cross-device effects.

@@ compile-mogg | The kernel ABI replaces the Python object graph
```text
Python attention shard
  self.q_proj, self.k_proj, self.q_norm, self.rope, self.kv_params
                           │ tracing and lowering
                           ▼
Mojo adapter arguments
  Q output view             pointer + shape/layout + dtype
  X / W / scales            typed input views
  KV block views            mutable storage + cache metadata
  offsets / layer / freqs    typed inputs and specialization settings
  DeviceContext             target and stream services
```

Capturing a view in a callback retains access information, not a copy of the full tensor. MOGG's conformance step makes these argument contracts agree. A plain InputTensor accepts direct reads; a fused-accessor contract can call an input/output function. Available fusion follows the actual adapter signature.

@@ compile-mgp | Tensor bytes, allocations and memory reuse
```text
Tensor                                      logical footprint
local H[64,3072], BF16                         384 KiB
Q[64,6144], BF16                               768 KiB
current K[64,1024], BF16                       128 KiB
current V[64,1024], BF16                       128 KiB
conceptual QKV[64,8192], BF16                 1,024 KiB
one expert gate/up Wgu[3072,3072], FP8            9 MiB
one expert down Wdown[3072,1536], FP8           4.5 MiB
one expert's three matrices, FP8              13.5 MiB
32 local experts ×62 blocks, FP8              26.15625 GiB
```

Last line is weight values only: no scales, attention weights, embeddings, KV, workspace or communication. It is not the model's total GPU-memory requirement. Logical activation sizes also do not imply a separate fresh allocation at every op; views, fusion and reuse can reduce allocations.

For an expert weight block128×128, one FP32 scale adds4 bytes per block. A gate/up scale grid[24,24] contains576 values. Down scale grid[24,12] contains288. Quantization and layout preparation can introduce additional storage.

@@ compile-code | Host compilation, GPU compilation and launch are different events
```text
Graph compilation process (CPU)
  build IR → fuse/legalize → emit Mojo wrapper → specialize/jit
                            │
                    ┌───────┴─────────┐
                    ▼                 ▼
               host routine      GPU entry/resources
                    │                 │
                    └────── MEF ──────┘

Later model.execute
  ready host routine → DeviceContext.enqueue → GPU executes entry
```

The host routine may choose a branch based on runtime sizes. The GPU entry performs loads, arithmetic, synchronization and stores. A source dispatcher with several branches is not evidence that all its kernels run in every invocation.

@@ compile-mef | How AsyncRT makes a dependency graph runnable
```text
Primitive P: QKV host routine
    depends on ready X, weights, cache metadata, context
           │ schedules device work and exposes dependencies
           ▼
Primitive K: K norm
           ▼
Primitive R: Q/K RoPE
           ▼
Primitive A: attention reads final Q/K/V

Independent rank work can proceed when its inputs are ready.
Cross-device EP dispatch/combine retain their protocol dependencies.
```

An AsyncValue can hold a pending/ready/error state; a chain models side effects without tensor payload. A waiting worker need not spin or block synchronously after every operation. The executable registers readiness/dependencies and runs eligible work. Source: [[l_async||AsyncValue]], [[l_invokable||MEF invocation]], GEX Overview's AsyncRT/MEF/DeviceContext discussion.

@@ init-ready | Initialization finishes the data path promised by tracing
```text
TRACE                    COMPILE                       INIT
Weight.to(GPU r) ─────→ storage/copy primitive ─────→ GPU buffer with values
concat Q/K/V ────────→ invariant preparation ─────→ reusable joined Wstack
frequency math ─────→ constant/invariant work ───→ prepared coefficients

EXECUTE
kernel X/W views point to initialized resources + current activations
```

Exact hoisting and allocation outcomes require the compiled IR/runtime trace. The source establishes available transformations and runtime contracts. This distinction is why the page marks preparation as eligible instead of asserting every concat became one allocation.

@@ execute | Actor-complete invocation timeline
```text
CPU pipeline       Native engine / MEF       DeviceContext/stream       GPU
     │                     │                        │                   │
     ├─ execute(Buffers) ──→│                        │                   │
     │                     ├─ ready host routine ──→│                   │
     │                     │                        ├─ enqueue(kernel) →│
     │                     │                        │      loads/math/stores
     │                     │                        │← ordered completion
     │                     ├─ next dependent work ─→│                   │
     │                     │                        ├─ … ──────────────→│
     │                     │                        │                   │
     ├─ request host result│                        ├─ D2H copy ───────→│
     │← host-ready IDs ────┤                        │                   │
     └─ detokenize         │                        │                   │
```

One kernel's completed stores need not immediately become CPU-visible output. GPU consumers can continue reading them on device. Host reads synchronize with the requested result's readiness, not with an invented CPU barrier after every tensor operation.

@@ gpu-pre | What threads cooperate on during RMSNorm
```text
token row t, width3072
thread0: x[c0],x[c0+stride],… → partial sum of squares
thread1: x[c1],x[c1+stride],… → partial sum of squares
   …
                  partial sums
                       │ reduction within warp / across warps as selected
                       ▼
                mean_sq → inv_rms
                       │ available to output work
thread group stores y[c] = normalized x[c] × gamma[c]
```

Traversal/packing decisions belong to the rowwise implementation. The diagram explains the cooperation without claiming that one particular block size is universal. Each block's shared staging belongs to that block; gamma and input rows remain global tensors read by the kernel.

@@ gpu-qkv | “Fused” API and the FP8 scratch/store implementation
```text
X + Wstack + scales
        │ blockwise scaled FP8 GEMM
        ▼
scratch[64,8192] on device     ← common path allocates an output buffer
        │ elementwise mapped epilogue
        ├─ col0…6143     → Q[64,6144]
        ├─ col6144…7167  → K cache[layer,request,p,head,d]
        └─ col7168…8191  → V cache[layer,request,p,head,d]
```

The graph sees one fused QKV/cache operation. The selected FP8 common helper can launch a matmul then apply its mapped epilogue. Calling it fused describes the API and output behavior; it is not proof of a single GPU kernel or absence of scratch memory.

Source: [[qkv_kernel|def _matmul_blockwise_scaled_fp8_common|temporary buffer and matmul]], [[qkv_kernel|def _store_fused_qkv_element|output/cache mapping]].

@@ gpu-knorm | A KV view is a description of locations in a pool
Illustrative page sizeP=16; this is not a claim about the recipe's configured page size. Let request R0's logical page3 map to physical page91.

```text
cache_pos=53 → logical_page=53//16=3, slot=53%16=5
page_table[R0,3]=91

KV pool (one conceptual addressing view)
 layer7
   ├─ K selector0 → physical page91 → slot5 → head2 → dim7
   └─ V selector1 → physical page91 → slot5 → head2 → dim7
```

K and V views use the same underlying pool plus different selector/stride information. Constructing those views does not allocate a second pool. The physical layout/order may differ from this conceptual drawing; source layout/strides determine byte addresses. BF16 K or V current row is8×128×2=2048 bytes. Both together across 62 layers are248KiB per cached token, before pool overhead and any alternate cache dtype.

@@ gpu-rope | Work domain and threads are separate numbers
```text
semantic callback domain = [64 token rows,56 heads,128 channels]
                          =458752 scalar coordinate positions

if illustrative SIMD width W=8:
    callback groups =458752/8 =57344

GPU backend chooses grid/block and may use grid-stride traversal.
Those57344 callback groups do not imply57344 simultaneously resident threads.
```

Q-head callbacks read Q and write Q output. K-head callbacks load/store cache entries and skip the unchanged suffix. The callback name is `rope_fn`; the enqueued kernel belongs to the selected elementwise backend. It is incorrect to report `rope_fn` alone as a universal concrete launch symbol/grid.

Source: [[qk_rope|var launch_shape|launch domain]], [[elementwise_gpu||GPU elementwise traversal implementations]].

@@ gpu-attn | How key chunks give the same softmax result
For one query vector, process visible keys in tiles while retaining three quantities: running max m, sum l and weighted numerator o. Exact real-valued equations:

```text
initial: m=−∞, l=0, o[d]=0
new score tile s[p]:
    m_new = max(m, max(s))
    α     = exp(m−m_new)
    p[p]  = exp(s[p]−m_new)
    l_new = α·l + Σ p[p]
    o_new = α·o + Σ p[p]·V[p,:]
finish: output[:] = o[:]/l
```

Mask future positions before exponentiation. This lets successive K/V tiles contribute to one globally normalized result without storing all scores. The rescaling α is essential: summing independently normalized tile outputs would be wrong. GPU kernels use equivalent exp2/scaling forms, mixed precision and target-specific fragment layouts.

For prefill row5 only 6 keys are visible. For decode after 64 prefix tokens the one new query sees65 keys. GQA shares the K/V tiles across related query heads, but each head/query retains its own m,l,o.

@@ gpu-router | Concrete launch from the selected single-group source
The Python function is named `moe_router_group_limited`, but its `n_groups==1` branch emits `mo.moe.single.group.router`. That selects another adapter and GPU kernel.

```text
num_tokens=64, experts=256, top_k=8
tokens_per_block=4
grid_dim=(ceil(64/4),1,1)=(16,1,1)
block_dim=(4×32,1,1)=(128,1,1)

block1
  warp0 → token4      warp1 → token5
  warp2 → token6      warp3 → token7

for token5, lane l loads eight expert scores:
    4l…4l+3       and       128+4l…131+4l
lane0: 0…3,128…131; lane31:124…127,252…255
32 lanes ×8 candidates/lane =256 candidates
```

Each lane sorts its eight candidates. Eight rounds select the warp's largest corrected score, breaking ties toward the lower expert ID, and remove that winner. The original scores are kept separately. Lanes0…7 receive the winners' original scores, normalize them and store selected IDs/weights. Four token warps do not mix their reductions.

Source: [[l_kernels|if n_groups == 1:|Python branch]], [[router_gpu|comptime tokens_per_block = 4|launch geometry]], [[router_gpu|def single_group_router_kernel|GPU body]]. These are source-derived launch parameters, not a profiler measurement.

@@ gpu-dispatch | What synchronizes eight GPUs?
```text
Sender rank3                                Receiver rank1
read route to expert35
reserve / choose communication slot
write token payload + metadata ───────────→ peer receive storage
publish readiness/count     ──────────────→ readiness observed
                                            │ ordered payload read
                                            ▼
                                      expert35 packed input rows
                                            │ offsets ready
                                            ▼
                                      grouped GEMM can consume
```

A CUDA block barrier only coordinates threads in that block. It cannot make remote GPU writes complete. EP uses its communication protocol's counters/signals and memory ordering for that. Within each communication CTA, local barriers coordinate its own threads. Compiler/stream dependencies connect completed dispatch outputs to local GEMM.

Source: [[ep_gpu|def dispatch_kernel|fused dispatch]], [[ep_gpu|def dispatch_wait_kernel|receive/offset work]], [[ep_host|def ep_fused_dispatch_kernel_api|host launch]].

@@ gpu-gemm | B200 persistent CTAs are not A100 four-warp tiles
```text
grid:148 persistent CTAs  ← source B200.sm_count
one CTA:224 threads =7 warps
┌─────────┬─────────┬───────────┬──────────────────────────┐
│ TMA     │ MMA     │ scheduler │ 4 epilogue warps         │
│ loads   │ tcgen05 │ reserved  │ TMEM→convert→store       │
└─────────┴─────────┴───────────┴──────────────────────────┘
                    repeat for assigned expert/output tiles

example work identity: (expert35, m_tile0, n_tile2)
    A rows from expert35's offset segment
    B columns/output features for n_tile2, expert35 only
    traverse all required K chunks
    finish that output tile; each active role advances its tile iterator
```

MMA shape(64,128,32) is selected in this FP8 dispatcher. Do not confuse it with the full grid, total output or guaranteed instruction count. MatmulConfig derives further tile/stage settings. The 148 CTAs persist over work; they do not mean only 148 output tiles exist. The launcher reserves a scheduler warp, while the current active load/MMA/epilogue loops each use TileScheduler and fetch_next_work(). All roles must advance through matching work identities.

Scale-row alignment guard can select a fallback before this launch. Source: [[gemm|comptime umma_shape|MMA shape]], [[gemm|B200.sm_count|persistent grid]], [[gemm|block_dim=(32 * 7)|roles/thread count]].

@@ gpu-gemm | Pipeline slots, phase bits, shared memory and TMEM
```text
global A/B/scales
     │ TMA producer obtains an EMPTY stage
     ▼
shared slot0   slot1   slot2 … slot(S−1)    (ring)
     │ publish FULL with transaction/barrier state
     ▼
MMA consumer waits → issues Tensor Core work → releases stage
     │
     ▼
TMEM accumulation stages
     │ completed accumulator ready
     ▼
epilogue warps read/convert/store → release accumulator stage
```

For S stages, logical chunk j commonly maps to a reusable slot j%S with an associated phase. Stage0 used by chunk0 and later chunkS is the same storage at different times. A phase bit distinguishes successive uses. A producer cannot overwrite operands still being consumed. A consumer cannot read a stage until its transfer/barrier condition is satisfied.

Shared-memory bytes are computed from staging, scales, output tiles and barriers. They are not the full expert matrix sizes. `external_memory` accesses a launch-provided dynamic shared region; it does not allocate a full independent copy per thread. TMEM is SM100 Tensor Memory used for tensor-core accumulators in this implementation.

Source: [[gemm|var load_mma_pipeline|producer/consumer pipeline]], [[tma_state|struct PipelineState|phase/index state]], [[pipeline|struct ProducerConsumerPipeline|barrier protocol]].

@@ gpu-silu | Three different kinds of scaling in this layer
```text
RMSNorm gamma          learned per-channel factor before attention/MoE
FP8 quant scale        reconstruct magnitude of quantized input/weight blocks
router mixture weight coefficient multiplying a completed expert output
```

For gate/up, SiLU(g)=g×sigmoid(g). `z=SiLU(g)×up` is calculated before preparing the down-projection quantized inputs. A dynamic scale describes z's numeric range, not an expert's routing probability. Source: [[strategy||FP8 strategy calls]], [[strategy|def fused_silu_quantize|FP8 activation/quantization path]], [[quant_gpu|struct _QuantizeFp8Kernel|generated-reader quantization kernel]].

@@ gpu-combine | Where the eight private expert results are added
```text
expert2 output for(rank3,t5,slot0) ── ×w0 ─┐
expert35 output for(rank3,t5,slot1) ─ ×w1 ─┤
                       …                 ├─ SUM by channel → MoE[5,:]
expert233 output for(rank3,t5,slot7) ─×w7 ─┘
```

Every expert already accumulated its internal GEMM dot products before this point. EP combine performs a separate eight-term reduction for each hidden channel. The source-rank/token/slot identity survives dispatch so the reduction does not accidentally mix different tokens or selected routes. Source: [[ep_gpu|def combine_kernel|combine entry]], [[ep_gpu|def combine_wait_kernel|wait/reduction entry]].

@@ gpu-tail | Model output is logits, not text
```text
last hidden[8,3072]
    → final norm
    → vocab shard GEMMs + allgather
    → logits[8,200064] FP32 on device
    → sampler chooses one vocabulary ID per request
    → selected IDs copied/read on CPU
    → tokenizer decoding → text fragments
```

For the illustrated batch, FP32 logits contain8×200064×4=6,402,048 bytes, or6.10546875MiB. Returning selected IDs need not copy this whole matrix to the CPU. Sampling options and APIs determine which outputs are transferred.

@@ check-shapes | Prefill versus the next decode
```text
                                           PREFILL           NEXT DECODE
requests                                       8                   8
tokens/request                                64                   1
global token rows                            512                   8
local DP rows                                 64                   1
prefix length before invocation                0                  64
new Q rows per local rank                     64                   1
keys visible to final query                   64                  65
expert assignments globally                 4096                  64
last-token vectors for head                    8                   8
```

Hidden widths, heads, experts and weights are unchanged. Runtime row counts and sequence lengths can change dispatch choices. The compiled graph's symbolic dimensions allow this variation subject to its validated shape/cache contracts.

@@ branches | Selected path versus alternatives
The selected explanation follows DP attention + EP MoE with the FP8 recipe. Source guards remain visible so the reader does not confuse a valid alternative with an operation that always executes.

```text
parallel mode
├─ DP_EP [this lesson] → local attention/residuals; expert communication
├─ TP_EP              → shard attention; combine Q/K statistics; EP
└─ TP_TP              → shard attention and expert intermediate features

quantized expert implementation
├─ FP8 [this lesson]  → grouped gate/up → SiLU/quantize → grouped down
├─ NVFP4 / MX…        → different layouts/scales/specialized paths
└─ fused mega-FFN     → only when readiness/format/feature guards allow it
```

Checkpoint config fields alone do not prove a runtime feature is active. In particular, listing MTP modules does not mean this standard MAX decoder uses them. Source: [[block|def _select_parallelism_mode|mode selection]], [[ep_forward|if batch_mgr.config.fused_moe_ready|guarded fused branch]], [[weights|skip_prefixes|skip additional checkpoint layers]].

@@ measure | Measurements that would settle the remaining implementation choices
The useful next evidence is the actual compiled graph and profiler trace for this recipe: exact target-specific QKV/attention entries, fusion decisions, workspace reuse, received expert counts, communication time and occupancy. This document does not manufacture those measurements from generic CUDA formulas.

Source links record file hashes and the inspected MAX revision. The browser/arithmetic validation for this reader is CPU-RUN evidence; it is independent of GPU model correctness/performance testing.
