@@ orientation | How to read this expanded tree
The lifecycle tree keeps the MiniMax example beside the actual source. A callee expands into its meaningful assignments, calls, loops, guards and returns. Source links open the complete file at the exact line. Function signatures, docstrings and import lists are not pasted into the tree.

```text
conceptual call
├─ example / ownership / tensor dimensions
├─ Comments: diagram and watched variables
└─ expanded implementation
   ├─ Guard: selected / alternative condition
   │  └─ Set / derive → nested call → synchronize → store
   └─ Return to its caller
```

Source alternatives remain visibly guarded. A Python step under GRAPH TRACE records IR; the same-looking arithmetic under a GPU entry computes runtime values. An enqueue under a Mojo host routine submits GPU work. Following a callback definition explains what runs when the traversal invokes it; defining the callback alone does not execute it.

The fixed example is eight B200 ranks, DP attention, EP MoE, 62 layers, FP8 weight paths and BF16 activation/cache illustrations. Actual optional fusions, allocator reuse and dispatch choices require compiled/runtime evidence.

@@ object-modules | Object identity, checkpoint identity and device identity
```text
MiniMaxM2Model                    Python pipeline/engine owner
├─ state_dict[name] ────────────► WeightData.data: host Buffer
├─ graph_specs()
│  └─ MiniMaxM2                  Python graph-building Module
│     ├─ embed_tokens
│     ├─ layers[7]
│     │  ├─ self_attn            Q/K/V/O Linear + Q/K gamma
│     │  ├─ input_layernorm      pre-attention gamma
│     │  ├─ post_attention_layernorm
│     │  └─ mlp                  router + 256 expert declarations
│     │     └─ experts[35]       gate/up/down + scales
│     ├─ norm                   final gamma
│     └─ lm_head                untied vocabulary weight
└─ model                        compiled engine Model
   └─ executable resources     prepared device buffers / code

Base declaration name → shard declaration/view → compiled resource
Python self            → graph TensorValue     → runtime tensor view
```

The first `self` in MiniMaxM2Model is not the `self` in MiniMaxM2Attention. Each method uses its own receiver. A Mojo callback later captures pointers/layouts/metadata rather than receiving any of those Python instances.

The adapted model state dictionary can hold WeightData wrappers. Module.load_state_dict validates each wrapper and stores its underlying Buffer in `_weight_values[full_weight_name]`. Module.state_dict then supplies the concrete buffer registry to GraphSpec; `raw_state_dict()` instead supplies Weight declarations.

@@ load-file-map | One expert weight keeps its identity across four representations
```text
checkpoint file mapping
  data section + tensor offset
          │
          ▼
host Buffer[1536,3072] FP8        scale Buffer[12,24] FP32
          │                                │
          └──── adapted names ──────────────┘
layers.7.mlp.experts.35.gate_proj.{weight,weight_scale}
          │ registry
          ▼
mo.constant_external(name,shape,dtype)
          │ placement / sharding / INIT
          ▼
rank1's expert3 device weight + device scale views
          │ grouped GEMM chooses expert ID / row segment
          ▼
kernel global load / TMA → shared tile → scaled MMA contribution
```

4.5 MiB is this expert's FP8 gate value payload. It is not the amount allocated for one shared-memory tile, and it is not the full expert network. Gate, up and down each have their own learned values. Quantization scales and any packing/alignment add separate storage.

@@ compiler-rmo-detail | Same shape, different IR result identities
```text
before legalize:
  X ──┐
      ├─ rmo.matmul ── %old:[M,N] ── consumers
 WT ──┘

after legalize:
  X ──┐
      ├─ mo.matmul  ── %new:[M,N] ── reconnected consumers
 WT ──┘

%old ≠ %new as SSA handles
type(%old) = type(%new) in this legal 2-D case
runtime mathematical result is required to be preserved
```

An IR replacement edits the program. A GPU copy transfers bytes. They are different actions even when both are described informally as “moving a tensor.” The replacement does not launch a matrix product while the compiler visits the operation.

@@ compiler-accessors | Coordinate callbacks retain the important tensor relationships
```text
gather output(t,d)     → embedding[local_id[t],d]
norm input(t,d)        → hidden[t,d]
K norm input(t,c)      → cache[page(t),slot(t),c//128,c%128]
QKV output(t,c,v)      → Q[t,c] OR K/V cache location
SiLU input(t,j)        → silu(G[t,j]) × Up[t,j]
```

The callback's coordinates are logical tensor coordinates. A launcher separately maps blocks/warps/threads/SIMD groups onto those coordinates. A fused reader can compute a pointwise expression only when the selected kernel ABI allows it. Plain-input and fused-output contracts are not interchangeable.

@@ compiler-storage-detail | Liveness explains why residuals survive across kernels
```text
H0 ───┬─ pre-norm → QKV → Q/K norm → RoPE → GQA → WO ─┐
      └───────────────────────────────────────────────+→ H1
                                                     │
H1 ───┬─ post-norm → router → dispatch → experts → combine ─┐
      └───────────────────────────────────────────────────+→ H2

H0 can be released/reused after its residual add if no other user remains.
H1 must stay live until the MoE residual add completes.
Weights / KV pool / EP buffers have longer lifetimes than these temporaries.
```

In-place concatenation, invariant motion and buffer reuse depend on these use/lifetime constraints. A logical TensorValue is not necessarily a fresh independent GPU allocation. The compiler must still preserve every live residual and every required ordering edge.

@@ compiler-mef-detail | Actors from request submission to device completion
```text
Pipeline CPU       Native invocation        Mojo host adapter          GPU
    │ execute(inputs)    │                         │                    │
    ├───────────────────►│                         │                    │
    │                    │ wait required operands │                    │
    │                    ├────────────────────────►│                    │
    │                    │                         │ enqueue(kernel)    │
    │                    │                         ├───────────────────►│
    │                    │                         │ return submission  │
    │                    │                         │          loads/MMA/stores
    │                    │ readiness / stream completion ◄─────────────┤
    │                    │ next dependent work                          │
    │ decoder logits ready                                              │
    │ sampling → selected-ID transfer/read → detokenization              │
```

The dependency program can expose independent ready work. This diagram establishes ownership and causality; it does not claim a measured timeline or one CPU synchronization after each GPU operation.

@@ gpu-rope-detail | Q/K head indexing with the actual MiniMax widths
```text
callback head_idx:   0 … 47       48 … 55
                    Q heads      K heads 0 … 7

Q head13 prefix pairs:
  local channels (0,32), (1,33), …, (31,63)
  global Q channels (1664,1696), …, (1695,1727)
  suffix1728 … 1791 unchanged

K head2 prefix pairs:
  local channels (0,32), …, (31,63)
  flattened K channels (256,288), …, (287,319)
  suffix320 … 383 stays unchanged in cache
```

The callback's K head range is shifted by num_q_heads before cache access. Q and K use the same coefficient row for the same token position. The normalized Q/K values differ, so their rotated outputs differ even with identical cosine/sine coefficients.

@@ gpu-embedding-detail | Token row, weight row and device owner are three different coordinates
```text
input token_ids[197] = 25011
                      │
vocabulary rank1 owns [25008,50016): local_id = 25011-25008 = 3
                      │
GPU gather callback for output (197,d)
  indices_fn([197])  → 3
  input_fn([3,d])    → this rank's embedding weight[3,d]
  output_fn([197,d]) → partial embedding output[197,d]

vocabulary rank0   rank1       ranks2…7
        0          value         0
        └────────────┼───────────┘
               SUM allreduce
                     │
       replicated embedding[197,d] on every rank
                     │
       DP rank3 selects global rows192…255
                     └── local hidden[5,d] for request3
```

The gather chooses a learned row and copies its channels. It has no reduction over 3072 input features. The later allreduce combines shard contributions; it does not add embedding rows belonging to different token IDs. Each request's row stays identifiable throughout this path.

SOURCE · [[gather_gpu|var data_index = indices_fn[1](indices_index)|load the selected row index]] · [[gather_gpu|var data = input_fn[simd_width|load its channel values]] · [[elementwise_gpu|struct _GridStrideKernel|callback traversal entry]].

@@ gpu-online-softmax-detail | Correct old contributions when a new tile raises the maximum
```text
old state: m, l, o[d]
new score tile: s[...], values V[...,d]

m_new = max(m, max(s))
alpha = exp(m - m_new)
p     = exp(s - m_new)
l_new = alpha*l    + sum(p)
o_new = alpha*o[d] + sum(p*V[:,d])

final result[d] = o_new/l_new after the last visible tile
```

For query token5 in prefix-free prefill, only keys0…5 are visible. A kernel may load a wider tile, but its causal mask makes later keys contribute zero. The CPU arithmetic test compares tiled and direct softmax for an illustrative six-key row.

@@ gpu-gemm-pipeline-detail | One output tile, all K chunks, reusable shared slots
```text
output work identity: (expert35, m_tile0, n_tile2)
rows0…63, output columns256…383

chunk0   features   0…127 ─┐
chunk1   features 128…255  │ each contributes to the SAME [64,128] tile
...                       ├─ TMEM accumulators retain running sums
chunk23  features2944…3071 ┘

input ring (illustrative S=3):
chunk0 → slot0, generation0
chunk1 → slot1, generation0
chunk2 → slot2, generation0
chunk3 → slot0, generation1  ← only after old slot0 consumers release it

producer: EMPTY wait → TMA input/scales → FULL signal
consumer: FULL wait  → tensor-core update → EMPTY signal
```

The selected kernel computes its actual stage count from available shared memory. Three slots here illustrate wraparound; they are not a measured configuration. Slots hold input chunks, while TMEM holds the running output accumulators. Reusing an input slot does not reset the output sum.

@@ r-gemm-device | Read the shared pointers as regions of one CTA allocation
```text
launch shared_mem_bytes reserves ONE dynamic shared region per CTA
external_memory() returns its base to every participating thread

base_ptr_smem
  ├─ a_smem_base        A stages: S × (64×128) FP8 values
  ├─ b_smem_base        B stages: S × (128×128) FP8 values
  ├─ c_smem_base        output staging, with the output dtype
  ├─ a_scales_smem_base A scale stages: S × 64 FP32 values
  ├─ load_mma_mbar_ptr  empty/full barrier pairs for the S input slots
  └─ later regions     output/CLC barriers, response and TMEM-address data

Input slot j includes A_stage[j], B_stage[j], scale_stage[j]
and the matching barriers. These regions need not be adjacent in memory.

slot0: A0/B0/scales0 → consume → release → A3/B3/scales3  (if S=3)
                        │
                        └─ the output sum stays in TMEM across K chunks
```

Watch `a_smem_size`, `b_smem_size`, `c_smem_size` and `a_scales_smem_size`. Pointer offsets first count elements of the pointer's current type; the subsequent `unsafe_bitcast` changes how the next region is addressed. Treating every offset as a byte count gives the wrong layout. No thread allocates a private copy of these complete shared matrices.

For this FP8 block tile, the input-stage budget is `8192 + 16384 + 256 + 16 = 24848` bytes. The last 16 bytes are two 8-byte input-pipeline barriers, not another tensor tile. Output staging and later bookkeeping are additional regions. The host derives S after reserving those regions; it does not infer S from 148 SMs.

SOURCE · [[gemm|var base_ptr_smem = external_memory|shared base and typed offsets]] · [[gemm|var load_mma_pipeline = ProducerConsumerPipeline|input-slot ownership pipeline]].

@@ r-attention-kernel | Different warps perform different parts of one attention tile
```text
SM100MHA2Q._kernel_impl role split, when this body is chosen:

warp IDs     steady-state work
0…7          score masking / maxima / exponentials / row sums
8…11         correct the accumulated output as row maxima change
12           issue QKᵀ and P×V tensor-core operations
13           load Q and paged K/V into shared input staging
14…15        no matrix/softmax role in this body

load warp13 ── ready input ──► MMA warp12 ── scores ──► softmax warps
                                  ▲                         │
                                  └──── staged P weights ───┘
                                  │ P×V partial numerator
                                  ▼
                           correction / final normalization / store

Before this split:
  warp0 initializes barriers; warp1 allocates TMEM;
  warp2 prefetches descriptors; CTA/cluster synchronization publishes setup.
```

All lanes still execute their branch of the same GPU entry. A warp role is an assignment of work to 32 threads; it is not a separate host enqueue. The producer/consumer barriers order the shared/TMEM handoffs while those roles progress independently.

`num_q` in this family means Q subtiles, not MiniMax's 48 query heads. The dispatcher and entry can choose a one-Q body, a two-Q body, or a guarded partition route. This diagram explains the expanded `_kernel_impl`; it is not a claim that every request reaches the two-Q path. Keep the source guards visible when following the 64-token example.

For query head13/token5, the mathematical row still has visible keys0…5 from KV head2. The tile can include more storage coordinates; causal masking removes future positions before they contribute to the result.

SOURCE · [[sm100_attention_body|if warp_idx < 8:|softmax roles]] · [[sm100_attention_body|elif warp_idx < 12:|correction roles]] · [[sm100_attention_body|if warp_idx == 13:|load role]] · [[sm100_attention_body|elif warp_idx == 12:|MMA role]].

@@ r-attention-mma | Follow scores and partial numerators without confusing them with final probabilities
```text
one query/head row, processing visible keys tile by tile

QKᵀ             → s[p] = dot(Q,K[p]) / sqrt(128)
mask + max      → new running maximum m
exponentials    → Ptile[p] = exp(s[p] - m)
Ptile × Vtile   → contribution to the output NUMERATOR
correction      → rescale earlier numerator/sum when m increases
last tile       → numerator[d] / running_sum = attention output[d]
```

The staged exponentials need not sum to one for each tile. Normalizing each tile separately and then adding its result would change the answer. The running denominator and maximum let many key tiles produce the same result as one softmax over all visible keys. `fa4_mma` performs matrix operations on the supplied staged weights; softmax/correction helpers maintain the normalization state.

@@ gpu-dispatch-detail | Block synchronization and peer synchronization solve different problems
```text
inside one CTA:
  loading threads ── barrier / named barrier ── consuming threads

across GPUs:
  source payload stores
       ↓ publication fence / ordering protocol
  completion signal
       ↓ receiving wait / acquire protocol
  destination consumes peer payload
```

A CTA barrier cannot synchronize a CTA on another GPU. A flag is only useful if its publication and consumption order the payload correctly. The source expands `_publish_peer_stores`, `_acquire_wait` and dispatch/combine helpers beneath their actual callers.

@@ gpu-combine-detail | Where the eight expert results are added
```text
origin: rank3 / token5 / coordinate d

expert2   → route0 → weight0 × result0[d] ─┐
expert35  → route1 → weight1 × result1[d]  │
...                                      ├─ sum8 → MoE[5,d]
expert233 → route7 → weight7 × result7[d] ─┘
                                                │
retained H1[5,d] ────────────────────────────────+→ H2[5,d]
```

This sum happens after the individual expert networks return their outputs. The private dot-product accumulators inside an expert GEMM compute one expert's output first. They are not directly merged across all GPUs' threads to implement the mixture.
