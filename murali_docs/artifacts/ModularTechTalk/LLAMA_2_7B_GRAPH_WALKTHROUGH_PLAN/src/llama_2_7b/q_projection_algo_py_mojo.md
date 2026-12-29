<p class="q-scope"><strong>SOURCE</strong> · One device, Llama 2 7B dimensions, ordinary unquantized BF16 route. Source excerpts are copied from the checked repository. Section 04a uses an illustrative generic NVIDIA configuration; no GPU dispatch, timing or occupancy was measured.</p>

<nav class="q-nav" aria-label="Implementation sections"><a href="#q-equation">00 · Object map</a><a href="#q-python">01 · Python files</a><a href="#q-graph">02 · Graph</a><a href="#q-mojo">03 · Mojo adapter</a><a href="#q-dispatch">04 · Dispatch</a><a href="#q-4a">04a · Detailed kernel walkthrough</a><a href="#q-math-overview">04a.00 · All the math</a><a href="#q-full-source">05 · Complete source</a><a href="#q-source-call-tree">06 · Source call tree</a><a href="#q-chunks-warps">07 · Chunks and warps Q&amp;A</a><a href="#q-enqueued-kernel">08 · Enqueued kernel Q&amp;A</a></nav>
<div class="q-controls" hidden><button type="button" data-open="true">Expand all</button><button type="button" data-open="false">Collapse all</button></div>

<!-- q-section:q-equation|00 · One connected object map: Python → graph → Mojo → query values -->
**The Q projection is the first third of a joined Q/K/V matrix product in this source path.** `q_proj` names learned weights; it does not mean that Python launches a separate Q kernel on every call.

```text
block = layers[7] : TransformerBlock
├─ input_layernorm : RMSNorm
│  └─ normalized x [T,4096]
└─ self_attn : AttentionWithRope
   └─ qkv_proj : StackedLinear
      ├─ q_proj : Linear → weight WQ [4096,4096]  ┐
      ├─ k_proj : Linear → weight WK [4096,4096]  ├─ stacked=False
      ├─ v_proj : Linear → weight WV [4096,4096]  ┘
      └─ __call__(x) during graph tracing
         ├─ stacked_weight → concat WQ, WK, WV → Wstack [12288,4096]
         └─ linear(x, Wstack)
            └─ ops.matmul(x, Wstack.T)
               └─ records rmo.matmul; returns symbolic qkv [T,12288]
                  │
                  ▼ compile: legalize, select kernels, specialize, plan buffers
                  mo.matmul with GPU implementation
                  │
                  ▼ execute: compiled model has ready tensor buffers/views
                  MatmulGPU.execute(c, a, b, ctx)
                  └─ matmul → GPU dispatch → selected implementation
                     └─ host enqueue → GPU loads, MMA, output stores
                        └─ C = qkv [T,12288]
                           ├─ Q columns 0:4096       → rotate Q → attention
                           ├─ K columns 4096:8192    → rotate K → KV cache
                           └─ V columns 8192:12288   → KV cache
```

The diagram shows `stacked=False`, the separate-weight mode. With `stacked=True`, `StackedLinear` owns one weight `[12288,4096]` and uses it directly. Both modes lead to one joined projection expression. Python `Module` objects and `Weight` declarations are distinct from checkpoint files and device buffers.

| Name | Prefill, T=512 | Meaning |
|---|---|---|
| A / x | `[512,4096]` | Normalized activation rows from the preceding RMSNorm |
| Stored Wstack | `[12288,4096]` | Q weight rows, then K rows, then V rows |
| Logical B | `[4096,12288]` | Transposed interpretation of Wstack for the equation |
| C / qkv | `[512,12288]` | Joined result: one row for each current token |
| Logical Q slice | `C[:,0:4096]` | Before RoPE; head view `[512,32,128]` |

```text
C[m,n] = sum over k=0…4095 of A[m,k] × Wstack[n,k]

M = T                 N = 12288                 K = 4096
output rows           output columns           reduction/input width
                                               (not the attention key tensor)
```

SOURCE · [[block-attention|TransformerBlock calls attention after RMSNorm]] · [[qkv-create|construct QKV]] · [[stack-call|call StackedLinear]] · [[gpu-adapter|registered Mojo entry]]

<!-- q-section:q-python|01 · Python files: who creates the objects, weights and projection expression? -->
Read these files in the order below. The first phase constructs objects; the later `__call__` path records tensor operations while the graph is being traced.

<!-- q-topic:q-python-files|01.1 · File responsibilities and the object constructor -->
| File under `max/python/max/` | What it contributes |
|---|---|
| `pipelines/architectures/llama3/llama3.py` | Shared Llama implementation constructs decoder blocks and attention objects using the model configuration. The directory name does not change the Llama 2 dimensions used here. |
| `nn/transformer/transformer.py` | `TransformerBlock` owns the attention and normalization modules. Its call passes the normalized tensor to attention. |
| `nn/attention/attention_with_rope.py` | `AttentionWithRope` calculates Q/K/V widths, constructs `qkv_proj`, then records its use and the subsequent RoPE/cache operations. |
| `nn/stacked_linear.py` | `StackedLinear` owns the three child layers or one prejoined weight. Its call obtains the joined weight and calls the `linear` function. |
| `nn/linear.py` | `Linear` declares a learned weight. The separate module-level function `linear(...)` selects the ordinary or quantized graph expression. |
| `graph/ops/matmul.py` | `ops.matmul` checks symbolic operands and inserts the matrix-product graph operation. |

[[snippet:construct]]

```text
in_dim = hidden_size = 4096
q_weight_dim  = head_dim × query_heads = 128 × 32 = 4096
kv_weight_dim = head_dim × KV_heads    = 128 × 32 = 4096
out_dims = [4096,4096,4096]
names    = [q_proj,k_proj,v_proj]        same order as the output slices

self.qkv_proj = StackedLinear(...)
                 │
                 └─ constructs a Python object and weight declarations
                    numerical matrix multiplication happens later
```

For this teaching route, `has_bias=False`, no quantization configuration, and no weight clipping. The constructor supports other configurations; those branches are outside this ordinary BF16 example. These per-layer projection weights are reused across requests.

SOURCE · [[attention-class|AttentionWithRope]] · [[stack-class|StackedLinear]]

<!-- q-topic:q-python-weights|01.2 · Three child Linear objects and the joined weight -->
**Separate checkpoint names can feed one joined calculation.** In `stacked=False` mode, the constructor creates a child for each name:

[[snippet:children]]

A child `Linear` declares its weight in `linear.py`:

[[snippet:weight]]

`out_dim=4096` and unquantized `in_dim=4096` give `[4096,4096]`. The optional quantized packing helper in this source does not pack the ordinary BF16 dimensions. `Weight` describes the named tensor to bind to checkpoint data; this line does not load the full matrix from a file or multiply it by x.

```text
checkpoint tensor names                    Python ownership
model.layers.7.self_attn.q_proj.weight      qkv_proj.q_proj.weight
model.layers.7.self_attn.k_proj.weight      qkv_proj.k_proj.weight
model.layers.7.self_attn.v_proj.weight      qkv_proj.v_proj.weight
                                          │
_omit_module_attr_name omits qkv_proj       │
from the separate children's weight names ┘

WQ [4096,4096] ┐
WK [4096,4096] ├─ concatenate along output-feature rows → Wstack [12288,4096]
WV [4096,4096] ┘
```

[[snippet:stack-property]]
[[snippet:stack-collect]]
[[snippet:stack-concat]]

The last two excerpts surround optional clipping/quantization handling in the full function. They show the ordinary collection and concatenation operations, not a newly authored executable replacement.

At trace time `ops.concat` creates a graph expression. The compiled initialization/weight handling determines when the transformed weight is materialized or reused. This source does not imply a fresh 96 MiB weight concatenation on every token. At BF16 size, Wstack's logical payload is `12288 × 4096 × 2 = 100,663,296 bytes = 96 MiB`.

SOURCE · [[stack-names|checkpoint name handling]] · [[stack-weight|stacked_weight]] · [[stack-concat|concatenation]]

<!-- q-topic:q-python-call|01.3 · StackedLinear.__call__: symbolic x, w and result -->
[[snippet:stack-call]]

Read the variables as a trace of one call:

```text
x : TensorValue [512,4096]
│  refers to the symbolic result of RMSNorm
│
├─ self.stacked_weight          → symbolic Wstack [12288,4096]
├─ .to(x.device)                → device placement / transfer expression if needed
│                                already matching placement can be a no-op
└─ linear(x,w,quant_config=None,...)
   └─ result : TensorValue [512,12288]
      └─ bias is None here → return result
         └─ caller names it qkv
```

`self` is the same layer object that was built earlier. `x` changes with the current graph inputs; the learned weights belong to this layer. The scale properties are for supported quantized routes. In the unquantized branch, `linear` reaches the ordinary matmul expression below.

**The child `Linear.__call__` methods are not invoked three times by this `StackedLinear.__call__`.** It collects their weights and calls the module-level `linear` once on the joined weight. During graph tracing this constructs the operation; compiled model execution later computes the numbers.

<!-- q-topic:q-python-linear|01.4 · linear.py: why weight.T appears -->
The ordinary unquantized branch of the module-level `linear` function is:

[[snippet:linear]]

```text
x [M,4096]  @  weight.T [4096,12288]  →  result [M,12288]

weight is stored as [output feature, input feature]
weight[n,k] supplies the coefficient for input feature k of output feature n

One Q feature:
Q[m,130] = x[m,0]×WQ[130,0] + ... + x[m,4095]×WQ[130,4095]
```

The transpose is the logical matrix orientation. The compiler may express it with a view, transpose flag or transformed weight layout; this Python expression alone does not promise a new physical transpose on every request. `out_dtype=None` selects the matching operand dtype. Output dtype and internal accumulation dtype can differ: section 04a follows BF16 values with FP32 accumulators.

SOURCE · [[linear-call|linear function and its alternative branches]]

<!-- q-section:q-graph|02 · graph/ops/matmul.py: from symbolic operands to a compiled operation -->
[[snippet:graph]]

| Source statement | What it does |
|---|---|
| `TensorValue(lhs/rhs)` | Adapts supported inputs to symbolic tensor values. |
| `assert_same_device(...)` | Checks that the operands describe the same device. It does not transfer a buffer. |
| `out_dtype` checks | Establish the graph result dtype; the matching BF16 case keeps BF16 output. |
| `Graph.current._add_op_generated(rmo.MatmulOp, ...)` | Inserts a graph node at the active graph's insertion point. |
| `[0].tensor` | Obtains the symbolic result with inferred shape. |
| `result.type = TensorType(...)` | Records the chosen result dtype, shape and device in the IR. |
| `return TensorValue(result)` | Returns the graph value consumed by the following attention operations. |

```text
TRACING ON HOST                        COMPILATION / INITIALIZATION
x, Wstack.T : symbolic operands          graph + bound learned weights
           │                                         │
           ▼                                         ▼
rmo.matmul node                         legalization / graph transforms
result shape [512,12288]                            mo.matmul
           │                                         │
           ▼                                         ▼
qkv used by next graph op                resolve registered implementation
                                        specialize shapes/types/fusion
                                        plan buffers and dependencies
                                                     │
                                                     ▼
EXECUTION: ready A / weight B / destination C → MatmulGPU.execute(...)
```

**Symbolic tensors are prepared for compilation.** `ops.matmul` does not perform the GPU dot products. In the compiled execution, tensor wrappers/views refer to the storage supplied by the runtime; constructing a view does not copy all of A, B or C.

The output destination is supplied to the Mojo adapter. A Python `TensorValue` is not itself a newly allocated GPU output buffer. The compiler/runtime buffer plan may allocate or reuse storage according to lifetimes and fusion.

SOURCE · [[graph-emit|graph insertion]] · [[compiler-rmo|RMO legalization]] · [[gpu-adapter|GPU registration]]

<!-- q-section:q-mojo|03 · MatmulGPU.execute: tensor views and optional output fusion -->
<!-- q-topic:q-adapter-contract|03.1 · The registered entry, parameters and c/a/b order -->
[[snippet:adapter]]

```text
Python graph role                  Compiled Mojo argument
lhs = x                         →  a: activation view [M,K]
rhs = Wstack.T                  →  b + transpose_b: logical B [K,N]
symbolic result qkv             →  c: output destination [M,N]
runtime's device/queue context  →  ctx

Call order: MatmulGPU.execute(c, a, b, ctx)
                             ↑
                         output first
```

| Parameter / field | Meaning in this route |
|---|---|
| `transpose_b` | Interpretation of B. With raw Wstack `[N,K]`, `True` supplies the logical `[K,N]` operand. The lowering decides the actual layout/flag pair. |
| `packed_b` | This GPU adapter requires it to be false. |
| `has_epilogue_fusion` | Whether to pass a fused output callback into matmul. |
| `target` | Compile-time backend selector. |
| `_trace_name` | Trace label, not tensor contents. |
| `c._has_compute_fusion` | Whether the output wrapper carries a transform that returns values. |
| `ctx` | Runtime handle used by the host launch path. |

`a` and `b` are `InputTensor` wrappers. `c` is a `_FusedComputeOutputTensor` wrapper that can carry output behavior. These wrappers are not the Python `Linear` or `StackedLinear` object. Inference reads the weight; it does not train or update it.

<!-- q-topic:q-output-fusion|03.2 · Direct store, store epilogue and compute epilogue -->
The adapter defines two callbacks before choosing which route to use:

[[snippet:epilogue]]
[[snippet:compute]]

```text
has_epilogue_fusion?
├─ False → matmul(c_view,a_view,b_view,ctx)
│          └─ kernel's ordinary output stores
└─ True
   ├─ has_compute_lambda=True
   │  └─ pass output_compute_fn
   │     └─ fused transformation returns values → kernel stores those values
   └─ otherwise
      └─ pass epilogue_fn
         └─ c._lambda_store → generated output store body
            └─ that body owns the write and any fused output calculation
```

`coords` identifies the output location. `val` is the computed SIMD group handed to the callback. `{var c}` captures the wrapper and its state; it does not copy the full output buffer. `rebind[...]` aligns the compile-time type expression used at this interface; it is not an extra matrix multiplication.

A generated store body can simply store its input or apply a fused consumer before storing. The type name alone does not show what was fused. Inspect the generated epilogue to establish the actual compiled behavior. Section 04a's main calculation uses the **direct-store branch** so the output can be followed to C without an additional operation.

SOURCE · [[gpu-adapter|all three adapter branches]] · [[lambda-store|delegation through the output-store callback]]

<!-- q-topic:q-adapter-views|03.3 · to_tile_tensor: same data, a lower-level view -->
The adapter's ordinary final branch is:

[[snippet:adapter-plain]]

```text
ManagedTensorSlice                TileTensor view passed to matmul
c ── to_tile_tensor[.int64]() ───► output pointer + shape/strides
 a ─ to_tile_tensor[.int64]() ───► activation pointer + shape/strides
 b ─ to_tile_tensor[.int64]() ───► weight pointer + shape/strides

The BF16 values stay in their buffers.
.int64 selects the view's linear-index type; it does not turn BF16 into int64.
```

The library receives the output first, then the two inputs. Shape/layout type parameters can carry static facts used during specialization. Runtime dimensions and pointers supply values that are not compile-time constants.

<!-- q-section:q-dispatch|04 · Dispatch and launch: choose a backend before following its kernel -->
**Dispatch chooses the implementation; the next section explains one selectable generic implementation.** The same mathematical Q projection can use different kernels across GPU targets, shapes, dtypes and compilation settings.

```text
MatmulGPU.execute
└─ linalg.matmul(...)
   └─ _matmul_impl → _matmul_gpu → _matmul_gpu_impl
      ├─ vendor-forced configuration → vendor path
      ├─ SM100 target → SM100 dispatch
      ├─ H100 target → try SM90 dispatch; return if handled
      ├─ eligible generic multistage route → choose MatmulConfig
      │  └─ _multistage_gemm_runtime_impl
      │     ├─ split-K → workspace + GEMM launch + reduction launch
      │     └─ no split-K → one selected GEMM entry
      │        ├─ store-epilogue entry
      │        ├─ compute-epilogue entry
      │        └─ ordinary entry       ← section 04a's example
      └─ other supported routes, including a later GEMV shape gate
```

This tree highlights the relevant choices; it is not a complete list of every platform fallback. `M=1` meets a GEMV shape condition, but an earlier target-specific path can handle it first. Neither a Python `q_proj` name nor the existence of a GPU decides this branch by itself.

In the ordinary no-split-K launch branch:

[[snippet:enqueue]]

| Launch input | What crosses this boundary |
|---|---|
| `gemm_kernel_type` | Entry specialized for layouts, index types, engines and configuration |
| `c, a, b` | Tensor views into the current output, activations and weights |
| `grid_dim` | Tile coverage and, if applicable, K partitions |
| `block_dim` | Threads cooperating on one tile |
| `shared_mem_bytes` | Dynamic shared storage required per block by this configuration |
| `func_attribute` | Requested dynamic shared-memory limit |

One enqueue covers many output tiles. Return from `enqueue_function` means submission has progressed, not that every GPU store has completed. Runtime/stream dependencies must make inputs ready and order later consumers after their required results.

SOURCE · [[matmul-impl|shared dispatcher]] · [[gpu-dispatch|GPU dispatch]] · [[launch|runtime launcher]]

[A100 only · how MAX selects the config, grid and block →](../../driver_hardware/nvidia/a100_matmul_config_selection.html)

<!-- q-section:q-4a|04a · One Q projection kernel, step by step: tiles, threads, MMA and output -->
**Start at [04a.00](#q-math-overview) for the entire math sequence without source code, then follow “Next” through 04a.1–04a.9.** The same value, `Q[5,130]`, connects the arithmetic, block, warp, accumulator and output buffer.

```text
ready A and Wstack
       │
       ▼
choose output tile → stage A/B chunks → warp matrix multiply-accumulate
                            ▲                    │
                            └── next K chunk ────┘  repeat 128 chunks
                                                 │
                                                 ▼
                       RoPE ← C/QKV stores ← cast and rearrange accumulators

04a.1–04a.6 : complete ordinary calculation
04a.7       : bounds and decode
04a.8       : optional split-K schedule
04a.9       : execution timeline and the next Python-described operation
```

**Illustrative selected configuration:** generic NVIDIA multistage kernel, BF16 A/B/C, FP32 accumulators, `transpose_b=True`, no output fusion, no split-K, one warp K partition. Use the `MatmulConfig` constructor's block `[128,128,32]`, warp `[64,64,32]`, and four pipeline stages. These numbers explain this source route; they are not a claim that H100 or B200 dispatch picks it.

<!-- q-topic:q-math-overview|04a.00 · The entire algorithm's math, in the order 04a.1 → 04a.9 -->
**Play the QKV calculation, then animate each of the nine steps below with its source code.** Select a Q/K/V block, watch input chunks reach shared memory, follow the warp's partial sums, and store the output. “Finish K” includes the remaining chunks and stops before the store.

[[qkv-animation]]

**SOURCE · illustrative arithmetic.** Use the same generic NVIDIA configuration as the detailed walkthrough: 512 tokens, BF16 inputs/output, FP32 accumulation, block tile 128×128, K chunk 32, warp tile 64×64, four pipeline stages, one warp K partition, no split-K and direct output stores.

<p><strong>A100 hardware reference:</strong> the execution hierarchy, SM resources and scheduling walkthrough are in the <a href="../../driver_hardware/nvidia/a100_execution_hardware.html">NVIDIA hardware guide</a>.</p>
<p><a href="../../driver_hardware/nvidia/puzzle_16_manual_tiling.html">Puzzle 16 · animate manual tiling with the 9 × 9 input matrices →</a></p>
<nav class="q-nav" aria-label="A100 hardware reference">
<a id="q-execution-primer" href="../../driver_hardware/nvidia/a100_execution_hardware.html#q-execution-primer">Grid → thread hierarchy ↗</a>
<a id="q-hardware-map" href="../../driver_hardware/nvidia/a100_execution_hardware.html#q-hardware-map">A100 hardware diagram ↗</a>
<a id="q-physical-inventory" href="../../driver_hardware/nvidia/a100_execution_hardware.html#q-physical-inventory">Physical resource counts ↗</a>
<a id="q-scheduler-explorer" href="../../driver_hardware/nvidia/a100_execution_hardware.html#q-scheduler-explorer">Scheduling animation ↗</a>
</nav>

```text
A [512,4096]          normalized token activations
Wstack [12288,4096]   WQ above WK above WV; 4096 rows per projection

C = A × Wstackᵀ = [ Q | K | V ]                 C [512,12288]
C[m,n] = Σ over k=0…4095 of A[m,k] × Wstack[n,k]

M=512 tokens     N=12288 output features     K=4096 input features
K in the sum is the reduction width; the middle output slice is the key tensor.
```

<nav class="q-nav" aria-label="Animations for the nine math steps">
<a href="#q-step-1">1 · Grid</a>
<a href="#q-step-2">2 · Ownership</a>
<a href="#q-step-3">3 · Loading</a>
<a href="#q-step-4">4 · MMA</a>
<a href="#q-step-5">5 · One value</a>
<a href="#q-step-6">6 · Store</a>
<a href="#q-step-7">7 · Bounds</a>
<a href="#q-step-8">8 · Split-K</a>
<a href="#q-step-9">9 · Handoff</a>
</nav>

### 1 · Divide the output into block tiles — [04a.1](#q-tile-launch)

[[qkv-step:1]]

<pre id="q-grid-explorer" style="white-space:pre-wrap" tabindex="0">Begin with the output rectangle. Its 512 rows represent 512 tokens. Each row contains 4096 Q features, 4096 K features and 4096 V features, giving 3×4096 = 12,288 columns.

How Grid and Block dimensions are choosen for A100 hardware.

A100 hadware has 108 SM&#x27;s, each has 2048 threads = 64 warps of * 32 threads in each/per warp.
Shared Memory Requirement is -&gt;
     A(512, 4096) * W(4096, 12288) = Output(512, 12288) of dtype BF16(i.e 2bytes).
     = (512*4096)+(4096*12288)+(512*12288)*2
     =  4MB      + 96MB       + 12MB
     = (2097152   + 50331648   + 6291456)*2
     = 58720256 * 2
     = 117440512 bytes
     = 112MB

117440512

we have output dimensions of 512 * 12288. Let&#x27;s say we need 1 thread to calculate each of them. so we need 512 * 12288 threads.</pre>

### 2 · Locate Q[5,130] within a block and warp — [04a.2](#q-warp-map)

[[qkv-step:2]]

Locate Q[5,130] in the Q tile whose columns are 128–255. This is the example followed below.

```text
output coordinate (row 5, column 130)
  → logical block (floor(5/128), floor(130/128)) = (0,1)
  → block region C[0:128,128:256]
  → local coordinate (5,2)
  → warp 0's region C[0:64,128:192]
```

These are logical tile coordinates after any block remapping. A lane holds fragments of the collective calculation.

### 3 · Bring matching input chunks to the block — [04a.3](#q-input-staging)

[[qkv-step:3]]

Our block keeps its output rectangle fixed while advancing through 128 chunks of the input width: 4096/32 = 128.

```text
chunk j covers input features 32j : 32j+32

A[0:128, 32j:32j+32] × Wstack[128:256, 32j:32j+32]ᵀ
       [128,32]       ×                [32,128]
                     ↓
             contribution to C[0:128,128:256]

global input buffers → shared-memory slots → warp operand fragments
```

Each shared slot holds (128×32 + 128×32)×2 bytes = 16 KiB of BF16 inputs. Four reusable slots require 64 KiB; three chunks are initially prefetched. Later copies overlap computation on ready chunks. Threads wait for required data before using it and reuse a slot after its current data are consumed.

### 4 · Accumulate the contributions across all K — [04a.4](#q-mma)

[[qkv-step:4]]

A matrix multiply-accumulate (MMA) adds a small matrix product to existing partial sums. For this BF16 route, one collective update has logical shape [16,16]×[16,8] → [16,8], with FP32 accumulators.

```text
per-thread values in one output fragment = (16×8)/32 = 4
fragments/thread for a 64×64 warp tile    = (64/16)×(64/8) = 32
accumulator values/thread               = 32×4 = 128
K steps within each 32-feature chunk     = 32/16 = 2

S₀ = zero output tile
Sⱼ₊₁ = Sⱼ + A chunk j × Wstack chunk jᵀ       j = 0…127
S₁₂₈ = complete FP32 accumulated tile
```

Keep the same accumulators across all chunks. In real floating-point execution, the hardware's accumulation order and rounding matter; these equations describe the mathematical reduction.

<p id="q-chunk-explorer"><a href="#qkv-animation">Animate the 128 input chunks ↑</a>. Choose “Page's 7.5 example” for the values below, or “Every chunk contributes” to see a changing sum throughout the calculation.</p>

### 5 · Evaluate one complete value — [04a.5](#q-value)

[[qkv-step:5]]

Use the detailed section's synthetic inputs: the first four products are 1×0.5, 2×1, 3×(−1), and 4×2; every remaining product is zero.

```text
Q[5,130] = 0.5 + 2 − 3 + 8 + 0 = 7.5
chunk 0 contributes 7.5; chunks 1…127 contribute zero

before RoPE: head = floor(130/128) = 1; head channel = 130 mod 128 = 2
Q[5,130] ↔ Q viewed as [512,32,128] at [5,1,2]
```

In the illustrated NVIDIA fragment layout, warp 0 lane 21 holds this accumulator: row = floor(21/4) = 5 and column = 128 + (21 mod 4)×2 = 130. All lanes still participate in the matrix instructions that produce it.

### 6 · Round, rearrange and write the result — [04a.6](#q-store)

[[qkv-step:6]]

```text
FP32 accumulated values → BF16 values in shared output staging
                        → barrier → regroup for wider writes → global C

128-bit store / 16-bit BF16 = 8 values per group
64 columns / 8 = 8 lane positions across the warp tile
32 lanes / 8 = 4 row positions per write round

store lane 8: column = 128 + (8 mod 8)×8 = 128
              rows = floor(8/8) + 4i = 1,5,9,…
              at i=1, write C[5,128:136], including Q[5,130]

accumulator lane 21 → shared staging → store lane 8 → C[5,130] = 7.5
```

BF16 rounds the FP32 result; 7.5 is exactly representable and stays 7.5. The lane mapping assumes the same eight-value store width as 04a.6. The 32 KiB output-staging tile reuses input shared storage, so the illustrated shared-memory maximum stays 64 KiB.

### 7 · Handle boundaries and decode — [04a.7](#q-bounds)

[[qkv-step:7]]

All tiles are full for M=512. For M=513, ceil(513/128)=5 row tiles: the last starts at row 512 and has only one valid row. Mask/zero-fill out-of-range input positions as required and suppress invalid output stores.

For one-token decode, A is [1,4096] and C is [1,12288]. Wstack stays [12288,4096]; **each output still sums 4096 products**. Dispatch may choose a different small-M or GEMV implementation. The 384-block prefill example does not describe that decode launch.

### 8 · Distinguish the optional ways to divide K — [04a.8](#q-split-k)

[[qkv-step:8]]

```text
ordinary loop:   one block, all 128 chunks → one accumulated output tile
warp partition: different warps divide K → join partials inside the block
grid split-K:   different blocks divide K → workspace → later reduction

four-way grid split-K example:
P₀[m,n] = sum over k=   0…1023 of A[m,k] × Wstack[n,k]
P₁[m,n] = sum over k=1024…2047 of A[m,k] × Wstack[n,k]
P₂[m,n] = sum over k=2048…3071 of A[m,k] × Wstack[n,k]
P₃[m,n] = sum over k=3072…4095 of A[m,k] × Wstack[n,k]
C[m,n] = P₀[m,n] + P₁[m,n] + P₂[m,n] + P₃[m,n]
```

Grid split-K uses logical workspace [4,M,N] and a later reduction launch. Its partial-result dtype depends on the selected configuration, and its summation order can change rounding. It is an alternative schedule; the ordinary example in steps 1–6 does not perform this extra split/reduction.

### 9 · Hand the completed projection to the next operation — [04a.9](#q-timeline)

[[qkv-step:9]]

```text
setup/trace/compile → bound weights and a planned execution
                              ↓
RMSNorm produces A → host submits matmul → GPU performs steps 1–6 → C
                                                                  ↓ dependency
                                           C [512,12288] = [Q | K | V]
                                             ├─ Q → RoPE → current attention
                                             ├─ K → RoPE → layer's KV cache
                                             └─ V ──────→ layer's KV cache
```

The host can continue before GPU stores finish; the consumer must respect the output dependency. Packed request offsets, position/frequency data and layer/cache metadata guide this handoff. The projected Q value 7.5 is **before RoPE**; position-dependent rotation can mix it with its partner channel. The following RoPE/split/cache operation has its own execution and fusion choices.

<!-- q-topic:q-tile-launch|04a.1 · How many blocks, warps and threads cover the output? -->
<span id="q-tiles"></span>
| Quantity | Running example | Meaning |
|---|---|---|
| M, N, K | `512, 12288, 4096` | Output rows, joined output columns, input width |
| BM, BN, BK | `128, 128, 32` | One block's output tile and one input-width chunk |
| WM, WN | `64, 64` | One warp's output region |
| Warps in M × N | `(128/64) × (128/64) = 2 × 2` | Four warps per block |
| Warp K partitions | `1` | Each warp output region traverses all K |
| Threads/block | `2 × 2 × 1 × 32 = 128` | Cooperative workers for a block tile |
| Grid | `(ceil(12288/128), ceil(512/128), 1) = (96,4,1)` | 384 blocks |
| K chunks/block | `4096/32 = 128` | Repeated work inside each block |

[[snippet:grid]]

```text
C [512 rows, 12288 columns]
             N direction → 96 tiles, each 128 columns
          0        1        2                      95
      ┌────────┬────────┬────────┬─── ... ───┬────────┐
M   0 │        │ follow │        │           │        │ rows   0:128
↓     ├────────┼────────┼────────┼───────────┼────────┤
    1 │        │        │        │           │        │ rows 128:256
      ├────────┼────────┼────────┼───────────┼────────┤
    2 │        │        │        │           │        │ rows 256:384
      ├────────┼────────┼────────┼───────────┼────────┤
    3 │        │        │        │           │        │ rows 384:512
      └────────┴────────┴────────┴───────────┴────────┘

Q: tile columns 0…31     K: 32…63     V: 64…95

follow tile (block_m=0, block_n=1): C[0:128,128:256]
contains C[5,130], which is Q[5,130]
```

The 384 launched blocks are not a residency claim. Each block covers many values and loops over K. This is not the gather grid-stride rule `one thread = one packed group`; a GEMM block accumulates a two-dimensional output tile.

SOURCE · [[config|MatmulConfig defaults]] · [[config-threads|thread count]] · [[config-grid|grid dimensions]]

<!-- q-topic:q-warp-map|04a.2 · Locate our output value in a block and a warp -->
The kernel can swizzle block indices to change the order of tile visits. Use `block_m` and `block_n` **after that remapping**; tile `(0,1)` need not correspond to raw `blockIdx=(1,0)`.

[[snippet:warp-map]]

```text
follow logical tile C[0:128,128:256]

                     columns 128:192        columns 192:256
                  ┌──────────────────────┬──────────────────────┐
rows 0:64         │ warp 0               │ warp 1               │
                  │ Q[5,130] lives here  │                      │
                  ├──────────────────────┼──────────────────────┤
rows 64:128       │ warp 2               │ warp 3               │
                  └──────────────────────┴──────────────────────┘

warp_id = thread_idx.x // 32     (one warp K partition here)
warp_y, warp_x = divmod(warp_id, 2)
warp_row = block_m*128 + warp_y*64
warp_col = block_n*128 + warp_x*64
```

A warp's 32 threads cooperate on matrix instructions. A thread does not independently calculate a complete 64×64 tile. Each thread holds portions, called **fragments**, of the operands and output accumulators. Together their fragments cover the warp's region.

For the illustrated configuration, a warp owns 4096 output values, distributed as 128 accumulator values per thread. That is logical storage, not a measurement of registers allocated by the compiler. The compiler's actual storage and spilling depend on the final specialization.

SOURCE · [[block-map|block remapping and warp coordinates]] · [[accumulator|thread-local accumulator tile]]

<!-- q-topic:q-input-staging|04a.3 · Load A and B tiles: global buffers → shared stages → fragments -->
Our block keeps the same output region while advancing through input-feature K:

```text
chunk j        K range           A tile                    stored B tile
   0           0:32             A[0:128,0:32]             Wstack[128:256,0:32]
   1          32:64             A[0:128,32:64]            Wstack[128:256,32:64]
   2          64:96             A[0:128,64:96]            Wstack[128:256,64:96]
 ...            ...                    ...                         ...
 127        4064:4096            A[0:128,4064:4096]        Wstack[128:256,4064:4096]

One chunk: logical [128,32] × [32,128] contributes to the SAME C[128,128].
Stored B is [128,32] here because transpose_b=True.
```

**What is a pipeline stage?** A reusable shared-memory slot for one A/B chunk, not another model layer or another kernel launch.

```text
GPU global buffers             shared memory within this block
A / Wstack ── async copies ──► slot 0: A chunk + B chunk
                              slot 1: A chunk + B chunk
                              slot 2: A chunk + B chunk
                              slot 3: A chunk + B chunk
                                          │
                                          ▼ wait until required copies are ready
                                  load operand fragments
                                          │
                                          ▼
                                   warp MMA computation

After a slot's current values are consumed, reuse it for a later K chunk.
Copies for later chunks can overlap the calculation of ready chunks.
```

The source prefetches `num_pipeline_stages - 1`, so four stages initially prefetch three chunks. It commits async-copy groups and waits before using the required stage:

[[snippet:wait]]

`async_copy_wait_group` waits for the relevant asynchronous copies; `barrier()` coordinates the block's threads before shared data are consumed. These are intra-kernel dependencies, separate from ordering the preceding RMSNorm and following RoPE kernels.

The A/B payload per stage is `(128×32 + 32×128) × 2 bytes = 16 KiB`; four stages require 64 KiB. For these settings the output-staging tile is 32 KiB and reuses shared storage, so the helper's maximum is 64 KiB. This is requested shared storage from the illustrated configuration, not an occupancy measurement.

SOURCE · [[input-tiles|global iterators]] · [[shared-buffers|circular shared buffers]] · [[prefetch|prefetch and wait]] · [[config-shared|shared-memory sizing]]

<!-- q-topic:q-mma|04a.4 · Accumulate: what an MMA and a fragment mean -->
**MMA means matrix multiply-accumulate.** A warp collectively performs a small matrix update `D = A_fragment × B_fragment + C_fragment`. The operation updates several output values at once.

For BF16 inputs and FP32 accumulation, the illustrated NVIDIA shape is `[16,8,16]`:

```text
one collective MMA:
A fragment's logical shape   [16,16]
B fragment's logical shape   [16, 8]
C/D logical output shape     [16, 8] → 128 output values shared by 32 threads

per-thread C fragment size = (16×8)/32 = 4 FP32 values

our warp tile [64,64]:
num_m_mmas = 64/16 = 4
num_n_mmas = 64/ 8 = 8
C fragments per thread = 4×8 = 32
accumulator values/thread = 32×4 = 128

one BK=32 chunk requires 32/16=2 MMA steps along K for each fragment pair
128 K chunks complete the K=4096 reduction
```

The per-thread accumulator tile starts at zero:

[[snippet:accumulators]]

`c_reg_tile` is the thread's local accumulator storage. It is not the full C matrix and it is not an independently allocated global output buffer. The source's `TensorCore` object drives collective instructions over the distributed fragments:

[[snippet:mma]]

```text
chunk 0:   accumulator = 0                  + products from k=0:32
chunk 1:   accumulator = previous partial   + products from k=32:64
...
chunk 127: accumulator = previous partial   + products from k=4064:4096

Accumulators survive across the K loop.
Do not zero them again between chunks.
```

The kernel gives `multistage_mma` this iteration count:

[[snippet:k-count]]

With one warp K partition it becomes `ceil(4096/32)=128`. A warp K partition is a separate optional way to divide K inside a block; section 04a.8 distinguishes it from grid split-K.

SOURCE · [[mma-shape|NVIDIA BF16 MMA shape]] · [[fragment-size|fragment-size equation]] · [[mma|multistage loop]]

<!-- q-topic:q-value|04a.5 · Follow one complete value: Q[5,130] -->
<span id="q-dot-product"></span>
**Synthetic values, with all 4096 input features accounted for.** Set every product after the first four to zero for this arithmetic example:

| k | A[5,k] | WQ[130,k] | Product |
|---|---:|---:|---:|
| 0 | 1 | 0.5 | 0.5 |
| 1 | 2 | 1 | 2 |
| 2 | 3 | −1 | −3 |
| 3 | 4 | 2 | 8 |
| 4…4095 | 0 | 0 | 0 |

```text
Q[5,130] = 0.5 + 2 - 3 + 8 + 0 = 7.5

chunk 0   supplies 7.5
chunks 1…127 supply 0 in this synthetic example
final FP32 accumulator value = 7.5

Location before RoPE:
  logical block tile (0,1)
  warp 0
  C[5,130] = Q[5,130]
  query head = 130 // 128 = 1       (the second head, zero-based)
  head channel = 130 % 128 = 2
  Q viewed as [T,32,128] → Q[5,1,2]
```

For the source's NVIDIA fragment layout, lane 21 in warp 0 owns the accumulator contribution at this coordinate:

```text
first accumulator fragment's row = warp_row + lane//4 = 0 + 21//4 = 5
first pair's column              = warp_col + (lane%4)*2
                                 = 128 + 1*2 = 130
pair includes C[5,130] and C[5,131]

All lanes participate in the collective MMA.
The lane holding an accumulator need not be the lane issuing its final store.
```

Section 04a.6 shows that ownership handoff. The arithmetic here explains a complete dot product; real weights and hardware floating-point summation order are not reproduced by these synthetic numbers.

SOURCE · [[store-coords|fragment coordinate mapping]] · [[linear-default|dot-product equation from linear]]

<!-- q-topic:q-store|04a.6 · Cast, rearrange and store: why another thread can write our value -->
For the selected BF16 output path, the source rearranges FP32 accumulators through shared memory so threads can issue wider global stores. This reuses storage whose input tiles have finished serving the MMA loop.

[[snippet:stage-output]]

```text
warp 0's distributed FP32 accumulators
│   includes lane 21's value for C[5,130]
▼ cast to BF16 while staging
shared warp output tile [64,64] (swizzled storage layout)
│   barrier: staged values ready for cooperating threads
▼ read groups arranged for wider writes
thread's BF16 group → global C
```

**For a 128-bit store width, BF16 gives W=8 values.** With WN=64:

```text
thread_cols = WN/W = 64/8 = 8
thread_rows = warp_size*W/WN = 32*8/64 = 4

NVIDIA warp 0, final-store lane 8:
  first row = warp_row + lane//thread_cols = 0 + 8//8 = 1
  column    = warp_col + (lane%thread_cols)*W = 128 + 0 = 128
  later rows = 1 + i*4

i=1 → row 5 → group C[5,128:136]
                    [128,129,130,131,132,133,134,135]
                              ↑
                     includes our Q value 7.5

MMA accumulator owner: lane 21  ── shared staging ──► store lane: 8
```

The kernel reads its actual `simd_size` from `simd_width_of[c_type]()`. The mapping above explicitly uses eight BF16 values; a different selected vector width changes the store distribution. The swizzle changes shared-memory addresses, while the logical output coordinates stay the same.

The direct-store branch chooses an in-range or masked global copy:

[[snippet:store]]

If an output callback is selected instead, the same output coordinates go through `store_output`. The compute callback returns transformed values for the kernel to store; the store callback owns the generated write behavior. Section 03.2 explains those alternatives. Our main example performs ordinary stores into C.

**BF16 output is rounded from the FP32 accumulator.** The synthetic number 7.5 is exactly representable, so that example retains 7.5. Other accumulated values can change when rounded.

SOURCE · [[store-stage|BF16 staging and global-store path]] · [[store|callback handling]]

<!-- q-topic:q-bounds|04a.7 · Bounds, tails and one-token decode -->
For the running example, `M=512`, `N=12288`, `K=4096` divide the illustrated block sizes exactly. Each logical tile is full. A different row count changes this:

```text
M=513, BM=128 → ceil(513/128)=5 row tiles

block_m=0 → rows   0:128
block_m=1 → rows 128:256
block_m=2 → rows 256:384
block_m=3 → rows 384:512
block_m=4 → row 512 valid; rows 513:640 outside A/C
             │
             ├─ masked input reads / zero-fill as required
             └─ bounded output stores; no writes to nonexistent rows
```

The input iterators carry shape/stride bounds and valid-row counts. The output path checks whether a warp tile lies within C and uses masked stores when it does not. These checks are part of the selected implementation, not permission to use every arbitrary K size: earlier dispatch also checks shape and dtype compatibility.

| Changes for one-token decode | Stays the same |
|---|---|
| A becomes `[1,4096]`; C becomes `[1,12288]` | The learned Wstack remains `[12288,4096]` |
| Output work and useful row parallelism shrink | Each Q output still sums 4096 input-feature products |
| Dispatch can choose a small-M or GEMV implementation | Q/K/V feature ordering remains the same |

If we reused this tile configuration for arithmetic, grid_y would be 1 with many inactive rows. **That is not a prediction of the selected decode kernel.** The dispatcher can take an earlier architecture-specific implementation before reaching its later GEMV branch.

SOURCE · [[input-tiles|input bounds]] · [[store-bounds|output bounds]] · [[gpu-dispatch|shape/target dispatch]]

<!-- q-topic:q-split-k|04a.8 · Why K loops, warp partitions and split-K are three different things -->
```text
A · Ordinary K loop (our main example)
    one block owns C tile
    └─ chunk 0 → chunk 1 → ... → chunk 127
       same accumulators; one final output tile; no split-K workspace

B · Warp K partitions inside one block (optional)
    warps assigned different K ranges for the same output region
    └─ partial accumulator tiles → within-block join → final store
       controlled by num_warp_k_partitions

C · Grid split-K (optional)
    several blocks own different K ranges for the SAME output tile
    └─ each writes a partial result to workspace
       └─ later reduction kernel combines partitions → final C
          controlled by runtime_config.num_k_partitions
```

For an illustrative four-way grid split-K on the same K=4096:

```text
partition 0 → k=0:1024        ┐
partition 1 → k=1024:2048     ├─ workspace [4,M,N]
partition 2 → k=2048:3072     │  └─ combine partial[p,m,n] across p → C[m,n]
partition 3 → k=3072:4096     ┘
```

The launch helper explicitly allocates this workspace when needed:

[[snippet:split-k]]

The complete branch launches the split-K GEMM, then calls `_split_k_reduce_impl`. The reduction is also where optional final output handling is applied. Workspace element type comes from the selected `split_k_reduction_type`; do not assume every partial is FP32 just because the MMA accumulators are FP32.

Thus, “one enqueue covers the output” applies to the ordinary no-split-K route. It does not apply to the separate multi-launch split-K schedule. Numerical reduction order can differ between these algorithms.

SOURCE · [[split-k|split-K launch and workspace branch]] · [[gpu-kernel-impl|within-block warp partition reduction]]

<!-- q-topic:q-timeline|04a.9 · Execution timeline: where Python ends and RoPE/cache handling begins -->
<span id="q-output"></span>
```text
MODEL SETUP / COMPILATION
Python creates modules and Weight declarations
  → tracing constructs concat / transfer / matmul / RoPE graph expressions
  → compiler selects implementations and buffer/dependency plan
  → initialized model has bound weights and executable code

ONE MODEL EXECUTION
runtime / host                      GPU work and buffers
──────────────                      ────────────────────
inputs and dependencies ready  ───►  preceding RMSNorm produces A
invoke compiled matmul adapter
select/prepare launch
ctx.enqueue_function(...)      ───►  blocks read A and Wstack
host may continue                     loop over K chunks; accumulate
                                      write C = joined QKV
later consumer dependency      ───►  RoPE/split/store reads projected values
                                      Q → attention input
                                      rotated K and V → request's KV cache
```

Graph tracing already described the subsequent operation in `attention_with_rope.py`:

[[snippet:rope]]

| Argument | Meaning for this handoff |
|---|---|
| `qkv` | Joined result `[T,12288]` described by the graph and produced during execution |
| `input_row_offsets` | Packed request boundaries, e.g. `[0,512]` for one request |
| `freqs_cis` | RoPE frequency data placed on the result's device/dtype |
| `kv_collection` | Cache storage and metadata for this request batch |
| `layer_idx` | The decoder layer's cache location, e.g. layer 7 |
| `n_heads` | 32 query heads in this Llama 2 7B geometry |
| `fuse` | Whether this helper joins RoPE, splitting and cache storage in its own implementation |

The helper's `fuse` setting does not mean it has been fused into the QKV GEMM. It names the next helper's own implementation choice. Likewise, optional Q/K normalization visible elsewhere in the shared attention class is not enabled in this ordinary Llama 2 example.

Q is used by the current attention computation. K and V are stored for cache readers across decode steps. Q's channel 130 maps to head 1/channel 2 before RoPE; rotation can mix it with its partner channel according to position, so the projected value is not generally the final attention query value.

SOURCE · [[rope-helper|rope_split_store_ragged]] · [[rope-kernel|fused RoPE/split/store kernel]] · [[flash-call|query consumer]]

Return to the [Q call stack](q_projection.html) or [section 00's object map](#q-equation).

<!-- q-section:q-full-source|05 · Complete source code · files, watch variables and examples -->
[[qkv-source:5]]

<!-- q-section:q-source-call-tree|06 · QKV projection algorithm · Python + Mojo source call tree -->
[[qkv-source:6]]

<!-- q-section:q-chunks-warps|07 · Q&A: K chunks, warp tiles and the final QKV output -->
> I understand the 128×128 output block. How do K chunks and warp tiles produce its final output? Use the same QKV example throughout.

**Chunks divide the input features processed over time. Warp tiles divide the output positions among teams of threads. Each warp processes all 128 K chunks for its own output positions.**

<p class="q-scope"><strong>SOURCE</strong> · A100 teaching configuration: BF16 inputs/output, FP32 accumulation, block tile 128×128×32, warp tile 64×64×32, four pipeline stages, one K partition. These are source-derived dimensions, not a measured GPU launch.</p>

<nav class="q-nav" aria-label="Chunks and warps questions"><a href="#q-chunks-same-example">07.1 · Same output block</a><a href="#q-chunks-one-answer">07.2 · One answer across chunks</a><a href="#q-warps-four-teams">07.3 · Four warp teams</a><a href="#q-warps-every-chunk">07.4 · Every warp, every chunk</a><a href="#q-warps-thread-sums">07.5 · 32 threads, 4096 answers</a><a href="#q-warps-final-output">07.6 · Store the final output</a></nav>

<!-- q-topic:q-chunks-same-example|07.1 · What does one output block need to calculate? -->
We keep exactly the same QKV matrices:

```text
A = X                    [512,4096]
Wstack                   [12288,4096]    stored Q/K/V weights
B = Wstack.T             [4096,12288]    logical multiplication view
C = A × B                [512,12288]

Row tiles    = 512 / 128   = 4
Column tiles = 12288 / 128 = 96
grid_dim     = (96,4,1)
Blocks       = 96 × 4 = 384
```

Here, `B` means the logical transposed weight matrix throughout. Follow the block assigned **output rows 0–127 and columns 0–127**. To finish that output tile, the block needs:

```text
A: these 128 rows, all 4096 features
                     ×
B: all 4096 features, these 128 columns
                     ↓
              C tile [128,128]
```

For any one output position, the row comes from A and the column comes from B:

```text
C[row,col] = sum over k=0…4095 of A[row,k] × B[k,col]
```

`BK=32` means the block processes the 4096 features in groups of 32:

```text
                       K: all 4096 input features
                 ┌────────┬────────┬─────┬───────────┐
A rows 0–127     │ 0…31   │ 32…63  │ ... │ 4064…4095 │
                 └────────┴────────┴─────┴───────────┘
                   chunk 0  chunk 1       chunk 127
                   128×32   128×32        128×32

                                  B columns 0–127
                                  ┌───────────────┐
B features    0…31   · chunk 0     │    32×128     │
                                  ├───────────────┤
B features   32…63   · chunk 1     │    32×128     │
                                  ├───────────────┤
                                  │      ...      │
                                  ├───────────────┤
B features 4064…4095 · chunk 127   │    32×128     │
                                  └───────────────┘
```

The matching A and B chunks contribute to the **same** output tile:

```text
Chunk   0: A[128,32] × B[32,128] → contribution [128,128]
Chunk   1: A[128,32] × B[32,128] → contribution [128,128]
   ...
Chunk 127: A[128,32] × B[32,128] → contribution [128,128]

Add all 128 contributions position by position
                         ↓
             Finished C tile [128,128]

Number of chunks = 4096 / 32 = 128
Terms per answer = 32 terms/chunk × 128 chunks = 4096
```

Each contribution has the same 128×128 shape because the output rows and columns stay fixed. Only the input-feature range changes. The implementation updates running sums; it does not need to save 128 separate contribution matrices.

SOURCE · [[source-tab:config-grid|Grid dimensions ↗]] · [[source-tab:input-tiles|Input tile iterators ↗]] · [[source-tab:q-k-loop|K-chunk loop ↗]]

<!-- q-topic:q-chunks-one-answer|07.2 · How do the chunks produce one final answer, C[5,10]? -->
Follow **C[5,10]**, inside our selected output block. Its complete dot product is:

```text
C[5,10] =
    A[5,0]    × B[0,10]
  + A[5,1]    × B[1,10]
  + ...
  + A[5,4095] × B[4095,10]
```

The kernel reaches the answer gradually:

```text
Start:
    running sum = 0

Chunk 0 · k = 0…31:
    running sum += A[5,0]  × B[0,10]
                 + A[5,1]  × B[1,10]
                 + ...
                 + A[5,31] × B[31,10]
    The running sum now includes 32 terms.

Chunk 1 · k = 32…63:
    running sum += A[5,32] × B[32,10]
                 + A[5,33] × B[33,10]
                 + ...
                 + A[5,63] × B[63,10]
    The previous sum stays; it now includes 64 terms.

...

Chunk 127 · k = 4064…4095:
    running sum += A[5,4064] × B[4064,10]
                 + ...
                 + A[5,4095] × B[4095,10]
    It now includes all 4096 terms: completed C[5,10].
```

```text
Same output position: C[5,10]

       add k=0…31      add k=32…63           add k=4064…4095
  0 ──────────────► S₀ ──────────────► S₁ ... ──────────────► final answer

  One continuing running sum across 128 chunks
```

The same rule applies independently to every output position in the block. `C[5,10]`, `C[5,11]` and `C[6,10]` each have their own running sum. Their sums are never added together to obtain another output element.

SOURCE · [[source-tab:accumulator|Initialise accumulator fragments ↗]] · [[source-tab:q-k-loop|Process all K chunks ↗]] · [[source-tab:tensor-core-mma|Update the existing accumulators ↗]]

<!-- q-topic:q-warps-four-teams|07.3 · What is a warp, and which answers does each warp calculate? -->
**A warp is a team of 32 threads. In our chosen configuration, each team calculates one 64×64 part of the output block. Those 32 threads keep updating their results until all 4096 input features have been processed.**

Our selected configuration uses a 128×128 block tile and a 64×64 warp tile:

```text
Warp teams needed across rows    = 128 / 64 = 2
Warp teams needed across columns = 128 / 64 = 2

Total warp teams = 2 × 2 = 4
Total threads    = 4 × 32 = 128
```

The block's 128 threads form these four teams:

| Team | Thread numbers within this block | Output rows | Output columns |
|---|---|---|---|
| Warp 0 | 0–31 | 0–63 | 0–63 |
| Warp 1 | 32–63 | 0–63 | 64–127 |
| Warp 2 | 64–95 | 64–127 | 0–63 |
| Warp 3 | 96–127 | 64–127 | 64–127 |

```text
               First block's output: 128 × 128

                  Columns 0–63        Columns 64–127
               ┌───────────────────┬───────────────────┐
Rows 0–63      │      WARP 0       │      WARP 1       │
               │   Threads 0–31    │   Threads 32–63   │
               │                   │                   │
               │  4096 output      │  4096 output      │
               │  positions        │  positions        │
               ├───────────────────┼───────────────────┤
Rows 64–127    │      WARP 2       │      WARP 3       │
               │   Threads 64–95   │  Threads 96–127   │
               │                   │                   │
               │  4096 output      │  4096 output      │
               │  positions        │  positions        │
               └───────────────────┴───────────────────┘

Entire rectangle: BLOCK TILE
Each quadrant:    WARP TILE
```

**“Warp 0 calculates the upper-left part” means it calculates all these individual answers:**

```text
C[0,0]     C[0,1]     ... C[0,63]
C[1,0]     C[1,1]     ... C[1,63]
  ...        ...          ...
C[63,0]    C[63,1]    ... C[63,63]
```

Warp 0's responsibility includes **all 4096 terms for C[5,10]**, along with the complete dot products for its other 4095 output positions. The 64×64 warp tile describes the output region assigned to a team of 32 threads.

SOURCE · [[source-tab:config-threads|Derive the thread count ↗]] · [[source-tab:warp-coordinates|Map each warp to its output quadrant ↗]]

<!-- q-topic:q-warps-every-chunk|07.4 · What do the four warps do during each K chunk? -->
**During chunk 0, all four warps work on their own output positions using features 0–31.** Their input regions follow directly from their assigned rows and columns:

| Warp | A region it needs | B region it needs | Running answers it updates |
|---|---|---|---|
| 0 | Rows 0–63, features 0–31 | Features 0–31, columns 0–63 | Upper-left 64×64 |
| 1 | Rows 0–63, features 0–31 | Features 0–31, columns 64–127 | Upper-right 64×64 |
| 2 | Rows 64–127, features 0–31 | Features 0–31, columns 0–63 | Lower-left 64×64 |
| 3 | Rows 64–127, features 0–31 | Features 0–31, columns 64–127 | Lower-right 64×64 |

For Warp 0:

```text
     A rows 0–63                  B features 0–31
     features 0–31                columns 0–63

        [64 × 32]       ×             [32 × 64]
                        │
                        ▼
              Contribution to its
               64 × 64 running sums
```

During chunk 1, Warp 0 still owns those same output positions:

```text
     A rows 0–63                  B features 32–63
     features 32–63               columns 0–63

        [64 × 32]       ×             [32 × 64]
                        │
                        ▼
              ADD contribution to
              those SAME running sums
```

You can follow one answer from each warp:

```text
                     Warp 0       Warp 1       Warp 2       Warp 3
Output position      C[5,10]      C[5,74]      C[69,10]     C[69,74]
                     ───────      ───────      ────────     ────────
Initially               0            0            0            0

Chunk 0              Add terms    Add terms    Add terms    Add terms
features 0–31        for [5,10]   for [5,74]   for [69,10]  for [69,74]

Chunk 1              Add next     Add next     Add next     Add next
features 32–63       32 terms     32 terms     32 terms     32 terms

   ...                  ...          ...          ...          ...

Chunk 127            Add final    Add final    Add final    Add final
features 4064–4095   32 terms     32 terms     32 terms     32 terms

                     Complete     Complete     Complete     Complete
                     C[5,10]      C[5,74]      C[69,10]     C[69,74]
```

Each column above follows a **different answer**. Each column accumulates vertically through time. The diagram shows each warp's progress through the same K range; it does not imply that all four warps issue instructions in the same clock cycle.

The block stages input tiles in shared memory. For example, Warps 0 and 1 need the same A rows but different B columns; Warps 0 and 2 need the same B columns but different A rows. Shared input data can serve multiple warp teams.

SOURCE · [[source-tab:shared-buffers|Block-shared input buffers ↗]] · [[source-tab:q-k-loop|Select each warp's input regions within the K loop ↗]]

<!-- q-topic:q-warps-thread-sums|07.5 · How can only 32 threads calculate 4096 answers? -->
Each thread holds **multiple running sums**. For this configuration:

```text
One warp owns                 64 × 64 = 4096 output values
Threads in that warp                            32

Accumulator values per thread = 4096 / 32 = 128
```

Conceptually, the running sums are distributed like this:

```text
Warp 0: 32 threads

Thread 0     holds 128 running sums ─┐
Thread 1     holds 128 running sums  │
Thread 2     holds 128 running sums  │
   ...                              ├─ Together: 4096 running sums
Thread 31    holds 128 running sums ─┘
```

The MAX kernel creates these per-thread accumulator fragments, initialises them to zero, and passes them into the multiplication loop. These sums are distributed according to the matrix instruction's layout. A thread's values can correspond to scattered positions within the 64×64 output region.

For the A100 BF16 path, **the 32 threads cooperate in Tensor Core instructions**. Each thread supplies its assigned pieces of the inputs and accumulators; the instructions update the distributed results. Repeated instructions cover the warp's entire output tile.

```text
Input chunk in shared memory
              │
              ▼
     Warp's 32 threads load
     their assigned input pieces
              │
              ▼
     Cooperatively execute
     matrix multiply-accumulate instructions
              │
              ▼
     Update their existing accumulator values
              │
              ▼
     Repeat for the next input chunk
```

Thus, **32 threads can produce 4096 answers because each thread retains many answers and the warp performs repeated computations over time**. The `64×64` describes the output region assigned to the team.

SOURCE · [[source-tab:accumulator|Per-thread accumulator allocation ↗]] · [[source-tab:mma-shape|BF16/FP32 matrix instruction shape ↗]] · [[source-tab:tensor-core-mma|Cooperative matrix multiply-accumulate ↗]]

<!-- q-topic:q-warps-final-output|07.6 · How do the four warps produce the final output? -->
After the last chunk, each warp has finished its own 4096 answers:

```text
Warp 0's finished answers ──► C[rows  0–63,  columns  0–63]
Warp 1's finished answers ──► C[rows  0–63,  columns 64–127]
Warp 2's finished answers ──► C[rows 64–127, columns  0–63]
Warp 3's finished answers ──► C[rows 64–127, columns 64–127]
```

For this BF16 output path, MAX stages the accumulated results through shared memory, converts them to the output precision, and writes them efficiently to the corresponding C positions.

```text
          Finished first output block

         ┌────────────────┬────────────────┐
         │ Warp 0 answers │ Warp 1 answers │
         ├────────────────┼────────────────┤
         │ Warp 2 answers │ Warp 3 answers │
         └────────────────┴────────────────┘

          4 × 4096 = 16,384 output values
                   = 128 × 128
```

**There is no addition of Warp 0's answers to Warp 1's answers in this configuration.** They fill different output positions. The additions happened inside each answer while processing its 128 K chunks.

The same arrangement repeats across all 384 blocks:

```text
One warp:       64 × 64                 =     4,096 answers
One block:      4 warps × 4,096         =    16,384 answers
Entire output:  384 blocks × 16,384     = 6,291,456 answers
                                           │
                                           └─ 512 × 12,288

C columns     0–4095   → Q
C columns  4096–8191   → K
C columns 8192–12287   → V
```

SOURCE · [[source-tab:store-stage|Convert and stage completed fragments ↗]] · [[source-tab:gpu-kernel-impl|Store each warp's output region ↗]]

Continue to [08 · What does the enqueued kernel function do?](#q-enqueued-kernel).

<!-- q-section:q-enqueued-kernel|08 · Q&A: what does each enqueued kernel function do? -->
> now explain what each enqueued kernel function does => using above concepts

**For our chosen A100 configuration, the host enqueues one matmul kernel. That single launch computes the entire QKV output using 384 blocks. Each block contains four warps, and every warp processes all 128 K chunks for its assigned output positions.**

This is the walkthrough's direct-output configuration with `num_k_partitions=1`; its [[source-tab:q-runtime-enqueue|enqueue operation is here ↗]].

<p class="q-scope"><strong>SOURCE</strong> · The same source-derived A100 configuration as Section 07. This explains one QKV matmul launch; no GPU dispatch, timing or occupancy was measured.</p>

We continue with:

```text
X                    [512,4096]
Wstack               [12288,4096]    stored weights
B = Wstack.T         [4096,12288]    logical multiplication view

C = X × B            [512,12288]
```

<p id="q8-kernel-flow"><strong>First, see which functions prepare the launch and which run inside it.</strong></p>

<p class="q-next">Call tree: <a href="#q-source-6-node-device-kernel">06-C · enter the submitted GPU kernel →</a></p>

```text
HOST: prepare and submit work
│
└─ _multistage_gemm_runtime(...)
   └─ multistage_gemm(...)
      └─ _multistage_gemm_runtime_impl(...)
         │
         ├─ Select the compiled multistage_gemm_kernel
         ├─ Calculate grid/block dimensions and shared-memory size
         └─ ctx.enqueue_function[multistage_gemm_kernel](...)
            │
            │  ONE kernel launch
            │  grid_dim  = (96,4,1)
            │  block_dim = (128,1,1)
            │
            ▼
GPU: execute the submitted work
│
└─ multistage_gemm_kernel(...)
   └─ _multistage_gemm_kernel_impl(...)
      │
      ├─ Find this block's output tile
      ├─ Find this thread's warp and lane
      ├─ Set up the block's shared-memory buffers
      ├─ Initialise this thread's accumulator values
      │
      ├─ multistage_mma(...)
      │  ├─ Stage input chunks in shared memory
      │  ├─ Load each warp's input fragments
      │  └─ TensorCore.mma(...)
      │     └─ Update accumulator values across all K chunks
      │
      └─ Convert and store the completed output values
```

The host forwarding functions are in the [[source-tab:runtime-forward|dispatcher ↗]]. The GPU entry calls the shared implementation in [[source-tab:gpu-kernel|multistage_gemm_kernel ↗]].

**The functions beneath the GPU entry are helpers within the launched kernel. They do not enqueue another kernel for each warp or chunk.**

Now let us walk through what this launch actually does.

<p id="q8-launch-job"><strong>The enqueue call describes the whole job.</strong></p>

<p class="q-next">Call tree: <a href="#q-source-6-node-enqueue">06-B · host submission</a> · <a href="#q-source-6-node-device-kernel">06-C · grid of GPU thread executions →</a></p>

Its arguments have these meanings:

| Launch argument | Meaning in our example |
|---|---|
| `a` | View of the existing X input buffer |
| `b` | View of the existing Wstack weight buffer; the specialization handles its transposed interpretation |
| `c` | View of the destination C buffer |
| `grid_dim=(96,4,1)` | Launch 384 blocks covering the output |
| `block_dim=(128,1,1)` | Give each block 128 threads: four warps |
| `shared_mem_bytes=65536` | Reserve 64 KiB of shared memory per resident block |

These values come from the [[source-tab:config-threads|configuration methods ↗]] and the enqueue operation linked above.

```text
One enqueue
    │
    └─ One grid
       │
       ├─ 384 blocks
       │     │
       │     └─ 128 threads per block
       │
       └─ 384 × 128 = 49,152 logical thread executions
```

Each thread executes the kernel body using its own thread and block identifiers. The GPU schedules the blocks onto available SM resources; launching 384 blocks does not require all 384 to run simultaneously. See the <a href="../../driver_hardware/nvidia/a100_execution_hardware.html#q-execution-primer" target="_blank" rel="noopener">A100 execution hierarchy ↗</a>.

<p id="q8-output-tile"><strong>Inside <code>_multistage_gemm_kernel_impl</code>, each block identifies its output responsibility.</strong></p>

<p class="q-next">Call tree: <a href="#q-source-6-node-swizzle">06-C · block assignment</a> · <a href="#q-source-6-node-gpu-warp-map">warp and lane assignment →</a></p>

Follow the block assigned:

```text
C rows    0–127
C columns 0–127
```

The function calculates warp coordinates and assigns the four output regions:

```text
                     Columns 0–63      Columns 64–127
                   ┌─────────────────┬─────────────────┐
Rows 0–63          │     Warp 0      │     Warp 1      │
                   │  Threads 0–31   │  Threads 32–63  │
                   ├─────────────────┼─────────────────┤
Rows 64–127        │     Warp 2      │     Warp 3      │
                   │  Threads 64–95  │ Threads 96–127  │
                   └─────────────────┴─────────────────┘
```

For example, a thread with `thread_idx.x=37` gets:

```text
warp_id = 37 // 32 = 1
lane_id = 37 % 32  = 5

Therefore:
    This is lane 5 of Warp 1.
    Its accumulator fragment belongs to the upper-right output region.
```

The implementation also remaps block coordinates for its memory-access ordering, so the diagram follows the block's **assigned output tile**. These calculations and shared-buffer setup are in the [[source-tab:block-map|kernel implementation ↗]].

<p id="q8-working-storage"><strong>The same function creates the working storage.</strong></p>

<p class="q-next">Call tree: <a href="#q-source-6-node-gpu-external-memory">06-C · external_memory</a> · <a href="#q-source-6-node-shared">shared slot pairs</a> · <a href="#q-source-6-node-iterator">TileTensorIter</a> · <a href="#q-source-6-node-gpu-local-operands">private operand fragments</a> · <a href="#q-source-6-node-accumulators">private accumulators →</a></p>

For this configuration, each block has shared input buffers, while each thread has its own accumulator fragment:

```text
ONE BLOCK
│
├─ Shared input buffers
│  └─ Accessible by the block's 128 threads
│
└─ Private accumulator fragments
   ├─ Thread 0:   128 running sums
   ├─ Thread 1:   128 running sums
   ├─ ...
   └─ Thread 127: 128 running sums

   Together: 128 × 128 = 16,384 running sums
                        = this block's output tile
```

The accumulator values start at zero. Their allocation and the call that updates them are [[source-tab:accumulator|here ↗]].

<p id="q8-chunk-pipeline"><strong><code>multistage_mma</code> performs the repeated chunk calculations.</strong></p>

<p class="q-next">Call tree: <a href="#q-source-6-node-multistage-mma">06-C · complete pipeline</a> · <a href="#q-source-6-node-prefetch">initial fill</a> · <a href="#q-source-6-node-k-loop">all 128 chunks →</a></p>

<p class="q-next">Follow the copies: <a href="#q-source-6-node-copy-helper">issue</a> → <a href="#q-source-6-node-copy-commit">commit per thread</a> → <a href="#q-source-6-node-copy-wait">wait per thread</a> → <a href="#q-source-6-node-input-barrier">meet at the block barrier</a> → <a href="#q-source-6-node-gpu-refill">reuse slot 0 for chunk 4</a></p>

For our block, the logical work is:

```text
Chunk 0: features 0–31
│
├─ Stage X rows 0–127, features 0–31
├─ Stage B features 0–31, columns 0–127
└─ Four warps update their own accumulator fragments

Chunk 1: features 32–63
│
├─ Stage the next input regions
└─ Four warps ADD to their existing accumulator fragments

...

Chunk 127: features 4064–4095
│
├─ Stage the final input regions
└─ Four warps complete their accumulator fragments
```

For every chunk, each warp performs:

```text
Its A region          Its logical B region
  [64,32]         ×          [32,64]
                  │
                  ▼
       Add to its [64,64] running results
```

The source pipelines this work: it stages upcoming input chunks while processing earlier chunks. The shared-memory buffers are reused as computation progresses. This all happens inside [[source-tab:prefetch|multistage_mma ↗]].

<p id="q8-mma-updates"><strong><code>TensorCore.mma</code> updates the running answers using the loaded fragments.</strong></p>

<p class="q-next">Call tree: <a href="#q-source-6-node-mma-wrapper">06-C · select register fragments</a> · <a href="#q-source-6-node-tensor-mma">update the warp's answers →</a></p>

For Warp 0's output position `C[5,10]`, its effect over time is:

```text
Initially:
    accumulator for C[5,10] = 0

After chunk 0:
    accumulator = sum of X[5,k] × B[k,10], k = 0…31

After chunk 1:
    accumulator = sum of X[5,k] × B[k,10], k = 0…63

...

After chunk 127:
    accumulator = sum of X[5,k] × B[k,10], k = 0…4095
                = completed C[5,10]
```

The warp's threads execute the matrix instructions cooperatively, updating their distributed fragments. The helper repeatedly passes the existing accumulator as an input and writes back the updated value; see [[source-tab:tensor-core-mma|TensorCore.mma ↗]].

<p id="q8-output-stores"><strong>Finally, the kernel stores the answers.</strong></p>

<p class="q-next">Call tree: <a href="#q-source-6-node-output-stage">06-C · convert and stage</a> · <a href="#q-source-6-node-output-barrier">barrier</a> · <a href="#q-source-6-node-output-copy">store C →</a></p>

For this BF16 output path, the implementation converts and stages the completed accumulator fragments through shared memory, then writes them to C. The relevant [[source-tab:store-stage|output-store code is here ↗]].

```text
Each thread's completed accumulator fragment
                         │
                         ▼
            Convert/stage output values
                         │
                         ▼
             Store at assigned C positions

Warp 0 → upper-left   64×64
Warp 1 → upper-right  64×64
Warp 2 → lower-left   64×64
Warp 3 → lower-right  64×64
                         │
                         ▼
              Completed 128×128 block
```

All 384 blocks perform this process for their assigned regions:

```text
384 completed blocks × 128 × 128 values
    = 6,291,456 values
    = complete C[512,12288]

C columns     0–4095   → Q
C columns  4096–8191   → K
C columns 8192–12287   → V
```

The host's enqueue call may return while this GPU work is still running. A later consumer must wait for the appropriate execution dependency before using the completed output. See the [source call tree's enqueue explanation](#q-source-6-node-enqueue).

Return to [07 · Chunks and warps](#q-chunks-warps) or [06 · Source call tree](#q-source-call-tree).
