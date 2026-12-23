<p class="q-scope"><strong>SOURCE</strong> · One device, Llama 2 7B dimensions, ordinary unquantized BF16 route. Source excerpts are copied from the checked repository. Section 04a uses an illustrative generic NVIDIA configuration; no GPU dispatch, timing or occupancy was measured.</p>

<nav class="q-nav" aria-label="Implementation sections"><a href="#q-equation">00 · Object map</a><a href="#q-python">01 · Python files</a><a href="#q-graph">02 · Graph</a><a href="#q-mojo">03 · Mojo adapter</a><a href="#q-dispatch">04 · Dispatch</a><a href="#q-4a">04a · Detailed kernel walkthrough</a></nav>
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

<!-- q-section:q-4a|04a · One Q projection kernel, step by step: tiles, threads, MMA and output -->
**Start at 04a.1 and follow “Next”.** The same value, `Q[5,130]`, connects the arithmetic, block, warp, accumulator and output buffer.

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
