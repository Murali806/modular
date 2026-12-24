<p class="q-scope"><strong>SOURCE</strong> · One device, Llama 2 7B dimensions, ordinary unquantized BF16 route. Source excerpts are copied from the checked repository. Section 04a uses an illustrative generic NVIDIA configuration; no GPU dispatch, timing or occupancy was measured.</p>

<nav class="q-nav" aria-label="Implementation sections"><a href="#q-equation">00 · Object map</a><a href="#q-python">01 · Python files</a><a href="#q-graph">02 · Graph</a><a href="#q-mojo">03 · Mojo adapter</a><a href="#q-dispatch">04 · Dispatch</a><a href="#q-4a">04a · Detailed kernel walkthrough</a><a href="#q-math-overview">04a.00 · All the math</a></nav>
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
**One connected calculation, without source code.** Follow the nine steps below in the same order as the detailed sections. Steps 1–6 complete the ordinary product; steps 7–8 explain boundaries and an optional alternate schedule; step 9 follows the result into attention.

**SOURCE · illustrative arithmetic.** Use the same generic NVIDIA configuration as the detailed walkthrough: 512 tokens, BF16 inputs/output, FP32 accumulation, block tile 128×128, K chunk 32, warp tile 64×64, four pipeline stages, one warp K partition, no split-K and direct output stores.

<div id="q-execution-primer" class="q-visual" aria-labelledby="q-execution-primer-title">
<h4 id="q-execution-primer-title">Grid, block, warp, thread and SM · work versus hardware</h4>
<p><strong>A kernel is a GPU function. One ordinary kernel launch creates one grid of work.</strong> The GPU schedules that grid's blocks onto its physical SMs. Launching more work reuses the same hardware.</p>
<p class="q-scroll-hint q-visual-caption">Scroll tables and the diagram sideways to see all columns.</p>
<table>
<thead><tr><th scope="col">Term</th><th scope="col">Meaning</th><th scope="col">This walkthrough</th></tr></thead>
<tbody>
<tr><th scope="row">Grid · logical</th><td>All blocks belonging to one kernel launch; its dimensions count blocks.</td><td>(96,4,1) = 384 blocks.</td></tr>
<tr><th scope="row">Block · logical</th><td>A group of threads scheduled together on one SM, with block-local shared memory and barriers.</td><td>(128,1,1) = 128 threads; computes a 128×128 output tile.</td></tr>
<tr><th scope="row">Warp · execution group</th><td>Threads from one block grouped for instruction execution. NVIDIA fixes the group width at 32; the kernel's block size determines how many groups it needs.</td><td>128/32 = 4 warps per block.</td></tr>
<tr><th scope="row">Thread · logical</th><td>One instance of the kernel program, with its own indices and values. It occupies a lane within a warp.</td><td>Thread 77 belongs to warp 2, lane 13; handles fragments of several outputs.</td></tr>
<tr><th scope="row">SM · physical</th><td>Streaming Multiprocessor: a processor containing schedulers, registers, shared memory and arithmetic units.</td><td>A full A100 has 108 SMs; each runs resident blocks.</td></tr>
</tbody>
</table>
<p><strong>Logical counts:</strong> 1 grid, 384 blocks, 4 warps/block, 128 threads/block and 49,152 threads across this launch. <strong>Physical resources:</strong> 108 SMs and their register files, memories, schedulers and execution units. <strong>Hardware rules:</strong> 32 threads/warp and the capacity limits below. A 128×128 tile describes data, while 128 threads describes workers.</p>
<h4>One grid can use many SMs; one SM can serve multiple grids</h4>
<pre tabindex="0" aria-label="Schematic assignment of blocks from two independent grids to SMs"><code>LOGICAL WORK                         PHYSICAL GPU
Launch A → Grid A: A0, A1, A2, ... ─┐
                                  ├─ scheduler ─┬─ SM 0: [A0] [A1]
Launch B → Grid B: B0, B1, B2, ... ─┘             ├─ SM 1: [A2] [B0]
                                                └─ other SMs

Work hierarchy: grid → blocks → warps → threads
Placement: all threads of one block execute on one SM
Completed block releases resources → another block can start</code></pre>
<p class="q-visual-caption">SOURCE · Schematic placement when independent launches can overlap and resources fit. A0/B0 label example blocks; order and placement vary. Grid A can compute Q/K/V together. Grid B represents another independent kernel, if present.</p>
<p><strong>Grids per SM:</strong> there is no fixed “N grids inside one SM” arrangement. An SM hosts <em>blocks</em>, potentially drawn from several grids. Dependencies can require launches to run in sequence. CUDA lists up to <strong>128 resident grids per device</strong> for SM80; this is a GPU-wide ceiling, not a per-SM allocation or a guarantee of overlap.</p>
<h4>Blocks per grid · how much work was launched</h4>
<p>Multiply the grid dimensions: <strong>96 × 4 × 1 = 384 blocks here</strong>. The chosen dimensions depend on output coverage. For an ordinary A100 launch, grid x can be at most <strong>2³¹−1</strong> blocks; y and z can each be at most <strong>65,535</strong>. A 1D grid therefore supports up to 2,147,483,647 blocks. These are launch limits; blocks become resident as resources free up.</p>
<h4>Blocks per SM · how much work can be resident at once</h4>
<p><strong>Resident</strong> means the block has resources allocated on an SM, whether its warps are ready to execute or waiting. A100's architectural ceiling is <strong>32 resident blocks per SM</strong>. The kernel's resource usage can lower it. An SM can process many more blocks over time.</p>
<table>
<thead><tr><th scope="col">A100 / SM80 limit</th><th scope="col">Scope</th><th scope="col">Effect for this kernel</th></tr></thead>
<tbody>
<tr><th scope="row">1,024 threads</th><td>Maximum in one block</td><td>Our chosen block contains 128 threads.</td></tr>
<tr><th scope="row">32 resident blocks</th><td>One SM, across its resident work</td><td>At most 32 before checking other resources.</td></tr>
<tr><th scope="row">2,048 resident threads</th><td>One SM</td><td>floor(2048/128) = 16 such blocks.</td></tr>
<tr><th scope="row">64 resident warps</th><td>One SM</td><td>floor(64/4) = 16 such blocks.</td></tr>
<tr><th scope="row">Up to 164 KiB shared memory</th><td>One SM; configured capacity matters</td><td>64 KiB/block → floor(164/64) = 2 at most.</td></tr>
<tr><th scope="row">65,536 32-bit registers</th><td>One SM</td><td>Actual allocated registers per block impose another limit.</td></tr>
</tbody>
</table>
<div class="q-residency-bound">
<strong>This configuration: at most two resident blocks per SM</strong>
<p class="q-equation">resident blocks ≤ min(32, 16, 16, 2, register limit) ≤ 2</p>
<p>Two such blocks would contain <strong>8 resident warps and 256 resident threads</strong>. The remaining grid blocks start as resources become available. This is a source-derived upper bound: shared-memory configuration, allocation overhead, compiler register use and other resident work determine the actual count.</p>
</div>
<p><strong>Resident warps and warp schedulers count different things.</strong> A100 can retain up to 64 warps on an SM and has four schedulers that issue instructions from ready warps. Being resident does not mean all those warps issue an instruction in the same cycle.</p>
<p class="q-visual-caption">SOURCE · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#thread-hierarchy">Thread hierarchy</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#concurrent-kernel-execution">Concurrent launches</a> · <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications">SM80 limits</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/ampere-tuning-guide/index.html#occupancy">Ampere residency limits</a> · [[config-shared|kernel shared-memory calculation]]</p>
<p><a href="#q-hardware-map">See the A100 SM resource diagram →</a> · <a href="#q-grid-explorer">Explore this launch's tiles, warps and threads →</a></p>
</div>

<div id="q-hardware-map" class="q-visual" aria-labelledby="q-hardware-title">
<h4 id="q-hardware-title">Hardware example · NVIDIA A100 · Ampere / SM80</h4>
<p><strong>Use one full A100 with 108 SMs</strong> as the hardware context for this walkthrough. A100 supports the BF16 Tensor Core math and asynchronous input copies used by this generic kernel.</p>
<p class="q-visual-caption">SOURCE · Selected teaching configuration: the tile sizes below come from MatmulConfig defaults. Actual MAX dispatch can choose other configurations. No A100 execution was measured here. The 108-SM diagram assumes the full GPU, with no MIG partition.</p>
<p><a href="#q-physical-inventory">Physical parts and counts →</a> · <a href="#q-scheduler-explorer">How the two levels of scheduling work →</a></p>
<div class="q-launch-levels">
<div><strong>1 grid</strong><b>(96, 4, 1)</b><span>384 blocks for this launch</span></div>
<div><strong>Each block</strong><b>(128, 1, 1) threads</b><span>4 warps = 128 threads</span></div>
<div><strong>Each warp</strong><b>32 threads</b><span>Lane IDs 0–31</span></div>
<div><strong>Each thread</strong><b>One execution lane</b><span>Its own registers and accumulator fragments</span></div>
</div>
<p class="q-hardware-arrow">↓ GPU scheduling assigns whole blocks to available SMs ↓</p>
<div class="q-gpu-package">
<strong>A100 GPU · 108 physical Streaming Multiprocessors (SMs)</strong>
<div class="q-sm-strip"><span>SM 0</span><span>SM 1</span><span>…</span><span>SM 107</span></div>
<div class="q-sm-detail">
<strong>Zoom into one SM · schematic placement</strong>
<p>An SM is a physical processor that runs resident blocks using the resources below.</p>
<div class="q-sm-resources">
<div><strong>Registers · 256 KiB per SM</strong><p>65,536 slots × 32 bits hold thread-local values: addresses, operands and partial sums. Here each thread logically holds 128 FP32 accumulator values; compiler allocation also needs other registers.</p></div>
<div><strong>Shared memory · up to 164 KiB per SM</strong><p>Threads in a block exchange and reuse data here. This configuration uses 4 × 16 KiB = 64 KiB per block for staged A/B chunks. Waits and barriers make chunks ready before use or reuse.</p></div>
<div><strong>4 warp schedulers per SM</strong><p>Each selects a ready warp from its assigned warps and issues its next instruction. A warp waiting for data lets another ready warp progress. These schedulers serve warps from resident blocks over time.</p></div>
<div><strong>Arithmetic units per SM</strong><p>4 Tensor Cores execute matrix multiply-accumulate; BF16 products update FP32 sums here. 64 FP32 CUDA cores handle scalar float math; 64 INT32 units handle integer math such as indices. Load/store units move data.</p></div>
</div>
<p class="q-hardware-arrow">Global A/B → shared chunks → register operands → Tensor Core MMA → FP32 sums → BF16 shared tile → global C</p>
<div class="q-resident-block">
<strong>One resident block · all 128 threads run on this SM</strong>
<div class="q-hardware-warps"><span><strong>Warp 0</strong><br>threads 0–31</span><span><strong>Warp 1</strong><br>threads 32–63</span><span><strong>Warp 2</strong><br>threads 64–95</span><span><strong>Warp 3</strong><br>threads 96–127</span></div>
<p>Thread 77 → warp 2, lane 13: 77 = 2×32 + 13.</p>
</div>
<p class="q-visual-caption">An SM can host multiple blocks when registers, shared memory and thread limits permit. All four warps of one block stay together on one SM. Block-to-SM assignment and execution order are decided at runtime.</p>
<p class="q-visual-caption">Four warps per block is this kernel's choice; four schedulers per SM is A100 hardware shared by resident warps.</p>
</div>
</div>
<p><strong>Whole launch:</strong> 384 blocks × 4 warps = 1,536 warps; × 32 = <strong>49,152 logical threads</strong>. These are totals across the launch. The hardware reuses its execution resources as work progresses; a thread is not a dedicated CUDA core.</p>
<p><strong>Keep the units clear:</strong> 128×128 is a block's <em>output tile</em> (16,384 values). (128,1,1) is its <em>thread layout</em> (128 threads). Likewise, a warp's 64×64 tile is computed cooperatively by 32 threads.</p>
<p>The output shape and tile sizes determine the grid; SMs supply execution resources. <a href="#q-grid-explorer">Animate the counts and inspect a tile →</a></p>
</div>

SOURCE · [[config|selected tile configuration]] · [[config-grid|grid and block dimensions]] · [NVIDIA A100 hardware](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) · [Ampere features](https://docs.nvidia.com/cuda/archive/12.1.0/ampere-tuning-guide/index.html) · [SMs, blocks and warps](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

<div id="q-physical-inventory" class="q-visual" aria-labelledby="q-physical-title">
<h4 id="q-physical-title">What physically exists inside this A100?</h4>
<p><strong>Hardware context: a full A100, Ampere / SM80, with 108 enabled SMs.</strong> Use the 40 GB model for the memory diagram. The 80 GB model has more HBM capacity; a MIG partition exposes a subset of GPU resources. The GA100 die design has 128 SMs, while the A100 product enables 108.</p>
<p class="q-scroll-hint q-visual-caption">Scroll the table sideways to compare per-SM and whole-GPU counts.</p>
<table>
<thead><tr><th scope="col">Physical resource</th><th scope="col">One SM</th><th scope="col">Full A100 · 108 SMs</th><th scope="col">Purpose</th></tr></thead>
<tbody>
<tr><th scope="row">SM processors</th><td>1</td><td>108 enabled</td><td>Execute the resident blocks.</td></tr>
<tr><th scope="row">Processing partitions</th><td>4</td><td>432</td><td>Each has its own scheduler, register-file partition and execution units.</td></tr>
<tr><th scope="row">Warp schedulers / dispatch units</th><td>4 / 4</td><td>432 / 432</td><td>Select eligible warp instructions and send them to execution pipelines.</td></tr>
<tr><th scope="row">32-bit register slots</th><td>65,536 = 256 KiB</td><td>7,077,888 = 27 MiB, distributed</td><td>Hold thread values and accumulators.</td></tr>
<tr><th scope="row">FP32 CUDA cores</th><td>64</td><td>6,912</td><td>Scalar floating-point arithmetic, including fused multiply-add.</td></tr>
<tr><th scope="row">INT32 units</th><td>64</td><td>6,912</td><td>Integer arithmetic, including index calculations.</td></tr>
<tr><th scope="row">FP64 units</th><td>32</td><td>3,456</td><td>Double-precision arithmetic.</td></tr>
<tr><th scope="row">Tensor Cores</th><td>4</td><td>432</td><td>Matrix multiply-accumulate; this example uses BF16 inputs and FP32 sums.</td></tr>
<tr><th scope="row">Load/store units</th><td>32</td><td>3,456</td><td>Execute memory instructions.</td></tr>
<tr><th scope="row">Combined L1 data / shared-memory storage</th><td>192 KiB</td><td>108 local pools = 20.25 MiB</td><td>Physical on-chip storage partitioned between cache and shared memory.</td></tr>
<tr><th scope="row">Shared-memory capacity within that pool</th><td>Up to 164 KiB</td><td>108 separate allocations of capacity; no common shared-memory pool</td><td>Per-block scratch space. Capacity depends on the configured carveout.</td></tr>
<tr><th scope="row">L2 cache</th><td>Access to GPU-wide cache</td><td>40 MB</td><td>Cache global-memory traffic across SMs.</td></tr>
<tr><th scope="row">HBM device memory</th><td>Access through the memory system</td><td>40 GB in this selected model</td><td>Store weights, inputs, output tensors and other long-lived buffers.</td></tr>
</tbody>
</table>
<p class="q-visual-caption">SOURCE · Counts from NVIDIA's <a href="https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf">A100 whitepaper, Table 2 and SM diagram</a> and <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">Ampere architecture description</a>. Whole-GPU arithmetic multiplies per-SM counts by 108. KiB = 1024 bytes; MB/GB retain NVIDIA's product labels.</p>
<pre tabindex="0" aria-label="Physical memory and execution units of an A100 SM"><code>A100 GPU + HBM package
├─ HBM: 40 GB device memory ← weights / A / C buffers
├─ Memory controllers and on-chip interconnect
├─ L2 cache: 40 MB
└─ 108 enabled SMs
   └─ one SM
      ├─ Instruction cache: stores the kernel instructions
      ├─ 192 KiB combined L1 data / shared-memory storage
      │  └─ up to 164 KiB configured for block shared memory
      └─ 4 processing partitions; EACH contains:
         ├─ 1 warp scheduler → 1 dispatch unit
         ├─ 16,384 × 32-bit register slots = 64 KiB
         ├─ 16 FP32 + 16 INT32 + 8 FP64 arithmetic units
         ├─ 1 Tensor Core + 8 load/store units
         └─ instruction cache and special-function hardware</code></pre>
<p>Special-function hardware handles operations such as approximate reciprocal and transcendental functions. Instruction caches hold code; L1/L2 caches hold data. Copy engines, PCIe/NVLink interfaces and memory controllers move data around the GPU and between devices. The table focuses on the resources used to explain this GEMM.</p>
<h4>How many “physical threads”?</h4>
<p><strong>A thread is a program instance with hardware-backed execution state.</strong> A100 can retain up to <strong>2,048 resident threads = 64 warps per SM</strong>. Across 108 SMs, the theoretical capacity is <strong>221,184 resident thread contexts</strong>, subject to each kernel's resource needs. Arithmetic pipelines serve those contexts over time.</p>
<div class="q-residency-bound">
<strong>Three different counts in this example</strong>
<p>6,912 FP32 cores: physical scalar arithmetic units.<br>221,184 thread contexts: GPU-wide architectural residency ceiling.<br>49,152 threads: logical work launched by this QKV kernel.</p>
<p>The <a href="#q-execution-primer">64 KiB/block bound</a> permits at most two of these blocks on one SM: 256 resident threads. If every SM achieved that bound, at most 27,648 threads from this grid would be resident together. Register use and other limits can reduce that number.</p>
</div>
<p>Thread 77's register values stay in its assigned register storage while its warp waits. The next instruction may use an integer unit, a load/store pipeline or Tensor Core machinery. Hardware allocation associates a warp with an SM partition; no whole CUDA core is permanently reserved for thread 77.</p>
<p class="q-visual-caption">SOURCE · <a href="https://docs.nvidia.com/cuda/ampere-tuning-guide/#occupancy">Ampere occupancy limits</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#hardware-multithreading">Thread state and hardware multithreading</a>. Counts above describe capacity and source-derived bounds, with no measured occupancy.</p>
<h4>What the registers and shared memory hold here</h4>
<pre tabindex="0" aria-label="Separate roles of global memory, shared memory and registers"><code>HBM / cached global buffers
  A[512,4096] and Wstack[12288,4096]
       │ asynchronous input copies
       ▼
SM shared memory: this block's 64 KiB allocation
  4 reusable slots × (A chunk 8 KiB + B chunk 8 KiB)
       │ wait for data, then load operand fragments
       ▼
Thread register values → Tensor Core MMA → FP32 accumulator values
       │ after all 128 K chunks
       ▼
Reuse shared storage for BF16 output staging → global C[512,12288]</code></pre>
<p>The four warps hold 128 logical FP32 accumulator values per thread: <strong>128 threads × 128 values × 4 bytes = 64 KiB</strong> of accumulator values per block. Addresses and operand fragments need additional registers. The compiled register count and any spilling determine the actual allocation. The SM's <strong>256 KiB register file</strong> and its <strong>192 KiB L1/shared pool</strong> are separate physical storage; 164 KiB shared memory is a carveout of the latter.</p>
<p class="q-visual-caption">SOURCE · [[accumulators|accumulator layout]] · [[config-shared|shared-storage calculation]] · [[store-stage|output staging]]. The teaching arithmetic counts values; compiler register allocation can differ.</p>
<h4>How many multiply-accumulate units?</h4>
<p><strong>MAC</strong> means multiply-accumulate: s ← s + a×b. Floating-point fused multiply-add (FMA) counts as two FLOPs: one multiply and one add. State the precision and unit type when comparing counts.</p>
<table>
<thead><tr><th scope="col">Path</th><th scope="col">Physical units per SM</th><th scope="col">Peak arithmetic throughput per SM</th></tr></thead>
<tbody>
<tr><th scope="row">Scalar FP32 FMA</th><td>64 FP32 cores</td><td>64 FMA/clock = 128 FLOPs/clock.</td></tr>
<tr><th scope="row">Dense BF16 Tensor Core MMA</th><td>4 Tensor Cores</td><td>4 × 256 = 1,024 FMA-equivalents/clock = 2,048 FLOPs/clock.</td></tr>
</tbody>
</table>
<p>Across 108 SMs, the Tensor Core rate is <strong>110,592 dense BF16 FMA-equivalents per clock</strong>. This is a throughput count; the physical inventory lists <strong>432 Tensor Cores</strong>. One warp's 16×8×16 matrix update contains 2,048 multiply-add contributions and takes multiple cycles. A warp collectively supplies its fragments; one thread does not own a Tensor Core. This QKV example uses dense math; sparse peak rates require a different contract.</p>
<p class="q-visual-caption">SOURCE · <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">Tensor Core rates and BF16 support</a> · <a href="https://developer.download.nvidia.cn/video/gputechconf/gtc/2020/presentations/s21730-inside-the-nvidia-ampere-architecture.pdf">NVIDIA architects' presentation: matrix instructions and cycles</a>. Peak throughput assumes enough ready work; it is distinct from instruction latency and measured kernel speed.</p>
</div>

<div id="q-scheduler-explorer" class="q-visual" aria-labelledby="q-scheduler-title">
<h4 id="q-scheduler-title">How scheduling works · launch → block admission → warp instructions</h4>
<pre tabindex="0" aria-label="Host launch, GPU block scheduling and SM warp instruction issue"><code>Host submits a kernel grid and its dependencies
       ↓ launch becomes ready
GPU work distribution: choose blocks whose resources fit on an SM
       ↓ admit a block; reserve registers, shared memory and warp slots
SM: split its threads into warps; assign warps to processing partitions
       ↓ each partition has its own warp scheduler
Check next instruction: dependencies ready? execution pipeline available?
       ├─ eligible warp → select → dispatch instruction → execution unit
       └─ waiting warp → retain state; select other eligible work
             ↑ results / memory / required synchronization complete
       ↓ all threads of a block finish
Release block resources → admit another pending block</code></pre>
<p><strong>Block scheduling chooses placement; warp scheduling chooses the next instruction to issue.</strong> The four warp schedulers are inside each SM. Each serves its assigned resident warps; hardware dependency tracking (including scoreboards) prevents an instruction from consuming a result before it is ready. If every assigned warp is blocked, that scheduler has an idle issue opportunity.</p>
<p>An A100 partition can issue a warp instruction at up to one per clock when eligible work and the required pipeline are available. Execution can take multiple cycles. Four schedulers therefore do not imply that four entire warps finish every clock. Registers hold waiting warps' state, so selecting another resident warp needs no CPU intervention or save-to-HBM step.</p>
<p class="q-visual-caption">SOURCE · <a href="https://docs.nvidia.com/nsight-compute/ProfilingGuide/#sections-and-rules">Nsight Compute: resident, eligible and issued warps</a> · <a href="https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html#hardware-multithreading">Hardware scheduling</a> · <a href="https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/">A100 SM partition diagram</a>. CUDA does not guarantee a fixed block order or a round-robin warp policy.</p>
<h4>Step through one scheduler's decisions</h4>
<p>A0 and B0 represent warps from two resident blocks assigned to the same scheduler in this sketch. Other warps and the other three schedulers also run. These are illustrative events at a reading pace; the sequence is not a cycle-accurate GPU simulation.</p>
<div class="q-animation-controls" hidden>
<button type="button" data-scheduler-action="back">Previous event</button>
<button type="button" data-scheduler-action="play" aria-pressed="false">Play scheduling</button>
<button type="button" data-scheduler-action="next">Next event</button>
<button type="button" data-scheduler-action="reset">Restart scheduling</button>
<span id="q-scheduler-progress">1 / 7</span>
</div>
<div class="q-scheduler-state" hidden>
<div data-scheduler-warp="a"><strong>Warp A0</strong><span></span></div>
<div data-scheduler-warp="b"><strong>Warp B0</strong><span></span></div>
<div class="q-scheduler-issue"><strong>Scheduler / dispatch</strong><span id="q-scheduler-issued"></span></div>
</div>
<ol class="q-derivation q-scheduler-events" aria-live="polite">
<li data-a="queued" data-b="queued" data-issue="Waiting for block admission"><strong>1 · Blocks are pending.</strong><p>The launch has 384 blocks. GPU work distribution considers an SM with room for blocks A and B. Assume both fit the compiled register and shared-memory requirements.</p></li>
<li data-a="eligible" data-b="eligible" data-issue="Choose an eligible instruction"><strong>2 · Blocks become resident.</strong><p>Resources are reserved and their warps are assigned. A0 and B0 now have hardware-backed state on this partition. Other pending blocks remain available for later admission.</p></li>
<li data-a="issued" data-b="eligible" data-issue="A0 → memory pipeline"><strong>3 · Issue A0's input-memory work.</strong><p>The memory system begins fetching data. A0 can execute independent instructions, but a later instruction that requires unavailable data must wait.</p></li>
<li data-a="waiting" data-b="issued" data-issue="B0 → Tensor Core pipeline"><strong>4 · Issue ready work from B0.</strong><p>A0 reaches a data dependency. B0 has ready operand fragments, so the scheduler can issue B0's matrix instruction. A0's register state remains allocated. This hides some memory latency with useful work.</p></li>
<li data-a="issued" data-b="waiting" data-issue="A0 → Tensor Core pipeline"><strong>5 · A0 becomes eligible again.</strong><p>Its required data and synchronization are complete. The scheduler can select A0's next matrix instruction when that pipeline can accept it. Here B0 is waiting on an earlier result.</p></li>
<li data-a="waiting" data-b="waiting" data-issue="No eligible warp → idle issue opportunity"><strong>6 · Both can wait.</strong><p>If these are the only assigned warps and both depend on unfinished work, this scheduler cannot issue. Other partitions may still make progress. Increasing resident work helps only when it supplies eligible instructions.</p></li>
<li data-a="finished" data-b="resident" data-issue="Block A completes → room for a pending block"><strong>7 · Resources are reused.</strong><p>After all of block A's warps finish, its block allocation can be released. Another pending block can enter the SM. A0 finishing by itself is not enough to declare the whole block complete.</p></li>
</ol>
<p><strong>For this GEMM:</strong> staged asynchronous copies bring later K chunks while ready chunks feed MMA. Copy waits and block barriers protect shared-memory reuse. The compiler supplies instructions and resource requirements; GPU scheduling decides which eligible instructions progress.</p>
<p class="q-visual-caption">SOURCE · [[prefetch|input prefetch]] · [[mma-call|matrix instruction loop]] · <a href="https://docs.nvidia.com/nsight-compute/ProfilingGuide/#warp-stall-reasons">Warp waiting reasons</a>. Animation labels are a conceptual model, with no measured scheduling trace.</p>
<p><a href="#q-physical-inventory">Back to physical resource counts ↑</a> · <a href="#q-grid-explorer">Continue with the QKV tile calculation →</a></p>
</div>

```text
A [512,4096]          normalized token activations
Wstack [12288,4096]   WQ above WK above WV; 4096 rows per projection

C = A × Wstackᵀ = [ Q | K | V ]                 C [512,12288]
C[m,n] = Σ over k=0…4095 of A[m,k] × Wstack[n,k]

M=512 tokens     N=12288 output features     K=4096 input features
K in the sum is the reduction width; the middle output slice is the key tensor.
```

### 1 · Divide the output into block tiles — [04a.1](#q-tile-launch)

**Begin with the output rectangle.** Its 512 rows represent 512 tokens. Each row contains 4096 Q features, 4096 K features and 4096 V features, giving 3×4096 = **12,288 columns**.

| Number | Where it comes from | What it counts |
|---|---|---|
| 512 | The example's prefill token count | Rows of the output matrix |
| 12,288 | 4096 Q + 4096 K + 4096 V | Columns of the output matrix |
| 128×128 | The chosen block tile for this walkthrough | Output values covered by one block |
| 64×64 | The chosen warp tile for this walkthrough | Output values covered by one warp |
| 32 | NVIDIA's warp size | Threads cooperating in one warp |

The block and warp tile sizes are kernel configuration choices. Once those sizes are selected, division tells us how many tiles cover the output. **A tile is a rectangle of output values. A block is the group of threads that computes that rectangle.**

<div id="q-grid-explorer" class="q-visual" data-stage="0">
<h4>Build the grid, then zoom into one block</h4>
<p>Use Next to follow the six calculations. Play advances the explanation. Select a tile to inspect its output coordinates.</p>
<div class="q-animation-controls" hidden>
<button type="button" data-grid-action="back">Previous</button>
<button type="button" data-grid-action="play" aria-pressed="false">Play</button>
<button type="button" data-grid-action="next">Next</button>
<button type="button" data-grid-action="reset">Restart</button>
<span id="q-grid-progress">1 / 6</span>
</div>
<ol class="q-derivation" aria-live="polite">
<li><strong>Divide the 512 rows into groups of 128.</strong><p>Rows 0–127, 128–255, 256–383 and 384–511 form four row tiles.</p><p class="q-equation">512 ÷ 128 = 4 row tiles</p></li>
<li><strong>Divide the 12,288 columns into groups of 128.</strong><p>Each vertical strip is 128 output features wide. There are 96 strips across the entire QKV output.</p><p class="q-equation">12,288 ÷ 128 = 96 column tiles</p></li>
<li><strong>Count the intersections of rows and columns.</strong><p>Every row tile crosses all 96 column tiles. Each intersection is one block's 128×128 output tile. Grid x counts columns, y counts rows, and z is 1 for this ordinary schedule.</p><p class="q-equation">grid = (96, 4, 1) → 96 × 4 × 1 = 384 blocks</p></li>
<li><strong>Divide one block's tile among its warps.</strong><p>A 128×128 tile contains two 64-row groups and two 64-column groups. Their four intersections belong to warps 0, 1, 2 and 3.</p><p class="q-equation">(128 ÷ 64) × (128 ÷ 64) = 2 × 2 = 4 warps</p></li>
<li><strong>Count the threads in those four warps.</strong><p>Each NVIDIA warp contains 32 threads. The four warps cooperate to compute the block's 16,384 output values, with distributed accumulators across their threads.</p><p class="q-equation">4 warps × 32 threads = 128 threads per block</p></li>
<li><strong>Locate the Q, K and V column tiles.</strong><p>Each projection is 4096 columns wide. Dividing by 128 gives 32 tile columns per projection. Zero-based numbering puts Q first, then K, then V.</p><p class="q-equation">4096 ÷ 128 = 32 → Q 0–31 · K 32–63 · V 64–95</p></li>
</ol>
<div class="q-matrix-scroll" tabindex="0" aria-label="Output grid diagram, scroll horizontally on a narrow screen">
<div class="q-matrix-diagram">
<div class="q-matrix-heading">512 token rows ↓<br>12,288 output columns →</div>
<div class="q-band-headings"><div>Q · 4096 columns<br>tile columns 0–31</div><div>K · 4096 columns<br>tile columns 32–63</div><div>V · 4096 columns<br>tile columns 64–95</div></div>
<div class="q-row-labels"><span>rows 0–127</span><span>128–255</span><span>256–383</span><span>384–511</span></div>
<div class="q-output-grid" role="img" aria-label="Four rows of tiles and 96 columns of tiles. Q, K and V each have 32 columns of tiles.">
<div class="q-projection-band q-band-q"></div><div class="q-projection-band q-band-k"></div><div class="q-projection-band q-band-v"></div><div class="q-selected-tile" style="--tile-column:1;--tile-row:0"></div>
</div>
</div>
</div>
<p class="q-visual-caption">Each small rectangle represents one 128×128 output tile. The display enlarges the row height for readability. Scroll the grid horizontally on narrow screens.</p>
<p id="q-selected-description" class="q-selection-readout" aria-live="polite">Selected Q tile (row 0, column 1) covers output rows 0–127 and columns 128–255.</p>
<div class="q-inspect-controls" hidden>
<label>Tile row <input id="q-tile-row" type="range" min="0" max="3" value="0"><output id="q-tile-row-value" for="q-tile-row">0</output></label>
<label>Tile column <input id="q-tile-column" type="range" min="0" max="95" value="1"><output id="q-tile-column-value" for="q-tile-column">1</output></label>
<div class="q-projection-picks"><button type="button" data-projection-column="0">First Q tile</button><button type="button" data-projection-column="32">First K tile</button><button type="button" data-projection-column="64">First V tile</button></div>
<label>Inspect warp <select id="q-warp-choice"><option value="0">Warp 0</option><option value="1">Warp 1</option><option value="2">Warp 2</option><option value="3">Warp 3</option></select></label>
</div>
<div class="q-block-zoom">
<p><strong>Zoom into the selected 128×128 output tile</strong><br>Split at 64 rows and 64 columns. Each rectangle below belongs to one warp.</p>
<div class="q-warps"><div data-warp="0" class="q-active-warp"><strong>Warp 0 · 32 threads</strong><span>rows 0–63 · columns 128–191</span></div><div data-warp="1"><strong>Warp 1 · 32 threads</strong><span>rows 0–63 · columns 192–255</span></div><div data-warp="2"><strong>Warp 2 · 32 threads</strong><span>rows 64–127 · columns 128–191</span></div><div data-warp="3"><strong>Warp 3 · 32 threads</strong><span>rows 64–127 · columns 192–255</span></div></div>
<div class="q-thread-panel" hidden><p id="q-thread-description">Warp 0 contains block-local threads 0–31.</p><div class="q-lanes" aria-hidden="true"></div><p>The chips show thread numbers. Together the 32 threads compute their 64×64 output region.</p></div>
</div>
<p class="q-visual-caption">The diagram shows logical output ownership. Playback advances teaching steps at a fixed reading pace.</p>
</div>

**Why ceiling division?** Round up when a final partial tile is needed. Here both divisions are exact. With 513 tokens, four groups cover 512 rows and a fifth group covers the remaining row.

```text
512 rows = 128 + 128 + 128 + 128       → 4 row tiles
513 rows = 128 + 128 + 128 + 128 + 1   → 5 row tiles

ceil(513/128) = ceil(4.0078125) = 5
```

The grid uses **(column tiles, row tiles, K partitions)** in this route. The final 1 means one grid partition covers the full reduction width. Applying these choices gives the original calculation below.

```text
row tiles    = ceil(512/128)   = 4
column tiles = ceil(12288/128) = 96
grid         = (96,4,1)       → 384 blocks
warps/block  = (128/64) × (128/64) = 4
threads/block = 4 × 32 = 128

column tiles 0…31 → Q     32…63 → K     64…95 → V
```

Column numbering starts at zero. Tile column j covers output columns 128j through 128j+127, which gives these boundaries.

| Projection | Output columns | Tile columns | Number of tile columns |
|---|---|---|---|
| Q | 0–4095 | 0–31 | 31 − 0 + 1 = 32 |
| K | 4096–8191 | 32–63 | 63 − 32 + 1 = 32 |
| V | 8192–12287 | 64–95 | 95 − 64 + 1 = 32 |

```text
one 128×128 output tile
┌──────────────────┬──────────────────┐
│ warp 0 · 64×64   │ warp 1 · 64×64   │ 64 rows
│ 32 threads       │ 32 threads       │
├──────────────────┼──────────────────┤
│ warp 2 · 64×64   │ warp 3 · 64×64   │ 64 rows
│ 32 threads       │ 32 threads       │
└──────────────────┴──────────────────┘
      64 columns         64 columns

4 warps × 32 threads = 128 threads in this block
```

Each block computes all 4096 input-feature contributions for its output tile. The 384 blocks describe the full launch. Hardware schedules those blocks across the available processing units.

### 2 · Locate Q[5,130] within a block and warp — [04a.2](#q-warp-map)

```text
output coordinate (row 5, column 130)
  → logical block (floor(5/128), floor(130/128)) = (0,1)
  → block region C[0:128,128:256]
  → local coordinate (5,2)
  → warp 0's region C[0:64,128:192]
```

These are logical tile coordinates after any block remapping. Warp 0's 32 lanes collectively hold its 64×64 = 4096 accumulators: 128 values per lane in this configuration. A lane holds fragments of the collective calculation.

### 3 · Bring matching input chunks to the block — [04a.3](#q-input-staging)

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

<div id="q-chunk-explorer" class="q-visual">
<h4>Advance through the 128 input chunks</h4>
<p>Follow the same block (0,1) and the synthetic Q[5,130] example below. The first four products sum to 7.5, and all later products are zero.</p>
<div class="q-animation-controls" hidden><button type="button" data-chunk-action="reset">Restart chunks</button><button type="button" data-chunk-action="play" aria-pressed="false">Play chunks</button><button type="button" data-chunk-action="next">Next chunk</button><label>Completed chunks <input id="q-chunk-count" type="range" min="0" max="128" value="0"></label></div>
<p id="q-chunk-progress" class="q-selection-readout" aria-live="polite">0 / 128 chunks · 0 / 4096 input features accumulated</p>
<progress id="q-chunk-progress-bar" max="128" value="0" aria-label="Completed K chunks"></progress>
<div class="q-chunk-flow"><div><strong>A input chunk</strong><span>[128 rows × 32 features]</span><span id="q-chunk-a">Next · A rows 0–127, features 0–31</span></div><b aria-hidden="true">×</b><div><strong>Transposed weight chunk</strong><span>[32 features × 128 columns]</span><span id="q-chunk-b">Next · Wstack rows 128–255, features 0–31</span></div><b aria-hidden="true">→</b><div class="q-accumulator-card"><strong>Add products to the output tile</strong><span>[128 × 128 FP32 accumulators]</span><span id="q-chunk-sum">Q[5,130] partial sum = 0</span></div></div>
<p id="q-chunk-state">All accumulators start at zero. Advance one chunk to add products from features 0–31.</p>
<p class="q-visual-caption">A shared-memory slot is reused as chunks advance. At 128 completed chunks, the full dot product is ready for the BF16 output store.</p>
<noscript><p>After chunk 0 the example sum is 7.5. After all 128 chunks it is still 7.5, ready for the output store.</p></noscript>
</div>

### 5 · Evaluate one complete value — [04a.5](#q-value)

Use the detailed section's synthetic inputs: the first four products are 1×0.5, 2×1, 3×(−1), and 4×2; every remaining product is zero.

```text
Q[5,130] = 0.5 + 2 − 3 + 8 + 0 = 7.5
chunk 0 contributes 7.5; chunks 1…127 contribute zero

before RoPE: head = floor(130/128) = 1; head channel = 130 mod 128 = 2
Q[5,130] ↔ Q viewed as [512,32,128] at [5,1,2]
```

In the illustrated NVIDIA fragment layout, warp 0 lane 21 holds this accumulator: row = floor(21/4) = 5 and column = 128 + (21 mod 4)×2 = 130. All lanes still participate in the matrix instructions that produce it.

### 6 · Round, rearrange and write the result — [04a.6](#q-store)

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

All tiles are full for M=512. For M=513, ceil(513/128)=5 row tiles: the last starts at row 512 and has only one valid row. Mask/zero-fill out-of-range input positions as required and suppress invalid output stores.

For one-token decode, A is [1,4096] and C is [1,12288]. Wstack stays [12288,4096]; **each output still sums 4096 products**. Dispatch may choose a different small-M or GEMV implementation. The 384-block prefill example does not describe that decode launch.

### 8 · Distinguish the optional ways to divide K — [04a.8](#q-split-k)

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
