The architecture table's **03 Q projection** is the query part of a joined Q/K/V projection. In this source route, `qkv_proj(x)` creates one result with Q first, K second and V third. Follow the symbols below to the offline source; open the [implementation guide](q_projection_algo_py_mojo.html) for code beside comments.

<nav class="qp-inpage" aria-label="Call stack sections"><a href="#q-overview">00 · Map</a><a href="#q-startup">01 · Setup</a><a href="#q-trace">02 · Graph</a><a href="#q-compile">03 · Compile</a><a href="#q-runtime">04 · Execute</a><a href="#q-buffers">05 · Buffers</a></nav>

[[section:q-overview|00 · Q projection in the complete attention path]]

**SOURCE · semantic stages.** The tree describes dependencies; compiler fusion may change the launch boundaries.

<pre class="qp-tree" tabindex="0" aria-label="Q projection through attention">One decoder layer: normalized hidden rows x [T,4096]
└─ [[qkv-call|self.qkv_proj(x)]] → qkv [T,12288]
   ├─ Q: columns     0…4095    [T,4096]   ← architecture row 03
   ├─ K: columns  4096…8191    [T,4096]
   ├─ V: columns 8192…12287    [T,4096]
   └─ [[rope-helper|rope_split_store_ragged(...)]] consumes the joined result
      ├─ rotate Q → xq [T,32,128] → [[flash-call|flash_attention_ragged(...)]]
      ├─ rotate K → write this layer's K cache
      └─ retain V → write this layer's V cache</pre>

| Name | Llama 2 7B example | Meaning |
|---|---|---|
| `T` | 512 for this prefill; 1 for one request's next token | Rows in this execution, not the full cached context |
| `D` | 4096 | Input hidden width |
| `Hq`, `Hkv` | 32, 32 | Query and KV head counts for this model |
| `Dh` | 128 | Channels per head; `Hq × Dh = 4096` |
| Q output | `[T,4096]` | The first third of this joined projection |

The [architecture table](../architecture.html) supplies the model geometry. [[qkv-create|The attention constructor]] computes output widths from head counts, so another model with fewer KV heads need not have three equal thirds.

[[/section]]

[[section:q-startup|01 · Startup: checkpoint weights → layer objects]]

**SOURCE · setup relationships and phase order.** Each decoder layer owns its own Q/K/V weights. The example below picks layer 7; the same construction repeats for other layers.

<pre class="qp-tree" tabindex="0" aria-label="Weight and object construction">Checkpoint / normalized state dictionary
├─ [[weights-load|load_weights(...)]] → named weight data
└─ model construction
   └─ attention for layer 7
      └─ [[qkv-create|StackedLinear(in_dim=4096, out_dims=[4096,4096,4096], ...)]]
         ├─ names = [q_proj, k_proj, v_proj]
         ├─ stacked=True: owns an already stacked weight
         └─ stacked=False: owns child projection weights
            └─ during graph tracing: [[stack-concat|ops.concat(weights)]] along output rows

Logical weight view used by the projection
┌───────────────────────────────┐
│ WQ [4096,4096]                 │  rows     0…4095
├───────────────────────────────┤
│ WK [4096,4096]                 │  rows  4096…8191
├───────────────────────────────┤
│ WV [4096,4096]                 │  rows 8192…12287
└───────────────────────────────┘
Wstack [12288,4096] = [output feature, input feature]</pre>

`stacked=False` describes how weights are owned. [[stack-call|StackedLinear.__call__]] still invokes `linear(x, w)` once after obtaining the joined weight. Its Python call builds graph operations; it does not copy and concatenate weights in Python for every generated token. The compiler and initialization path determine when constant preparation and transfers happen.

Read [01 · object arguments](q_projection_algo_py_mojo.html#q-python) for `in_dim`, `out_dims`, `names`, `device`, and the weight lookup.

[[/section]]

[[section:q-trace|02 · Graph tracing: Python calls build a matrix-product operation]]

**SOURCE · graph-construction call tree.** `TensorValue` represents a graph value at this phase.

<pre class="qp-tree" tabindex="0" aria-label="Python to graph call stack">[[llama-forward|Llama forward graph tracing]]
└─ Transformer / decoder layers
   └─ [[block-attention|self.self_attn(..., self.input_layernorm(x), ...)]]
      └─ [[qkv-call|qkv = self.qkv_proj(x)]]
         └─ [[stack-call|StackedLinear.__call__(x)]]
            ├─ [[stack-weight|self.stacked_weight]] → Wstack
            ├─ w = Wstack.to(x.device)
            └─ [[linear-call|linear(x, w, quant_config=..., ...)]]
               └─ ordinary unquantized branch
                  └─ [[linear-default|ops.matmul(x, weight.T, out_dtype=out_dtype)]]
                     └─ [[graph-emit|Graph.current._add_op_generated(rmo.MatmulOp, ...)]]
                        └─ symbolic qkv [T,12288]
                           └─ [[rope-call|rope_split_store_ragged(...)]] builds the next stage</pre>

| Graph input / output | Shape | Role |
|---|---|---|
| `lhs = x` | `[T,4096]` | Normalized hidden rows |
| `rhs = weight.T` | `[4096,12288]` | Transposed logical weight operand |
| `qkv` | `[T,12288]` | Projected features for the next attention stage |

`.T` expresses a transposed operand. A backend may represent that with a transpose flag or prepare a layout; this syntax alone does not establish a fresh physical transpose every execution.

[[/section]]

[[section:q-compile|03 · Compilation and initialization: graph → executable]]

**SOURCE · compiler phases.** The links identify source ancestry and registrations, not a captured compiler trace for a particular GPU.

<pre class="qp-tree" tabindex="0" aria-label="Compilation and initialization">[[compile-init-caller|compile_and_init_graphs(session, specs)]]
├─ trace graph specifications
├─ compile
│  ├─ [[compiler-rmo|RMO legalization pass]]: lower the matrix-product graph operation
│  ├─ layout, fusion and device-specific implementation selection
│  │  ├─ GPU registration: [[gpu-adapter|mo.matmul → MatmulGPU.execute]]
│  │  └─ CPU registration: [[cpu-adapter|mo.matmul → MatmulCPU.execute]]
│  ├─ [[buffer-planning|buffer reuse planning]]
│  └─ [[jit-library|generate compiled library]]
└─ [[session-init-all|session.init_all(..., weights_registry=...)]]
   └─ initialize compiled models and their weight state

Requests reuse the initialized executable and model weights.</pre>

The [Mojo adapter comments](q_projection_algo_py_mojo.html#q-mojo) explain the output tensor, input tensors, transpose flag, fusion callbacks and device context. Quantized and distributed routes have additional preparation and dispatch; this guide follows the ordinary one-device route.

[[/section]]

[[section:q-runtime|04 · Execution: compiled host work → selected GPU kernel → Q]]

**SOURCE · compiled execution and implementation ancestry.** The Python graph-building calls above are not repeated as an eager Python layer loop for each request. Compiler inlining can erase function boundaries shown here.

<pre class="qp-tree" tabindex="0" aria-label="Runtime and GPU implementation call stack">[[model-execute|ExecutableModel::execute(...)]]
└─ runtime schedules ready work
   └─ [[compiled-primitive|mgp_generic_execute]] → compiled host entry
      └─ [[gpu-adapter|MatmulGPU.execute(c, a, b, ctx)]] implementation ancestry
         └─ [[matmul-impl|matmul → _matmul_impl]]
            └─ [[gpu-dispatch|_matmul_gpu → _matmul_gpu_impl]]
               ├─ target / dtype / layout / shape / fusion gates
               │  ├─ [[vendor-forced|forced vendor BLAS]], if configured
               │  ├─ [[sm100|Blackwell tensor-core dispatch]], if supported
               │  ├─ [[sm90|H100 dispatch]], if it accepts this operation
               │  └─ generic multistage GEMM, when its guards accept
               ├─ later [[gemv|GEMV gate]] for m=1 or n=1, if reached
               └─ later fallback routes

Example selected route: generic multistage GEMM, no split-K
└─ [[launch|_multistage_gemm_runtime_impl]]
   └─ [[enqueue|ctx.enqueue_function[gemm_kernel_type](...)]]
      └─ GPU: [[gpu-kernel|multistage_gemm_kernel]]
         └─ [[gpu-kernel-impl|_multistage_gemm_kernel_impl]]
            ├─ set up global/shared-memory tile iterators
            ├─ [[accumulator|c_reg_tile = ... .fill(0)]]
            ├─ [[mma|multistage_mma(...)]], reduce along input width K=4096
            └─ store output fragments → C [T,12288]
               └─ [[rope-kernel|RoPE / split / KV store]] consumes C
                  └─ rotated Q [T,32,128] → attention</pre>

This dispatch outline highlights relevant routes; the source contains additional target branches. **One-token decode does not establish that GEMV will run:** earlier dispatch branches can return before the `m == 1` gate. See [04 · dispatch](q_projection_algo_py_mojo.html#q-dispatch) and [05 · the tiled implementation](q_projection_algo_py_mojo.html#q-tiles).

[[/section]]

[[section:q-buffers|05 · Prefill, decode and buffer lifetime]]

**SOURCE · logical buffers and derived arithmetic**, for one request. Byte counts assume BF16 storage and exclude allocator padding and kernel scratch.

| Item | 512-token prefill | Next-token decode |
|---|---|---|
| Input `x` | `[512,4096]`, 4 MiB | `[1,4096]`, 8 KiB |
| Joined `qkv` | `[512,12288]`, 12 MiB | `[1,12288]`, 24 KiB |
| Q portion | `[512,4096]`, 4 MiB | `[1,4096]`, 8 KiB |
| Logical Q MACs | 8,589,934,592 | 16,777,216 |
| Joined QKV MACs | 25,769,803,776 | 50,331,648 |

<pre class="qp-tree qp-buffer" tabindex="0" aria-label="Shared weights and per-execution buffers">Reusable model state
└─ Wstack [12288,4096] = 96 MiB at BF16
   └─ WQ portion [4096,4096] = 32 MiB

Current execution's logical activation values
x → qkv → rotated Q → attention result
           ├─ rotated K → persistent per-request K cache
           └─ V         → persistent per-request V cache</pre>

The Q portion is a logical slice; it need not be allocated as a separate pre-RoPE buffer. Physical storage can be reused when dependencies permit. The persistent KV cache is separate from projection weights and temporary query activations. For packed decode across `B` requests with one new token each, `T = B`; a cached context of 513 tokens does not make the projection's `M` dimension 513.

Continue with the [source and comments guide](q_projection_algo_py_mojo.html#q-dot-product), including one complete query dot product and its head/channel mapping.

[[/section]]
