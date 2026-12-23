**Q projection learns a new feature vector for every input token.** For output column `j`, it takes the dot product of the normalized hidden row and row `j` of `WQ`. This implementation joins Q, K and V in one projection; Q occupies the first 4096 result columns for the Llama 2 7B dimensions used here.

<nav class="qp-inpage" aria-label="Implementation sections"><a href="#q-equation">00 · Shapes</a><a href="#q-python">01 · Python</a><a href="#q-graph">02 · Graph</a><a href="#q-mojo">03 · Mojo adapter</a><a href="#q-dispatch">04 · Dispatch</a><a href="#q-tiles">05 · Tiles</a><a href="#q-dot-product">06 · Worked value</a><a href="#q-output">07 · RoPE</a></nav>

[[section:q-equation|00 · Equation and buffers: where Q sits in the joined output]]

**SOURCE · model geometry and the matrix-product contract.** Symbols `M`, `N` and `K` below name matrix dimensions. Matrix dimension `K` is distinct from the attention key tensor also called K.

<pre class="qp-tree qp-buffer" tabindex="0" aria-label="Input, weight and output matrix shapes">A = normalized x          B = logical Wstack.T             C = qkv
[M, K]                    [K, N]                          [M, N]
[T, 4096]        ×        [4096, 12288]            =        [T, 12288]

Stored weight indexing:          Wstack[n,k]
Ordinary projection:              C[m,n] = Σ A[m,k] × Wstack[n,k]
                                          k=0…4095

C row m: ┌────────────────┬────────────────┬────────────────┐
         │ Q, 4096 values │ K, 4096 values │ V, 4096 values │
         └────────────────┴────────────────┴────────────────┘
columns     0…4095           4096…8191        8192…12287
head view: each portion = 32 heads × 128 channels</pre>

| Dimension | Prefill example | Decode example | What it counts |
|---|---|---|---|
| `M = T` | 512 | 1 | Input rows in this execution |
| `K = D` | 4096 | 4096 | Products contributing to each output value |
| `N` for Q only | 4096 | 4096 | Query output features |
| `N` in this joined call | 12288 | 12288 | Query + key + value output features |

The [architecture table](../architecture.html) gives the model dimensions. [[qkv-create|The constructor]] determines their joined widths, and [[linear-default|the unquantized linear branch]] gives the equation. Counts are mathematical MACs, not hardware instruction counts or timing measurements.

[[/section]]

[[section:q-python|01 · Python: construct the projection, obtain weights, call linear]]

[[panel:construct]]
**SOURCE · object setup.** Example: layer 7's attention object creates `self.qkv_proj`.

| Variable / argument | Example | Meaning |
|---|---|---|
| `hidden_size` / `in_dim` | 4096 | Features in one input row |
| `head_dim` | 128 | Width of one attention head |
| `num_attention_heads` | 32 | Query heads |
| `num_key_value_heads` | 32 | KV heads in Llama 2 7B |
| `q_weight_dim` | `128 × 32 = 4096` | Q output width |
| `kv_weight_dim` | `128 × 32 = 4096` | Width of K and of V separately |
| `out_dims` | `[4096,4096,4096]` | Q/K/V widths in that order |
| `names` | `q_proj, k_proj, v_proj` | Child weight names and concatenation order |
| `dtype`, `device` | BF16, device 0 | Teaching route's weight type and placement |
| `stacked` | Boolean | One prejoined weight or child weights |
| `has_bias` | False for this route | Optional output bias |

`linear_cls`, `quant_config`, and `clip_weight` allow other model configurations. Their presence does not mean quantization or clipping is active in this example.
[[/panel]]

[[panel:stack]]
**SOURCE · graph tracing.** These values are symbolic tensors while constructing the graph.

| Variable | Example shape | Meaning |
|---|---|---|
| `self` | Layer 7's `StackedLinear` | Owns weight names and projection configuration |
| `x` | `[512,4096]` | Normalized input rows |
| `self.stacked_weight` | `[12288,4096]` | Q, then K, then V weight rows |
| `w` | `[12288,4096]` | Weight value placed on `x.device` in the graph |
| `result` | `[512,12288]` | Joined projection output |
| `bias` | `None` here | When present, added across output features |

[[stack-weight|stacked_weight]] returns a prejoined weight or calls `_concat_child_weights()`. [[stack-concat|ops.concat(weights)]] joins child rows. **Both ownership modes reach the same `linear(x, w, ...)` call.**

For `T=1`, only `x` and `result` change their leading dimension; the learned weights remain the same. `.to(x.device)` expresses graph placement, and can be a no-op when placement already matches.
[[/panel]]

[[/section]]

[[section:q-graph|02 · Python → graph: matrix operands, transpose and result dtype]]

[[panel:linear]]
**SOURCE · ordinary unquantized branch of `linear`.**

| Expression | Example | Meaning |
|---|---|---|
| `x` | `[512,4096]` | Left operand |
| `weight` | `[12288,4096]` | Output-feature rows |
| `weight.T` | `[4096,12288]` | Logical right operand |
| `out_dtype` | `None` by default | Use matching input dtype; an explicit value changes result dtype |

The graph may preserve a transposed view/flag or arrange the operand differently. The expression does not itself imply a physical transposed copy on each request. Other branches of [[linear-call|linear]] handle quantized configurations.
[[/panel]]

[[panel:graph]]
**SOURCE · `ops.matmul` constructs an operation.**

| Variable | Example | Meaning |
|---|---|---|
| `lhs`, `rhs` | `x`, `weight.T` | Symbolic input operands |
| `Graph.current` | Graph being traced | Receives the new matrix-product operation |
| `rmo.MatmulOp` | RMO graph operation | Describes matmul for subsequent compiler passes |
| `inferred` | Shape `[512,12288]` | Generated operation's inferred tensor result |
| `result` | MLIR result value | Given the chosen dtype, shape and device |
| Returned `TensorValue` | `qkv` in the caller | Symbolic output passed to subsequent graph operations |

The common BF16 route produces BF16 output. A backend can use a wider internal accumulator; output dtype and accumulation dtype describe different stages. [[compiler-rmo|RMO legalization]] is part of the later compilation pipeline. No dot products are executed by these Python graph-building lines.
[[/panel]]

[[/section]]

[[section:q-mojo|03 · Mojo: the registered matrix-product adapter and its arguments]]

[[panel:adapter]]
**SOURCE · registered GPU adapter.** This code adapts graph tensor wrappers to the library's matrix-product interface.

| Parameter / argument | Meaning and example |
|---|---|
| `transpose_b` | How to interpret the stored right operand. For `b=Wstack [12288,4096]`, `True` makes it the logical `[4096,12288]` operand. The lowered layout determines the actual flag. |
| `packed_b` | Special packed right operand; this GPU adapter asserts it is disabled. |
| `has_epilogue_fusion` | Compile-time selection of fused output handling. It is not assumed enabled for Q. |
| `target` | Compile-time target used to select CPU/GPU implementation. |
| `_trace_name` | Description passed to tracing; not a tensor. |
| `c` | Output wrapper for `[M,N] = [512,12288]`. May carry compiler-generated output functions. |
| `a` | Input wrapper for `[M,K] = [512,4096]`. |
| `b` | Weight operand wrapper; its layout and `transpose_b` together define B. |
| `ctx` | Device context used for device work and launches. |

`c`, `a`, `b` are passed **output first**, unlike Python's `ops.matmul(lhs, rhs)`. `to_tile_tensor[.int64]()` creates tensor views with 64-bit linear indexing; it does not cast BF16 data to integer or make a new data copy.

| Nested function / variable | Role |
|---|---|
| `coords` | Output coordinates, e.g. row 5, joined column 130 |
| `val` | SIMD group of computed output values |
| `_width` | Number of values in that SIMD group |
| `epilogue_fn` | Stores via `c._lambda_store` |
| `output_compute_fn` | Applies `c._fused_compute_output_lambda` and returns values |
| `has_compute_lambda` | Whether the wrapper contains compute fusion |

`{var c}` captures the output wrapper for the nested function. The three branches select compute fusion, store epilogue, or a direct library call. `transpose_a=False` matches the ordinary left operand `[M,K]`.
[[/panel]]

[[/section]]

[[section:q-dispatch|04 · Dispatch: which implementation receives those tensors?]]

**SOURCE · dispatch conditions.** [[matmul-impl|_matmul_impl]] routes GPU targets through `_matmul_gpu` and CPU targets through the CPU implementation. Within [[gpu-dispatch|_matmul_gpu_impl]], earlier branches can return before later ones are reached.

[[panel:dispatch]]
The excerpt shows two hardware-specific branches. These are conditional choices, not measurements of which branch the tutorial ran.

| Gate | Outcome when accepted |
|---|---|
| Earlier [[vendor-forced|`MODULE_USE_VENDOR_BLAS`]] | Vendor implementation |
| `ctx.target._has_blackwell_tcgen05()` | SM100 dispatch |
| `ctx.default_device_info == H100` | Try SM90 dispatch; return when `status` is true |
| Later generic GEMM guards | Select a compatible multistage configuration |
| Later [[gemv|`n == 1 or m == 1`]] gate | GEMV, if this point is reached and dtype guard permits |

For one-request decode, `m=1`, `n=12288`, `k=4096`. That meets the GEMV shape condition but does **not** prove GEMV runs: an earlier target-specific route can already have handled the operation.

Tile sizes, warps, pipeline stages and scratch requirements come from the selected configuration. Use a GPU run or captured compiler/runtime evidence to identify the actual selection.
[[/panel]]

[[panel:enqueue]]
**SOURCE · one selectable generic route: no split-K, no output fusion.** Other branches in [[launch|the launcher]] handle output closures and split-K.

| Variable / argument | Meaning |
|---|---|
| `gemm_kernel_type` | Kernel specialized for tensor layouts, index types, engines and `config` |
| `c, a, b` | Output, activation and weight tensor views |
| `M, N` | Output row and column counts |
| `runtime_config.grid_dim(M,N)` | Blocks needed to cover the output with this configuration |
| `runtime_config.block_dim()` | Threads per block for this configuration |
| `shared_mem_bytes` | Dynamic shared-memory requirement |
| `func_attribute` | Dynamic shared-memory limit requested for the function |
| `ctx.enqueue_function[...]` | Enqueues the selected GPU entry with these launch arguments |

`grid_dim` and `block_dim` describe launch geometry. They are not equal to tensor dimensions: one block covers a tile, and one thread can compute several values.
[[/panel]]

[[/section]]

[[section:q-tiles|05 · Inside a selected tiled GEMM: load tiles → accumulate → store]]

**SOURCE · generic multistage implementation.** [[gpu-kernel|multistage_gemm_kernel]] reaches [[gpu-kernel-impl|_multistage_gemm_kernel_impl]]. This is one selectable backend; it does not describe every specialized backend.

<pre class="qp-tree qp-buffer" tabindex="0" aria-label="Tiled GPU matrix multiplication">Global tensors A and B
└─ a_gmem_iter / b_gmem_iter: locate input tiles
   └─ a_smem_iter / b_smem_iter: staged shared-memory tiles
      └─ multistage_mma: multiply fragments and accumulate across K tiles
         └─ c_reg_tile: thread-local accumulator fragments
            ├─ join within-block K partitions, if configured
            └─ write the corresponding values of global C</pre>

[[panel:accumulate]]
| Variable / parameter | Meaning and illustrative value |
|---|---|
| `a_type` | Activation element dtype, BF16 in this teaching route |
| `accum_type` | Type chosen by `get_accum_type[a_type]()` for accumulation |
| `BM`, `BN` | Output rows and columns covered by a block tile |
| `BK` | Input-width chunk consumed per K tile |
| `WM`, `WN` | Output tile dimensions assigned to a warp |
| `num_m_mmas`, `num_n_mmas` | Counts of MMA fragments along that warp tile's M and N directions |
| `c_frag_size` | Elements per accumulator fragment as distributed to a thread |
| `c_reg_tile` | Local accumulator storage, initialized to zero; it is not the full output matrix |
| `a_gmem_iter`, `b_gmem_iter` | Iterators over global A/B tiles |
| `a_smem_iter`, `b_smem_iter` | Iterators over shared-memory staging layouts |
| `num_pipeline_stages` | Number of stages in the load/compute pipeline |
| `num_warp_k_partitions` | Cooperative K partitions within a block |

**Illustrative arithmetic, not a selected configuration:** with `K=4096`, `BK=32` and one warp K partition, there are `4096 / 32 = 128` K tiles. Each contributes a partial sum to the same output accumulators.

If multiple warp K partitions are configured, the shown reduction joins their partial results. This within-block reduction differs from a launcher using separate split-K blocks and an extra reduction kernel.

[[mma|multistage_mma]] performs the staged computation. Later stores map fragment values to their true output coordinates; [[store|store_output]] handles output closures when those branches are active.
[[/panel]]

[[/section]]

[[section:q-dot-product|06 · One complete output value: token row 5, Q column 130]]

**SOURCE-derived equation · synthetic values.** The example uses the real width of 4096; all products after the fourth are deliberately zero, so this is a complete dot product rather than an unexplained prefix.

| Input-feature index `k` | `x[5,k]` | `WQ[130,k]` | Product |
|---|---:|---:|---:|
| 0 | 1 | 0.5 | 0.5 |
| 1 | 2 | 1 | 2 |
| 2 | 3 | −1 | −3 |
| 3 | 4 | 2 | 8 |
| 4…4095 | 0 | 0 | 0 |

<pre class="qp-tree" tabindex="0" aria-label="Worked query dot product and head mapping">Q[5,130] = 0.5 + 2 - 3 + 8 + 0 = 7.5

Where is it?
├─ C[5,130] in the joined output (130 is in Q's first 4096 columns)
├─ token row = 5
├─ query head = 130 // 128 = 1             [zero-based second head]
└─ channel within that head = 130 % 128 = 2
   └─ before RoPE: Q viewed as [T,32,128] has Q[5,1,2] = 7.5</pre>

RoPE can change this value by mixing it with a paired channel using the token position. The dot product above ends at the projection output, before that rotation. Actual learned weights and floating-point reduction order are not modeled by these synthetic numbers.

| Mathematical work | Formula | `T=512` | `T=1` |
|---|---|---:|---:|
| Q MACs | `T × 4096 × 4096` | 8,589,934,592 | 16,777,216 |
| QKV MACs | `T × 12288 × 4096` | 25,769,803,776 | 50,331,648 |

The architecture's Q row accounts for the Q third. Kernel work for this joined call includes all three thirds. Treating one multiply-accumulate as two floating-point operations doubles these counts; it still does not predict latency.

[[/section]]

[[section:q-output|07 · The output handoff: split features, rotate Q/K, store K/V]]

[[panel:rope]]
**SOURCE · next stage in `AttentionWithRope.__call__`.** The helper can use a fused or unfused route according to `fuse`.

| Variable / argument | Meaning and example |
|---|---|
| `qkv` | Joined projection result `[512,12288]` |
| `freqs_cis` | RoPE frequency data, adapted to the result dtype and device |
| `input_row_offsets` | Boundaries between packed requests; `[0,512]` for one 512-token request |
| `kv_collection` | Cache buffers and metadata used to place K/V |
| `layer_idx` | Cache slice for this layer, e.g. 7 |
| `n_heads` | 32 query heads |
| `interleaved` | Pairing convention for the rotary channels |
| `fuse` | Selects the helper's fused or unfused implementation |
| `xq` | Rotated query output, reshaped to `[T,32,128]` for attention |

[[rope-helper|rope_split_store_ragged]] and [[rope-kernel|the fused kernel]] identify which projected features become queries and which update K/V. Q is an activation for this execution; K and V are retained in the request's cache for subsequent attention.

`input_row_offsets` identifies packed row boundaries. Position/cache metadata determines how a new decode row relates to the existing context; a local row index of 0 does not imply absolute token position 0.

An optional Q/K normalization branch appears earlier in the complete attention source. It is not part of the ordinary Llama 2 7B route illustrated here.
[[/panel]]

Return to the [full Q call stack](q_projection.html#q-runtime), [architecture table](../architecture.html), or continue to the [RoPE guide](rope.html).

[[/section]]
