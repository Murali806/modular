<p class="q-scope">SOURCE · one-device Llama 2 7B teaching configuration: 32 query heads, 32 KV heads, head_dim=128, unquantized BF16 buffers. This follows the registered fused RoPE/split/store route in the repository, with no GPU timing claim.</p>

<nav class="q-nav" aria-label="Call stack sections"><a href="#heads-stack">00 · Full call stack</a><a href="#heads-buffers">01 · Buffers</a><a href="#heads-positions">02 · Positions and pages</a><a href="#heads-boundaries">03 · Other routes</a></nav>

<!-- section:heads-stack|00 · Full call stack · construction → trace → compile → execution → GPU math -->

<div class="heads-tree">
<pre tabindex="0" class="heads-full-stack">
Llama 2 7B · Heads + RoPE, including the fused K/V cache writes
│  Input QKV[T,12288] comes from the joined projection in the preceding stage.
│  4096 channels = 32 heads × 128 channels/head; V is stored without rotation.
│
├─ A · PREPARE: builtin kernel package exposes registered implementations
│  └─ [[rope-register|Struct_rope_split_store_ragged_paged[interleaved].execute]]
│     Registered symbol: "mo.rope_split_store.ragged.paged".
│     Its contract includes one Q output plus a mutable KV-block input.
│     Loading an implementation declaration does not rotate request tensors.
│
├─ B · CONSTRUCT: LlamaModelBase.load_model → load_graphs → graph_specs
│  └─ _single_device_spec → Llama3(config)
│     ├─ [[rope-create|rope = create_rope_embedding(hidden_size, num_attention_heads, theta, max_seq_len, ...)]]
│     │  └─ [[rope-factory|factory selects a RotaryEmbedding-derived object]]
│     │     This implementation uses Llama3RotaryEmbedding on the ordinary factory branch.
│     │     With no scaling parameters, its inverse frequencies use the base formula.
│     │     Example settings: hidden_size=4096, n_heads=32, head_dim=128, theta=10000.
│     │     interleaved comes from config/checkpoint convention; it is not determined by head count.
│     ├─ Transformer stores self.rope; each AttentionWithRope stores a reference to rope
│     │  Attention also stores n_heads, kv_params, qkv_proj, and _fuse_rope_and_store=True by default.
│     └─ TransformerBlock(attention=AttentionWithRope(...), ...) stores self.self_attn
│        Python objects describe graph construction. The GPU receives tensor views and parameters.
│
├─ C · TRACE: GraphSpec.trace → Llama3.trace → Graph(..., forward, input_types)
│  └─ forward(symbolic inputs) → Transformer.__call__ → embedding → _process_hidden_states
│     ├─ [[rope-shared|freqs_cis = self.rope.freqs_cis]]
│     │  ├─ [[rope-inverse|_compute_inv_freqs: inverse frequencies j=0..63 → theta^(-2*j/128)]]
│     │  ├─ [[rope-frequencies|freqs_cis_base: positions × inverse frequencies → cos/sin → stack]]
│     │  │  CPU graph operations produce [2*max_seq_len,64,2]; coefficients are not learned weights.
│     │  └─ [[rope-flatten|freqs_cis: reshape coefficient pairs to [2*max_seq_len,128]]]
│     │     The same frequency table is supplied to the decoder layers.
│     └─ iterate layers → TransformerBlock.__call__(layer_idx, h, KV, freqs_cis, offsets)
│        └─ self.self_attn(layer_idx, self.input_layernorm(h), KV, freqs_cis, offsets)
│           ├─ qkv = self.qkv_proj(X) → symbolic [T,12288] = [Q | K | V]
│           ├─ [[rope-call|cast freqs_cis to qkv.dtype, then .to(qkv.device)]]
│           │  Records coefficient dtype/device placement; tracing has not copied token results.
│           └─ [[rope-helper|rope_split_store_ragged(kv_params, qkv, offsets, freqs, KV, layer_idx, n_heads, ...)]]
│              ├─ q_dim = n_heads * head_dim = 4096; interleaved is a specialization parameter
│              ├─ [[rope-cache-leaves|flatten_without_attention_dispatch_metadata() exposes cache operands]]
│              │  kv_blocks, page_stride, cache_lengths, lookup_table, max_prompt_length, max_cache_length.
│              │  Flattening produces a list of operand references, not a copy of the cache contents.
<!-- answer:heads-rope-math-answer|Q&A · RoPE on Q/K, split heads, and KV-cache operand references -->

**Yes. RoPE is applied to both Q and K. V is stored without rotation.** This fused operation returns rotated Q and writes rotated K plus unchanged V into the KV cache. That is its explicit contract in [[rope-helper|rope_split_store_ragged]].

Let’s follow the same Llama 2 7B example:

```text
T = 512 tokens
32 heads
128 values per head

q_dim = 32 × 128 = 4096
qkv.shape = [512,12288]
```

**The rotation works on pairs of values within each head.**

For pair number `j = 0…63`, at token position `p`:

<div class="heads-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block" aria-label="omega j equals theta to the power minus 2 j over 128; c equals cos of p omega j; s equals sin of p omega j"><mrow><msub><mi>ω</mi><mi>j</mi></msub><mo>=</mo><msup><mi>θ</mi><mrow><mo>−</mo><mfrac><mrow><mn>2</mn><mi>j</mi></mrow><mn>128</mn></mfrac></mrow></msup><mo>,</mo><mspace width="1em"/><mi>c</mi><mo>=</mo><mi mathvariant="normal">cos</mi><mo>(</mo><mi>p</mi><msub><mi>ω</mi><mi>j</mi></msub><mo>)</mo><mo>,</mo><mspace width="1em"/><mi>s</mi><mo>=</mo><mi mathvariant="normal">sin</mi><mo>(</mo><mi>p</mi><msub><mi>ω</mi><mi>j</mi></msub><mo>)</mo></mrow></math></div>

Rotate a pair `(a,b)` using:

<div class="heads-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block" aria-label="a prime equals a c minus b s; b prime equals a s plus b c"><mrow><msup><mi>a</mi><mo>′</mo></msup><mo>=</mo><mi>a</mi><mi>c</mi><mo>−</mo><mi>b</mi><mi>s</mi><mo>,</mo><mspace width="1em"/><msup><mi>b</mi><mo>′</mo></msup><mo>=</mo><mi>a</mi><mi>s</mi><mo>+</mo><mi>b</mi><mi>c</mi></mrow></math></div>

Apply this separately to the Q pair and the K pair:

```text
Q pair (qa,qb) → (qa*c − qb*s, qa*s + qb*c)
K pair (ka,kb) → (ka*c − kb*s, ka*s + kb*c)
```

For a given token position and pair number, Q and K use the same coefficients, but their input values differ. This is the pairwise rotation described by RoPE. (<a href="https://arxiv.org/html/2104.09864v1" target="_blank" rel="noopener">arxiv.org</a>)

For example, with illustrative input values:

```text
Q pair = (2,3) → (2c − 3s, 2s + 3c)
K pair = (5,7) → (5c − 7s, 5s + 7c)
```

The `interleaved` specialization tells the kernel **which two channels form a pair**. The source supports these two arrangements:

| Setting | Pairs within one 128-value head |
|---|---|
| `interleaved=True` | `(0,1), (2,3), …, (126,127)` |
| `interleaved=False` | `(0,64), (1,65), …, (63,127)` |

The split-half branch gathers the two halves, rotates the pairs, and stores them back in their corresponding positions. See [[rope-pair|pair indexing]] and the [[rope-worker|fused kernel]].

**Now, how are the heads identified inside `[512,12288]`?**

For every token, the projection output already has these contiguous regions:

```text
One row: qkv[t,:]

columns     0 … 4095       4096 … 8191       8192 … 12287
          ┌──────────────┬─────────────────┬─────────────────┐
          │      Q       │        K        │        V        │
          │ 4096 values  │   4096 values   │   4096 values   │
          └──────────────┴─────────────────┴─────────────────┘

Inside EACH region:

          ┌────────┬────────┬────────┬─────┬────────┐
          │ head 0 │ head 1 │ head 2 │ ... │head 31 │
          │  128   │  128   │  128   │     │  128   │
          └────────┴────────┴────────┴─────┴────────┘
```

The kernel determines the head and channel by indexing. For head `h` and channel `d`:

```text
Q[t,h,d] is read from qkv[t,        h*128 + d]
K[t,h,d] is read from qkv[t, 4096 + h*128 + d]
V[t,h,d] is read from qkv[t, 8192 + h*128 + d]
```

For example, **head 2, channel 10**:

```text
Q → qkv[t,  266]     =    0 + 2*128 + 10
K → qkv[t, 4362]     = 4096 + 2*128 + 10
V → qkv[t, 8458]     = 8192 + 2*128 + 10
```

These offsets follow the Q/K/V branches in [[rope-body|rope_split_store.mojo]].

For the **split-half layout**, head 2’s first rotary pair is therefore:

```text
Q pair: qkv[t,256]  and qkv[t,320]
                    head 2       head 2
                    channel 0    channel 64

K pair: qkv[t,4352] and qkv[t,4416]
                    head 2       head 2
                    channel 0    channel 64
```

Both pairs use the coefficients for pair `j=0`.

**The fused operation does not need to create three separate head-shaped tensors first.** Its indexing reads the appropriate region and head directly:

```text
                       flat qkv [512,12288]
                                │
             ┌──────────────────┼───────────────────┐
             ▼                  ▼                   ▼
         Q region           K region            V region
         rotate             rotate              retain values
             │                  │                   │
             ▼                  ▼                   ▼
     Q output [512,4096]    paged K cache       paged V cache
             │
             ▼
     reshape [512,32,128]
             │
             ▼
       attention input
```

The explicit Q reshape is performed immediately after the fused call in [[rope-call|AttentionWithRope.__call__]]. It exposes the head dimension; it does not perform another rotation.

**For the cache operands, “references” means the existing graph-value objects stored in `kv_collection`.**

For the ordinary unquantized path, flattening effectively does this:

```python
cache_operands = [
    kv_collection.kv_blocks,
    kv_collection.page_stride,
    kv_collection.cache_lengths,
    kv_collection.lookup_table,
    kv_collection.max_prompt_length,
    kv_collection.max_cache_length,
]
```

Consequently:

```python
cache_operands[0] is kv_collection.kv_blocks       # True
cache_operands[2] is kv_collection.cache_lengths  # True
cache_operands[3] is kv_collection.lookup_table   # True
```

A new Python list is created, containing the same operand objects. During tracing, `kv_blocks` is a `BufferValue`; the metadata operands are `TensorValue` objects. See [[rope-cache-leaves|the exact flatten implementation]].

Here is an illustrative runtime interpretation:

| Operand reference | What its runtime value describes |
|---|---|
| `kv_blocks` | Existing GPU allocation containing cached K/V values |
| `page_stride` | Distance **in elements** between physical cache pages |
| `cache_lengths` | Existing token counts, e.g. `[7,11]` for two requests |
| `lookup_table` | Logical-page → physical-page mapping for each request |
| `max_prompt_length` | Scalar tensor supplying the batch’s prompt-length bound |
| `max_cache_length` | Scalar tensor supplying its cache-length bound |

The cache view preserves the backing allocation and its stride metadata; `page_stride` is defined in [[rope-page-stride|the cache implementation]].

Consider this example:

```text
input_row_offsets = [0,300,512]
cache_lengths     = [7,11]

packed token row t = 301
    → belongs to request 1
    → local token index = 301 − 300 = 1
    → position p = existing cache length + local index
                 = 11 + 1
                 = 12
```

That position calculation is performed by the [[rope-worker|fused kernel]].

For an illustrative page size of 16:

```text
position 12 → logical page 0, slot 12

lookup_table[1,0] = 200
    → use physical page 200

For layer 7, head 2:
    rotate Q using freqs_cis[12,:] → Q_output[301,:]
    rotate K using freqs_cis[12,:] → K cache, page 200, slot 12
    store V                    → V cache, page 200, slot 12
```

**Flattening merely makes these existing cache operands available to the operation. The later GPU execution uses them to locate and update the required K/V entries.**

<!-- /answer -->
│              └─ [[rope-custom|ops.inplace_custom("mo.rope_split_store.ragged.paged", values=..., out_types=[Q_type])]]
│                 ├─ Q_type = TensorType(qkv.dtype, [T,4096], qkv.device)
│                 ├─ create mo.custom with symbol, operands and current device chain
│                 ├─ [[rope-chain|replace graph.device_chains[device] with the operation's output chain]]
│                 │  This models side-effect ordering for the KV writes and later attention.
<!-- answer:heads-device-chain-answer|Q&A · Why replace graph.device_chains[device] with the output chain here? -->

**This updates the graph’s dependency chain so later operations know that they come after the RoPE operation’s KV-cache writes.**

`graph.device_chains[device]` holds the **latest symbolic chain value for that device**. MAX describes these as per-device chains that preserve execution order. See [[rope-device-chains|Graph.device_chains]].

The important distinction here is that the RoPE operation produces two kinds of results:

```text
rope_split_store_ragged
    ├─ returns a new Q tensor
    └─ modifies the existing KV cache:
         write rotated K
         write V
```

Q is an ordinary tensor result. The K/V writes are **side effects on an existing buffer**. The chain records ordering for those side effects. [[rope-helper|Source: operation contract]].

Consider the graph being built for `GPU(0)`. Call the current chain `C0`:

```text
Before adding RoPE:

graph.device_chains[GPU(0)] = C0
```

`ops.inplace_custom` reads that chain, passes it into the new operation, and requests an output chain alongside the tensor outputs:

```python
chain_operand = graph.device_chains[device]

(*results, out_chain), custom_op = graph._add_op_get_op_with_results(
    mo.custom,
    results_=[*out_mlir_types, _ChainType().to_mlir()],
    operands_=[*values, chain_operand],
    symbol=symbol_attr,
)

graph.device_chains[device] = out_chain
```

This is the actual sequence in [[rope-custom|inplace_custom]].

For this RoPE call, visualize it as:

```text
                     QKV, freqs, offsets, KV buffer
                                  │
                                  ▼
C0 ───────────────► RoPE / split / KV store
                                  │
                         ┌────────┴────────┐
                         ▼                 ▼
                    Q tensor              C1
                                    output chain

Now update:
graph.device_chains[GPU(0)] = C1
```

**Why update it here?** Because the new operation has just been created, so its output chain now exists. Updating the dictionary immediately makes that chain available when the next operation is constructed.

For example, flash attention also uses `ops.inplace_custom`. It reads the current device chain, so the graph can become:

```text
C0 ──► RoPE + KV store ──► C1 ──► Flash attention ──► C2
             │                         ▲
             └──── rotated Q ──────────┘
                                       ▲
                 existing KV buffer ───┘

After constructing flash attention:
graph.device_chains[GPU(0)] = C2
```

Flash attention’s use of `inplace_custom` is visible in [[rope-flash-custom|kernels.py]].

**What would happen if the dictionary entry stayed at `C0`?**

A later operation using that entry would receive the earlier chain:

```text
                       ┌─► RoPE / KV write ──► C1
C0 ────────────────────┤
                       └─► Later cache operation
```

The later operation would lack the explicit **chain dependency on the RoPE write**. Updating the entry creates the required connection:

```text
C0 ──► RoPE / KV write ──► C1 ──► Later cache operation
```

There is an additional detail in this particular example: **flash attention already consumes the Q tensor returned by RoPE**, so it also has a tensor dependency. The chain separately expresses mutable-buffer ordering and continues to work for operations that communicate through buffer updates without returning a connecting tensor. That is why this bookkeeping belongs in the general `inplace_custom` helper.

Finally, “replace” means **change which chain value the dictionary points to**:

```text
Before: dictionary points to C0
After:  dictionary points to C1

The graph still contains:
C0 → RoPE operation → C1
```

This happens during graph construction. The assignment records a dependency; it does not wait for the GPU or execute the KV writes at that moment. The compiler/runtime later uses the recorded dependencies to preserve the required ordering.

<!-- /answer -->
│                 └─ return [0].tensor → xq; reshape xq to [T,32,128] for flash_attention_ragged
│                    [0] selects the operation result, not token 0. The reshape preserves element order.
│                    Symbolic tensors are prepared for compilation; no GPU rotation runs in __call__.
│
├─ D · COMPILE / INIT: compile_and_init_graphs → session.compile_reusing_mefs(...)
│  ├─ [[compiler-import|ImportPackages / kernel verification resolve the custom symbol and execute signature]]
│  │  The helper explicitly requests the fused operation; it is already one graph node here.
│  ├─ [[q-map-adaptor|MO → MAP: lower the custom implementation call under its declared contract]]
│  │  QKV/frequencies/offsets are ordinary tensor inputs; KV blocks permit mutation; Q is an output.
│  │  This wrapper's tensor signature does not supply arbitrary fused QKV reader callbacks.
│  ├─ [[q-map-call-mogg|MAP → MOGG: produce typed implementation calls, tensor views and context arguments]]
│  ├─ [[q-mgp-memory|MGP: plan storage/lifetimes and order work around buffer dependencies]]
│  │  Plan Q[T,4096] storage; pass the request's existing KV pool and metadata to the call.
│  │  Metadata may expose dynamic T; model compilation does not allocate one Python head object per token.
│  └─ [[q-emit-pass|emit/specialize Mojo code → compiled model; INIT prepares eligible invariant state]]
│     Frequency construction/placement is invariant for this example; exact hoisting depends on compilation.
│     The compiled program controls allocation/copy timing. The Python frequency property records graph ops.
│
├─ E · EXECUTE: model.execute(prepared inputs, cache buffers, metadata, ...)
│  ├─ earlier RMSNorm and QKV matmul produce the current GPU QKV[T,12288]
│  └─ runtime reaches [[rope-register|Struct_rope_split_store_ragged_paged.execute(output, qkv, offsets, freqs, KV leaves, layer_idx, ctx)]]
│     ├─ [[rope-cache-adapter|generic_get_paged_cache(...) reconstructs a typed cache collection from buffer views]]
│     │  Uses the supplied storage and metadata; constructing a view does not allocate another KV pool.
│     └─ [[rope-paged|rope_split_store_paged_ragged(qkv.to_tile_tensor(), offsets, freqs, collection, layer_idx, Q, ctx)]]
│        ├─ [[rope-cache-view|get_key_cache(layer_idx) / get_value_cache(layer_idx) select K and V views]]
│        │  Each selects a different KV selector within the same pool, at this layer.
│        └─ _rope_split_store_ragged → [[rope-position|get_freq_pos(dim_idx, global_token_idx, cache_pos) returns cache_pos]]
│           └─ [[rope-body|_rope_split_store_ragged_impl(..., get_freq_pos, context)]]
│              ├─ q_dim=4096, k_dim=4096, qk_offset=8192, combined_dim=12288
│              ├─ retain qkv, Q, K/V views, offsets, freqs and position callback in rope_split_store_fn
│              └─ [[rope-launch|elementwise[simd_width=gcd(target_width,128), target=target](fn, (T,12288), ctx)]]
│                 This traverses the whole joined input: Q work + K work + V work.
│
└─ F · BODY / LAUNCH: part of the execution started in E
   ├─ [[rope-elementwise|elementwise target dispatcher]] → CPU / eligible plugin / GPU backend
   │  └─ [[rope-gpu|GPU host code chooses a traversal and launch geometry]]
   │     └─ e.g. [[rope-grid|_GridStrideKernel retains fn and shape; ctx.enqueue_function submits the kernel]]
   │        The GPU entry supplies Coord(token_row, col) and SIMD width to the callback.
   │        Enqueue can return before GPU stores complete; downstream work needs its dependencies.
   └─ GPU callback: [[rope-worker|rope_split_store_fn[width,alignment](idx)]]
      ├─ global_token_idx = idx[0]; col = idx[1]
      ├─ [[rope-ragged|bi = get_batch_from_row_offsets(offsets, global_token_idx)]]
      │  ti = global_token_idx - offsets[bi]; cache_pos = cache_lengths[bi] + ti.
      │  Example offsets=[0,3,5], lengths=[7,11], global row=4 → bi=1, ti=1, cache_pos=12.
      ├─ [[rope-q|col &lt; 4096: Q region → load pairs → rope_value → write Q output]]
      │  Select head-local frequencies using hdi = col % 128 and frequency row cache_pos.
      │  Interleaved layout: rotate adjacent channel pairs. Split-half layout: gather matching halves first.
      │  Q destination is its original token row; Q does not go into the persistent KV cache.
      ├─ [[rope-k|4096 ≤ col &lt; 8192: K region → rotate pairs → k_cache.store(...)]]
      │  kv_col=col-4096; (head,dim)=divmod(kv_col,128); write at this request's cache_pos.
      │  The same pair arithmetic is used for Q/K, with each vector's own input values.
      └─ [[rope-v|8192 ≤ col &lt; 12288: V region → load values → v_cache.store(...)]]
         V uses head/channel indexing but no cosine/sine rotation.
         └─ [[rope-cache-store|PagedKVCache.store maps token position through the request's page table]]
            logical_page, slot = divmod(cache_pos, page_size); physical_page = LUT[bi,logical_page].
            Write selected layer + K/V half + physical_page + slot + head + channel.
            Existing prefix rows remain available; this operation writes the current input positions.
            └─ attention consumes Q[T,32,128] plus rotated K and unrotated V from the cache
               QKᵀ → softmax → weighted V → output projection. See the attention stage next.
</pre>
</div>

<!-- section:heads-buffers|01 · Who owns each buffer, who reads it, and who writes it? -->

[[rope-register|SOURCE · adapter inputs/outputs]] · [[rope-paged|SOURCE · cache views and invocation]]

| Buffer / value | Example shape | Producer / owner | This operation |
|---|---|---|---|
| QKV | `[512,12288]`, BF16, 12 MiB | Previous projection writes compiled execution storage | Reads Q/K/V regions |
| Frequency table | `[2*max_seq_len,128]` on the base route | RoPE graph constructs cos/sin; attention casts/places it | Reads coefficient pairs by absolute position |
| Q output | `[512,4096]`, BF16, 4 MiB | Storage supplied by the compiled runtime | Writes rotated Q; attention later reads `[512,32,128]` |
| KV pool | Pages × K/V × layers × slots × heads × channels, with layout strides | Cache subsystem provides retained storage and allocated request pages | Writes new K/V entries in the selected layer |
| Offsets | `[batch_size+1]`, uint32 | Input preparation packs request token rows | Reads to map global row → request/local row |
| Cache lengths | `[batch_size]`, uint32 | Runtime cache metadata for the existing prefix | Reads; this callback does not increment them |
| Lookup table / page stride | Request→page mapping / physical layout | Cache management and input preparation | Reads to resolve retained storage |
| Layer index | uint32 scalar | Transformer supplies the decoder layer number | Selects that layer's K/V slice |

```text
Projection                 Fused Heads + RoPE                 Next attention
QKV device buffer
├─ Q: columns 0..4095   ── pair rotation ──> Q output ──────────────┐
├─ K: columns 4096..8191 ── pair rotation ──> K pages ───────────────┤ reads
└─ V: columns 8192..12287 ─ unchanged ─────> V pages ───────────────┘
                                    existing KV pool, selected layer

512 current rows: 4 MiB Q + 4 MiB K + 4 MiB V payload
                 K/V writes occupy 8 MiB of the retained cache.
These are tensor payload sizes, excluding padding, pool reserve and allocator reuse.
```

There are no separately returned K and V tensors on this fused route. “Split heads” means interpreting channels as `(head, channel)`; it does not create 32 Python objects or 32 independent device allocations. [[rope-call|The returned Q is reshaped only after the custom operation.]]

<!-- section:heads-positions|02 · Follow one packed token into its cache page -->

[[rope-ragged|SOURCE · packed row search]] · [[rope-cache-store|SOURCE · page lookup and store]]

```text
Two requests, five active tokens:
offsets       = [0, 3, 5]       request 0 has rows 0,1,2; request 1 has rows 3,4
cache_lengths = [7, 11]        prefixes already stored before this invocation

packed row 4
  └─ request bi=1 → local ti=4-3=1 → absolute position=11+1=12
       ├─ frequency table row 12 supplies this token's Q/K rotations
       └─ cache write position 12
            page_size=4 (small illustrative pages)
            divmod(12,4) = (logical page 3, slot 0)
            LUT[1] = [6,2,9,4] → physical page 4
            layer 7 / K or V / page 4 / slot 0 / head / channel
```

The packed row, local row, absolute position, and physical page ID are four different indices. Request 1's first active row uses position 11, even though it occupies packed row 3. Initial prefill with no prefix uses positions `0..T-1`; one-token decode after 512 cached tokens uses position 512.

Open [the implementation examples](heads_rope_algo_py_mojo.html#heads-worker) for the exact Q/K pair loads and V store at this row.

<!-- section:heads-boundaries|03 · Scope, alternatives, and the next operation -->

- [[rope-unfused|fuse=False]] records separate split, RoPE and cache-store operations for testing compiler fusion. This guide follows `fuse=True`.
- [[rope-helper|Explicit position IDs and Q/K normalization]] have additional helper branches/contracts. The worked Llama example uses cache-derived positions without Q/K normalization.
- `interleaved=True` pairs adjacent channels; `False` pairs corresponding channels in each half-head. Use the convention associated with the model's weights.
- The traversal also has CPU and plugin routes. A GPU launch shape or callback width is target dependent; the numerical diagrams describe logical work.
- [Q projection](q_projection.html) produces QKV; [paged attention](attention_dispatch.html) consumes this stage's Q and cache writes. Fusing this operation does not establish fusion with either neighboring kernel.

The [Python↔Mojo companion](heads_rope_algo_py_mojo.html) places the object relationship, exact source excerpts, and arithmetic together.
