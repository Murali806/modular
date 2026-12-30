<p class="q-scope">SOURCE · Llama 2 7B example: T active tokens, 32 Q/K/V heads, 128 channels/head. Python constructs the graph; the compiled Mojo implementation rotates Q/K and writes Q plus paged K/V. Examples below use ordinary unquantized buffers.</p>

<nav class="q-nav" aria-label="Implementation sections"><a href="#heads-objects">00 · Objects</a><a href="#heads-python">01 · Python graph</a><a href="#heads-adapter">02 · Mojo adapter</a><a href="#heads-worker">03 · GPU worker</a><a href="#heads-math">04 · Pair math</a><a href="#heads-launch">05 · Traversal</a></nav>

<!-- section:heads-objects|00 · Python ↔ Mojo · one relationship diagram -->

<pre tabindex="0">
PYTHON OBJECTS / GRAPH BUILDING                   COMPILED MOJO / RUNTIME VIEWS
┌─ Llama3 : Transformer
│  ├─ rope : Llama3RotaryEmbedding
│  │  ├─ head_dim=128, theta, max_seq_len
│  │  ├─ interleaved flag
│  │  └─ freqs_cis → symbolic coefficient tensor ─────────── freqs_cis input view
│  └─ layers[i] : TransformerBlock
│     └─ self_attn : AttentionWithRope
│        ├─ rope ───── same configuration object
│        ├─ qkv_proj : StackedLinear
│        │  └─ __call__(X) → QKV[T,12288] ───────────────── qkv input view
│        ├─ kv_params: heads=32, head_dim=128
│        └─ __call__(..., KV, offsets, freqs)
│           └─ rope_split_store_ragged(...)      graph symbol + specialization
│              └─ ops.inplace_custom(...) ───────────────────────────────────┐
│                 ├─ Q result TensorValue[T,4096]                           │
│                 └─ device chain for mutable KV effects                    │
│                                                                          ▼
│                         [[rope-register|Struct_rope_split_store_ragged_paged[interleaved]]]
│                         └─ static execute(..., layer_idx, ctx)
│                            ├─ output: OutputTensor → Q TileTensor
│                            ├─ qkv / freqs / offsets: InputTensor → TileTensor
│                            ├─ kv_blocks: MutableInputTensor
│                            └─ [[rope-cache-adapter|generic_get_paged_cache]] → PagedKVCacheCollection
│                               ├─ get_key_cache(layer_idx) → K view
│                               └─ get_value_cache(layer_idx) → V view
│                                  └─ [[rope-body|_rope_split_store_ragged_impl]]
│                                     └─ rope_split_store_fn closure
│                                        ├─ captures QKV, Q, K/V, offsets, freqs
│                                        ├─ traversal supplies (row,col), width
│                                        ├─ [[rope-value|rope_value]] rotates Q/K SIMD pairs
│                                        └─ Q.store / K.store / V.store
│
└─ after the operation: Q.reshape([T,32,128]) → flash_attention_ragged(Q, KV, ...)

PagedCacheValues (Python graph values) ── flattened operands ──> Mojo cache views
Physical KV storage belongs to the cache subsystem; these objects provide access.
The compiler specializes the registered struct; no Python attention object is sent to GPU.
</pre>

[[rope-call|SOURCE · Python caller]] · [[rope-register|SOURCE · registered contract]] · [[rope-paged|SOURCE · view handoff]]

<!-- section:heads-python|01 · Python: coefficient graph, operation insertion, and result shape -->

### Frequencies are computed coefficients

For the unscaled base formula, pair `j` has inverse frequency `theta^(-2*j/128)`, for `j=0..63`. At position `p`, the pair uses `cos(p*inverse_frequency)` and `sin(p*inverse_frequency)`. All heads use these coefficients; Q/K values differ across heads. [[rope-inverse|Inspect the inverse-frequency construction.]]

[[snippet:frequency]]

The property builds a graph using CPU `range`, `outer`, `cos`, `sin` and `stack` operations. It then [[rope-flatten|reshapes `[2*max_seq_len,64,2]` to `[2*max_seq_len,128]`]]. The attention layer records its cast and transfer to the QKV device. This table is derived from configuration, rather than loaded as a trained projection weight.

### Attention passes operands to a single custom operation

[[snippet:python-call]]

| Expression | Meaning in the example |
|---|---|
| `qkv` | Joined symbolic matmul result `[T,12288]` |
| `self.n_heads` | 32 query heads |
| `self.kv_params.head_dim` | 128 channels/head |
| `input_row_offsets` | Boundaries between packed requests |
| `self.rope.interleaved` | Weight-compatible channel-pairing convention |
| `xq.reshape(...)` | Reinterpret 4096 Q channels as 32×128 after the operation |

### Result declaration and cache side effects

[[snippet:op-result]]

On the ordinary branch, `op_name` is `mo.rope_split_store.ragged.paged`. The [[rope-cache-leaves|flattened cache operands]] include existing blocks and their page/length metadata. One result is declared for Q; K/V writes are effects on the mutable input buffer.

[[snippet:chain]]

The graph records the device chain along with the operands, then updates the current chain. This preserves ordering for subsequent operations that use the mutated cache. `out_types` describes Q storage requirements; it is not a GPU allocation performed by this Python call. The full [compile/init and runtime sequence](heads_rope.html#heads-stack) follows this graph into execution.

<!-- section:heads-adapter|02 · Mojo: registered adapter → tensor views → layer-specific cache views -->

[[snippet:adapter]]

| Type in `execute` | Role |
|---|---|
| `OutputTensor` | Q destination supplied by the compiled caller |
| `InputTensor` | Read access to joined QKV, frequencies, offsets and metadata |
| `MutableInputTensor` | Permission to write K/V values into the provided cache pool |
| `UInt32 layer_idx` | Select this decoder layer's cache slice |
| `DeviceContext` | Target/runtime context used to submit work |

`to_tile_tensor()` exposes a pointer/layout view. `generic_get_paged_cache` organizes the existing blocks and metadata into a typed cache collection. Neither operation copies the complete tensor.

[[snippet:cache-views]]

[[rope-cache-view|The collection selects K with kv_idx=0 and V with kv_idx=1]]. It also selects `layer_idx`, then creates a strided view into the shared pool. K and V views refer to different offsets in the same allocation. `_rope_split_store_ragged` supplies a small `get_freq_pos` callback that returns `cache_pos` for this route.

```text
KV pool [pages, K-or-V, layers, slots, heads, channels]
                  │          │
                  │          └─ layer_idx = 7
                  ├─ 0 → key view   [pages, slots, heads, channels]
                  └─ 1 → value view [pages, slots, heads, channels]

Pool stride metadata is retained in the views; do not assume each layer view
is an independently allocated, tightly packed tensor.
```

<!-- section:heads-worker|03 · One GPU callback: request position → Q/K/V branch → destination -->

### Map a packed row to its position

[[snippet:position]]

For `offsets=[0,3,5]`, `cache_lengths=[7,11]`, and packed row 4: request `bi=1`, local row `ti=1`, cache/frequency position `12`. All three regions for this token use the same request position. [[rope-ragged|The lookup searches the row boundaries.]]

### Split heads by channel coordinates

```text
One input row: QKV[t, 0............................................12287]
              | Q: 0..4095 | K: 4096..8191 | V: 8192..12287 |
              each region: head 0 [128 values] ... head 31 [128 values]

Q: head = col // 128
K: local_col = col - 4096; head, dim = divmod(local_col,128)
V: local_col = col - 8192; head, dim = divmod(local_col,128)
```

For Q/K's split-half branch, the traversal's pair index is mapped to two physical channel ranges before loading. It is not always a contiguous input SIMD load starting at `col`.

### Q, interleaved layout

[[snippet:q-interleaved]]

`freq_pos` selects the position row and `hdi=col%128` selects its coefficient columns. Adjacent values represent a real/imaginary pair; the rotated result is stored in the Q output at the same token/channel location.

### Q, split-half layout

[[snippet:q-halves]]

[[snippet:pair]]

For a 128-channel head, physical pairs are `(0,64), (1,65), ..., (63,127)`. `interleave` temporarily arranges the loaded values for `rope_value`; its result is deinterleaved and stored back into the two original half-head ranges.

```text
Illustrative callback width W=8, packed row=4, Q col=256 (head 2):
  hdi=0; head_start=256; re_idx=0; im_idx=64; W/2=4
  read QKV[4,256:260] + QKV[4,320:324]
       → 4 rotary pairs → read freqs[12,0:8] → rotate
       → write Q[4,256:260] and Q[4,320:324]

Same head in K: callback col=4096+256=4352
  read QKV[4,4352:4356] + QKV[4,4416:4420]
       → rotate → store K(request=1, head=2, position=12, dims=0:4 and 64:68)
```

[[rope-k|K follows the same pair calculation]], then calls `k_cache.store` instead of writing Q. The physical page is selected through the request's lookup table.

### V is copied into cache without RoPE

[[snippet:v-store]]

```text
Same row/head in V: callback col=8192+256=8448, W=8
  read QKV[4,8448:8456]
       → store V(request=1, head=2, position=12, dims=0:8)

Example page_size=4; LUT[1]=[6,2,9,4]:
  divmod(position=12,4) → logical page=3, slot=0
  lookup physical page=LUT[1,3]=4
  write layer 7 / V / physical page 4 / slot 0 / head 2 / channels 0:8
```

[[rope-cache-store|SOURCE · `PagedKVCache.store` performs the page lookup and tensor store.]] The page size and LUT above are explanatory examples, not a production default. Cache lengths and the LUT are inputs; this callback does not advance request lengths or allocate pages.

<!-- section:heads-math|04 · Pair arithmetic · why Q/K rotate and V stays unchanged -->

[[snippet:value]]

The implementation multiplies each value pair as a complex number by a `(cos,sin)` coefficient pair:

```text
[re']   [ cos(angle)  -sin(angle) ] [re]
[im'] = [ sin(angle)   cos(angle) ] [im]

re' = re*cos - im*sin
im' = re*sin + im*cos

Illustrative coefficients cos=0.6, sin=0.8; input pair (2,3):
re' = 2*0.6 - 3*0.8 = -1.2
im' = 2*0.8 + 3*0.6 =  3.4
2² + 3² = 13; (-1.2)² + 3.4² = 13, before finite-precision rounding.
```

This angle is chosen for simple arithmetic; it is not the actual coefficient at position 12. The real table provides 64 frequency pairs per position for each 128-channel head. `rope_value` computes in `freq_dtype`, then returns the input dtype; the caller's cast determines the coefficient precision on this route.

Mathematically, `R(p)ᵀ R(q) = R(q-p)` for each pair, so the dot product between rotated Q at `p` and K at `q` encodes their relative position. The implementation rotates Q/K before attention scores are formed. V supplies the content that the resulting attention weights combine, and this kernel stores its values without rotation. These are the pair equations used by [[rope-value|the source helper]] and the branch behavior in [[rope-v|the V path]].

<!-- section:heads-launch|05 · Traversal, buffer lifetime, and what “fused” means here -->

[[snippet:launch]]

`launch_shape=(T,12288)` covers the joined QKV input, even though the returned Q has only 4096 columns. `kernel_simd_width=gcd(target_simd_width,128)` must be at least 2 and divide the head size. The source's callback guard accommodates traversal specialization at narrower widths.

```text
Host: _rope_split_store_ragged_impl
  └─ elementwise(fn, shape=(T,12288), context)
       └─ GPU traversal chooses grid/block geometry and retains fn's captures
            └─ enqueue traversal kernel
                 └─ GPU thread → (row,col), SIMD width
                      └─ rope_split_store_fn → Q/K rotation or V store

Example T=512, W=8: 512*12288/8 = 786432 packed callback groups.
  Q region: 262144 groups → Q output
  K region: 262144 groups → key cache
  V region: 262144 groups → value cache
Callback groups are logical work units, not a claim about the number of blocks.
```

[[rope-elementwise|The shared dispatcher]] has CPU, plugin and GPU routes; [[rope-gpu|the GPU backend]] chooses traversal based on its target and shape. This guide does not assume one launch geometry for every GPU.

The fused operation combines splitting, rotary math and cache writes, avoiding separate K/V output intermediates on this path. The QKV producer and attention consumer remain separate graph operations here. The buffers captured in the traversal must stay alive until device work completes; enqueue returning only reports submission progress.

At the Python boundary, Q is returned and reshaped to `[T,32,128]`; at the device boundary, both Q stores and KV side effects must be ready for later attention. Return to [00 · full call stack](heads_rope.html#heads-stack) for compilation, runtime and ownership context.
