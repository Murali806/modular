<p class="q-scope">SOURCE · Llama 2 7B example: T active tokens, 32 Q/K/V heads, 128 channels/head. Python constructs the graph; the compiled Mojo implementation rotates Q/K and writes Q plus paged K/V. Examples below use ordinary unquantized buffers.</p>

<nav class="q-nav" aria-label="Implementation sections"><a href="#heads-objects">00 · Objects</a><a href="#heads-python">01 · Python graph</a><a href="#heads-adapter">02 · Mojo adapter</a><a href="#heads-worker">03 · GPU worker</a><a href="#heads-math">04 · Pair math</a><a href="#heads-launch">05 · Traversal</a><a href="#heads-gpu-lines">06 · GPU callback · line by line</a></nav>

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

For the complete source-linked expansion of this callback and its callees, open [06 · GPU callback, line by line](#heads-gpu-lines).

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

<!-- section:heads-gpu-lines|06 · rope_split_store_fn · every source range, its callees, and one GPU thread -->

SOURCE · The linked ranges below cover the complete callback, including its captures, compile-time guards, both Q/K layouts and all returns. Click a source range to open the original code in another tab. The tree explains what those lines do; expandable watch notes follow the same example throughout.

```text
QKV[512,12288], Q[512,4096], BF16, 32 heads × 128 channels
offsets=[0,300,512], cache_lengths=[7,11], layer=7
page_size=16, lookup_table[1,0]=200

One token: packed row=301 → request bi=1 → local ti=1 → cache_pos=12
Illustrative W=8: four rotary pairs per Q/K callback.
Q coordinate=(301,256); K coordinate=(301,4352); V coordinate=(301,8448).
```

These are **source-level execution steps**, not a disassembly or a recorded GPU run. Inlining, instruction scheduling, register allocation and lowering can change the final machine-instruction order. `comptime` decisions happen during specialization; runtime variables below belong to the executing GPU thread. The chosen width and launch example are illustrative.

<div class="heads-tree">
<pre tabindex="0" class="heads-full-stack">
_rope_split_store_ragged_impl → host launch → GPU entry → rope_split_store_fn
│
├─ A · SPECIALIZE / HOST SETUP — before any callback reads QKV
│  ├─ [[rope-body|_rope_split_store_ragged_impl[dtype,freq_dtype,cache_t,q_out_dtype,FuncType,target,interleaved]]]
│  │  qkv/frequencies/offsets are read views; Q is writable; K/V are writable cache views.
│  │  FuncType describes get_freq_pos(Int,Int,Int) → Int; the default callback returns cache_pos.
│  ├─ comptime kv_params=cache_t.kv_params; kv_type=cache_t.dtype
│  │  head_size=128; num_kv_heads=32; the worked input/output/cache dtypes are BF16.
│  ├─ comptime assert qkv.flat_rank == q_output.flat_rank == freqs_cis.flat_rank == 2
│  │  These are three separate rank checks in the source.
│  ├─ comptime assert q_out_dtype == dtype OR (kv_type.is_float8() AND q_out_dtype.is_float8())
│  │  The BF16 example passes through q_out_dtype == dtype.
│  ├─ q_dim=Int(q_output.dim[1]())=4096; k_dim=head_size*num_kv_heads=4096
│  │  total_seq_len=Int(qkv.dim[0]())=512; batch_size=offsets.dim[0]()-1=2
│  ├─ if batch_size == 0: return — no callback launched for an empty request list
│  ├─ combined_dim=qkv.dim[1]()=12288; qk_offset=q_dim+k_dim=8192
│  └─ [[rope-launch|launch_shape=(512,12288); kernel_simd_width=gcd(target_simd_width,128)]]
│     ├─ comptime asserts: width ≥ 2 and 128 % width == 0
│     ├─ device_ctx=context.value() when supplied; otherwise the CPU context
│     └─ elementwise[simd_width=kernel_simd_width,target=target](rope_split_store_fn,shape,ctx)
│        [[rope-elementwise|target dispatch]] → [[rope-gpu|GPU traversal selector]] → [[rope-grid-host|grid-stride launch helper]]
<!-- answer:heads-line-setup|Watch · What is compiled away, what is captured, and what is launched? -->

The outer function prepares the closure and launches traversal. It does not itself run the Q/K/V calculation once for every token.

| Source construct | When it matters |
|---|---|
| Dtypes, `head_size`, `num_kv_heads`, `interleaved`, SIMD widths | Specialization parameters/constants; choose generated code |
| `comptime assert` | Rejects an unsupported specialization before GPU execution |
| `q_dim`, `total_seq_len`, offsets and buffer views | Runtime setup values retained for the traversal |
| `if batch_size == 0` | Early exit from outer setup |
| `def rope_split_store_fn ... { ... }` | Defines a callable value carrying the listed captures |
| `elementwise(...)` | Dispatches and submits the selected traversal |

The outer function also has `@__unsafe_nested_origins_read_only`. The source comment explains a compiler exclusivity-check workaround: the K and V views share the collection's mutable origin, although their selected offsets are disjoint. This annotation is not a GPU lock and does not make the stores read-only. The source links expose the comment and declaration. [[rope-body|Inspect the complete outer definition.]]

No trained QKV payload is copied merely to capture a tensor view. The callback carries access to the original storage, plus scalar settings and metadata views.

<!-- /answer -->
│
├─ B · GPU ENTRY — one submitted traversal, many GPU threads
│  ├─ k=_GridStrideKernel(func=rope_split_store_fn,shape,packed counts,...)
│  └─ <mark class="heads-enqueue">[[rope-grid-enqueue|ctx.enqueue_function]]</mark>(k,grid_dim=num_blocks,block_dim=block_size,...)
<!-- answer:heads-grid-block-answer|Q&A · Where are RoPE’s grid, block and thread dimensions? -->

**RoPE does use a grid, blocks and threads. Their dimensions are chosen by the shared `elementwise` backend, rather than inside `rope_split_store_fn`.**

The callback only describes **what to do at a supplied coordinate**. The backend decides **which GPU thread receives that coordinate**. You can see this separation in [[rope-launch|rope_split_store.mojo]].

```mojo
RoPE implementation
│
├─ launch_shape = (512, 12288)
│  This is the tensor region to process—not the GPU grid dimensions.
│
└─ elementwise(rope_split_store_fn, launch_shape, ctx)
   │
   └─ GPU backend
      ├─ choose block_size
      ├─ calculate num_blocks
      └─ ctx.enqueue_function(
             k,
             grid_dim=num_blocks,
             block_dim=block_size
         )
         │
         └─ _GridStrideKernel.__call__ runs on GPU threads
            ├─ read block_idx.x and thread_idx.x
            ├─ calculate assigned tensor coordinate
            └─ rope_split_store_fn[width,alignment](coordinate)
               └─ rotate/store Q, K or V
```

The actual enqueue is in [[rope-grid-enqueue|elementwise.mojo:561]].

**Where does the block size 256 come from on A100?**

**For A100, `block_size=256` is derived from the source code’s default calculation. It is not an arbitrary choice.** SOURCE · [[rope-a100-target|A100 selects the Ampere datacenter family]] · [[rope-a100-family|that family supplies the register limit and warp size]].

```mojo
max_registers_per_block = 64 × 1024 = 65,536
warp_size               = 32
```

The [[rope-block-sizing|elementwise backend]] then calculates:

```mojo
registers_per_thread = 255    # Fixed value used by this sizing rule

block_size_unrounded
    = 65,536 // 255
    = 257 threads

Round DOWN to a multiple of the warp size:

default_block_size
    = 257 − (257 % 32)
    = 257 − 1
    = 256 threads
```

Therefore, for this A100 default:

```mojo
block_dim       = (256, 1, 1)
threads/block   = 256
warps/block     = 256 / 32 = 8
```

**The `255` here does not mean the compiled RoPE callback actually uses 255 registers per thread.** It is the fixed value the backend uses to calculate its default block size; this calculation does not inspect the callback’s actual register usage.

There is also an [[rope-block-override|explicit override]]:

```mojo
comptime block_size = get_defined_int[
    "MOJO_ELEMENTWISE_BLOCK_SIZE", default_block_size
]()
```

**256 threads per block is the source-derived default for A100 on this elementwise path, provided `MOJO_ELEMENTWISE_BLOCK_SIZE` is not overridden. It is not a measured launch from a model run.**

Using the HTML’s illustrative width `W=8` and the **source-derived A100 default block size `256`**:

```mojo
Tensor values       = 512 × 12288 = 6,291,456
Callback groups     = 6,291,456 / 8 = 786,432

Blocks for coverage = ceil(786,432 / 256)
                    = 3,072

Illustrative launch:
  grid_dim  = (3072, 1, 1)
  block_dim = ( 256, 1, 1)
```

The source applies a hardware-dependent cap to the block count. If that cap requires a smaller grid, threads revisit additional groups through a grid-stride loop. See [[rope-grid-count|the grid calculation]].

**How does one thread reach RoPE?**

For this example, [[rope-grid-call|the GPU entry]] maps threads as follows:

```mojo
First assigned group:

group = block_idx.x × 256 + thread_idx.x
flat  = group × 8
row, col = divmod(flat, 12288)

Block 0, thread 0 → group 0 → Coord(0, 0)
Block 0, thread 1 → group 1 → Coord(0, 8)
Block 0, thread 2 → group 2 → Coord(0,16)
                                  │
                                  ▼
                 rope_split_store_fn[8,8](idx)
```

Here, **8 means values handled by one callback invocation—not eight threads**. The callback uses `idx` to choose its Q/K/V work; it does not need to read `block_idx` itself.

The HTML does mention this, but it is buried in a collapsed note: [section 06 → “Watch · Follow an actual thread coordinate in an illustrative launch”](heads_rope_algo_py_mojo.html#heads-line-thread). The connection between **launch geometry → thread → coordinate → RoPE callback** should be more prominent.

<!-- /answer -->
│     └─ [[rope-grid-call|_GridStrideKernel.__call__ executes on each launched GPU thread]]
│        ├─ tid=thread_idx.x+block_size*block_idx.x
│        ├─ stride=block_size*grid_dim.x
│        ├─ [[rope-pdl|with PDL(): predecessor/dependent-grid ordering where supported]]
│        ├─ for base_idx in range(tid,num_packed_elems,stride*elems_per_thread)
│        │  └─ comptime for e in range(elems_per_thread)
│        │     ├─ idx=base_idx+e*stride; if idx &lt; num_packed_elems: process this item
│        │     ├─ [[rope-unflatten|_start_indices_of_nth_element(idx*W,shape) → (row,col)]]
│        │     └─ evenly divided route: self.func[W,W](Coord(row,col))
│        │        self.func IS the captured rope_split_store_fn value.
│        └─ the generic entry also has uneven-vector/tail handling
│           For [512,12288] and W=8: row divisible by W, unpacked_tail_length=0.
<!-- answer:heads-line-thread|Watch · Follow an actual thread coordinate in an illustrative launch -->

Use `W=8`, `block_size=256`, `grid_dim.x=3072` for this arithmetic example. **256 is the source-derived A100 default when `MOJO_ELEMENTWISE_BLOCK_SIZE` is not overridden**; see [the derivation above](#heads-grid-block-answer). The width and grid are used for the numerical walkthrough, not reported as measurements of a model run.

```text
num_packed_elems = 512 × 12288 / 8 = 786432
stride          = 256 × 3072      = 786432

block_idx.x=1806, thread_idx.x=32
  tid = 32 + 256×1806 = 462368
  base_idx=462368, e=0 → idx=462368 < 786432
  scalar offset = idx×8 = 3698944
  divmod(3698944,12288) = (301,256)

  self.func[8,8](Coord(301,256)) → the Q callback followed below

For an illustrative elems_per_thread=4:
  e=1,2,3 → indices exceed num_packed_elems → skip
  next base_idx also exceeds it → this thread's packed loop ends
```

`comptime for e` expands the per-iteration cases during compilation; the outer grid-stride `for` is runtime traversal. `_start_indices_of_nth_element` starts with the flat index, divides by each inner extent from right to left, and leaves the outer quotient as coordinate 0. For rank 2, it is exactly the row/column `divmod` above. Static extents permit compile-time simplification of the division.

The K and V examples are different callback invocations, usually on different threads:

| Work | Packed group | Illustrative block/thread | Coordinate |
|---|---:|---|---|
| Q | 462368 | `(1806,32)` | `(301,256)` |
| K | 462880 | `(1808,32)` | `(301,4352)` |
| V | 463392 | `(1810,32)` | `(301,8448)` |

The kernel is submitted once for this traversal. The per-thread calls below run inside it. The SIMD lanes discussed below are values within a thread's vector; they are not eight separate GPU threads. [[rope-grid-call|Source: loops and callback calls.]]

<!-- /answer -->
│
└─ C · GPU CALLBACK: rope_split_store_fn[width,alignment](idx_arg)
   ├─ [[walk:capture|signature and capture list]]
   │  width:Int; alignment:Int=1; idx_arg:Coord
   │  captures q_dim, qk_offset, combined_dim, batch_size,
   │           freqs_cis, qkv, q_output, k_cache, v_cache,
   │           input_row_offsets, get_freq_pos.
   │  combined_dim/batch_size are captured but not consulted in this body.
   ├─ [[walk:entry|decode the supplied coordinate]]
   │  comptime simd_width=width; comptime assert idx_arg.rank==2
   │  global_token_idx=Int(idx_arg[0])=301; col=Int(idx_arg[1])=256 for the Q example.
   ├─ [[walk:alignment|compile-time width guard and load/store alignments]]
   │  comptime if simd_width >= 2: compile the pair-processing body
   │  align_qkv=align_of[SIMD[dtype,W]]() on GPU; scalar alignment on CPU
   │  align_freq=align_of[SIMD[freq_dtype,W]]() on GPU; scalar alignment on CPU
   │  align_q_out=align_of[SIMD[q_out_dtype,W]]() on GPU; scalar alignment on CPU
   │  The callback accepts alignment but computes these byte-alignment requirements itself.
<!-- answer:heads-line-alignment|Watch · SIMD width, alignment and the width-one specialization -->

`width` is the number of logical SIMD lanes for this invocation. For the example it is 8, allowing four two-channel rotations. The rank assertion checks that the callback received two coordinates.

The callback's `alignment` parameter satisfies the traversal interface. The body does not directly use that parameter. Its `align_qkv`, `align_freq` and `align_q_out` instead come from `align_of` for the respective SIMD types. Pointer load/store alignment is expressed in **bytes**; it tells the compiler the address alignment available for the access. It does not allocate memory or move a pointer to an aligned address.

The source's width guard is a compile-time guard. The generic traversal can instantiate width-one calls; without the guard, the split-half branch would attempt a zero-width half-vector. The requested RoPE width is separately required to be at least two and divide the head size. For this worked shape, the evenly divided route has no width-one tail to execute. [[rope-pointer-load|Pointer alignment contract]] · [[rope-launch|requested-width checks]].

<!-- /answer -->
   ├─ [[walk:request|find this token's request and absolute cache position]]
   │  ├─ [[rope-ragged|get_batch_from_row_offsets(input_row_offsets,global_token_idx) → bi=1]]
   │  │  Binary search finds offsets[1] ≤ 301 &lt; offsets[2], i.e. 300 ≤ 301 &lt; 512.
   │  ├─ ti=Int(UInt32(global_token_idx)-rebind[UInt32](input_row_offsets.load((bi,))))
   │  │  load offsets[1]=300 → subtract → ti=1
   │  └─ [[rope-length|cache_pos=k_cache.cache_length(bi)+ti → 11+1=12]]
   │     cache_length reads the retained lengths view; it does not count cache entries.
<!-- answer:heads-line-request|Watch · Every line in the request lookup and get_freq_pos -->

The metadata lookup is done once per callback invocation, before choosing Q, K or V. A GPU thread receiving more than one callback repeats it for each assigned position.

```text
get_batch_from_row_offsets(offsets,301)
  comptime assert offsets.flat_rank == 1
  row_offsets_size = offsets.num_elements() = 3
  assert 0 ≤ 301 < offsets[2]=512
  low=0; high=2
  while low+1 != high:
      mid=floor((low+high)/2)=1
      301 >= offsets[1]=300 → low=1
  low+1 == high → loop ends
  return low=1

input_row_offsets.load((1,)) → SIMD[uint32,1](300)
rebind[UInt32](...)          → scalar-compatible type, same bits
UInt32(301) - UInt32(300)    → 1
Int(...)                    → ti=1

cache_length(1)
  return Int(cache_lengths.load((1,))) → 11

cache_pos = 11 + 1 = 12
```

`bi` is the request index; `ti` is this request's local index within the current input; `cache_pos` includes its existing prefix. The default `get_freq_pos(dim_idx,global_token_idx,cache_pos)` simply returns its third argument. Q/K call it after determining the head-local dimension. It chooses frequency **row 12**; the actual frequency load happens later. The default function ignores its first two arguments. [[rope-position|Source: default position callback]].

The callback reads these metadata tensors; it does not increment lengths, allocate cache pages, or modify the lookup table. Compare [the request/page diagram](heads_rope.html#heads-request-indices-answer).

<!-- /answer -->
   ├─ [[walk:q-index|Q branch: if col &lt; q_dim]]
   │  hdi=col%head_size; freq_pos=get_freq_pos(hdi,global_token_idx,cache_pos)
   │  For col=256: hdi=0, freq_pos=12. Head 2 begins at column 256.
   │
   │  ├─ [[walk:q-interleaved|comptime if interleaved: adjacent-pair representation]]
   │  │  ├─ val=qkv.load[width=W,alignment=align_qkv]((global_token_idx,col))
   │  │  │  For W=8: read QKV[301,256:264] into this thread's logical vector.
   │  │  ├─ freq=freqs_cis.load[width=W,alignment=align_freq]((freq_pos,hdi))
   │  │  │  Read freqs[12,0:8] = [c0,s0,c1,s1,c2,s2,c3,s3].
   │  │  └─ q_output.store[alignment=align_q_out]((global_token_idx,col),...)
   │  │     └─ [[rope-value|rope_value(val,freq)]] → [[rope-cast|cast_saturating[q_out_dtype](...)]] → Q[301,256:264]
   │  │        Calls/helper arithmetic are expanded in D below.
   │  │
   │  ├─ [[walk:q-halves|else: split-half representation — gather, rotate, scatter]]
   │  │  ├─ comptime width_2=SIMDLength(simd_width)/2=4
   │  │  ├─ align_qkv_2 / align_q_out_2 = align_of their four-lane SIMD types on GPU
   │  │  ├─ head_start=col-hdi=256
   │  │  ├─ [[rope-pair|re_idx,im_idx=get_safetensors_idx(hdi,head_size) → (0,64)]]
   │  │  ├─ val_re=qkv.load[width=4,...]((301,head_start+re_idx)) → columns 256:260
   │  │  ├─ val_im=qkv.load[width=4,...]((301,head_start+im_idx)) → columns 320:324
   │  │  ├─ val=rebind[SIMD[dtype,8]](val_re.interleave(val_im))
   │  │  │  [[rope-interleave|interleave]] → [a0,b0,a1,b1,a2,b2,a3,b3]; no global store here.
   │  │  ├─ freq=freqs_cis.load[width=8,...]((12,hdi=0))
   │  │  ├─ res=[[rope-value|rope_value(val,freq)]] → eight interleaved rotated values
   │  │  ├─ var res_re:SIMD[dtype,4]; var res_im:SIMD[dtype,4]
   │  │  │  Local value declarations, not new GPU output buffers.
   │  │  ├─ res_re,res_im=res.deinterleave() → four real and four imaginary lanes
   │  │  ├─ q_output.store[alignment=align_q_out_2]((301,256),cast_saturating(res_re))
   │  │  └─ q_output.store[alignment=align_q_out_2]((301,320),cast_saturating(res_im))
   │  │
   │  └─ [[walk:q-return|return]] — finish THIS callback; do not fall through to K or V
<!-- answer:heads-line-q|Watch · Why split-half col=256 reads two different channel ranges -->

With `interleaved=False`, the traversal coordinate is a position in a virtual adjacent-pair ordering. `get_safetensors_idx(hdi,128)` returns `(hdi//2, hdi//2+64)`. Those are physical indices within the stored head.

```text
Stored Q head 2, columns 256…383:
 [a0 a1 a2 ... a63 | b0 b1 b2 ... b63]
  └─ real half ───┘ └─ imaginary half ┘

Callback col=256, hdi=0, W=8:
  val_re = [a0,a1,a2,a3] from columns 256…259
  val_im = [b0,b1,b2,b3] from columns 320…323
       │ interleave
       ▼
  [a0,b0,a1,b1,a2,b2,a3,b3]
       │ rotate against [c0,s0,c1,s1,c2,s2,c3,s3]
       ▼
  [a0',b0',a1',b1',a2',b2',a3',b3']
       │ deinterleave
       ├─ [a0',a1',a2',a3'] → Q columns 256…259
       └─ [b0',b1',b2',b3'] → Q columns 320…323

Next callback col=264, hdi=8:
  re_idx=4; im_idx=68
  reads columns 260…263 and 324…327
  uses frequency columns 8…15 → pairs j=4…7
```

Advancing the traversal coordinate by eight advances **four pairs**. This is why treating every split-half callback as a contiguous eight-value load from `col` gives the wrong explanation.

`interleaved` is a specialization parameter. One compiled specialization uses the adjacent-pair block; another uses the split-half block. A GPU thread does not dynamically switch the model's pairing convention. Both produce values in the matching output layout.

`rebind` resolves the expected SIMD type; it does not rotate, cast numeric values or allocate a buffer. The actual numeric dtype conversion is done by `.cast` / `cast_saturating`.

<!-- /answer -->
   ├─ [[walk:k-index|K branch: if col &lt; qk_offset — after the Q branch has returned]]
   │  kv_col=col-q_dim; hi,di=divmod(UInt(kv_col),UInt(head_size))
   │  For col=4352: kv_col=256, hi=2, di=0.
   │  freq_pos=get_freq_pos(Int(di),global_token_idx,cache_pos)=12
   │
   │  ├─ [[walk:k-interleaved|comptime if interleaved: load adjacent pairs, rotate, store K]]
   │  │  ├─ val=qkv.load[width=W,alignment=align_qkv]((301,4352))
   │  │  ├─ freq=freqs_cis.load[width=W,alignment=align_freq]((12,0))
   │  │  └─ k_cache.store(bi,Int(hi),cache_pos,Int(di),cast_saturating[kv_type](rope_value(val,freq)))
   │  │     Arguments: request=1, head=2, sequence position=12, starting channel=0.
   │  │
   │  ├─ [[walk:k-halves|else: split-half K — two loads, four rotations, two cache stores]]
   │  │  ├─ comptime width_2=4; align_qkv_2=align_of four-lane input SIMD on GPU
   │  │  ├─ k_head_base=q_dim+Int(hi)*head_size=4096+256=4352
   │  │  ├─ re_idx,im_idx=get_safetensors_idx(Int(di),head_size)=(0,64)
   │  │  ├─ val_re=qkv.load[width=4,...]((301,k_head_base+re_idx)) → 4352:4356
   │  │  ├─ val_im=qkv.load[width=4,...]((301,k_head_base+im_idx)) → 4416:4420
   │  │  ├─ val=rebind[SIMD[dtype,8]](val_re.interleave(val_im))
   │  │  ├─ freq=freqs_cis.load[width=8,...]((12,Int(di)))
   │  │  ├─ roped=rope_value(val,freq)
   │  │  ├─ declare roped_re,roped_im as SIMD[dtype,4]
   │  │  ├─ roped_re,roped_im=roped.deinterleave()
   │  │  ├─ k_cache.store(1,2,12,re_idx=0,cast_saturating[kv_type](roped_re))
   │  │  └─ k_cache.store(1,2,12,im_idx=64,cast_saturating[kv_type](roped_im))
   │  │     Both stores use the layer-7 K view; D expands the page lookup and physical store.
   │  │
   │  └─ [[walk:k-return|return]] — finish THIS callback; V below is not executed
<!-- answer:heads-line-k|Watch · K's projection offset disappears before cache addressing -->

The joined projection places K at columns `4096…8191`. Subtracting `q_dim` converts that joined-buffer column into a K-local column. Dividing by 128 then gives the KV head and its within-head coordinate.

```text
QKV input address uses joined-buffer columns:
  QKV[301,4352:4356]   + QKV[301,4416:4420]
            │ rotation of four pairs
            ▼
Cache store arguments use request/head/sequence/channel:
  k_cache.store(1,2,12, 0, rotated_real[4])
  k_cache.store(1,2,12,64, rotated_imag[4])
            │ layer 7 and kv_idx=0 already selected in the view
            ▼
  kv_blocks[200,0,7,12,2,0:4]
  kv_blocks[200,0,7,12,2,64:68]
```

There is no temporary full K-output matrix here. `k_cache.store` writes directly through the selected cache view. The cast uses `kv_type`, because the cache destination has its own dtype parameter; in this example it is BF16. Both K and Q use the same frequency coefficients for this token and pair, while their learned projection values differ.

<!-- /answer -->
   └─ [[walk:v-store|V branch: earlier Q/K returns leave only col ≥ 8192]]
      ├─ val=qkv.load[width=W,alignment=align_qkv]((global_token_idx,col))
      │  Example col=8448 → load QKV[301,8448:8456].
      ├─ v_col=col-qk_offset=256
      ├─ hi,di=divmod(UInt(v_col),UInt(head_size)) → (2,0)
      ├─ cl=v_cache.value().cache_length(bi) → 11
      │  .value() accesses the present OptionalReg V view; it does not allocate storage.
      └─ v_cache.value().store(bi,Int(hi),ti+cl,Int(di),cast_saturating[kv_type](val))
         Arguments: request=1, head=2, sequence position=12, starting channel=0.
         No frequency load, rope_value, interleave or deinterleave on this V path.
         Function ends here; control returns to the traversal's current thread loop.
<!-- answer:heads-line-v|Watch · The V branch reads the prefix length again -->

Before the region branches, the body calculated `cache_pos` using the K view's length. The V branch nevertheless reads `v_cache.value().cache_length(bi)` into `cl` and supplies `ti+cl` to its store. Both views share the collection's lengths, so this example yields 12 either way. This is the sequence in the actual source; it is not an increment.

```text
QKV[301,8448:8456] → val[8] → cast to cache dtype
                                  │
                                  ▼
v_cache.store(1,2,12,0,val)
  → kv_blocks[200,1,7,12,2,0:8]
```

V is already in its ordinary head/channel layout. It does not use the virtual rotary-pair indexing used by split-half Q/K. The return from a Q/K branch or the end of V finishes one callback invocation. It does not return every GPU thread from the kernel: the calling grid-stride loop can invoke the callback again for another position.

<!-- /answer -->
</pre>
</div>

<div class="heads-tree">
<pre tabindex="0" class="heads-full-stack">
D · CALLEES — descend from the calls above to arithmetic and memory operations
│
├─ [[rope-value|rope_value(val,freq)]] — Q/K use this helper; V does not
│  ├─ x_re,x_im=val.cast[freq_dtype]().deinterleave()
│  ├─ f_re,f_im=freq.deinterleave()
│  ├─ r=ComplexSIMD(x_re,x_im)*ComplexSIMD(f_re,f_im)
│  │  └─ [[rope-complex|ComplexSIMD.__mul__(self,rhs)]]
│  │     ├─ real=self.re.fma(rhs.re, -self.im*rhs.im)
│  │     └─ imag=self.re.fma(rhs.im,  self.im*rhs.re)
│  └─ return rebind[SIMD[dtype,W]](r.re.interleave(r.im).cast[dtype]())
│     Result has the input vector's dtype and interleaved pair ordering.
<!-- answer:heads-line-rotation|Watch · Four pairs pass through every line of rope_value -->

```text
val  = [a0,b0,a1,b1,a2,b2,a3,b3]
freq = [c0,s0,c1,s1,c2,s2,c3,s3]

val.cast[freq_dtype]().deinterleave():
  x_re=[a0,a1,a2,a3]; x_im=[b0,b1,b2,b3]

freq.deinterleave():
  f_re=[c0,c1,c2,c3]; f_im=[s0,s1,s2,s3]

ComplexSIMD multiplication, independently for each lane j:
  r.re[j] = fma(aj,cj, -bj*sj)   mathematically aj*cj − bj*sj
  r.im[j] = fma(aj,sj,  bj*cj)   mathematically aj*sj + bj*cj

r.re.interleave(r.im):
  [a0',b0',a1',b1',a2',b2',a3',b3']
      → cast back to dtype → returned vector
```

The function is typed in `freq_dtype` for this calculation; it does **not** unconditionally request FP32. On the described path, the caller has cast coefficients to the QKV dtype. Final instruction choice and any internal lowering are compiler/target matters. The helper computes no sine or cosine: it loads and uses coefficients prepared earlier.

For the earlier illustrative pair `(2,3)` with chosen coefficients `(0.6,0.8)`, ideal arithmetic gives `(-1.2,3.4)`. This illustrates the formula before finite-precision rounding; it is not a claim about the actual coefficient at position 12.

`ComplexSIMD` packages two SIMD values; it does not create a GPU matrix. The two `.fma` expressions spell out the complex multiply. The extra product supplied to each FMA is computed as shown, so floating-point results should not be described as exact real-number arithmetic.

<!-- /answer -->
├─ [[rope-interleave|SIMD.interleave]] / [[rope-deinterleave|SIMD.deinterleave]] — rearrange this thread's vector lanes
│  ├─ interleave: length=1 special case; otherwise llvm.vector.interleave2(self,other)
│  └─ deinterleave: assert length>1; length=2 special case; otherwise llvm.vector.deinterleave2
│     These are vector rearrangements; they neither read another thread's values nor enqueue work.
│
├─ [[rope-pair|get_safetensors_idx(head_dim_idx,head_size)]]
│  └─ return (head_dim_idx//2, head_dim_idx//2+head_size//2)
│     For hdi=8, head_size=128 → (4,68). Caller adds the Q or K head's base column.
│
├─ [[rope-cast|cast_saturating[out_dtype](values)]]
│  ├─ comptime if in_dtype==out_dtype OR destination is not float8: return values.cast[out_dtype]()
│  │  BF16→BF16 follows this route; no clamp or quantization scale is applied.
│  ├─ float8 input on the remaining route: widen to float32 and call the helper again
│  ├─ form SIMD min_val/max_val from the destination's finite representable limits
│  └─ return clamp(values,min_val,max_val).cast[out_dtype]() — the float8-destination route
│     The worked BF16 callback does not execute these float8 clamp lines.
│
├─ [[rope-tile-load|TileTensor.load[width,alignment](coord)]] — used by QKV, frequencies and metadata
│  ├─ comptime assert the coordinate's structure is supported by this tensor/layout
│  ├─ offset=self.layout[linear_idx_type=Self.linear_idx_type](coord)
│  └─ [[rope-raw-load|_load_storage(width,alignment,invariant,non_temporal)(offset)]]
│     └─ [[rope-pointer-load|self.ptr.unsafe_load(...)(offset)]] → unsafe_offset(offset) → no-offset load overload
│        └─ BF16 path: pointer bitcast to SIMD pointer → [[rope-pointer-pop-load|pop.load]] → device memory read
│           Returns a SIMD value to the executing thread, not a new GPU tensor allocation.
│
├─ [[rope-cache-store|PagedKVCache.store(bs,head_idx,tok_idx,head_dim_idx,val)]] — K/V destination
│  ├─ lut_block_idx,tok_in_block_idx=divmod(tok_idx,self.page_size)
│  │  divmod(12,16) → (logical page 0, slot 12)
│  ├─ block_idx=Int(self.lookup_table.load((bs,lut_block_idx))) → LUT[1,0]=200
│  ├─ debug_assert physical page &lt; blocks.dim[0](); debug_assert head &lt; num_heads
│  ├─ assert head_dim_idx &lt; head_size; assert slot &lt; blocks.dim[1]()
│  └─ self.blocks.store((block_idx,tok_in_block_idx,head_idx,head_dim_idx),val)
│     The existing view pointer already includes kv_idx and layer_idx.
│     This block_idx is a PHYSICAL CACHE PAGE ID, not GPU block_idx.x.
│
└─ [[rope-tile-store|TileTensor.store(coord,value)]] — shared final path for Q and cache writes
   ├─ requires writable view; comptime assert compatible coordinate structure
   ├─ offset=self.layout[linear_idx_type=Self.linear_idx_type](coord)
   └─ [[rope-raw-store|_store_storage(alignment,non_temporal)(offset,value)]]
      └─ ptr.unsafe_mut_cast[True]().[[rope-pointer-store|unsafe_store(...)(offset,value)]]
         └─ unsafe_offset(offset) → no-offset unsafe_store → [[rope-pointer-pop-store|_store → pop.store]]
            Checks positive width/alignment; BF16 takes the ordinary store branch.
            Pointer bitcast describes a SIMD access; pop.store becomes a device memory write.
            All ordinary TileTensor stores above follow this path, using their own view layouts.
<!-- answer:heads-line-memory|Watch · From a tensor coordinate to the exact backing allocation -->

Use explanatory packed row-major layouts for QKV, frequencies and Q, and the packed cache layout from the earlier view diagram. Offsets here count elements; multiply by two for BF16 bytes.

| Access | Offset calculation |
|---|---|
| QKV real half `(301,256)`, width 4 | `301×12288+256 = 3698944`; next three elements are contiguous |
| Frequency vector `(12,0)`, width 8 | `12×128 = 1536`; values are four `(cos,sin)` pairs |
| Q output `(301,256)`, width 4 | `301×4096+256 = 1233152`; Q has its own 4096-column row stride |
| K view `(200,12,2,0)`, width 4 | view offset `200×4194304 + 12×4096 + 2×128`; add the selected K/layer pointer offset |

```text
Pool base
  + K/layer-7 offset 458752
  + page offset      200 × 4194304
  + slot offset       12 × 4096
  + head offset        2 × 128
  + channel offset     0
  = address for kv_blocks[200,0,7,12,2,0] (in elements)

The imaginary-half store changes channel offset 0 → 64.
The V view replaces the selected-pointer offset with 2555904.
```

`TileTensor.load/store` consult the actual layout. These arithmetic examples do not assert that every possible runtime layout is tightly packed; supplied page padding is retained through the view's stride. The pointer methods form addresses and lower to memory primitives; the precise GPU instruction sequence is not shown by these Mojo lines.

Each split-half store writes four adjacent values in one half. Across callbacks, every pair is covered once: head-local virtual positions `0,8,…,120` select pair starts `0,4,…,60`, covering all 64 rotary pairs without overlap.

The callback uses per-thread temporary values and global tensor/cache accesses. It has no shared-memory tile allocation or block-wide barrier. Its stores are independent for valid assigned coordinates; model/kernel dependencies handle visibility to later attention. The scope outside it provides [[rope-pdl|PDL entry/exit ordering where supported]].

<!-- /answer -->
</pre>
</div>

The GPU entry's PDL scope calls `wait_on_dependent_grids()` on entry and `launch_dependent_grids()` on exit for the default supported path. That scope is outside the individual callback. Returning from the host submission is not proof that Q/K/V writes have completed. Return to [the launch and buffer diagrams](heads_rope.html#heads-enqueue-answer) to connect this body to the whole model execution.
