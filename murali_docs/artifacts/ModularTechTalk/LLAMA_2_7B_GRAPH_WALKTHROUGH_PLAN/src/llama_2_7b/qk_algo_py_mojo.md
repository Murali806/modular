<p class="q-scope">SOURCE · stages 08–10 · one combined math and Python/Mojo walkthrough: QK scores → causal mask/online softmax → weighted values → head merge. The source walkthrough follows the NVIDIA FA2 prefill body; example tile sizes below explain the maths and do not claim a measured launch.</p>

<!-- section:math|01 · Entire fused calculation · QK → mask/softmax → weighted values -->

For request `b`, head `h`, new query `i`, key position `j`:

```text
raw_score[i,j] = Σ(d=0…127) Q[i,h,d] × Kcache[b,h,j,d]
S[i,j]        = raw_score[i,j] / sqrt(128)

Q [T,128] × K.T [128,L] → S [T,L]
L = prefix C + new tokens T   (for this request)
```

Q and K have already undergone RoPE. **The sum runs across channels, not across heads or tokens.** Each of the 32 heads has its own score rows. Llama 2 7B has one query head per KV head (`32/32=1`).

<pre class="study-diagram" tabindex="0">
query i → [ q0 q1 q2 … q127 ]
             ×  ×  ×       ×       add 128 terms → one score S[i,j]
key j   → [ k0 k1 k2 … k127 ]

Repeat with key 0, key 1, … key L−1 → one complete score row.
Repeat with query 0, query 1, …       → the conceptual score matrix.
</pre>

SOURCE · [[attn-scale|scale construction]] · [[attn-qk-mma|kernel reduction]].

The remaining stages use those same scores and keys:

```text
08: S[i,j] = dot(Q′[i], K′[j]) / sqrt(128)
09: keep j ≤ C+i; P[i,j] = exp(S[i,j]−m[i]) / sum_visible(exp(S[i,:]−m[i]))
10: O[i,d] = sum_visible(P[i,j] * V[j,d]), for d=0…127
    merge heads: [512,32,128] → [512,4096]
```

The selected GPU implementation computes these expressions by tiles. It carries a running maximum, denominator and weighted-V numerator instead of creating complete global-memory S and P matrices. [Sections 06–10 below](#mask) connect this math to exact Mojo excerpts and one full-size worked row.

<!-- section:example|02 · Tiny example · all dot products are visible -->

Use **head_dim=4 for this arithmetic example**, so scale is `1/2`. The real model uses head_dim=128.

```text
Q = [1 0 1 0]      K = [1 1 1 1]
    [0 1 0 1]          [0 2 0 2]
                       [1 3 1 3]

Q × K.T = [2 0 2]       divide each value by 2 → S = [1 0 1]
          [2 4 6]                                   [1 2 3]

S[1,2] = (0×1 + 1×3 + 0×1 + 1×3) / 2 = 3
```

| Watch | Value | Meaning |
|---|---|---|
| Query `i` | 1 | Second new query |
| Key `j` | 2 | Third key in its request's history |
| Raw dot product | 6 | Sum of four products |
| Scaled score | 3 | Unnormalized score, not a probability |
| If prefix `C=1` | Query absolute position = `1+1=2` | Key 2 is causally visible |

The next stage masks inaccessible keys and normalizes the visible scores. `[1,2,3]` becomes approximately `[0.090031,0.244728,0.665241]`. The [online-softmax section](#online) explains the shared denominator, and [the full-size worked row](#worked-row) follows both softmax and weighted V in this page.

<!-- section:tiles|03 · Tiles and channel chunks · follow one output tile -->

Choose an **illustrative** query tile of 64 rows, a key tile of 128 rows, and a channel chunk of 32:

```text
                     Q channels                    K channels
                  0…31 32…63 64…95 96…127       0…31 32…63 64…95 96…127
64 query rows     [ q0 | q1 | q2 | q3 ]
128 key rows                                       [ k0 | k1 | k2 | k3 ]

Score tile[64,128] starts at zero.
  chunk0: Q[:,  0:32 ] × K[:,  0:32 ].T → add contribution[64,128]
  chunk1: Q[:, 32:64 ] × K[:, 32:64 ].T → add contribution[64,128]
  chunk2: Q[:, 64:96 ] × K[:, 64:96 ].T → add contribution[64,128]
  chunk3: Q[:, 96:128] × K[:, 96:128].T → add contribution[64,128]

Each score: 4 chunks × 32 terms = 128 terms.
Finished score tile → scale + mask → online softmax → weighted V.
Next key tile has DIFFERENT key columns; repeat for those key positions.
```

The channel loop **adds contributions to the same scores**. Moving to the next key tile **produces different scores** and updates the running softmax/output state. These are two different loops.

SOURCE · [[attn-fa2-body|mha_single_batch]]: `loop_over_kvcache` visits key tiles; `multistage_mma` reduces the head-depth dimension. Threads and warps cooperate over matrix fragments; the diagram does not assign one scalar score permanently to one thread.

<!-- section:python|04 · Python records one fused attention operation -->

[[code:attn-values]]

| Operand | Watch example | Why it is present |
|---|---|---|
| `input` | Q `[512,32,128]` | Query activations after RoPE |
| `input_row_offsets` | `[0,512]` | One request containing 512 query tokens |
| Cache leaves | K/V blocks, LUT, prefix lengths, limits | Read the correct request and layer's keys/values |
| `layer_idx` | 7 | Layer 7's cache slice |
| `scale` | FP32 `0.08838834765` | Normalize the dot-product scale |
| Dispatch metadata | Required by this API | Select suitable attention execution paths |

[[code:attn-record]]

The declared output shape is **Q's shape** `[T,32,128]`, because this operation includes weighted values as well. `[T,L]` is an intermediate mathematical shape inside the operation.

<!-- section:mojo|05 · Mojo launch and QK body · source beside watch values -->

[[code:attn-fa2-launch]]

<div class="study-watch">WATCH · one-request prefill: max_prompt_len=512, num_heads=32, batch_size=1. On this NVIDIA route, grid.x counts query tiles, grid.y counts heads, grid.z counts requests. BM and threads come from the attention configuration. Do not substitute QKV projection's 384-block GEMM grid.</div>

[[code:attn-qk-mma]]

| Source value | Meaning during this call |
|---|---|
| `p_reg_tile` | Destination score accumulators distributed among threads |
| `q_smem_iter` | Iterator over staged Q channels |
| `k_smem_iter` | Iterator over staged K channels |
| `True` / `transpose_b` | Compute Q × K-transposed |
| `depth` | 128 head channels |
| `BK` | Channel chunk per MMA staging step |
| `ufloordiv(depth,BK)` | Number of channel chunks for this supported configuration |

The same kernel continues through [06 · scale/mask](#mask), [07 · online softmax](#online), and [08 · weighted-V accumulation](#weighted-values), detailed below. It finishes with:

[[code:attn-normalize]]

`rowsum` supplies the denominator for each query row. The result is an attention vector, ready for head merging and the output projection. Full source opens in a new tab from every source link.

<!-- section:mask|06 · Stage 09 · scale the scores and mask future keys -->

For our initial prefill, `C=0`, `T=L=512`. Follow head2 and query `i=301`. Keys `0…301` are visible; keys `302…511` are future positions. If a prefix existed, the comparison would use `C+i`, not just `i`.

<pre class="study-diagram" tabindex="0">
Query row301 · absolute query position301

Key tile0        Key tile1        Key tile2                      Key tile3
0…………127         128…………255       256…301 | 302…………383           384…………511
128 visible      128 visible      46 keep | 82 hidden             all hidden

Each visible key has one score. Each hidden key gets no probability.
</pre>

[[code:attn-mask-scale]]

`scale_log2e` equals `log2(e)/sqrt(128)` on this ordinary causal route. This allows the softmax helper to use `exp2`: `exp(x) = exp2(x*log2(e))`. The helper's stored row maxima are in these base-2 score units; mathematical formulas elsewhere use natural-log scores unless stated otherwise.

[[code:causal-select]]

`coord[2]` is `score_row + start_pos`; `coord[3]` is the first key position in this SIMD fragment. `iota` constructs the successive key positions. The comparison selects the existing score for visible lanes and [[mask-value|the source's finite sentinel `−2^100`]] for hidden lanes. The mathematical mask is usually written `−∞`; the source deliberately uses a finite value to avoid some `−∞−(−∞)` cases. For this row, which has visible keys, masked exponentials make no contribution in the selected arithmetic.

[[attn-qk-scale|The caller]] also checks tail coordinates. [[attn-skip-tile|A wholly future query/key tile is skipped]] before loading/multiplication. For illustrative BM64, query301 belongs to the query tile256…319; the key tile384…511 is wholly future for that entire query tile. Partial tiles still apply the per-lane mask shown above.

<!-- section:online|07 · Stage 09 · one softmax across ALL key tiles -->

For each query row, retain `m` (maximum), `l` (denominator) and `u[128]` (weighted-V numerator). Initial state on the ordinary no-sink path is `m=−∞`, `l=0`, `u=0`.

```text
For current tile's masked scores s and matching V rows:
  m_new = max(m_old, max(s))
  alpha = exp(m_old − m_new)
  E     = exp(s − m_new)
  l_new = alpha*l_old + sum(E)
  u_new = alpha*u_old + E @ V

After ALL key tiles: O = u_final / l_final
```

Each new maximum changes the reference for all old exponentials. **Rescale both the old denominator and the old output numerator.** The current tile's E values are not independently normalized probabilities.

| Math | Source variable | Lifetime |
|---|---|---|
| Scores, then E | `p_reg_tile` / helper's `score_reg_tile` | Reset to zero for the next QK tile; overwritten by softmax exponentials |
| Maximum m | `rowmax`, `score_frag_rowmax` | Retained across key tiles, in base-2 units on this path |
| Rescaling alpha | `correction` | Computed for this tile's new maximum |
| Denominator l | `rowsum`, `score_frag_rowsum` | Retained sum for the whole row |
| Numerator u | `output_reg_tile` | Retained 128-channel result fragments distributed among threads |

[[code:attn-online]]

The helper receives the current score fragments **and the old output fragments**. Participating lanes combine maxima and sums; when the score row spans multiple warps, the helper communicates through shared `warp_scratch` with barriers.

[[code:online-max]]

[[code:online-correct]]

[[code:online-sum]]

[[code:online-output]]

The last excerpt rescales the old weighted-V numerator. The following source saves the new maximum and denominator:

[[code:online-state]]

Stage10's MMA then adds this tile's `E @ V` into the already corrected `output_reg_tile`. Softmax correction and weighted-V accumulation must be read together; they update one state.

<!-- section:weighted-values|08 · Stage 10 · load V, multiply the weights, and accumulate -->

<pre class="study-diagram" tabindex="0">
QK contraction: Q[BM,128] × K.T[128,BN] → scores[BM,BN]
                                      ↓ scale + mask + exp relative to new maximum
PV contraction: E[BM,BN] × V[BN,128] → contribution[BM,128]
                                      ↓ add to corrected previous numerator
                             output_reg_tile[BM,128]
</pre>

**QK reduces head channels; E×V reduces key positions.** `E[:,j]` and `V[j,:]` must refer to the same key token and head. V comes from the unrotated value-cache view selected for this layer; the paged view resolves the request's physical pages.

[[code:attn-v-load]]

`BN // BK` copies stage the current key tile's V values. For the illustrative `BN=128, BK=32`, four chunks cover its 128 key positions. Copy commit submits a group; each selected path waits and synchronizes before MMA reads the shared data.

**Path A · `num_warps_n > 1`: shared E staging.**

[[code:attn-pv-shared]]

The helper assembles E's distributed fragments in shared storage so the following matrix multiplication can read them in its required arrangement. This is a tile-sized intermediate, not a full probability matrix.

[[code:attn-pv-mma-shared]]

**Path B · the other compile-time branch: reuse register fragments.**

[[code:attn-pv-local]]

[[code:attn-pv-mma-local]]

In both branches, `transpose_b=False`: V has the logical multiplication shape `[BN,128]`. `static_num_iters=BN/BK` counts chunks along key positions, whereas the earlier QK call used `depth/BK` along the 128 head channels. Both branches accumulate into the same corrected output; only one branch is compiled for the chosen configuration.

After the key-tile traversal finishes:

[[code:attn-normalize]]

`recip(rowsum)` is the inverse denominator for that query row. All 128 output channels use that denominator. The operation does not add separately normalized tile outputs.

<!-- section:worked-row|09 · Full-size example · query301, head2, all 512 key positions -->

Keep the real example's dimensions: Q `[512,32,128]`, K/V cache `[1,512,32,128]`, prefix0. We choose simple **synthetic operand values**, not checkpoint values, so every update is visible. Only head2/query301 and output channel0 are watched; the kernel computes all channels.

```text
Q′[301,2,:] = [sqrt(128), 0, …, 0]       # 128 channels
K′[j,2,:]   = [s_j,       0, …, 0]

Thus dot(Q′[301,2],K′[j,2])/sqrt(128) = s_j.
```

| Key positions | Count | Natural-log scaled score s | Base-2 score in the helper | V[j,2,0] |
|---|---:|---|---:|---:|
| 0…127 | 128 | 0 | 0 | 10 |
| 128…255 | 128 | ln2 | 1 | 20 |
| 256…301 | 46 | ln4 | 2 | 40 |
| 302…511 | 210 | Any score: masked | Mask sentinel | Any value: excluded |

Use illustrative key tiles of 128 positions. The query block keeps rows256…319 with BM64, but this watch follows only row301. Key tile256…383 has 46 visible positions for this row. Key tile384…511 is wholly future for the block.

<pre class="study-diagram" tabindex="0">
Start: m=−∞, l=0, u[0]=0

Tile0 · keys0…127
  m_new=0; each E=exp(0−0)=1
  l=128
  u[0]=128×10=1280

Tile1 · keys128…255
  m_new=ln2; alpha=exp(0−ln2)=1/2; each new E=1
  l=(1/2)×128 + 128       = 192
  u[0]=(1/2)×1280 + 128×20 = 3200

Tile2 · keys256…383 · only256…301 visible
  m_new=ln4; alpha=exp(ln2−ln4)=1/2
  46 visible E=1; 82 masked E=0
  l=(1/2)×192 + 46        = 142
  u[0]=(1/2)×3200 + 46×40 = 3440

Tile3 · keys384…511 · fully masked for query tile256…319
  skipped; retained state stays unchanged

Final O[301,2,0] = 3440 / 142 = 24.225352112676…
</pre>

The source's exp2 arithmetic gives the same corrections: its running maxima are `0 → 1 → 2`, so `exp2(0−1)=exp2(1−2)=1/2`.

Check against the complete softmax row directly:

```text
Unshifted weights: 128×1 + 128×2 + 46×4 = 568
Probabilities per key:
  keys0…127   → 1/568
  keys128…255 → 2/568
  keys256…301 → 4/568
  future keys → 0

O[301,2,0] = (128×1×10 + 128×2×20 + 46×4×40) / 568
           = 13760 / 568
           = 3440 / 142
```

A tile-local normalization would produce watched outputs 10, 20 and 40; adding those gives 70, not 24.225352…. The shared running denominator is what combines all visible keys correctly.

These are ideal arithmetic checks. Target BF16 casts, accumulation and exponential implementations can round differently; this is not a recorded GPU result. SOURCE · [[online-state|running denominator]] · [[online-output|old numerator correction]] · [[attn-pv-mma-shared|new numerator contribution]] · [[attn-normalize|final division]].

<!-- section:head-merge|10 · Store the attention vectors and merge the head axes -->

The selected BF16 output path stages completed fragments in shared memory, synchronizes the block, then performs a bounded shared-to-global copy. The destination is the corresponding query/head portion of the output buffer.

[[code:attn-store]]

The Python attention builder records the following reshape after the fused operation:

[[code:attn-merge]]

<pre class="study-diagram" tabindex="0">
Fused attention output O[512,32,128]

one token row:
[ head0:128 channels | head1:128 channels | … | head31:128 channels ]
                               │ reshape / merge head axes
                               ▼
merged[512,4096]

merged[i, h*128+d] = O[i,h,d]
O[301,2,0] = 24.225352… → merged[301,256] = the same value
</pre>

This reshape concatenates the head/channel axes logically; it does not add the 32 heads. Stage11 then applies `self.o_proj` to the merged vectors. The source excerpt includes that next call to show the boundary; stage11 is a separate projection from the combined 08–10 attention calculation.

[Return to the single connected call stack](qk.html#call-stack).
