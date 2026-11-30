# Transformer Prefill, KV Cache, RMSNorm, RoPE, and Attention

> Conversation transcript exported to Markdown.

## User

Every stage in one pass. Select a stage for its calculation.

### Model configuration and stage table

| Stage | Input shape | Output shape | Key operation |
|---|---|---|---|
| 00 Tokenizer / input IDs | `text` | `[512]` | Host tokenization prepares prompt IDs once. |
| 01 Embedding | `[512]` | `[512,4096]` | `X = E[token_ids]`; `E [32000,4096]`; 250 MiB. |
| 02 Pre-attention RMSNorm | `[512,4096]` | `[512,4096]` | `x * rsqrt(mean(x^2)+1e-5) * gamma`; `gamma [4096]`; 8 KiB/layer. |
| 03 Q projection | `[512,4096]` | `[512,4096]` | `W_Q [4096,4096]`; `Y=A*W_Q^T`; 32 MiB/layer. |
| 04 K projection | `[512,4096]` | `[512,4096]` | `W_K [4096,4096]`; `Y=A*W_K^T`; 32 MiB/layer. |
| 05 V projection | `[512,4096]` | `[512,4096]` | `W_V [4096,4096]`; `Y=A*W_V^T`; 32 MiB/layer. |
| 06 Heads + RoPE | Q,K,V `[512,4096]` | Q',K',V `[512,32,128]` | View as 32 heads x 128 channels. Rotate Q and K by position; V unchanged. |
| 07 Append layer KV | K',V each `[512,32,128]` | cache K,V each `[1,512,32,128]` | Store K' and V for this layer. |
| 08 Attention scores | Q' `[512,32,128]`, K cache `[1,512,32,128]` | `[1,32,512,512]` | `S=Q'K'^T/sqrt(128)`. |
| 09 Causal mask + softmax | `[1,32,512,512]` | same | Future positions become `-inf`; softmax rows sum to 1. |
| 10 Weighted values + merge | P `[1,32,512,512]`, V cache `[1,512,32,128]` | `[512,4096]` | Per head `P[T,L]*V[L,128]`; concatenate heads. |
| 11 Output projection | `[512,4096]` | `[512,4096]` | `W_O [4096,4096]`; 32 MiB/layer. |
| 12 Attention residual | two `[512,4096]` | `[512,4096]` | `H=X+attention_output`. |
| 13 Post-attention RMSNorm | `[512,4096]` | `[512,4096]` | RMSNorm; 8 KiB/layer. |
| 14 FFN gate | `[512,4096]` | `[512,11008]` | `W_gate [11008,4096]`; 86 MiB/layer. |
| 15 FFN up | `[512,4096]` | `[512,11008]` | `W_up [11008,4096]`; 86 MiB/layer. |
| 16 SiLU(gate) x up | G,U `[512,11008]` | `[512,11008]` | `Z=SiLU(G) elementwise-multiply U`. |
| 17 FFN down | `[512,11008]` | `[512,4096]` | `W_down [4096,11008]`; 86 MiB/layer. |
| 18 FFN residual | two `[512,4096]` | `[512,4096]` | `X_next=H+FFN_output`; repeat stages 02-18 for 32 layers. |
| 19 Select last active row | `[512,4096]` | `[1,4096]` | Gather last active token before final norm/head. |
| 20 Final RMSNorm | `[1,4096]` | `[1,4096]` | RMSNorm; 8 KiB. |
| 21 Untied LM head + cast | `[1,4096]` | `[1,32000]` | `W_head [32000,4096]`; FP32 logits; 250 MiB. |
| 22 Sampling | `[1,32000]` | `[1]` | Greedy/configured policy. Sampled token gets KV on its next forward pass. |

Question: What is the meaning of step 21, and why is it needed?

## Assistant

Step 21 converts the model's internal 4096-dimensional representation into one score for every vocabulary token. Without it, the transformer has a meaningful hidden vector but cannot select a token ID.

```text
[1,4096] final normalized hidden state
        x W_head^T [4096,32000]
        -> [1,32000] logits
```

`W_head [32000,4096]` contains one learned 4096-dimensional output vector per vocabulary token. Each logit is a dot product:

`logit_j = sum_i h_i * W_head[j,i]`

The logits are unnormalized next-token scores. Stage 22 applies greedy selection or a sampling policy. "Untied" means the output matrix is separate from embedding matrix `E`, even though both have shape `[32000,4096]`. At 2 bytes/weight, it occupies 250 MiB.

---

## User

For the above 512-token prefill, what are the KV-cache requirements?

## Assistant

For batch 1, 512 tokens, 32 layers, 32 KV heads, head dimension 128, and FP16/BF16 cache:

`KV bytes = 2(K,V) * B * L * layers * KV_heads * head_dim * bytes`

`= 2 * 1 * 512 * 32 * 32 * 128 * 2`

`= 268,435,456 bytes = 256 MiB`

Per layer:

- K: `1*512*32*128*2 = 4 MiB`
- V: `4 MiB`
- K+V: `8 MiB`

Across 32 layers: `32 * 8 MiB = 256 MiB`.

Each cached token adds 512 KiB across all layers. The attention score and probability tensors are temporary activations, not persistent KV cache.

---

## User

Are `W_K`, `W_Q`, `W_V` tensors of size `[4096,4096]` per layer? Is the total `4096*4096*32`, or is `[4096,4096]` shared by all 32 layers?

For K cache: `[512,4096]*[4096,4096]=[512,4096]`; each element is 2 bytes. V is the same. Is `K+V = 512*4096*2 bytes*2` correct?

## Assistant

Each decoder layer has its own independent `W_Q`, `W_K`, and `W_V`, each shaped `[4096,4096]`. Across 32 layers, each collection contains `32*4096*4096` learned parameters.

Your KV formula is correct **for one layer**:

`512*4096*2 bytes*2 tensors = 8 MiB`

Across all 32 layers:

`512*4096*2 bytes*2*32 = 256 MiB`

`[512,4096]` and `[512,32,128]` have identical element counts because `32*128=4096`. The projection matrices are fixed model weights; K and V outputs are runtime cache data.

---

## User

`32 * 4096 * 4096 * 2 bytes = ?`

## Assistant

`4096*4096 = 16,777,216`

`16,777,216*32 = 536,870,912`

`536,870,912*2 = 1,073,741,824 bytes = 1 GiB`

Therefore all 32 layers' Q weights consume 1 GiB, K weights consume 1 GiB, and V weights consume 1 GiB. Q+K+V is 3 GiB at 2 bytes/weight.

---

## User

Explain the full math and each step within Stage 02, Pre-attention RMSNorm. Is it layer-wise?

## Assistant

Yes. Stage 02 is performed independently in every decoder layer, with a different learned gamma vector per layer.

For one token vector `x` of 4096 values:

`y_i = x_i / sqrt((1/4096)*sum_j(x_j^2) + epsilon) * gamma_i`

with `epsilon=1e-5`.

Operations:

1. Square all 4096 values.
2. Sum and divide by 4096 to get mean square.
3. Add epsilon.
4. Compute reciprocal square root.
5. Multiply all 4096 input values by that one per-token scale.
6. Multiply elementwise by learned `gamma[4096]`.

For `X[512,4096]`, the reduction creates 512 normalization factors, shape `[512,1]`, one per token. These factors broadcast over 4096 features. The shape stays `[512,4096]`.

Layer `l` computes:

`N_l = RMSNorm(X_l, gamma_l)`

Each pre-attention gamma costs `4096*2 = 8 KiB`; 32 layers cost 256 KiB. Stage 13 has another independent gamma per layer, and Stage 20 has a separate final gamma.

RMSNorm does not subtract the mean. It controls vector magnitude while learned gamma restores per-feature scaling flexibility.

---

## User

Similarly, explain Stage 06.

## Assistant

Stage 06 takes Q, K, and V from `[512,4096]`, interprets each 4096-feature vector as 32 heads of 128 features, then applies RoPE to Q and K.

1. Reshape/view:

`[512,4096] -> [512,32,128]`

No new elements are created.

2. For each token, each head's 128-dimensional Q and K vectors are grouped into 64 two-dimensional pairs:

`(0,1), (2,3), ..., (126,127)`

3. For token position `p` and pair index `i`, compute angle:

`theta_(p,i) = p * omega_i`

4. Rotate each Q pair and K pair:

`x' = x*cos(theta) - y*sin(theta)`

`y' = x*sin(theta) + y*cos(theta)`

5. Reassemble 64 rotated pairs into Q' and K', still 128 numbers/head.

6. V remains unchanged.

Output shapes remain:

- Q': `[512,32,128]`
- K': `[512,32,128]`
- V: `[512,32,128]`

During initial prefill, positions are 0 through 511. During decode, position is previous cache length plus row. K' and V are placed into cache; Q' is used for the current attention computation.

---

## User

Provide a mental model for `[512,32,128] -> position using RoPE -> Q', K'`.

## Assistant

Read `[512,32,128]` as:

- 512 token positions
- 32 independent attention heads per token
- 128 features per head

Focus on one token and one head. Its 128-dimensional Q vector and 128-dimensional K vector are each 64 small 2-D arrows. RoPE rotates those arrows by position-dependent angles, giving the vectors a position-dependent orientation.

Different pairs use different frequencies, like clock hands moving at different speeds. The output has the same shape, but its values now encode position. Q' and K' then participate in `Q'K'^T`, so content similarity and relative position jointly affect attention.

---

## User

In step 5, we generate 64 rotations, but where do we use them and what do we do with them?

## Assistant

The 64 rotations are operations, not separate outputs. Each is immediately applied to one pair of Q values and one pair of K values, replacing that pair with a rotated pair.

For example:

`(q0,q1) -> (q0',q1')`

After all 64 pair rotations, the pairs are reassembled:

`Q[128] -> Q'[128]`

and similarly:

`K[128] -> K'[128]`

The rotated Q' and K' values are directly used in Stage 08:

`score = Q' dot K'`

For one head over 512 tokens:

`Q'[512,128] * K'^T[128,512] -> scores[512,512]`

Rotating Q at position `m` and K at position `n` makes their dot product depend on relative offset `n-m`.

---

## User

Why is RoPE applied only to Q and K projections, but not V?

## Assistant

Q and K decide **where/how much to attend**; V supplies **what content to retrieve**.

`Attention(Q,K,V) = softmax(Q'K'^T/sqrt(128) + mask) * V`

RoPE changes Q/K matching so positions influence attention scores. Once the scores become probabilities, those probabilities already contain the positional effect. Stage 10 then mixes the unrotated V payloads.

Mental model:

- Q: What am I searching for?
- K: What can I offer?
- V: What information do I carry?
- RoPE: Where are Q and K relative to each other?

Thus RoPE controls routing/matching, not payload content. The cache stores rotated K' and ordinary V.

---

## User

Explain Stage 09 clearly.

## Assistant

Stage 09 converts raw attention scores into legal, normalized attention weights. Shape stays `[1,32,512,512]`.

For one head, Stage 08 produced `S[512,512]`, where row `i` is query token `i`, column `j` is key token `j`, and `S[i,j]` is their raw relevance score.

### Causal mask

For initial prefill, `C=0`, so:

`j > i -> S[i,j] = -infinity`

This creates a lower-triangular valid region. Token `i` may attend only to keys 0 through `i`.

### Stable softmax

For each row:

`m = max(valid scores)`

`P_j = exp(S_j-m) / sum_k exp(S_k-m)`

Masked `-infinity` entries become zero because `exp(-infinity)=0`. Every output row sums to 1.

Stage 10 then computes `P*V`. Therefore Stage 09 means:

`raw relevance scores -> remove future positions -> normalized mixing weights`

Optimized implementations such as FlashAttention may fuse/tile these operations instead of materializing the full score/probability tensor.

---

## User

How does Stage 09 work in the decode stage?

## Assistant

Decode usually processes one new query token against all keys already in the KV cache, including the new token's key after append.

After 512-token prefill, the first decode forward has:

- new Q': `[1,32,128]`
- K cache length after append: 513
- scores: `[1,32,1,513]`

The single query is at position 512 and all available keys are positions 0 through 512. Therefore there are normally no future positions present to mask. The causal mask is semantically retained but trivial for this row.

Softmax is still required across the 513 scores:

`P_j = exp(S_j-row_max) / sum_k exp(S_k-row_max)`

The result `[1,32,1,513]` sums to 1 across cache length for every head. Stage 10 uses these weights to mix V vectors 0 through 512.

At the next decode step the cache length is 514, then 515, and so on. Decode attention cost therefore grows linearly with context length even though only one new query is processed.

---

## User

Can you provide the entire above conversation as a downloadable `.md` file?

