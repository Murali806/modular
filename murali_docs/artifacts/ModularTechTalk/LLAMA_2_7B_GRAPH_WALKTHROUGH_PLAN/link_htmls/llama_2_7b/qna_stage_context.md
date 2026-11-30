# Stage-table context retained from the preceding export

The new full transcript refers to “your table” but does not include it.
This table is retained separately from the preceding export; it is context,
not a question or answer in `Download the new conversation transcript.md`.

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
