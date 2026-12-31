<!-- branch:mapped-weights -->
├─ Complete checkpoint coverage · apply this same loader loop to every learned parameter
│  ├─ block 7 attention weights: model.layers.7.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight
│  │  Each BF16 matrix is [4096,4096] → 32 MiB; four different names and four different trained matrices.
│  ├─ block 7 pre-attention gamma: model.layers.7.input_layernorm.weight → [4096]
│  │  BF16 payload is 8192 bytes. This is the scale used before the QKV projection.
│  ├─ block 7 FFN-input gamma: model.layers.7.post_attention_layernorm.weight → [4096]
│  │  A separate 8192-byte vector; it normalizes the attention residual before the MLP.
│  ├─ block 7 FFN gate: model.layers.7.mlp.gate_proj.weight → [11008,4096] → 86 MiB
│  ├─ block 7 FFN down: model.layers.7.mlp.down_proj.weight → [4096,11008] → 86 MiB
│  ├─ block 7 FFN up: model.layers.7.mlp.up_proj.weight → [11008,4096] → 86 MiB
│  │  Gate and up have equal shapes but different values. Down contracts the 11008 FFN features.
│  ├─ final gamma: model.norm.weight → [4096] → 8192 bytes
│  ├─ vocabulary head: lm_head.weight → [32000,4096] → 250 MiB
│  │  Untied in this example: lm_head.weight and embed_tokens.weight are different checkpoint entries.
│  └─ [[weights_safetensors|def _load_tensor(|For EACH name: _load_tensor() → file_handle.get_buffer(self.name) → WeightData]]
│     Name → _tensors_to_file_idx → _filepaths → retained SafeTensor → typed Buffer view.
│     The view starts at that tensor's offset in its mapped shard; tensors may share the same shard mapping.
│     Removing the model. prefix gives keys such as layers.7.mlp.gate_proj.weight in state_dict.
│     Layers 0…31 repeat the nine per-block entries; including embedding, final gamma and head gives 291 learned tensors.
│     RoPE frequencies, KV pages, activations and sampling controls are not additional learned checkpoint matrices.

<!-- branch:mlp-construction -->
├─ [[llama|mlp=mlp_cls(|evaluate mlp=MLP(dtype=BF16, hidden_dim=4096, feed_forward_length=11008, devices=[GPU(0)], linear_cls, ...)]]
│  self inside MLP.__init__ is the new MLP object for this block; has_bias=False and quant_config=None here.
│  ├─ [[linear|self.hidden_dim = hidden_dim|retain self.devices, num_devices=1, hidden_dim=4096 and feed_forward_length=11008]]
│  ├─ [[linear|self.gate_proj = linear_cls(|self.gate_proj = Linear(in_dim=4096, out_dim=11008, dtype=BF16, device=GPU(0))]]
│  │  ├─ [[linear|self.weight = Weight(|Linear creates Weight(name="weight", shape=[11008,4096], dtype=BF16, device=GPU(0))]]
│  │  │  Constructor declares the tensor. It does not load 86 MiB or call a GPU allocator.
│  │  └─ Module.__setattr__ retains weight in this Linear's _layer_weights and gate_proj in the MLP's _sublayers.
│  ├─ [[linear|self.down_proj = linear_cls(|self.down_proj = Linear(in_dim=11008, out_dim=4096, dtype=BF16, device=GPU(0))]]
│  │  Weight shape=[4096,11008]; a different learned 86 MiB matrix.
│  ├─ [[linear|self.up_proj = linear_cls(|self.up_proj = Linear(in_dim=4096, out_dim=11008, dtype=BF16, device=GPU(0))]]
│  │  Weight shape=[11008,4096]; another 86 MiB matrix. Construction order is gate → down → up.
│  └─ [[linear|self.activation_function = activation_function_from_name(|activation_function_from_name("silu") → self.activation_function; swiglu_limit=0]]
│     This stores the callable/settings. No SiLU, matrix multiplication or weight concatenation runs in this constructor.
│     Later registry keys: layers.7.mlp.gate_proj.weight / down_proj.weight / up_proj.weight.

<!-- branch:block-norm-construction -->
├─ Construct the two separate block norms before TransformerBlock.__init__ receives them
│  ├─ [[llama|attention_norm=create_norm(),|attention_norm=create_norm() → RMSNorm(dim=4096,dtype=BF16,eps=config.rms_norm_eps)]]
│  │  ├─ [[norm|self.weight = Weight("weight"|Weight("weight", BF16, [4096], device=CPU) belongs to this norm object]]
│  │  └─ retain dim, dtype, eps, weight_offset=0 and multiply_before_cast=False
│  │     After loading: layers.7.input_layernorm.weight → this object's gamma declaration and host Buffer.
│  └─ [[llama|mlp_norm=create_norm(),|mlp_norm=create_norm() → another RMSNorm instance and another Weight declaration]]
│     ├─ shape=[4096], initial declaration device=CPU; scalar settings match the configured Llama norm
│     └─ After loading: layers.7.post_attention_layernorm.weight → this second object's gamma and Buffer.
│        Same class and shape do not mean shared gamma values or shared object identity.

<!-- branch:block-attributes -->
├─ [[transformer|class TransformerBlock(Module):|TransformerBlock.__init__(attention,mlp,attention_norm,mlp_norm,residual_multiplier=1)]]
│  ├─ [[transformer|self.self_attn = attention|self.self_attn = attention → retain this block's AttentionWithRope]]
│  ├─ [[transformer|self.mlp = mlp|self.mlp = mlp → retain the MLP with gate/down/up Linear children]]
│  ├─ [[transformer|self.input_layernorm = attention_norm|self.input_layernorm = attention_norm → pre-attention norm]]
│  └─ [[transformer|self.post_attention_layernorm = mlp_norm|self.post_attention_layernorm = mlp_norm → pre-FFN norm]]
│     LayerList(layers) gives block 7 its layers.7 prefix during named-weight traversal.
│     There is no extra third, post-FFN norm inside this block. Its FFN residual feeds the NEXT block's input norm.

<!-- branch:head-construction -->
├─ [[llama|output = Linear(|output = Linear(in_dim=4096,out_dim=32000,dtype=BF16,device=GPU(0))]]
│  ├─ [[linear|self.weight = Weight(|Linear.__init__ declares weight[32000,4096], has_bias=False]]
│  │  One learned row per vocabulary item; each row has 4096 coefficients.
│  ├─ [[llama|if config.tie_word_embeddings:|config.tie_word_embeddings=False here → keep the head's own declaration]]
│  │  If True, set_shared_weight would reuse the embedding declaration; that is a different model configuration.
│  └─ [[transformer|self.lm_head = output|Transformer stores this object as self.lm_head]]
│     _load_weights later assigns lm_head.weight and associates its own 250 MiB host Buffer.

<!-- branch:final-norm-construction -->
├─ [[llama|super().__init__( >> norm=create_norm(),|norm=create_norm() → construct the FINAL RMSNorm before calling Transformer.__init__]]
│  ├─ [[norm|self.weight = Weight("weight"|new Weight("weight",BF16,[4096],CPU), eps and Llama cast policy]]
│  └─ [[transformer|self.norm = norm|Transformer stores this separate object as self.norm]]
│     Its registry name is norm.weight. 32×2 block norms + this final norm = 65 distinct gamma declarations.

<!-- branch:rope-construction -->
├─ [[llama|rope = create_rope_embedding(|rope = create_rope_embedding(hidden_size=4096, heads=32, theta, max_seq_len, ...)]]
│  ├─ [[rope|self.head_dim = head_dim|RotaryEmbedding retains head_dim=128, theta, max_seq_len and interleaved]]
│  ├─ [[rope|self._freqs_cis = _freqs_cis|self._freqs_cis starts as None on the normal generated-frequency path]]
│  └─ the same helper is passed to every attention object and retained as Transformer.self.rope
│     No trainable RoPE Weight is created. Accessing self.rope.freqs_cis during tracing builds coefficient operations.

<!-- branch:registry-complete -->
├─ [[nn_layer|def _iter_named_weights(|_iter_named_weights() also yields all block norms, output projection, FFN matrices, final norm and head]]
│  ├─ layers.7.input_layernorm.weight → owner: layers[7].input_layernorm
│  ├─ layers.7.post_attention_layernorm.weight → owner: layers[7].post_attention_layernorm
│  ├─ layers.7.self_attn.o_proj.weight → owner: layers[7].self_attn.o_proj
│  ├─ layers.7.mlp.gate_proj.weight → owner: layers[7].mlp.gate_proj
│  ├─ layers.7.mlp.down_proj.weight → owner: layers[7].mlp.down_proj
│  ├─ layers.7.mlp.up_proj.weight → owner: layers[7].mlp.up_proj
│  ├─ norm.weight → owner: single_model.norm; lm_head.weight → owner: single_model.lm_head
│  └─ [[nn_layer|self._weight_values[full_weight_name] = data|for EACH declaration: validate loaded data → self._weight_values[full_weight_name] = data]]
│     ├─ [[nn_layer|weight.name = full_weight_name|weight.name = full_weight_name → name used later by mo.constant_external]]
│     └─ [[nn_layer|def state_dict(|single_model.state_dict() → GraphSpec.weights → weights_registry() at INIT]]
│        Values are concrete host Buffers; raw_state_dict describes Weight declarations instead.
│        All these names use the same loading mechanism already expanded for embedding and QKV.

<!-- branch:trace-frequencies -->
├─ [[transformer|freqs_cis = self.rope.freqs_cis|freqs_cis = self.rope.freqs_cis → build the shared RoPE coefficient graph]]
│  ├─ [[rope|def _compute_inv_freqs(|_compute_inv_freqs(): iota=range(0,128,2), inverse_freq[i]=theta^(−2i/128)]]
│  │  The source uses FP64 for the exponent expression and casts inverse frequencies to FP32.
│  ├─ [[rope|freqs = ops.outer(t, inv_freqs)|freqs_cis_base(): t=range(0,2*max_seq_len); angle[p,i]=p*inverse_freq[i] for each pair]]
│  ├─ [[rope|[ops.cos(freqs), ops.sin(freqs)]|stack(cos(angle),sin(angle),axis=−1) → [2*max_seq_len,64,2] on CPU]]
│  ├─ [[rope|new_f_shape = [d1, d2 * d3]|reshape → freqs_cis[2*max_seq_len,128], alternating cosine/sine entries]]
│  └─ [[attention|freqs_cis = ops.cast(freqs_cis, qkv.dtype)|inside attention: cast to qkv.dtype, then .to(qkv.device)]]
│     The decoder layers reuse the coefficient graph. These values depend on configuration and position indices, not trained weights.
│     Constant folding / invariant preparation may materialize them before execution. Trace itself records operations.

<!-- branch:trace-output-projection -->
├─ [[attention|return self.o_proj(attn_out)|self.o_proj(attn_out) → Linear.__call__ → linear(attn_out,weight,...)]]
│  ├─ self now means layers[7].self_attn.o_proj; weight is layers.7.self_attn.o_proj.weight
│  ├─ [[graph|def add_weight(|Weight._mlir_value → Graph.add_weight → external CPU tensor[4096,4096] plus GPU placement]]
│  │  graph._weights[name] caches this declaration/reference; INIT resolves the matching 32 MiB host Buffer.
│  ├─ [[linear|return ops.matmul(x, weight.T|ops.matmul(attn_out, WO.T) → Cout[T,4096] TensorValue]]
│  └─ return Cout to TransformerBlock; rmo.add(x,Cout) records the attention residual h[T,4096]
│     The original x remains a live operand until that add. Recording the add performs no device copy.

<!-- branch:trace-post-norm -->
├─ [[transformer|self.post_attention_layernorm(h)|self.post_attention_layernorm(h) → this block's second RMSNorm.__call__]]
│  ├─ validate h.shape[-1]=4096 against self.weight.shape[0]=4096
│  ├─ [[norm|weight: TensorValue = self.weight.cast(x.dtype)|self.weight.cast(h.dtype) → read this gamma's Weight._mlir_value]]
│  │  ├─ [[graph|mo.constant_external,|Graph.add_weight → mo.constant_external("layers.7.post_attention_layernorm.weight")]]
│  │  │  Initial symbolic CPU tensor[4096]; graph._weights retains the declaration and reference.
│  │  └─ cast to h.dtype, then weight.to(h.device) → ops.transfer_to records CPU→GPU placement
│  │     Distinct name → distinct registry Buffer. This does not reuse input_layernorm's gamma.
│  ├─ [[rms_graph|mo.ReduceRmsNormOp,|ops.rms_norm(h,weight,eps,...) → Graph.current._add_op_generated(mo.ReduceRmsNormOp,...)]]
│  │  OUT: A[T,4096], same dtype/device as h; epsilon, offset and cast policy become op attributes.
│  └─ return symbolic A to self.mlp(A); keep h live for the later h + down_result residual

<!-- branch:trace-ffn -->
├─ [[linear|def _can_used_fused_mlp|self.mlp(A) → MLP.__call__ → _can_used_fused_mlp()]]
│  self is layers[7].mlp; A[T,4096] is the second norm's symbolic output.
│  ├─ [[linear|if self.quant_config is None:|No weight encoding and quant_config=None → use the joined gate/up expression]]
│  │  This Python graph-building choice is separate from compiler fusion and from config.stacked_mlp.
│  ├─ [[linear|def _concat_or_max_gate_up_weights|_concat_or_max_gate_up_weights → _concat_or_max_gate_up_tensors(Wgate,Wup)]]
│  │  ├─ each Weight resolves through Graph.add_weight using its OWN checkpoint name
│  │  │  layers.7.mlp.gate_proj.weight → mo.constant_external → symbolic CPU[11008,4096]
│  │  │  layers.7.mlp.up_proj.weight → mo.constant_external → symbolic CPU[11008,4096]
│  │  ├─ .to(GPU(0)) on each records transfer placement; matching device values can be reused
│  │  └─ [[linear|return ops.concat((gate_tensor, up_tensor))|ops.concat((Wgate,Wup),axis=0) → Wgu[22016,4096] joined weights]]
│  │     Rows 0…11007 are gate; rows 11008…22015 are up. No matrix data is concatenated by a Python per-token loop.
│  ├─ [[linear|self._concat_or_max_gate_up_weights(),|linear(A,Wgu,...) → ops.matmul(A,Wgu.T)]]
│  │  ├─ logical operands [T,4096] × [4096,22016] → joined J[T,22016]
│  │  └─ Graph.current._add_op_generated(rmo.MatmulOp,...) records a new result handle
│  │     J[:,0:11008]=A@Wgate.T; J[:,11008:22016]=A@Wup.T. One joined graph matmul, no Q/K/V weights here.
│  ├─ [[linear|gate_out, up_out = ops.split|ops.split(J,[11008,11008],axis=1) → G[T,11008] and U[T,11008] results]]
│  │  └─ [[stage_graph_split|mo.SplitOp,|split creates mo.SplitOp with two result types, axis 1 and constant split sizes]]
│  │     G[t,f] reads J[t,f]; U[t,f] reads J[t,11008+f]. Lowering may use views or copies.
│  ├─ [[stage_graph_elementwise|def silu(|self.activation_function(G) → ops.silu(G)]]
│  │  ├─ [[stage_graph_elementwise|return _activation(x, rmo.MoSiluOp)|_activation(...,rmo.MoSiluOp) → S[T,11008] symbolic result]]
│  │  └─ [[stage_graph_elementwise|mul = _elementwise_binary|gate_out * up_out → rmo.MulOp → Z[T,11008] symbolic result]]
│  │     Z[t,f]=silu(G[t,f])*U[t,f]. Each coordinate pairs corresponding gate/up features.
│  └─ [[linear|return self.down_proj(gate_out * up_out)|self.down_proj(Z) → Linear.__call__ → linear → ops.matmul(Z,Wdown.T)]]
│     ├─ layers.7.mlp.down_proj.weight → external CPU[4096,11008] → GPU placement
│     └─ Z[T,11008] × Wdown.T[11008,4096] → D[T,4096]
│     MLP returns D to its TransformerBlock caller, which adds the retained h below.

<!-- branch:trace-tail -->
├─ [[transformer|last_h = ops.gather|After layer 31: _postprocess_logits → logits_postprocess → last_h = ops.gather(...)]]
│  ├─ [[transformer|last_h = ops.gather|input_row_offsets[1:] − 1 → one last-token index per packed request]]
│  │  [0,512] → [511]; [0,3,5] → [2,4]. This is the activation row index, not a KV page index.
│  ├─ graph gather(axis=0): hidden[T,4096] → last_h[B,4096]
│  ├─ [[transformer|last_logits = ops.cast|evaluate norm(last_h) before calling lm_head]]
│  │  ├─ self is single_model.norm; gamma declaration is norm.weight[4096]
│  │  ├─ Weight._mlir_value → Graph.add_weight → mo.constant_external("norm.weight")
│  │  ├─ cast gamma to last_h.dtype → .to(last_h.device) → record transfer when needed
│  │  └─ mo.ReduceRmsNormOp(last_h,gamma,eps,...) → N[B,4096]
│  │     Same equation as block norms; different gamma and only B rows on this LAST_TOKEN route.
│  ├─ [[transformer|last_logits = ops.cast|lm_head(N) → Linear.__call__ → linear(N,Whead,...)]]
│  │  ├─ Graph.add_weight("lm_head.weight") → symbolic CPU[32000,4096] and GPU placement
│  │  ├─ logical Whead.T[4096,32000]; ops.matmul(N,Whead.T) → L[B,32000]
│  │  └─ [[transformer|last_logits = ops.cast|ops.cast(L,DType.float32) → logits[B,32000] result]]
│  │     Ordinary BF16 Linear first has a BF16 result, followed by this cast. Fusion must preserve its rounding semantics.
│  └─ [[transformer|return logits_outputs(|logits_outputs(...) → Graph.output → named decoder outputs]]
│     LAST_TOKEN returns next-token logits for sampling. ALL/VARIABLE request additional rows through other branches.

<!-- comment:weight-coverage -->

SOURCE · Complete learned-weight coverage for this one-device BF16 example. Watch names such as `Wgate_host` are explanatory labels; the loader's actual per-entry variable is `data`.

| Owner / name | Declared shape | BF16 payload | First activation using it |
|---|---|---|---|
| `embed_tokens.weight` | `[32000,4096]` | 250 MiB | token gather |
| `layers.7.input_layernorm.weight` | `[4096]` | 8 KiB | pre-attention x |
| `layers.7.self_attn.q_proj/k_proj/v_proj.weight` | each `[4096,4096]` | each 32 MiB | normalized x |
| `layers.7.self_attn.o_proj.weight` | `[4096,4096]` | 32 MiB | merged attention heads |
| `layers.7.post_attention_layernorm.weight` | `[4096]` | 8 KiB | attention residual h |
| `layers.7.mlp.gate_proj.weight` | `[11008,4096]` | 86 MiB | normalized h |
| `layers.7.mlp.up_proj.weight` | `[11008,4096]` | 86 MiB | the same normalized h |
| `layers.7.mlp.down_proj.weight` | `[4096,11008]` | 86 MiB | SiLU(gate) × up |
| `norm.weight` | `[4096]` | 8 KiB | last rows after layer 31 |
| `lm_head.weight` | `[32000,4096]` | 250 MiB | final normalized rows |

<pre class="diagram">
mapped checkpoint shard                          Python module tree
  ├─ gamma_attn host view                         layers[7].input_layernorm.weight
  ├─ gamma_ffn  host view                         layers[7].post_attention_layernorm.weight
  ├─ Wgate     host view                          layers[7].mlp.gate_proj.weight
  ├─ Wdown     host view                          layers[7].mlp.down_proj.weight
  └─ Wup       host view                          layers[7].mlp.up_proj.weight
             │ same full names link values to declarations │
             ▼                                             ▼
state_dict[name].data → single_model._weight_values[name] → GraphSpec.weights[name]
                                                                 │
TRACE: mo.constant_external(name) ◄───────────────────────────────┘ INIT lookup
             │
             ▼
device placement/preparation → typed runtime view → selected kernel argument

RoPE helper → generated frequencies        KV manager → mutable cache pool
Neither is an extra trainable FFN/norm/head checkpoint matrix.
</pre>

<!-- comment:norm-sites -->

<pre class="diagram">
Layer 7 entry x[T,4096]
  │
  ├─ RMSNorm(x, layers.7.input_layernorm.weight) → attention → Cout
  │                                                        │
  └──────────────────────── add ─────────────────────────────┘
                             │ h[T,4096]
                             ├─ RMSNorm(h, layers.7.post_attention_layernorm.weight)
                             │       └─ gate/up → SiLU×up → down → D
                             └──────────────── add ─────────────┘
                                                │
                                                ▼
                           layer 8 input_layernorm (different gamma)
                                                │ ... layer 31
                                                ▼
                         gather last rows → RMSNorm(norm.weight) → lm_head
</pre>

There are two norms **inside each block**, then one final model norm. The second block norm is after attention and before the FFN. The FFN output is added to `h`; the next block applies its own pre-attention norm.

<!-- comment:ffn-expression -->

<pre class="diagram">
 A[T,4096]                 Wgate[11008,4096]   Wup[11008,4096]
     │                                └── concat rows ──┘
     │                                  Wgu[22016,4096]
     └──────────── matmul(A,Wgu.T) ────────────┘
                           │ J[T,22016]
                    ┌──────┴───────┐
                 G[T,11008]      U[T,11008]
                    │ SiLU          │
                    └────── × ──────┘
                           │ Z[T,11008]
                           ├──── matmul(Z,Wdown.T) ─ Wdown[4096,11008]
                           │ D[T,4096]
 original h[T,4096] ─────── +
                           │ next block x[T,4096]
</pre>

Watch one real-size coordinate: `G[301,500]=J[301,500]`; `U[301,500]=J[301,11508]`; `Z[301,500]=silu(G[301,500])*U[301,500]`. Down projection mixes all 11008 Z features into each one of its 4096 output channels. These are equations for the recorded graph; concrete token values arrive during execution.

`Wgu` and the earlier watch name `Wjoined` both mean the joined gate/up tensor. Neither name is another learned checkpoint parameter.

<!-- branch:compile-mo -->
├─ This MO pass also processes both block norms, RoPE, output projection, FFN and the logits tail
│  ├─ [[compiler|pm.addPass(RMO::createLegalizeRMOOps());|LegalizeRMOOps → make supported MO operations; reconnect users to the new results]]
│  │  ├─ WO matmul: [T,4096] × [4096,4096] → [T,4096]
│  │  ├─ FFN joined matmul: [T,4096] × [4096,22016] → [T,22016]
│  │  ├─ down matmul: [T,11008] × [11008,4096] → [T,4096]
│  │  ├─ LM head matmul: [B,4096] × [4096,32000] → [B,32000]
│  │  └─ add/multiply rank and broadcasting rules become the matching MO contracts
│  │     Each old/new result can retain its shape while its IR definition changes. No activation values are copied.
│  ├─ [[compiler|buildShapeInferencePipeline(pm)|Shape inference, symbolic optimization and CSE propagate every intermediate's dimensions]]
│  │  ├─ both block norms preserve [T,4096]; final norm preserves [B,4096]
│  │  ├─ concat([Wgate,Wup],axis=0) fixes 22016 rows; split sizes 11008+11008 must equal that dimension
│  │  ├─ gather last indices replaces leading T with B; head fixes final dimension 32000
│  │  └─ RoPE's Q result is [T,4096]; KV is a mutable operand with metadata, not a second returned Q tensor
│  ├─ [[compiler|pm.addPass(MO::createConstantFoldPass|ConstantFold / hoist constant subgraphs → eligible RoPE frequencies and scalar controls]]
│  │  Configuration-only range/power/outer/cos/sin expressions can be folded or prepared once.
│  │  Position-dependent reads, actual Q/K rotation and mutable KV stores remain request work.
│  ├─ [[compiler|pm.addPass(MOGG::createPatternFusion|PatternFusion considers residual + norm and other enabled patterns]]
│  │  h=x+Cout; A=RMSNorm(h,gamma_ffn) may become a two-output residual-norm operation.
│  │  A fused operation must supply BOTH A to the MLP and h to the later FFN residual.
│  │  At the next block boundary, h+D and the next input norm can be another eligible pattern.
│  │  This is a possible rewrite, not a claim that every norm site fuses in a particular compiled model.
│  └─ [[compiler|pm.addPass(MO::createHoistParameterExpressions());|HoistParameterExpressions / RemoveUnusedOps → separate stable weight work from token work]]
│     Learned weight placement and gate/up joining are stable candidates; J,Z,D and logits depend on the request.
│     RoPE/store and paged attention are already explicit custom operations, not three newly discovered dense matrix ops.

<!-- branch:compile-map -->
├─ MOToMAP · spell out how these operations access tensors and where fusion is legal
│  ├─ [[mo_map|MOGG::getMojoKernelAdaptor(registry, op)|getMojoKernelAdaptor(registry,op) → find each operation's registered implementation contract]]
│  │  This lookup checks operation/target/parameters. It does not call a GPU kernel while the compiler walks the graph.
│  ├─ [[mo_map|return lowerToOpaque(op, *adaptor, *mapping)|Norms → opaque kernel region with input/output accessors and plain gamma input]]
│  │  ReduceRMSNorm.execute declares FusedInputTensor/FusedOutputTensor; gamma remains InputTensor[rank 1].
│  │  Example access: input(t,d)=h[t,d]; gamma(d)=gamma_ffn[d]; output(t,d)=A[t,d].
│  ├─ [[reg_kernels|struct Struct_rope_split_store_ragged_paged|RoPE/store → opaque call region selected by its custom symbol and interleaved parameter]]
│  │  QKV and frequencies are plain input tensors; cache blocks are mutable inputs; Q is the output destination.
│  │  Flat cache operands and chain dependencies remain available. There is no new trainable rope.weight.
│  ├─ [[reg_linalg|struct MatmulGPU|WO / FFN joined / down / head → MatmulGPU input and output contracts]]
│  │  A/B are plain input tensors; C has an output accessor. Logical transpose changes indices: WT[k,n]=W[n,k].
│  │  A callback can transform/store the output when the ABI and fusion checks allow it.
│  ├─ [[mo_map|lowerElementwiseToForeach(Operation *op|SiLU, multiply, residual add and cast → foreach coordinates, loads, arithmetic, stores]]
│  │  ├─ G(t,f)=J(t,f); U(t,f)=J(t,11008+f)
│  │  ├─ S(t,f)=silu(G(t,f)); Z(t,f)=S(t,f)*U(t,f)
│  │  ├─ FFN residual(t,d)=h(t,d)+D(t,d)
│  │  └─ logits(b,v)=cast_float32(L(b,v)); preserve any required BF16 rounding before that cast
│  └─ split/reshape/gather access paths retain their index mappings
│  │  Gather last_h(b,d)=hidden(offsets[b+1]−1,d). It selects activation rows, not weight rows or cache pages.
│  │  A view does not itself prove a zero-copy final plan; a materialized split can invoke its registered adapter.

<!-- branch:compile-map-fusion -->
├─ buildMapPipeline · optimize the MAP access regions produced by MOToMAP
│  ├─ [[compiler|MAP::createFuseKernels|FuseKernels → compose eligible regions while checking access patterns, uses and operand contracts]]
│  │  ├─ SiLU+multiply may become one foreach body; a supported matmul epilogue can absorb eligible output work
│  │  └─ both G and U are required; fusion cannot simply drop one half of J or arbitrarily fuse Z into a plain matmul input
│  │     Down's plain InputTensor contract still needs an appropriate stored/view tensor for Z.
│  └─ [[compiler|MAP::createAllocateAccumulatingBuffers|AllocateAccumulatingBuffers / RaiseBackContiguousViews / OutlineStructuredKernelBodies]]
│     Supply real store destinations, preserve legal views, and outline the settled kernel bodies.

<!-- branch:compile-mogg -->
├─ MAP → MOGG · turn the settled regions into typed calls and captures
│  ├─ [[compiler|MAP::createMAPToMOGG|MAPToMOGG lowers regions/access functions → mogg.routine and typed calls]]
│  ├─ block norm / post-attention norm / final norm → ReduceRMSNorm.execute(Y_view,X_view,gamma_view,ctx)
│  │  Static settings include epsilon, weight_offset, rank and multiply_before_cast=False.
│  │  Channel width 4096 is known; row count T or B can remain a runtime dimension.
│  ├─ RoPE/store → Struct_rope_split_store_ragged_paged.execute(Q_view,QKV_view,offsets,freqs,KV leaves,layer_idx,ctx)
│  │  interleaved is a specialization parameter; layer_idx selects this layer's cache slice at execution.
│  ├─ FFN: MatmulGPU.execute(J_view,A_view,Wgu_view,ctx) → split/access + SiLU/mul routine → MatmulGPU.execute(D_view,Z_view,Wdown_view,ctx)
│  │  These calls have distinct M,N,K/output shapes even though they can use the same adapter class.
│  └─ final tail: Gather.execute(last_h,hidden,indices,ctx) → ReduceRMSNorm.execute → MatmulGPU.execute → cast routine
│     Tensor views encode pointer, shape, strides and access functions; callbacks capture only operands they need.
│     No Python MLP, RMSNorm, Linear or RotaryEmbedding object becomes a GPU-kernel argument.

<!-- branch:compile-mogg-legalize -->
├─ buildMoggPipeline · legalize and outline the typed calls created by MAPToMOGG
│  ├─ [[compiler|MOGG::createLegalizeRowwiseKernels|LegalizeRowwiseKernels → lower supported rowwise forms before conforming call operands]]
│  ├─ [[compiler|MOGG::createConformCallOperands|ConformCallOperands → make actual operands match the selected adapter's tensor/access contracts]]
│  │  The norm's gamma remains a plain input; matmul A/B remain plain inputs; mutable RoPE cache views retain their access role.
│  └─ [[compiler|MOGG::createOutlineRoutines|OutlineRoutines → turn the settled routine bodies into callable wrappers]]
│     Norm, RoPE, FFN, gather and head wrappers capture their own operands/settings.
│     These passes construct callable code; the runtime supplies concrete pointers and launches it later.

<!-- branch:compile-mgp -->
├─ MOGG → MGP · buffers, shape specifications, placement, readiness and last uses
│  ├─ [[mogg_mgp|LogicalResult MOGraphLowering::lower(MO::ConstantExternalOp|Lower each named external weight → registry lookup with name, byte count, alignment and alias flags]]
│  │  gamma_pre/gamma_ffn/gamma_final: each 8192 bytes in BF16; WO 32 MiB; Wgate/Wup/Wdown each 86 MiB; Whead 250 MiB.
│  │  Names remain distinct even for identical shapes; external values come from the registry, not embedded learned numbers.
│  └─ [[mogg_mgp|LogicalResult MOGraphLowering::lower(MO::TransferOp|Lower each mo.transfer → createOutputStorage → lowerTransferImpl → guarded destination tensor]]
│  │  Wgate placement requests 86 MiB; Wup placement requests 86 MiB. Joined Wgu is 172 MiB IF separately materialized.
│  │  Allocation planning and concat placement can change copies/aliases. Do not infer three mandatory allocations from the graph.

<!-- branch:compile-mgp-plan -->
├─ buildMgpPipeline · plan invariant preparation, activation storage and readiness in the lowered buffer program
│  ├─ [[compiler|createConcatInPlacePass|ConcatInPlace → ExecInvariantCodeMotion → SimpleBufferReuse → DynamicMemoryPlanning]]
│  │  ├─ move eligible parameter concat/cast/transfer and constant frequency preparation into INIT
│  │  ├─ retain resulting buffers as model resources for repeated requests
│  │  └─ keep per-request RoPE/cache writes, A,J,Z,D,last_h and logits in EXECUTE
│  ├─ Materialized activation sizes for T=512, BF16; these are tensor footprints, not guaranteed fresh allocations
│  │  ├─ pre/post norm, Q, merged heads, output projection and D: [512,4096] → each 4 MiB
│  │  ├─ J[512,22016] → 21.5 MiB; G,U,Z[512,11008] → each 10.75 MiB if stored separately
│  │  └─ last_h[1,4096] → 8 KiB; head BF16 result[1,32000] → 62.5 KiB; FP32 logits → 125 KiB
│  ├─ Lifetimes constrain reuse
│  │  ├─ h stays live through both FFN matmuls, because h+D consumes it at the end
│  │  ├─ J remains available until all required G/U readers finish; views can retain its underlying storage
│  │  ├─ Z remains live while down matmul reads it; D remains live through the residual add
│  │  └─ weight buffers remain model resources; KV pages remain cache-manager resources across invocations
│  └─ device chains and guarded buffers order side effects and consumers
│     RoPE writes K/V → paged attention reads them. Final FP32 logits → sampler input. Readiness is not CPU-blocking after every op.

<!-- branch:compile-emission -->
├─ [[compiler|createEmitMojo|EmitMojo · emit host wrappers and accessor bodies for all these compiled regions]]
│  ├─ parameter/views: gamma[4096], WO, Wgu, Wdown, Whead, freqs, activation pointers and KV metadata
│  ├─ norm wrapper → ReduceRMSNorm.execute with the site's gamma and row shape
│  ├─ RoPE wrapper → Struct_rope_split_store_ragged_paged.execute with typed mutable cache operands
│  ├─ FFN wrappers → MatmulGPU.execute for joined and down projections plus required split/elementwise routines
│  ├─ tail wrappers → gather, final norm, head matmul and output cast
│  └─ [[compiler|createMergeIdenticalFuncs|The earlier MergeIdenticalFuncs pass can share equivalent wrappers while each call retains its own operands]]
│     Two gamma names or layer numbers do not require identical learned data. Sharing code does not merge weight Buffers.

<!-- branch:compile-code -->
├─ JitCompileKernels · compile these wrappers and their selected Mojo dependencies
│  ├─ [[jit|compileMojoToBinary|generated Mojo → elaboration/specialization → host object code + device code resources]]
│  │  Norm, RoPE, GEMM/GEMV, gather and generated foreach paths keep their own callable signatures.
│  ├─ norm host code can select rowwise GPU launchers; RoPE host code selects an elementwise traversal
│  ├─ FFN/head host code dispatches on shape, dtype and target; compiled alternatives can make runtime choices
│  └─ device entries contain reductions, rotations, tile MMA or pointwise loads/stores as appropriate
│     Compiling these entries launches no token workload. The kernel launch branches appear later under EXECUTE.

<!-- branch:compile-mef -->
├─ [[compiler|ErrorOr<BufferRef> M::MO::convertMGPToMEF|convertMGPToMEF → serialize this complete decoder's primitive and dependency program]]
│  ├─ model inputs: token IDs, offsets, KV buffers/metadata and runtime controls
│  ├─ INIT resources: all named learned weights plus eligible joined weights and generated frequencies
│  ├─ EXECUTE dependencies: embedding → [norm → QKV → RoPE/store → attention → WO → residual → FFN norm → FFN → residual] ×32
│  ├─ tail dependencies: last-row gather → final norm → head → FP32 logits
│  └─ emitted-code/resource references plus primitive operands and readiness dependencies
│     MEF is the compiled program artifact; it does not turn the mmap'ed checkpoint values into a new Python module tree.
│     Sampling has its own compiled graph/MEF in the pipeline and consumes the decoder logits afterward.

<!-- branch:init-all-weights -->
├─ Initialize ALL other learned weights and invariant resources in this same decoder INIT
│  ├─ [[spec|def weights_registry(|GraphSpec.weights_registry() → every full name retained by single_model.state_dict()]]
│  │  Includes both gammas per block, WO, all three FFN matrices, norm.weight and lm_head.weight.
│  ├─ [[nn_layer|self._weight_values[full_weight_name] = data|Named host Buffer data → native registry keeps pointer, tensor spec and owning storage alive]]
│  │  Watch: Wgate_host points to model.layers.7.mlp.gate_proj.weight's mapped payload through its Buffer view.
│  ├─ compiled external lookup → mgp_buffer_constant_external_cpu → weights_registry_lookup_mojo_string
│  │  Request layers.7.mlp.gate_proj.weight → returns Wgate_host; request norm.weight → returns gamma_final_host.
│  ├─ required device destination → mgp_buffer_alloc → DeviceContext.enqueue_create_buffer
│  │  Capacity follows the planned tensor/region: Wgate 86 MiB, Wdown 86 MiB, Whead 250 MiB, gamma 8 KiB here.
│  ├─ host-to-device work → mgp_buffer_host_to_device → DeviceContext.enqueue_copy
│  │  └─ [[cuda|cuMemcpyHtoDAsync|CUDA copy submits the selected host pointer, GPU pointer, byte count and stream]]
│  │     These are parameter transfers; no 512-token FFN activation matrix has been computed yet.
│  ├─ execute eligible joined gate/up preparation and frequency preparation once; retain the resulting resources
│  │  If concat uses a separate destination, Wgu is 172 MiB. The allocation/copy plan decides whether buffers alias or are reused.
│  └─ finish required initialization dependencies → engine Model retains initialized resources
│     Subsequent decoder invocations reuse them. Kernel input views later wrap these GPU buffers; they do not reload the checkpoint.

<!-- comment:compiler-matrix -->

SOURCE · The same compiler processes all these operators. These are source-based transformations, not IR captured from a particular model run.

| Representation | RoPE / KV | Second block norm | FFN | Final tail |
|---|---|---|---|---|
| Python trace / MO | custom op with Q output + mutable cache + chain | RMSNorm(h,gamma_ffn) | concat → matmul → split → SiLU×up → down → add | gather → RMSNorm → head → cast |
| MAP | typed opaque call/access contract | fused input/output accessors, plain gamma | opaque matmuls + eligible foreach fusion/views | gather/norm/head accessors + cast body |
| MOGG | typed RoPE adapter, layer/cache operands | ReduceRMSNorm call + settings | MatmulGPU calls + callback captures | typed calls carrying B rather than T rows |
| MGP | Q destination + existing cache buffer + chains | A destination, gamma resource, retain h | weight resources; J/Z/D storage and last uses | last_h/N/logits storage and output readiness |
| Emission / MEF | compiled host launch and rotation/store entry | compiled reduction/map entry | compiled dispatcher, GEMM pipeline and pointwise entries | selected head implementation + cast/output program |

<pre class="diagram">
Same FFN edge, four meanings

MO     %Z = mul(silu(%G),%U)                    [T,11008] symbolic result
                 │
MAP    for (t,f): load G[t,f], U[t,f] → math → output access
                 │
MOGG   typed generated routine + captured tensor views
                 │
MGP    Z storage / tensor specification / incoming dependencies / lifetime
                 │
MEF    ready host routine → ctx.enqueue_function(k) → device callback stores Z
                 │
       down matmul consumes Z, Wdown; residual consumes D AND retained h
</pre>

The GEX overview's tensor → accessor → typed-call → buffer diagrams apply to every column here. A compiler pass changes representation; it does not execute the FFN's dot products on the host.

<!-- comment:ffn-buffer-lifetime -->

<pre class="diagram">
Parameter resources (GLOBAL device memory, retained between requests)
  Wgate 86 MiB + Wup 86 MiB → Wgu 172 MiB if materialized
  Wdown 86 MiB              gamma_ffn 8 KiB

One request, layer 7 (GLOBAL activation storage; compiler may alias/reuse/fuse)
  h ───────────────────────────────────────────────────────────────────┐
  │                                                                    │
  └─ norm → A → joined GEMM → J → SiLU×up → Z → down GEMM → D ──► add ◄┘
                                                                   │
                                                                   ▼
                                                                x_next
  h/A/D: 4 MiB each       J: 21.5 MiB       Z: 10.75 MiB

Inside ONE illustrative 128×128 GEMM block (SHARED scratch)
  four [128,32] A slots + four [128,32] stored-weight slots = 64 KiB
  per-thread accumulator fragments are private registers

The entire 172 MiB Wgu is not copied into that block's shared memory.
Only the current K chunks enter its staging slots.
</pre>

<!-- branch:execute-post-norm -->
├─ [[reg_reductions|struct ReduceRMSNorm:|Post-attention norm · ReduceRMSNorm.execute(A,h,gamma_ffn,ctx)]]
│  IN: h[512,4096] on GPU; gamma_ffn is the initialized layers.7.post_attention_layernorm.weight view.
│  OUT: A[512,4096] for the FFN. The original h remains live for its residual add.
│  ├─ [[reg_reductions|struct ReduceRMSNorm: >> if output.shape() != input.shape():|check matching input/output shapes → capture typed input/output views]]
│  ├─ [[reg_reductions|struct ReduceRMSNorm: >> def input_fn[|input_fn(coords) → input._lambda_load(coords)]]
│  │  On the standalone path, this loads h[row,col]. A fused input contract can compute a permitted producer expression.
│  ├─ [[reg_reductions|struct ReduceRMSNorm: >> def output_fn[|output_fn(coords,val) → output._lambda_store(coords,val)]]
│  │  On the standalone path, this writes A[row,col]. Accessor fusion can add a permitted output transformation.
│  ├─ [[reg_reductions|comptime rms_cols = Int(input.static_spec.shape_tuple[rank - 1])|static last dimension 4096 → rms_norm(...,ComptimeInt[4096](),gamma.to_tile_tensor(),ctx)]]
│  └─ [[reg_rowwise_normalization|rowwise.launch[|rowwise.launch(body,shape,ctx) → selected GPU rowwise launcher]]
│     ├─ [[llama_row_gpu|def launch[|choose row distribution, SIMD width and warp/block strategy for this shape]]
│     │  Threads/block and rows/block come from that choice; the QKV GEMM's 128 threads are not a norm requirement.
│     └─ ctx.enqueue_function(selected _WarpKernel / _BlockKernel / other guarded rowwise entry)
│        └─ GPU entry invokes the captured body for its assigned rows
│           ├─ [[reg_rowwise_normalization|def square[|square(load h[row,col]) in FP32 accumulation type]]
│           ├─ [[reg_rowwise_normalization|square, load|row.reduce(ReduceSum) → combine participating lanes/threads → ssq]]
│           │  ssq(row)=sum(h[row,d]^2), d=0…4095. The launcher/reducer supplies the required synchronization.
│           ├─ [[reg_rowwise_normalization|var inv_rms = rsqrt(|inv_rms=rsqrt(ssq/4096 + eps)]]
│           ├─ gamma load at channel d → normed=h[row,d]*inv_rms
│           └─ [[reg_rowwise_normalization|var result = normed.cast[dtype]() * gamma_with_offset|Llama policy: cast normed to BF16, multiply by gamma_ffn[d], then output_fn(row,d,result)]]
│              The row's one inv_rms scales every channel; the gamma vector is shared across all rows at this norm site.

<!-- branch:execute-fused-norm -->
├─ [[reg_reductions|struct RMSNormResidualAdd:|If compiler selected the fused residual/norm operation: RMSNormResidualAdd.execute]]
│  Replaces the separate attention-residual add and post-attention norm launches at this boundary.
│  ├─ inputs: Cout, x, gamma_ffn; outputs: residual_output h and normalized_output A
│  ├─ [[reg_reductions|rms_norm_fused_residual[|input_fn/residual_input_fn + two output callbacks → rms_norm_fused_residual]]
│  ├─ GPU body computes h=x+Cout, sum(h²), inverse RMS, gamma scaling
│  └─ stores BOTH h and A; A feeds the FFN while h is carried to the later h+D add
│     This alternate subtree describes the fused choice. Follow the standalone norm subtree when it was not selected.

<!-- branch:execute-ffn-gemm -->
├─ [[reg_linalg|struct MatmulGPU|Joined gate/up · MatmulGPU.execute(J,A,Wgu,ctx)]]
│  A[512,4096], stored Wgu[22016,4096]; logical operation A×Wgu.T → J[512,22016].
│  ├─ [[reg_linalg|comptime has_compute_lambda|MatmulGPU examines the output-access contract]]
│  │  ├─ no epilogue → ordinary output store
│  │  ├─ store-style epilogue → callback receives coordinates/value and performs its accessor store
│  │  └─ compute-style callback → returns transformed value; selected kernel performs the store
│  └─ [[llama_matmul_gpu|def _matmul_gpu_impl[|linalg.matmul → _matmul_impl → _matmul_gpu_impl(M=512,N=22016,K=4096)]]
│     ├─ use the target's applicable early branches/tuning entry; otherwise select_config scores generic candidates
│     │  The shape is not QKV's N=12288. Kernel selection uses this matmul's dimensions and output contract.
│     └─ [[llama_matmul_gpu|def _multistage_gemm_runtime_impl[|Illustrative generic route → _multistage_gemm_runtime_impl]]
│        ├─ BM=BN=128, BK=32, WM=WN=64, S=4, split-K=1 → grid(172,4,1), block(128,1,1)
│        │  688 output blocks; four warps/block. Column tiles 0…85 are gate; 86…171 are up.
│        └─ ctx.enqueue_function[gemm_kernel_type](J,A,Wgu,...,grid_dim,block_dim,shared_mem_bytes)
│           Selected entry is multistage_gemm_kernel, _epilogue_fn or _compute_fn, according to the contract above.
│           └─ [[llama_gemm_multistage|def _multistage_gemm_kernel_impl[|GPU entry → _multistage_gemm_kernel_impl]]
│              ├─ block_swizzle maps the launched block to its logical 128×128 output rectangle
│              │  Watch gate rectangle rows 256…383, columns 384…511; J[301,500] is inside it.
│              ├─ warp_id selects one 64×64 quadrant; warp 1 owns rows 256…319, columns 448…511 here
│              │  Its 32 threads hold distributed accumulator fragments for that 4096-value quadrant.
│              ├─ external_memory(.SHARED) → four input staging slots for this block
│              │  Four A[128,32] chunks plus four stored-W[128,32] chunks → 64 KiB.
│              ├─ stack_allocation(.LOCAL).fill(0) → private FP32 accumulator fragments, initialized once
│              └─ [[llama_gemm_multistage|def multistage_mma[|multistage_mma → pipeline over K chunks j=0…127]]
│                 ├─ global A iterator: rows 256…383, K=32j…32j+31
│                 ├─ global stored-W iterator: rows 384…511, K=32j…32j+31
│                 ├─ [[llama_gemm_multistage|def _copy_tile_to_sram[|_copy_tile_to_sram → copy_dram_to_sram_async_ldmatrix → stage both input chunks]]
│                 │  Shared slot=j%4; ahead-of-use copies overlap compute, with protected slot reuse.
│                 ├─ async_copy_commit_group → async_copy_wait_group → barrier()
│                 │  Commit groups issued copies. Wait/barrier protects block-wide readers before consuming the stage.
│                 ├─ TensorCore.load_a / load_b → shared chunks into each lane's register fragments
│                 ├─ _mma → TensorCore.mma → NVIDIA matrix instructions update SAME output accumulators
│                 │  Each warp's quadrant adds 32 feature terms per chunk; 128 chunks finish 4096 terms/output.
│                 └─ after the LAST chunk: copy_local_to_shared → barrier → copy_sram_to_dram, or selected output callback
│                    Writes the block's J region. J remains in global device storage for its consumers.

<!-- branch:execute-ffn-elementwise -->
├─ [[llama_activations|def silu[|SiLU(gate) × up · compiled accessors and arithmetic for each (t,f)]]
│  G[t,f]=J[t,f]; U[t,f]=J[t,11008+f]. The graph split may be represented by views or a required split copy.
│  ├─ [[reg_elementwise|@extensibility.register("mo.silu")|registered SiLU body loads g and computes g/(1+exp(−g)) with its dtype/cast policy]]
│  ├─ [[reg_elementwise|@extensibility.register("mo.mul")|registered multiply combines that value with the matching U[t,f] element]]
│  └─ [[llama_elementwise_gpu|struct _GridStrideKernel[|Materialized foreach route → elementwise host dispatch → ctx.enqueue_function(k)]]
│     k is the selected traversal entry; on the grid-stride path it is _GridStrideKernel carrying the generated callback.
│     └─ GPU callback receives coordinate(t,f) and SIMD width
│        ├─ input accessor loads the corresponding J gate/up coordinates or their materialized G/U buffers
│        ├─ apply SiLU → multiply by up; preserve required intermediate casts
│        └─ output accessor stores Z[t,f]
│           No sum across features occurs here; each pair is independent. GEMM down performs the next reduction.
│           A legal fused epilogue can supply these values without a separate pointwise launch; follow the compiled contract.

<!-- branch:execute-ffn-down -->
├─ [[reg_linalg|struct MatmulGPU|Down projection · MatmulGPU.execute(D,Z,Wdown,ctx)]]
│  Z[512,11008] × Wdown.T[11008,4096] → D[512,4096]; stored Wdown[4096,11008] came from its own INIT resource.
│  └─ [[llama_matmul_gpu|def _matmul_gpu_impl[|linalg.matmul → _matmul_gpu_impl(M=512,N=4096,K=11008) → target/configuration selection]]
│     └─ [[llama_matmul_gpu|def _multistage_gemm_runtime_impl[|Illustrative selected generic route → _multistage_gemm_runtime_impl]]
│        ├─ grid(32,4,1), block(128,1,1), BM=BN=128, BK=32, four stages; 128 blocks
│        └─ ctx.enqueue_function[gemm_kernel_type](D,Z,Wdown,...)
│           └─ [[llama_gemm_multistage|def _multistage_gemm_kernel_impl[|GPU entry → _multistage_gemm_kernel_impl → multistage_mma]]
│              ├─ each output block retains its four warp quadrants and per-thread FP32 accumulator fragments
│              ├─ external shared slots hold Z[128,32] and stored-Wdown[128,32] chunks
│              ├─ j=0…343: async stage → wait/barrier → load fragments → MMA → advance global views / reuse protected slots
│              │  344 chunks × 32 features = 11008 multiply-add terms for each D[t,d].
│              └─ convert/store through the selected output contract
│                 D[301,100]=Σ Z[301,k]*Wdown[100,k], k=0…11007.

<!-- branch:execute-ffn-residual -->
├─ [[transformer|return h + mlp|FFN residual · compiled h + D → next decoder layer input]]
│  ├─ h[512,4096] is still the earlier attention residual; D is the completed down projection
│  ├─ [[reg_elementwise|@extensibility.register("mo.add")|Standalone add body at (t,d): result = h[t,d] + D[t,d] for this coordinate]]
│  │  └─ [[llama_elementwise_gpu|struct _GridStrideKernel[|generated foreach → elementwise → ctx.enqueue_function(k)]]
│  │     GPU callback loads both operands and stores the next x[t,d]; no reduction across channels.
│  └─ selected fusion can instead store this residual from a GEMM epilogue or a two-output residual/norm operation
│     The next layer uses its OWN input_layernorm gamma, QKV/WO/FFN weights and layer_idx for the KV cache.
│     After layer 31 this hidden state goes to last-row selection, not another FFN weight matrix.

<!-- branch:execute-last-row -->
├─ [[transformer|last_h = ops.gather|Last active row · gather hidden[offsets[b+1]−1,:] after the final FFN residual]]
│  ├─ packed[0,512] → row 511; packed[0,3,5] → rows 2 and 4
│  └─ [[reg_gather_scatter|@extensibility.register("mo.gather")|Materialized route: Gather.execute → gather / gather_elementwise_fn_wrapper]]
│     ├─ input hidden[T,4096]; indices[B]; output last_h[B,4096]
│     └─ [[llama_elementwise_gpu|struct _GridStrideKernel[|elementwise host dispatch → ctx.enqueue_function(selected traversal entry)]]
│        └─ GPU callback(b,d): read index[b], load hidden[index[b],d], store last_h[b,d]
│           B=1 copies only 8192 BF16 bytes of activations. This is a device-side gather, not device-to-host readback.
│           Fusion may replace the standalone output buffer with an eligible input accessor.

<!-- branch:execute-final-norm -->
├─ [[reg_reductions|struct ReduceRMSNorm:|Final norm · ReduceRMSNorm.execute(N,last_h,gamma_final,ctx)]]
│  IN: last_h[B,4096]; gamma_final is the initialized norm.weight buffer, separate from all 64 block gamma buffers.
│  ├─ validate shape → input_fn loads last_h → output_fn stores N; gamma.to_tile_tensor() wraps existing GPU storage
│  ├─ rms_cols=4096 → rms_norm(input_fn,output_fn,shape,ComptimeInt[4096](),gamma,ctx)
│  └─ [[llama_row_gpu|def launch[|rowwise host selection → ctx.enqueue_function(selected rowwise kernel)]]
│     └─ GPU body for each batch row b
│        ├─ FP32 sum of 4096 squares → reducer synchronization/combination → inv_rms
│        ├─ inv_rms=rsqrt(ssq/4096+eps)
│        └─ N[b,d]=BF16(last_h[b,d]*inv_rms)*gamma_final[d] → output_fn store
│           One packed request gives one normalized row here; block norms processed 512 rows in this example.

<!-- branch:execute-head -->
├─ [[reg_linalg|struct MatmulGPU|Vocabulary head · MatmulGPU.execute(L,N,Whead,ctx) followed by the graph's FP32 cast]]
│  N[1,4096], Whead[32000,4096] → L[1,32000]. Whead is the retained 250 MiB lm_head.weight device resource.
│  └─ [[llama_matmul_gpu|def _matmul_gpu_impl[|Dispatcher receives M=1,N=32000,K=4096 and the selected output-access contract]]
│     ├─ earlier vendor/hardware/generic branches may return with their selected implementation
│     │  Each selected launch covers this one-row vocabulary result; QKV's(96,4,1) grid is not applicable.
│     └─ [[llama_matmul_gpu|if n == 1 or m == 1:|If the later m==1 gate is reached: _gemv_dispatch → gemv_gpu → _gemv_gpu_impl]]
│        ├─ [[llama_gemv|def _gemv_gpu_impl[|inspect transpose_b, K divisibility, supported dtype, dimensions and device limits]]
│        ├─ [[llama_gemv|kernel_func = GEMVAlgorithm.GemvSplitK|Eligible transpose-B vector case can select GEMVAlgorithm.GemvSplitK]]
│        └─ [[llama_gemv|def _gemv_gpu_dispatch_impl[|_gemv_gpu_dispatch_impl → select the target's thread/tile configuration]]
│           └─ [[llama_gemv|def _gemv_gpu_dispatch_impl[ >> def _gemv_split_k_dispatch[|_gemv_split_k_dispatch chooses gemv_split_k / _epilogue_fn / _compute_fn]]
│              ├─ ctx.enqueue_function[kernel](L,N,Whead,M,N,K,grid_dim=(ceildiv(M,tile_m),ceildiv(N,tile_n)),block_dim=num_threads)
│              └─ [[llama_gemv|def _gemv_split_k_impl[|GPU entry → _gemv_split_k_impl → loads, partial sums and required thread reduction]]
│                 Sum the 4096 products for each vocabulary row; perform the selected output callback/store.
│                 This is a conditional source path. Its selected launch must be observed to report actual grid/thread counts.

<!-- branch:execute-logits-cast -->
├─ [[reg_elementwise|@extensibility.register("mo.cast")|Head result → graph's BF16-to-FP32 cast → logits[B,32000] result]]
│  ├─ standalone case: generated cast foreach → elementwise → ctx.enqueue_function(selected traversal entry)
│  │  └─ GPU callback(b,v): load BF16 L[b,v] → convert to FP32 → store logits[b,v]
│  ├─ eligible fused output accessor can perform the same required conversion/rounding within the selected head launch
│  └─ decoder returns the device logits Buffer; the sampler reads it after its dependencies are satisfied
│     For B=1, FP32 logits occupy 128000 bytes. Casting widens representation; it does not recover precision lost by BF16 rounding.
│     The full 32000-element row does not need to be copied to the host to select the next token.

<!-- comment:execution-lifetimes -->

<pre class="diagram">
HOST · MEF schedules ready generated routines
  norm launch → joined FFN launch → required SiLU/mul work → down launch → residual work
       │                │                    │                  │              │
GPU    └─ stores A       └─ stores J           └─ stores Z        └─ stores D     └─ stores x_next
                                                                           │
                          last-row gather → final norm → head/cast → device logits
                                                                           │
                                    separate sampler execution → device token ID
                                                                           │
                                    tracked DEVICE→HOST copy → host-visible ID
</pre>

Each arrow represents a data or stream/dependency requirement. An enqueue call can return before the corresponding stores finish. Host routines may submit dependent work using the runtime's ordering; this diagram does not place a CPU synchronization after every kernel.

<!-- branch:graph-spec-complete -->
├─ [[model|def _single_device_spec(|_single_device_spec → GraphSpec(module=single_model,input_types,weights=single_model.state_dict())]]
│  ├─ module: complete Python Llama3 object containing all 32 blocks, embedding, final norm and LM head
│  ├─ weights: full checkpoint-name → loaded value mapping for ALL its declared learned weights
│  ├─ input_types: runtime token IDs, packed offsets, KV leaves/metadata and controls
│  │  Weights are named model resources; token/offset/KV values change with the request.
│  └─ [[spec|def trace(|GraphSpec retains these inputs for the later trace() call expanded below]]
│     Typed graph.inputs become symbolic values; forward traverses the already-built Python modules once to record the decoder.
│     Each Weight is registered in graph._weights when first used; GraphSpec.weights supplies the concrete values at INIT.
│     Construction declared objects/weights; tracing creates operations and dependency edges; compilation lowers those operations.

<!-- branch:mlp-config -->
├─ [[config|self.stacked_mlp = (|config.stacked_mlp is derived from normalized checkpoint names during finalize]]
│  ├─ "layers.0.mlp.gate_up_proj.weight" present → StackedMLP with a checkpoint-stacked gate/up declaration
│  └─ separate gate_proj/up_proj/down_proj names here → ordinary MLP with three Linear children
│     Ordinary MLP can still join gate/up SYMBOLICALLY during __call__ when _can_used_fused_mlp() is true.
│     The stored checkpoint format, this graph-building optimization and later compiler fusion are three separate decisions.

<!-- branch:startup-o-proj -->
├─ [[attention|self.o_proj = linear_cls(|self.o_proj = Linear(in_dim=4096,out_dim=4096,dtype=BF16,device=GPU(0))]]
│  ├─ [[linear|self.weight = Weight(|Linear owns Weight("weight",shape=[4096,4096],dtype=BF16,device=GPU(0))]]
│  └─ full name after module traversal/loading: layers.7.self_attn.o_proj.weight
│     This 32 MiB matrix mixes the 4096 merged attention features; it is separate from Q/K/V and the FFN matrices.

<!-- branch:sampler-lifecycle -->
├─ [[pipeline|return compile_and_init_graphs(session, specs)|compile_and_init_graphs(session,sampler_specs) → initialize the separate sampler graphs]]
│  ├─ [[sampler|def __call__(self, *inputs|TRACE: TopKSampler.__call__(*symbolic_inputs) receives logits buffer, policy controls and previous tokens]]
│  │  ├─ record any configured penalties, minimum-token masking and structured-output bitmask work
│  │  ├─ [[sampler|tokens = topk_fused_sampling(|topk_fused_sampling(logits,temperature,top_k,top_p,min_p,seed,...) → token IDs]]
│  │  └─ record token-history update and next seed; no FFN or LM-head weights are loaded into this sampler object
│  ├─ COMPILE: the same MO → MAP → MOGG → MGP → EmitMojo/JIT → MEF pipeline lowers these sampler operations
│  │  Custom sampling uses its registered adapter; auxiliary pointwise/copy ops use their own compiled routines.
│  └─ INIT: retain sampler code/resources and engine Model; request-specific logits/policy buffers arrive during sampler EXECUTE
│     Decoder logits are already device results. The sampler begins after the required decoder-output dependencies.
