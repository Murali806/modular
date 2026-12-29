"""Authored MiniMax pages. Source facts are linked at the point of use."""
from build import diagram as D, section as S, watch as W, table as T, tree as C, refs as R, source as L

HF_CONFIG = 'https://huggingface.co/MiniMaxAI/MiniMax-M2.7/blob/0a6536713b0b03f3be97494e5cf8d22f668a3164/config.json'
NVIDIA = 'https://developer.nvidia.com/blog/minimax-m2-7-advances-scalable-agentic-workflows-on-nvidia-platforms-for-complex-ai-applications/'


def external(url, label):
    return f'<a href="{url}" target="_blank" rel="noopener">{label} ↗</a>'


def scope():
    return '''<p class="scope"><b>SOURCE · selected implementation:</b> MiniMaxAI/MiniMax-M2.7 · FP8 · one node with 8 B200 devices · DP attention + EP MoE · 32 experts/device. Optional expert replication/load balancing and FP4 fused paths are outside the main trace. <b>ILLUSTRATION:</b> 512 packed tokens, 64 on each attention rank. Routing counts and scalar values below are teaching examples, not captured model outputs.</p>'''


def references():
    return '<h3>Research and implementation evidence</h3>' + T(['Reference', 'Use in this lesson'], [
        [external(HF_CONFIG, 'Pinned MiniMax M2.7 config'), 'Exact dimensions, sigmoid routing, FP8 blocks, partial RoPE, no shared expert.'],
        [external(NVIDIA, 'NVIDIA · MiniMax M2.7'), 'Published 230B total / 10B active and 256 experts / top 8. These are rounded model-scale figures.'],
        [external('https://huggingface.co/blog/moe', 'Hugging Face · Mixture of Experts Explained'), 'Concept: sparse FFNs, learned router, capacity versus active work, communication and imbalance.'],
        [external('https://huggingface.co/blog/moe-transformers', 'Hugging Face · MoEs in Transformers'), 'Experts are learned subnetworks; practical execution groups token rows by expert.'],
        [external('https://arxiv.org/abs/2605.26494', 'MiniMax M2-series technical report'), 'Family design context, fine-grained experts and MTP. The pinned MAX path below determines what this lesson implements.'],
        ['<a href="{asset}sources.html">Local source explorer</a>', 'Complete original files, resolved line links, revision and SHA256. All local links work offline.'],
    ])


def architecture():
    body = '''<p>Read <a href="kernels/moe_concept.html">MoE concept</a> first. Then follow <a href="kernels/moe.html#moe-call-stack">00 · the connected call stack</a> and <a href="kernels/moe_algo_py_mojo.html#moe-enqueued-kernels">08 · what each submitted kernel does</a>.</p>'''
    body += S('architecture', 'MiniMax M2.7 · one decoder pass',
        '<p><b>The expert MLP replaces the dense FFN site.</b> The rest of the transformer still prepares contextual token vectors for it. Each of the 62 decoder blocks has its own router and its own 256 experts.</p>' + D('''
token IDs → embedding [T,3072]
   │
   └─ repeat 62 decoder blocks
      ├─ input RMSNorm
      ├─ Q [T,48×128], K/V [T,8×128]
      │  ├─ QK RMSNorm across each full projection
      │  ├─ partial RoPE: rotate 64 / 128 dimensions per head
      │  └─ GQA attention: 6 query heads share one K/V head → output projection
      ├─ residual add → h [T,3072]
      ├─ post-attention RMSNorm → X [T,3072]
      ├─ MoE
      │  ├─ router: 256 scores → select 8 experts per token
      │  ├─ each selected expert: 3072 → 1536 → 3072 (SwiGLU)
      │  └─ weighted sum of 8 expert outputs → Y [T,3072]
      └─ h + Y → next block
   │
final RMSNorm → vocabulary projection [T,200064] → sampling
''') + R(('block','class MiniMaxM2TransformerBlock'), ('block','def _get_mlp('), ('attention','def _apply_q_rms_norm('), ('rope','class ')), True)
    body += S('comparison', 'What changes from Llama 2 7B?', T(['Item', 'Llama 2 7B lesson', 'MiniMax M2.7'], [
        ['Hidden size / layers','4096 / 32','3072 / 62'],
        ['FFN','One dense SwiGLU FFN per block','256 separate experts per block, top 8 per token; expert intermediate size 1536'],
        ['Heads','32 query / 32 KV','48 query / 8 KV, head_dim 128; GQA ratio = 48/8 = 6'],
        ['QK norm','No corresponding QK norm in that baseline','Per-layer Q norm over 6144 values; K norm over 1024 values. Not separate RMS for each 128-wide head.'],
        ['Partial operation','Full-head RoPE','<b>Partial RoPE</b>, not “partial norm”: rotary_dim=64 of head_dim=128.'],
        ['Weight encoding','BF16 example','Checkpoint uses FP8 block weights and dynamic activation quantization; router and lm_head excluded by config.'],
        ['Execution example','A100 QKV GEMM example','8×B200 recipe, data-parallel attention and expert-parallel MoE'],
    ]) + '<p class="proof">SOURCE · ' + external(HF_CONFIG,'checkpoint dimensions') + ' · ' + L('config','partial_rotary_factor') + ' · ' + L('attention','per_head_norm=False') + '</p>' + \
        '<p>The config also contains MTP settings. This walkthrough follows MAX’s ordinary decoder/MoE graph; it does not imply that an MTP decoding path runs here.</p>')
    body += S('scale', '230B stored parameters, about 10B active per token',
        '<p>“Active” counts the selected expert computation plus shared model components. It does not mean the process loads only 10B parameters. Expert weights must remain accessible across the devices; different tokens can choose different experts.</p>' + \
        D('''
One expert, ignoring scales and biases:
  Wgate [1536,3072] + Wup [1536,3072] + Wdown [3072,1536]
  = 3 × 1536 × 3072 = 14,155,776 parameters

All expert weights:
  14,155,776 × 256 × 62 = 224,680,476,672 parameters

Selected expert weights along one token's decoder path:
  14,155,776 × 8 × 62 = 7,021,264,896 parameters

Add attention, embeddings, router, norms and output head.
The published totals are rounded: 230B stored, about 10B active/token.
8/256 = 3.125% of experts at each layer, NOT 3.125% of the entire model.
''') + '<p class="proof">SOURCE · arithmetic from ' + external(HF_CONFIG,'config') + '; rounded headline from ' + external(NVIDIA,'NVIDIA model table') + '</p>')
    body += S('deployment', 'Where this path lives in MAX Serve', scope() + R(('arch','MiniMaxAI/MiniMax-M2.7'),('recipe','model_path:'),('model','class MiniMaxM2Model')) + \
        D('''
MAX Serve model selection
  → SupportedArchitecture("MiniMaxM2ForCausalLM")
  → MiniMaxM2Model : LlamaModelBase
  → MiniMaxM2 → MiniMaxM2TransformerBlock × 62
  → MoEQuantized + SigmoidTopKRouter
  → EP dispatch → local FP8 expert GEMMs → EP combine

DP attention: GPU r owns its token batch; attention parameters are replicated.
EP MoE:      GPU r owns a subset of expert parameters; token vectors travel.

GPU 0: experts   0–31       GPU 4: experts 128–159
GPU 1: experts  32–63       GPU 5: experts 160–191
GPU 2: experts  64–95       GPU 6: experts 192–223
GPU 3: experts  96–127      GPU 7: experts 224–255
''') + '<p>Ownership above is the ordinary contiguous partition, with no optional expert remapping. “256 local experts” in the checkpoint is the layer’s expert count; with EP=8 it becomes 32 experts per rank.</p>' + R(('moe','def shard(self, devices: Iterable[DeviceRef]) -> list[Self]:'),('ep_forward','def _ep_forward(')))
    body += S('llama-links', 'Continue from the Llama explanations', '''<p>The same learning order is retained: connected tree → tensor/buffer maths → host submission → GPU work.</p><nav>
<a href="../../../LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/link_htmls/llama_2_7b/kernels/q_projection.html#q-call-stack">Llama QKV · call tree ↗</a>
<a href="../../../LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-chunks-warps">Llama §07 · chunks and warps ↗</a>
<a href="../../../LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html#q-enqueued-kernel">Llama §08 · each kernel ↗</a></nav>''')
    body += references()
    return body


def concept():
    body = '<p><b>An expert is a small learned FFN inside a decoder block.</b> A router chooses eight of the block’s 256 experts for each token vector. Their eight output vectors are multiplied by routing weights and added. One output vector goes to the next decoder block.</p>'
    body += S('moe-meaning','01 · What is mixed, and what is an expert?', D('''
Dense FFN site                         MiniMax MoE site
X[t,3072]                             X[t,3072]
   │                                    ├─ score all 256 experts
   └─ one learned FFN                   └─ choose 8
      └─ Y[t,3072]                          ├─ expert 2   → f₂(X)
                                           ├─ expert 35  → f₃₅(X)
                                           ├─ ... six more ...
                                           └─ weighted sum → Y[t,3072]

One expert is NOT a complete language model.
It does not contain its own attention, tokenizer or KV cache.
It has three projection matrices for its SwiGLU FFN.
Expert IDs are learned choices, not fixed labels such as "math" or "code".
''') + '<p>Routing reads the token’s current <b>contextual vector</b>, after attention and normalization. It does not look up a fixed expert from the vocabulary ID. The same word can choose different experts in different contexts or decoder layers.</p>' + \
        '<p class="proof">BACKGROUND · ' + external('https://huggingface.co/blog/moe','MoE Explained') + ' · ' + external('https://huggingface.co/blog/moe-transformers','MoEs in Transformers') + '</p>' + R(('block','norm_outs = forward_sharded_layers('),('moe','class MoE(')), True)
    body += S('router-math','02 · The exact MiniMax router maths', D('''
X                       [T,3072]
Router W                [256,3072]       learned, replicated on each rank
z = X @ W.T             [T,256]
s = sigmoid(z)          [T,256]          each score lies between 0 and 1
b                       [256]           learned correction bias
selection_key[t,e] = s[t,e] + b[e]

Sₜ = top 8 expert IDs by selection_key[t,:]
α[t,e] = s[t,e] / Σⱼ∈Sₜ s[t,j]           e ∈ Sₜ

OUT: topk_ids [T,8] + router_weights [T,8]
''') + '<p><span class="pink">The bias affects who is selected. It is not added into the final mixture weight.</span> MAX normalizes the <b>original sigmoid scores</b> over the eight selected experts. The routed scaling factor is 1 for this construction. This is not softmax over all 256 logits.</p>' + \
        R(('router','def __call__('), ('kernels_py','def moe_router_group_limited('), ('router_gpu','def single_group_router_kernel[')) + \
        W('A selected expert can have a lower unbiased score', T(['Expert','Original s','Bias b','Selection key','Meaning'],[
            ['233','0.20','0','0.20','Wins the eighth place when bias is off'],
            ['3','0.19','0.15','0.34','Can enter the selected set when bias is on'],
        ]) + '<p>Expert 3 is weighted using 0.19 after selection, not 0.34. Scores, bias and outputs in this page are synthetic; the model’s learned values are not downloaded.</p>'))
    body += S('expert-math','03 · What each selected expert calculates', D('''
For expert e:
  Gₑ = Xₑ @ Wgateₑ.T         [Mₑ,1536]
  Uₑ = Xₑ @ Wupₑ.T           [Mₑ,1536]
  Hₑ = SiLU(Gₑ) ⊙ Uₑ        [Mₑ,1536]
  Fₑ = Hₑ @ Wdownₑ.T         [Mₑ,3072]

Mₑ = number of routed rows for this expert in this step.
SiLU(a) = a × sigmoid(a); ⊙ means multiply matching elements.

GPU implementation joins gate/up OUTPUT rows:
  Wgate_upₑ [3072,3072] = [ Wgateₑ [1536,3072] ]
                         [ Wupₑ   [1536,3072] ]
  Xₑ @ Wgate_upₑ.T → [Gₑ | Uₑ] [Mₑ,3072]
  left half applies SiLU, then multiplies the right half.
''') + '<p><b>Two different meanings of “gate”:</b> the router gate selects expert IDs. The expert’s gate projection creates the 1536 activation values used in SwiGLU. They have different weights, shapes and jobs.</p>' + R(('moe','def gate_up_proj('),('moe_fp8','def _local_ep_compute('),('strategy','def fused_silu_quantize(')))
    body += S('combine-math','04 · Eight answers become one vector', '<p>Follow token 5, coordinate 10, using the same eight experts throughout. These are illustrative expert outputs, while the shapes are the model’s real shapes.</p>' + T(['Expert e','Score s','α = s / 4.4','Fₑ[token 5, coordinate 10]','s × Fₑ'],[
        ['2','0.9','0.204545','10','9'],['35','0.8','0.181818','20','16'],['68','0.7','0.159091','30','21'],['101','0.6','0.136364','40','24'],['134','0.5','0.113636','50','25'],['167','0.4','0.090909','60','24'],['200','0.3','0.068182','70','21'],['233','0.2','0.045455','80','16'],
    ]) + D('''
Y[5,10] = (9 + 16 + 21 + 24 + 25 + 24 + 21 + 16) / 4.4
        = 35.454545…

Repeat the weighted sum independently for coordinates 0…3071.
OUT for token 5: one vector [3072], not eight concatenated vectors [24576].
Next residual: block_output[5,:] = h[5,:] + Y[5,:].
''') + R(('ep_gpu','def combine_kernel['),('block','def _post_mlp(')))
    body += S('moe-explorer','05 · Animate one token: score → route → expert → combine', '''
<p class="mini-label">ILLUSTRATION · 256 experts, top 8, true model dimensions. The 3072 coordinates are represented by shapes; coordinate 10 uses synthetic expert answers.</p>
<div id="moe-demo"><div class="controls"><label>Local token <select id="demo-token"><option value="5">5</option><option value="0">0</option><option value="21">21</option><option value="63">63</option></select></label><label><input id="demo-bias" type="checkbox"> Apply correction bias</label><button id="demo-prev">← Back</button><button id="demo-next">Next →</button><button id="demo-play">Play</button><button id="demo-reset">Reset</button></div>
<div class="step-pills" id="demo-pills"></div><div id="demo-banner" class="stage-banner" aria-live="polite"></div>
<p class="mini-label">Each cell is an expert ID. Blue = selected. Each consecutive group of 32 experts belongs to one rank in this example.</p><div id="expert-grid" class="expert-grid"></div><div id="demo-routes" class="routes"></div>
<div class="stage-work"><div><h3>Watch variables</h3><pre id="demo-watch" class="live-diagram"></pre></div><div><h3>Data movement / computation</h3><pre id="demo-work" class="live-diagram"></pre></div></div></div>
''', True)
    body += S('grouping','06 · Why group token rows by expert?', '<p>Launching a separate tiny matrix multiply for every token–expert pair would repeat setup and reuse weights poorly. Grouping collects the rows that use the same expert so one grouped GEMM operation can process many expert problems.</p>' + D('''
512 tokens × 8 selections = 4096 logical token–expert assignments per layer
Σₑ Mₑ = 4096. The individual Mₑ need not be equal.

Logical compact-row example on rank 1:
  global experts = [35,36,37]      local expert_ids = [3,4,5]
  row_offsets  = [0,3,5,6]
  grouped X    = [ t0 → e35  ]    rows 0:3 use expert 35
                 [ t5 → e35  ]
                 [ t9 → e35  ]
                 [ t1 → e36  ]    rows 3:5 use expert 36
                 [ t6 → e36  ]
                 [ t7 → e37  ]    row 5:6 uses expert 37

This conceptual grouping shows why offsets are needed.
Token 5's seven other assignments go to their own expert groups/ranks.
Real buffers may also include unused expert slots and allocated capacity.

src_info remembers (source rank, source token, top-k slot).
After down projection: send contributions home → weighted sum in original order.
''') + '<p><span class="sky">Token 5 appearing in eight expert inputs does not create eight independent language-model tokens.</span> It creates eight assignments for this one MoE layer. The combine step returns one vector for token 5.</p>' + R(('ep_manager','def ep_dispatch_all('),('ep_manager','def ep_combine_all(')))
    body += S('parallel','07 · Expert parallelism and load balance', D('''
Source GPU 0 holds X[64,3072]
  token 5 selects [2,35,68,101,134,167,200,233]
     │
     ├─ expert 2   on GPU 0 → local compute
     ├─ expert 35  on GPU 1 → remote compute
     ├─ expert 68  on GPU 2 → remote compute
     ├─ ...
     └─ expert 233 on GPU 7 → remote compute
          │
          └─ contributions return to GPU 0, token 5, their original top-k slots
              └─ combine with α[5,:] → Y[5,3072]

No expert weight matrix needs to move for token 5.
The token vector / FP8 payload moves to the device owning the expert weights.
''') + '<p>Eight selected experts need not be on eight different GPUs. Several may live on the same GPU. Also, “4096 / 256 = 16 rows per expert” is only the arithmetic average for this example. Some experts may receive no rows; popular experts may receive many more.</p>' + \
        '<p>Routing bias helps influence the load distribution but does not promise equal counts. Training can use balancing objectives or bias updates; inference here reads trained router/bias weights. Communication, expert imbalance, small matrix sizes and weight capacity all affect serving cost.</p>' + \
        R(('router','self.e_score_correction_bias = Weight('),('ep_forward','def _ep_forward(')) + '<p class="proof">BACKGROUND · ' + external('https://huggingface.co/blog/moe','MoE load-balance and serving tradeoffs') + '</p>')
    body += '<p><a class="button-link" href="moe.html#moe-call-stack">Next · connect this maths to MAX’s call stack →</a></p>' + references()
    return body


def call_stack():
    body = scope() + '<p>Read the tree top to bottom. A–D happen while loading/tracing/compiling. E starts a real decoder execution; F–J are work inside that execution. Click any call to open its original source in a separate tab.</p>'
    text = '''
MiniMax M2.7 · one MoE site within one decoder execution
│
├─ A · MODEL SELECTION / CONFIG
│  ├─ {{arch|MiniMaxAI/MiniMax-M2.7|SupportedArchitecture → MiniMaxM2Model}}
│  ├─ {{config|class MiniMaxM2Config|MiniMaxM2Config}}: H=3072, I=1536, E=256, top_k=8
│  └─ {{model|def _create_model_config(|_create_model_config}}
│     ├─ read checkpoint router / bias / attention dtypes
│     └─ EPConfig: 8 ranks, 256 experts, BF16 combine; FP8 dispatch format
│
├─ B · DECLARATIONS / TRAINED WEIGHTS
│  ├─ {{model|def graph_specs(|graph_specs → MiniMaxM2(config)}}
│  │  └─ {{block|class MiniMaxM2TransformerBlock|MiniMaxM2TransformerBlock}} × 62
│  │     ├─ input RMSNorm + attention + post-attention RMSNorm
│  │     └─ {{block|def _get_mlp(|_get_mlp → MoEQuantized}}
│  │        ├─ {{router|class SigmoidTopKRouter|SigmoidTopKRouter}} owns router W[256,3072] + bias[256]
│  │        └─ expert e: Wgate[1536,3072], Wup[1536,3072], Wdown[3072,1536]
│  ├─ {{weights|def |weight adapter}}: checkpoint names → MAX weight names / WeightData
│  ├─ nn_model.load_state_dict(...) → GraphSpec(weights=nn_model.state_dict())
│  └─ {{model|def _init_distributed_runtime(|_init_distributed_runtime → EPCommInitializer.ep_init}}
│     OUT: reusable communication buffers / peer pointers for the device group
│
├─ C · TRACE: {{graphs|def trace(|GraphSpec.trace}} → symbolic decoder graph
│  └─ {{block|def __call__(|MiniMaxM2TransformerBlock.__call__}}
│     ├─ norm → attention → h = residual + attention output
│     ├─ norm_outs = post_attention_layernorm(h) → X [T_local,3072]
│     ├─ ep_manager.fetch_buffers(ep_inputs)
│     └─ {{ep_forward|def forward_moe_sharded_layers(|forward_moe_sharded_layers}}
│        └─ {{ep_forward|def _ep_forward(|_ep_forward}} — records routing / communication / expert work
│           ├─ gate(X) → {{router|def __call__(|SigmoidTopKRouter.__call__}}
│           │  ├─ gate_score(X) → logits[T_local,256]
│           │  ├─ sigmoid(logits) → scores[T_local,256]
│           │  └─ {{kernels_py|def moe_router_group_limited(|moe_router_group_limited}} (one group)
│           │     └─ custom mo.moe.single.group.router → IDs[T_local,8], α[T_local,8]
│           ├─ {{ep_manager|def ep_dispatch_all(|ep_dispatch_all}}
│           │  └─ custom mo.distributed.ep.dispatch.fp8
│           │     OUT/rank: expert_inputs + scales + offsets + IDs; save src_info
│           ├─ {{moe_fp8|def _local_ep_compute(|MoEQuantized._local_ep_compute}} on each expert rank
│           │  ├─ {{moe|def gate_up_proj(|gate_up_proj}}: stack local experts' gate/up weights
│           │  ├─ {{strategy|class Fp8Strategy|Fp8Strategy.grouped_matmul}} → gate_up[capacity,3072]
│           │  ├─ fused_silu_quantize → hidden_fp8[capacity,1536] + scales
│           │  └─ grouped_matmul(down_proj) → down[capacity,3072]
│           └─ {{ep_manager|def ep_combine_all(|ep_combine_all}} → Y[T_local,3072]; residual h + Y
│              All these values are symbolic tensors prepared for compilation.
│
├─ D · COMPILE / INIT: {{graphs|def compile_and_init_graphs(|compile_and_init_graphs}}
│  ├─ session.compile_reusing_mefs(traced_graph, ...)
│  │  ├─ typed graph tensor maths + custom operation names / settings
│  │  ├─ compiler lowering / eligible fusion → registered Mojo adapters
│  │  └─ target-specialized host dispatch + GPU entries + buffer dependencies
│  │     Compiler internals are a native boundary here; no emitted IR was captured.
│  └─ session.init_all(compiled, weights_registry=weights)
│     Bind names to trained buffers; initialize compiled model state.
│     Python MoE / router objects do not become GPU kernel arguments.
│
├─ E · EXECUTE: {{llama_model|def execute(|LlamaModelBase.execute}} → model.execute(*model_inputs.buffers)
│  IN: tokens, row offsets, KV buffers, DP splits, signals, EP buffers
│  └─ embedding + attention + norms → current MoE X on each rank
│
├─ F · ROUTER GPU WORK — maps to algo §08.1
│  ├─ router projection matmul → logits; eligible sigmoid reader feeds router
│  └─ {{router_adapter|struct Struct_moe_single_group_router|Struct_moe_single_group_router.execute}}
│     └─ {{router_gpu|def single_group_router[|single_group_router}} → enqueue single_group_router_kernel
│        ├─ 4 tokens/block, 128 threads/block; 1 warp handles each token
│        ├─ compare 256 corrected scores → select 8 IDs
│        └─ normalize original selected scores → α; write IDs and weights
│
├─ G · DISPATCH — maps to algo §08.2
│  └─ {{ep_adapter|struct DistributedEPDispatchFP8|DistributedEPDispatchFP8.execute}}
│     └─ {{ep_host|def ep_fused_dispatch_kernel_api[|ep_fused_dispatch_kernel_api}} on each device
│        └─ launch {{ep_gpu|def dispatch_kernel[|dispatch_kernel}}
│           ├─ quantize/package BF16 token → FP8 values + per-128-feature scales
│           ├─ send to owner ranks; publish completion / wait for incoming rows
│           └─ build expert offsets + local expert IDs + packed rows + src_info
│
├─ H · LOCAL EXPERTS — maps to algo §08.3–08.5
│  ├─ {{gemm_adapter|struct Struct_grouped_matmul_dynamic_scaled_fp8|grouped FP8 adapter.execute}}
│  │  └─ {{gemm|def grouped_matmul_dynamic_scaled_fp8[|grouped_matmul_dynamic_scaled_fp8}}
│  │     └─ SM100 → {{gemm|def grouped_matmul_sm100_blockwise_scaled_fp8_persistent[|persistent host launcher}}
│  │        ├─ validate scale stride; build TMA descriptors / shared-memory budget
│  │        └─ enqueue {{gemm|def blackwell_gmm_tma_umma_warp_specialized_blockwise_fp8_kernel[|Blackwell grouped GEMM entry}}
│  │           ├─ {{scheduler|struct TileScheduler|TileScheduler}} → (expert, token-row tile, output-column tile)
│  │           ├─ load warp → {{gemm|def load_AB[|load_AB}} / load_AB_partial → shared stages
│  │           ├─ MMA warp → {{sm100|def consumer_main_loop[|consumer_main_loop}} → tcgen05 MMA → TMEM
│  │           ├─ epilogue warps → {{gemm|def promote_accumulators[|promote_accumulators}} → scaled FP32 sums
│  │           └─ {{gemm|def multi_stage_reg_epilogue[|multi_stage_reg_epilogue}} → store BF16 gate/up
│  ├─ {{quant_adapter|struct QuantizeDynamicScaledFloat8RowBounded|row-bounded FP8 quantizer adapter}}
│  │  └─ {{quant_gpu|def quantize_dynamic_scaled_fp8[|quantize_dynamic_scaled_fp8}} → activation / requantization kernel
│  │     Read [gate | up] → SiLU(gate) × up → down-input FP8 + scales
│  └─ same grouped GEMM chain for down projection: 1536 → 3072
│     Offsets delimit valid expert rows; capacity is not the live row count.
│
├─ I · COMBINE — maps to algo §08.6
│  └─ {{ep_adapter|struct DistributedEPCombine|DistributedEPCombine.execute}}
│     └─ {{ep_host|def ep_fused_combine_kernel_api[|ep_fused_combine_kernel_api}} on each device
│        └─ launch {{ep_gpu|def combine_kernel[|combine_kernel}}
│           ├─ src_info → send expert outputs back to their source rank/token/slot
│           ├─ wait for the eight contributions for each source token
│           └─ Σ α[token,slot] × expert_output[slot,:] → Y[T_local,3072]
│
└─ J · h + Y → next decoder block; eventually logits → sampler
   Submitted work may still be running after a host launch returns.
   Runtime / stream / communication dependencies order every consumer.
'''
    body += S('moe-call-stack','00 · Full connected Python ↔ Mojo call stack', C(text), True)
    body += S('weight-watch','01 · What objects and buffers actually exist?', D('''
Python declarations                 Bound trained values / compiled state
MiniMaxM2TransformerBlock            checkpoint name → WeightData / Buffer
 └─ MoEQuantized                      experts.e.gate/up/down weights + scales
    ├─ SigmoidTopKRouter              router weight + correction bias
    └─ expert modules × 256
         │ trace
         ▼
Graph operands + named weights → compile/init → GPU allocations / views

Per expert-owning rank, per decoder layer (FP8 weight payload only):
  gate_up  [32,3072,3072] = 288 MiB
  down     [32,3072,1536] = 144 MiB
  total                    432 MiB
Scale buffers / other model weights / activations / KV / EP memory are extra.

Model weights persist across tokens.
X and expert outputs belong to this decoder step.
Communication buffers are reusable; their contents/counts change each step.
''') + R(('moe','def gate_up_proj('),('moe','def down_proj('),('model','nn_model.load_state_dict('),('ep_manager','def fetch_buffers(')))
    body += S('compile-watch','02 · What crosses the Python / compiler / Mojo boundary?', T(['Boundary','What it holds','What happens'],[
        ['Python module','Weight declarations, shapes, devices, scalar configuration','Builds symbolic operations. Does not evaluate all tokens during tracing.'],
        ['Graph custom op','Operation name, tensors, output types, parameters','Example: mo.grouped.matmul.dynamic.scaled.fp8 links to its registered execute adapter.'],
        ['Compiler / INIT','Typed implementations, eligible accessor fusion, storage/dependency plan','The source shows the public compile/init calls and adapters. A precise pass-by-pass MiniMax IR trace would require a compile run.'],
        ['Host adapter','Tensor views, context, callbacks and launch arguments','Checks target/layout, creates descriptors, submits the GPU entry.'],
        ['GPU entry','Device pointers, layouts, offsets, scales, IDs','Reads rows, calculates outputs and stores results. No Python MoE instance is passed.'],
    ]) + R(('kernels_py','def grouped_dynamic_scaled_fp8_matmul('),('gemm_adapter','struct Struct_grouped_matmul_dynamic_scaled_fp8'),('graphs','session.init_all(')) + \
        W('The input callback can carry fused maths', '<p>The router adapter takes a <code>FusedInputTensor</code> and loads it through <code>_lambda_load</code>. The row-bounded quantizer does the same. This allows eligible score/activation expressions to run inside the reader. It does not establish that every graph intermediate disappears; only a captured compiled graph could prove the complete fusion result.</p>' + R(('router_adapter','struct Struct_moe_single_group_router'),('quant_adapter','struct QuantizeDynamicScaledFloat8RowBounded'))))
    body += '<p><a class="button-link" href="moe_algo_py_mojo.html#moe-enqueued-kernels">Continue · §08 explains every launch with buffers and maths →</a></p>'
    return body


def algorithm():
    body = scope() + '<nav aria-label="Algorithm sections"><a href="#moe-objects">00 · Objects</a><a href="#moe-buffers">01 · Buffers</a><a href="#moe-source-tree">06 · GPU tree</a><a href="#moe-chunks-warps">07 · Chunks / warps</a><a href="#moe-enqueued-kernels">08 · Each launch</a></nav>'
    body += S('moe-objects','00 · One Python ↔ Mojo relationship diagram', D('''
PYTHON · trace-time objects                 GRAPH / MOJO · runtime contracts
MiniMaxM2TransformerBlock
 └─ MoEQuantized
    ├─ SigmoidTopKRouter ────────────────→ mo.moe.single.group.router
    │   gate_score + correction bias       └─ Struct_moe_single_group_router.execute
    │                                        └─ single_group_router_kernel
    ├─ ExpertParallelBatchManager ──────→ mo.distributed.ep.dispatch.fp8
    │                                        └─ dispatch_kernel on every rank
    ├─ Fp8Strategy.grouped_matmul ───────→ mo.grouped.matmul.dynamic.scaled.fp8
    │                                        └─ SM100 persistent grouped GEMM
    ├─ Fp8Strategy.fused_silu_quantize ──→ mo.quantize_dynamic_scaled_float8.row_bounded
    │                                        └─ activation accessor + FP8 kernel
    ├─ Fp8Strategy.grouped_matmul ───────→ down projection: same grouped GEMM route
    └─ ExpertParallelBatchManager ──────→ mo.distributed.ep.combine
                                             └─ combine_kernel on every rank

Python records symbols, operands, shapes and settings.
Mojo adapters receive tensor views, callbacks and device context.
GPU kernels receive pointers, layouts, scales, expert offsets and launch state.
''') + R(('ep_forward','def _ep_forward('),('strategy','class Fp8Strategy'),('ep_adapter','struct DistributedEPDispatchFP8'),('gemm_adapter','struct Struct_grouped_matmul_dynamic_scaled_fp8')), True)
    body += S('moe-buffers','01 · Follow the buffers, including metadata', T(['Buffer / setting','Shape / meaning','Who writes → who reads'],[
        ['Xᵣ','[64,3072] BF16 in this teaching batch','Post-attention norm → router and dispatch'],
        ['topk_ids / α','[64,8] int32 IDs / normalized weights','Router → dispatch / combine'],
        ['expert_inputs','[capacityᵣ,3072] FP8 + scales','Dispatch → gate/up grouped GEMM'],
        ['row_offsets','Group prefix sums, uint32','Dispatch → scheduler, row-bounded quantizer'],
        ['expert_ids','Group slot → local stored expert index; unused slots may be invalid','Dispatch → grouped weight addressing'],
        ['src_info','Return address for each packed assignment: source rank, token, top-k slot','Dispatch saves it → combine uses it'],
        ['gate_up','[capacityᵣ,3072] BF16, [1536 gate | 1536 up]','GEMM 1 → activation/quantizer'],
        ['down_input','[capacityᵣ,1536] FP8 + new scales','Activation/quantizer → GEMM 2'],
        ['down_output','[capacityᵣ,3072] BF16','GEMM 2 → combine'],
        ['Yᵣ','[64,3072] BF16','Combine → residual add'],
        ['usage_stats (EP path)','CPU constant with configured receive bound and local expert-slot count','EP manager → host launch code; <b>not a measurement of actual routing</b>'],
    ]) + '<p>Capacity is allocated room. The actual live rows come from the GPU’s offsets. The host uses configured bounds; it need not read the routing counts back to CPU for every expert step.</p>' + R(('ep_manager','def _common_grouped_matmul_metadata('),('ep_manager','def ep_dispatch_all('),('quant_adapter','struct QuantizeDynamicScaledFloat8RowBounded')))
    body += S('moe-source-tree','06 · Connected GPU call tree · maps directly to §08', C('''
One decoder MoE execution
│
├─ ROUTER — §08.1
│  └─ {{router_adapter|struct Struct_moe_single_group_router|adapter.execute}}
│     └─ {{router_gpu|def single_group_router[|single_group_router}} [host launch]
│        └─ {{router_gpu|def single_group_router_kernel[|single_group_router_kernel}} [GPU]
│           ├─ one warp/token → load expert scores + selection bias
│           ├─ eight warp-wide winner rounds; preserve unbiased selected scores
│           └─ normalize → topk IDs + α
│
├─ DISPATCH — §08.2
│  └─ {{ep_adapter|struct DistributedEPDispatchFP8|DistributedEPDispatchFP8.execute}}
│     └─ {{ep_host|def ep_fused_dispatch_kernel_api[|ep_fused_dispatch_kernel_api}} [host/device group]
│        └─ {{ep_gpu|def dispatch_kernel[|dispatch_kernel}} [one launch per rank]
│           ├─ copy_and_send_tokens → FP8 packing / scales / destination ranks
│           ├─ monitor_and_signal_completion → peers know data is ready
│           ├─ wait_for_arrivals_and_compute_offsets → each expert's row range
│           └─ copy_received_tokens_to_output → packed expert rows + src_info
│
├─ GATE + UP GROUPED GEMM — §08.3; maths in §07
│  └─ {{gemm|def grouped_matmul_dynamic_scaled_fp8[|grouped_matmul_dynamic_scaled_fp8}}
│     └─ {{gemm|def grouped_matmul_sm100_blockwise_scaled_fp8_persistent[|SM100 persistent launcher}}
│        ├─ create TMA descriptors; choose stage count from shared-memory budget
│        └─ enqueue {{gemm|def blackwell_gmm_tma_umma_warp_specialized_blockwise_fp8_kernel[|Blackwell grouped GEMM entry}}
│           ├─ shared storage / mbarriers / TMEM + per-thread FP32 fragments
│           ├─ {{scheduler|def fetch_next_work(|TileScheduler.fetch_next_work}}
│           │  └─ choose expert + 64-row × 128-column tile; revisit until done
│           ├─ warp 5: {{gemm|def load_AB[|load_AB}} or load_AB_partial
│           │  └─ bring A[64,128], stored W[128,128] and A scales to a free slot
│           ├─ warp 6: {{sm100|def consumer_main_loop[|consumer_main_loop}}
│           │  └─ wait for stage → four K=32 MMA updates → K=128 result in TMEM
│           ├─ warps 0–3: {{gemm|def promote_accumulators[|promote_accumulators}}
│           │  └─ wait for MMA → load TMEM + scales → accumulate in FP32 registers
│           ├─ after 24 K chunks: {{gemm|def multi_stage_reg_epilogue[|multi_stage_reg_epilogue}}
│           │  └─ cast/store valid BF16 answers for this expert tile
│           └─ repeat scheduler work in the same launch; warp 4 is a reserved role slot
│
├─ ACTIVATION / FP8 — §08.4
│  └─ {{quant_adapter|struct QuantizeDynamicScaledFloat8RowBounded|row-bounded adapter}}
│     └─ {{quant_gpu|def quantize_dynamic_scaled_fp8[|quantize_dynamic_scaled_fp8}} [host]
│        └─ _QuantizeFp8Kernel [GPU]
│           ├─ input accessor: SiLU(gate) × up
│           ├─ find max-abs / scale per row's 128-value group
│           └─ write FP8 [capacity,1536] + scales, stopping at row_offsets[-1]
│
├─ DOWN GROUPED GEMM — §08.5
│  └─ same grouped GEMM chain, Wdown[32,3072,1536]
│     └─ 12 K chunks → BF16 down_output[capacity,3072]
│
└─ COMBINE — §08.6
   └─ {{ep_adapter|struct DistributedEPCombine|DistributedEPCombine.execute}}
      └─ {{ep_host|def ep_fused_combine_kernel_api[|ep_fused_combine_kernel_api}} [host/device group]
         └─ {{ep_gpu|def combine_kernel[|combine_kernel}} [GPU]
            ├─ src_info → send contributions home
            ├─ wait_for_all_arrivals → received buffers can be read
            └─ weighted reduction by α → original token order → residual
''') + '<nav aria-label="Matching launch explanations"><a href="#launch-router">08.1 Router</a><a href="#launch-dispatch">08.2 Dispatch</a><a href="#launch-gate-up">08.3 Gate/up</a><a href="#launch-activation">08.4 SwiGLU / FP8</a><a href="#launch-down">08.5 Down</a><a href="#launch-combine">08.6 Combine</a></nav>')
    chunks = '<p><b>Keep the same model example:</b> 512 tokens across 8 ranks, hidden size 3072, expert width 1536. Focus on expert 2’s gate/up GEMM and the token-5 row packed into that expert’s range.</p>'
    chunks += '<h3 id="chunks-output">07.1 · What output does one block work on?</h3>' + D('''
Expert 2's problem:
  X₂ [M₂,3072] @ Wgate_up₂.T [3072,3072] → C₂ [M₂,3072]

Selected SM100 configuration:
  block tile = [64,128,128] → BM=64, BN=128, BK=128
  output tile = 64 rows × 128 columns
  MMA shape = [64,128,32]

Output columns 0…1535: GATE     columns 1536…3071: UP
N tiles = 3072 / 128 = 24
M tiles per expert = ceil(Mₑ / 64), with expert-row boundary handling

For a tile covering local expert rows 0…63, columns 0…127:
  A = this expert's token rows, all 3072 features
  B = all 3072 features, these 128 output columns
  output = [64,128]; only valid routed rows are stored
''') + R(('gemm','comptime umma_shape:'),('gemm','comptime BM = MMA_M'),('gemm','comptime assert BK == 128'))
    chunks += '<h3 id="chunks-k">07.2 · Why process K in chunks?</h3>' + D('''
K=3072; BK=128 → 3072 / 128 = 24 input chunks

chunk  0: k=   0…127  → A[64,128] × B[128,128] → partial[64,128]
chunk  1: k= 128…255  → A[64,128] × B[128,128] → partial[64,128]
...
chunk 23: k=2944…3071 → A[64,128] × B[128,128] → partial[64,128]

One answer C₂[m,10]:
  Σⱼ₌₀²³ Σₖ₌₁₂₈ⱼ¹²⁸ⱼ⁺¹²⁷ X₂[m,k] × Wgate_up₂[10,k]

Each chunk contributes to the SAME output rectangle.
Chunks are added. They are not placed side by side in the output.
Each 128-feature chunk is four MMA steps of K=32.
''') + '<p>With block-scaled FP8, each chunk’s dot product must be multiplied by its corresponding activation and weight scales. Those scales can change for the next chunk. The epilogue accumulates the scaled chunks in FP32.</p>' + D('''
qA and qW are stored FP8 values; sA and sW are dequantization scales.

Cₑ[m,n] ≈ Σⱼ₌₀²³ sA[m,j] × sW[e,floor(n/128),j]
                         × Σᵤ₌₀¹²⁷ qA[m,128j+u] × qW[e,n,128j+u]

GATE/UP: 24 chunks × 128 terms = 3072 terms per output value
DOWN:    12 chunks × 128 terms = 1536 terms per output value
''') + R(('gemm','def promote_accumulators['),('sm100','def consumer_main_loop['))
    chunks += '<h3 id="warp-roles">07.3 · What do the seven warps actually do?</h3>' + T(['Warp(s)','Threads','Role in this grouped SM100 kernel'],[
        ['0–3','128 threads','Epilogue: fetch MMA results, apply scales, keep FP32 sums and store completed output tiles.'],
        ['4','32 threads','Reserved scheduler role slot in the shared role layout. This particular grouped kernel uses TileScheduler directly; it has no separate is_scheduler() worker branch.'],
        ['5','32 threads','Load producer: stage A, W and A scales with TMA or the partial-row helper.'],
        ['6','32 threads','MMA consumer: issue Tensor Core operations after the input stage is ready.'],
    ]) + D('''
One CTA / block: 7 × 32 = 224 threads

warp 5:  global A,W ──TMA / guarded loads──► shared input slots
                                                │ ready barrier
warp 6:                               Tensor Core MMA ──► TMEM
                                                             │ completion
warps 0–3:                          scales + TMEM ──► FP32 running sums
                                                             │ after all K
                                                  BF16 global output

warp 4: reserved slot; not a fourth team computing a quadrant.
''') + '<p>Unlike the Llama A100 walkthrough, there are no four independent 64×64 warp tiles here. Warps have different pipeline roles. The MMA warp cooperates with Tensor Core hardware; the four epilogue warps handle distributed result fragments. A thread carries multiple values, so 224 threads can produce thousands of output values over time.</p>' + R(('sm100','struct WarpRole'),('gemm','block_dim=(32 * 7)'),('gemm','var scheduler = TileScheduler['))
    chunks += '<h3 id="persistent-grid">07.4 · Grid blocks are workers; tiles are work</h3>' + D('''
Host grid: (B200.sm_count,1,1) = (148,1,1) at this source revision
Block:    (224,1,1)

One rank owns 32 experts. Illustrative Mₑ=16 for every local expert:
  tiles/expert = ceil(16/64) × (3072/128) = 1 × 24 = 24
  total logical tiles on rank = 32 × 24 = 768

148 launched blocks handle these 768 tiles over time:
  block b asks TileScheduler for global work b, b+148, b+296, ...
  scheduler maps each work item to expert + row tile + column tile

768 is not grid_dim.x. The launch stays at 148 blocks.
The 16-row distribution is illustrative; real Mₑ comes from routing offsets.
''') + '<p>The source launch uses the B200 target record explicitly. This describes the code path, not a measured launch or proof of achieved occupancy. Descriptor alignment failure selects a reference fallback; different encodings/targets can take different routes.</p>' + R(('gemm','var grid_dim = ('),('target','comptime B200 ='),('scheduler','def fetch_next_work('))
    chunks += '<h3 id="pipeline-slots">07.5 · Shared slots, external_memory and synchronization</h3>' + D('''
Host launcher sets shared_mem_bytes=smem_size for each block.
GPU external_memory(..., address_space=.SHARED) obtains that block's base pointer.
Views divide this one allocation into A slots, W slots, scales and barriers.

One input stage for BM=64, BN=128, BK=128, FP8:
  A: 64×128×1 byte   =  8192 bytes
  W: 128×128×1 byte  = 16384 bytes
  total inputs      = 24576 bytes = 24 KiB
  + A scales + pipeline barriers

S = floor(remaining shared budget / per-stage bytes)
remaining budget excludes output staging, other barriers and bookkeeping.
S is chosen by this launcher. Do not carry over Llama's four BF16 stages.

chunk j uses stage j mod S, with a phase counter when the stages wrap:
  FREE → LOAD IN FLIGHT → READY → MMA / SCALE READERS → FREE
           producer              consumers
stage 0: chunk 0 ── fully consumed ── chunk S ── fully consumed ── chunk 2S
''') + '<p>The producer waits before reusing a stage. MMA waits before reading it. Epilogue warps also need that stage’s A scales, so reuse is released only after the required consumers finish. Separate completion barriers protect MMA results in TMEM. A host enqueue return does not replace any of these waits.</p>' + R(('gemm','var base_ptr_smem = external_memory['),('gemm','comptime max_pipeline_stages:'),('pipeline','struct ProducerConsumerPipeline')) + \
        W('Shared storage versus thread-private sums', '<p>All threads in the block refer to the same shared-stage region. The epilogue’s <code>stack_allocation[..., address_space=.LOCAL]</code> holds each thread’s own fragments of the running sums. It is not another copy of the shared expert matrix. TMEM is separate tensor-memory storage for MMA results on this architecture.</p>' + R(('gemm','var c_upper_main_tile = stack_allocation[')))
    body += S('moe-chunks-warps','07 · Q&A: chunks, warp roles and final expert answers',chunks,True)

    launches = '<p><b>One MoE is several dependent operations.</b> Router projection, top-k routing, communication, expert matmuls, activation/quantization and combine each have different work. This section describes the selected FP8 branch, not an exact measured count of all compiled launches.</p>'
    launches += D('''
HOST / runtime            GPU r                 PEER GPUs
  model.execute             │                        │
  router projection ───────► logits                  │
  routing launch ──────────► IDs + α                  │
  dispatch group ──────────► pack / send ◄────────────┤
                            │ packed expert rows     │
  grouped GEMM 1 ──────────► gate/up                  │
  activation/quantizer ────► down-input FP8           │
  grouped GEMM 2 ──────────► expert output             │
  combine group ──────────► send back ◄───────────────┤
                            │ α-weighted sum          │
  dependent residual ─────► h + Y                     │

All ranks participate in dispatch/combine; one multi-device graph op
expands to device-side work on the participating ranks.
''')
    launches += '<h3 id="launch-router">08.1 · Router: one warp selects eight experts for one token</h3>' + R(('router','def _gate_logits('),('router_adapter','struct Struct_moe_single_group_router'),('router_gpu','def single_group_router_kernel[')) + T(['IN','WORK','OUT'],[
        ['Xᵣ[64,3072], router W[256,3072]','Router projection computes 64×256 logits. This is a matmul preceding top-k routing.','logits[64,256]'],
        ['Score accessor + bias[256]','One warp reads 256 scores, ranks corrected keys, selects eight, normalizes original scores.','IDs[64,8] + α[64,8]'],
    ]) + D('''
64 tokens/rank → ceil(64/4)=16 routing blocks, 128 threads/block
block 1 handles tokens 4,5,6,7; warp 1 of that block handles token 5.

For E=256: lane l reads two vectors of four experts:
  experts 4l…4l+3 and 128+4l…131+4l
32 lanes × 8 scores/lane = 256 expert scores for that token.

Maintain two pieces of information:
  selection key = sigmoid score + bias
  mixture numerator = original sigmoid score

Eight winner rounds → [2,35,68,101,134,167,200,233] in the example.
Normalize their original scores (sum=4.4) → α.
''') + '<p>Helpers for loads, warp reductions and writes execute inside this submitted router kernel. They are not separate launches for each expert. The registered score input permits accessor fusion; no full MiniMax compilation was run to measure its final fusion.</p>'
    launches += '<h3 id="launch-dispatch">08.2 · Dispatch: move token data to expert owners</h3>' + R(('ep_adapter','struct DistributedEPDispatchFP8'),('ep_host','def ep_fused_dispatch_kernel_api['),('ep_gpu','def dispatch_kernel[')) + D('''
Token 5 starts on rank 0; selected expert 35 lives on rank 1.
  source vector X₀[5,:] [3072] BF16
      ↓ blockwise FP8 package: 24 feature groups × 128
  values[3072] FP8 + scales[24] + routing/source metadata
      ↓ peer send / completion protocol
  rank 1 groups this assignment under its local expert 3 (= global 35)
      ↓
  expert_inputs[packed_row,:], offsets, local expert_ids, src_info

src_info tells combine: destination rank 0, token 5, top-k slot 1.
The 3072 coordinates remain in order; the TOKEN ROW is regrouped.
''') + '<p>Some blocks send token payloads; others publish completion or wait for received rows and build offsets. The kernel uses communication counters and readiness protocols across devices. A block-local barrier alone cannot synchronize eight GPUs.</p>' + \
        W('What buffers and launch dimensions does dispatch use?', '<p>The selected NVIDIA wrapper uses the device target’s SM count for the grid and its maximum thread-block size for the block. This is a communication kernel, so it does not use the grouped GEMM’s 224-thread layout. Send/receive buffers and counters come from EP initialization; no expert Weight object is sent with the token.</p>' + R(('ep_host','comptime fused_dispatch = dispatch_kernel['),('ep_manager','def fetch_buffers(')))
    launches += '<h3 id="launch-gate-up">08.3 · Grouped gate/up GEMM: every local expert, one launch</h3>' + R(('kernels_py','def grouped_dynamic_scaled_fp8_matmul('),('gemm_adapter','struct Struct_grouped_matmul_dynamic_scaled_fp8'),('gemm','def grouped_matmul_sm100_blockwise_scaled_fp8_persistent[')) + T(['Host step','Purpose'],[
        ['Validate layout/dtypes','FP8 inputs and weights, transpose_b=True, 1×128 activation scales, 128×128 weight scales.'],
        ['Read configured bounds','Host receives expert-slot count and receive bound; actual group row ranges stay on GPU.'],
        ['Check A-scale stride','If capacity × sizeof(scale) is not 16-byte aligned, use the reference grouped FP8 fallback.'],
        ['Build descriptors','TMA describes how global A, W, output and A-scale tiles are addressed. Reshaping [localE,N,K] for descriptors does not mix expert weights.'],
        ['Choose stage count','Budget shared input stages after output staging, scales and barrier storage.'],
        ['Enqueue','grid=(148,1,1), block=(224,1,1) in this B200-specific source path. One persistent entry visits many expert tiles.'],
    ]) + D('''
GPU block b
  TileScheduler → expert 2, token-row tile m, output-column tile n
    │
    ├─ load producer: for j=0…23
    │    wait until slot j%S is reusable
    │    stage A[64,128], W[128,128], A scales
    │    publish ready
    │
    ├─ MMA consumer: wait for j's inputs
    │    four K=32 MMA steps → one K=128 partial in TMEM
    │    publish MMA completion
    │
    └─ epilogue consumers: wait for MMA + read corresponding scales
         partial × sA × sW → ADD to private FP32 result fragments
         after 24 chunks → store this expert tile's BF16 answers
         scheduler chooses another tile; same kernel launch continues

OUT: gate_up [capacity,3072] = [gate features | up features]
''') + W('Follow token 5 to one gate value', '<p>Suppose token 5 is packed at row 1 in expert 2’s group. Gate coordinate 10 is <code>Σₖ X₂[1,k]×Wgate₂[10,k]</code>. It gets 128 terms from each of 24 chunks. Routing weight α has not been applied yet. All valid rows in this expert group use the same Wgate₂.</p>') + \
        W('What happens with short expert groups?', '<p>A 64-row work tile may contain fewer than 64 valid expert rows. The loading path checks whether the full TMA region is usable and otherwise uses <code>load_AB_partial</code>. The output epilogue uses the expert’s end row to guard stores. A tiny Mₑ does not authorize writing past the expert group.</p>' + R(('gemm','def load_AB_partial['),('gemm','def multi_stage_reg_epilogue[')))
    launches += '<h3 id="launch-activation">08.4 · SwiGLU + dynamic FP8 quantization</h3>' + R(('strategy','def fused_silu_quantize('),('quant_adapter','struct QuantizeDynamicScaledFloat8RowBounded'),('quant_gpu','def quantize_dynamic_scaled_fp8[')) + D('''
gate_up[r,:] [3072]
    ├─ gate = gate_up[r,0:1536]
    └─ up   = gate_up[r,1536:3072]

For i=0…1535:
  h[r,i] = SiLU(gate[r,i]) × up[r,i]

Each group of 128 h-values:
  max absolute value → scale → FP8 quantized values
  store down_input_fp8[r,group] + scale[r,group]

12 groups per row = 1536 / 128
GPU reads row_offsets[-1] to bound the live row range.
Unused receive-buffer capacity is not treated as extra tokens.
''') + '<p>The Fp8Strategy source builds activation maths feeding the row-bounded quantizer; its adapter supports a fused input reader. The intended fused kernel computes the activation while reading its input. We have not captured emitted MiniMax IR to count any additional compiler-generated kernels.</p>' + \
        W('Launch maths for the ordinary blockwise path', '<p>For group_size=128, SIMD width=16: eight lanes cover one group; a 32-lane warp packs four row groups. Four warps give 128 threads and up to 16 rows per block at a fixed feature-group coordinate. The grid’s y dimension is 12 groups; x is bounded from capacity and capped by the target, then the kernel grid-strides to the device row limit.</p>' + R(('quant_gpu','comptime groups_per_warp ='),('quant_gpu','grid_dim=(grid_rows, num_groups, 1)')))
    launches += '<h3 id="launch-down">08.5 · Down grouped GEMM: expert width back to hidden width</h3>' + D('''
Hₑ [Mₑ,1536] FP8 @ Wdownₑ.T [1536,3072] FP8 → Fₑ [Mₑ,3072] BF16

N=3072 → 24 column tiles
K=1536 → 12 chunks of 128, each with 4 MMA steps of K=32
Same offsets / expert IDs → same assignment rows as gate/up

This down_output still contains ONE row per token–expert assignment.
It is not yet the source token's weighted MoE result.
''') + R(('moe_fp8','down_inputs = (down_in, silu_scales) + expert_inputs[2:]'),('moe','def down_proj('),('gemm','def grouped_matmul_dynamic_scaled_fp8['))
    launches += '<h3 id="launch-combine">08.6 · Combine: send home, weight, sum and restore order</h3>' + R(('ep_adapter','struct DistributedEPCombine'),('ep_host','def ep_fused_combine_kernel_api['),('ep_gpu','def combine_kernel[')) + D('''
expert rank                 source rank 0 / token 5
   e2 output ─────────────► slot 0 [3072] × α[5,0]
   e35 output ────────────► slot 1 [3072] × α[5,1]
   ...                                            ADD coordinate-wise
   e233 output ───────────► slot 7 [3072] × α[5,7]
                                                       │
                                                       ▼
                                                 Y₀[5,:] [3072]

For coordinate 10 in the concept example:
  (0.9×10 + 0.8×20 + … + 0.2×80) / 4.4 = 35.454545…

One weighted answer per coordinate. No concatenation of eight expert vectors.
Then h₀[5,:] + Y₀[5,:] → next decoder block.
''') + '<p>The adapter passes an output callback and a routing-weight callback. The GPU combine kernel waits for arrivals and reduces the returned expert rows. The source token order and top-k slot metadata are essential: a correct expert answer combined with another token’s α would be wrong.</p>'
    launches += '<h3 id="launch-dependencies">08.7 · Three different kinds of waiting</h3>' + T(['Scope','What it protects','Example'],[
        ['Within one GEMM block','Shared slots and TMEM results are not reused too early','Load ready → MMA complete → epilogue has read scales/results → slot released'],
        ['Across GPU ranks','Incoming payload and completion counters agree','Dispatch/combine peer protocol; readers wait before consuming received token data'],
        ['Across operations','The next kernel reads completed outputs','Gate/up → activation → down → combine → residual, ordered by runtime/device dependencies'],
    ]) + '<p>PDL launch attributes permit eligible overlap, but dependencies still apply. These helper functions are part of their containing kernel; a helper call is not automatically another enqueue.</p>' + R(('pipeline','struct ProducerConsumerPipeline'),('ep_gpu','def dispatch_kernel['),('ep_gpu','def combine_kernel['))
    body += S('moe-enqueued-kernels','08 · Q&A: what does each submitted kernel do?',launches,True)
    body += S('alternate-paths','09 · Which branches can change this story?', T(['Condition','Different route'],[
        ['No EP manager','Local routing/grouping and local expert compute; no cross-device EP dispatch/combine.'],
        ['TP attention + EP','Attention heads and norm statistics follow a different collective path; expert dispatch remains a distinct stage.'],
        ['NVFP4 / MXFP4','Different packing, scales and guarded fused FFN/communication implementations. They are not this FP8 trace.'],
        ['Other GPU target','Grouped dispatcher has target-specific routes. The described persistent entry is the SM100 branch.'],
        ['Misaligned activation scale stride','The persistent FP8 host wrapper falls back to a reference grouped implementation.'],
        ['Optional EPLB','Logical expert IDs may be remapped to physical replicas; contiguous ownership diagram no longer suffices.'],
    ]) + R(('gemm','def grouped_matmul_dynamic_scaled_fp8['),('ep_forward','def _ep_forward('),('moe_fp8','def _local_ep_compute(')))
    body += '<p><a href="moe.html#moe-call-stack">Return to §00 full lifecycle tree</a> · <a href="moe_concept.html#moe-explorer">Replay one token’s routing and combination</a></p>'
    return body


def pages():
    return [
        ('architecture.html','MiniMax M2.7 · from decoder to experts','MoE first, then the actual MAX Serve path. Same teaching structure as the Llama call trees.',architecture()),
        ('kernels/moe_concept.html','Mixture of Experts · learn the maths first','Follow one token vector through selection, eight expert FFNs and one weighted output.',concept()),
        ('kernels/moe.html','MoE · 00 call stack','Model load → graph trace → compile/init → router → dispatch → experts → combine.',call_stack()),
        ('kernels/moe_algo_py_mojo.html','MoE · Python ↔ Mojo algorithm','Full-size MiniMax examples, buffer watches, chunks/warp roles and every GPU launch.',algorithm()),
    ]
