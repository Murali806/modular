<!-- section:intro -->

One connected tree follows model setup, graph construction, compilation, initialization, request staging, compiled execution and host response. The detailed call subtrees are joined under their common callers. A **Comment** opens a diagram, watch table or worked example at that call; closing comments leaves the complete call tree visible.

A source arrow opens the implementation in another tab. At queue, compiler and GPU boundaries, follow the stated dependency or handoff. For example, `ctx.enqueue_function` submits device work; its return does not mean that the device stores have completed.

<div class="legend" aria-label="Highlight meanings">
<span><mark class="hl-graph">GRAPH</mark> symbolic tensors</span>
<span><mark class="hl-compiler">COMPILER</mark> rewrites / shapes / ABI</span>
<span><mark class="hl-memory">MEMORY</mark> owner / allocation / transfer</span>
<span><mark class="hl-launch">LAUNCH</mark> submitted function / device body</span>
<span><mark class="hl-sync">SYNC</mark> dependency / barrier / readiness</span>
<span><mark class="hl-result">RESULT</mark> store / readback</span>
</div>

<pre class="diagram">
HOST · once per loaded model                     HOST · each request / batch
checkpoint → model objects → symbolic graph       text → IDs / offsets / KV metadata
                           │                                           │
                           ▼                                           │
                compiler → MEF → INIT resources                         │
                           └─────────────────┬─────────────────────────┘
                                             ▼
                            AsyncRT / MEF host work → device launches
                                             ▼
GPU · input IDs → embedding → [decoder block × 32] → last row → norm → logits
                                  │                                       │
                                  └─ update / read persistent KV          ▼
GPU · sampling → next token ID → device-to-host copy → HOST · text response
</pre>

Scope: one-device BF16 Llama 2 7B; `T=512`, `D=4096`, 32 heads, head dimension 128, FFN width 11008, vocabulary 32000. Where a kernel configuration is illustrative, it is labelled. SOURCE diagrams explain code and data; they are not measured GPU timelines. **Rows 06–07 share the fused RoPE/store operation; rows 08–10 share the selected attention operation; rows 14–15 can share one matmul.**

<!-- section:objects -->

<p class="takeaway"><b>A layer object describes a computation and owns weight declarations.</b> Calling it during tracing records graph operations. The compiled model later runs those operations using concrete buffers. The name <code>model</code> alone does not identify which of these objects you are looking at.</p>

<h3>1 · Three objects that can be called “model”</h3>

<pre class="tree">
Python serving / orchestration
TextGenerationPipeline
└─ self._pipeline_model → Llama3Model instance (inherits LlamaModelBase)
   ├─ self.state_dict → normalized checkpoint-name → loaded weight data
   ├─ graph_specs() → _single_device_spec(model_config)
   │  ├─ single_model = Llama3(model_config)       ← Python layer hierarchy
   │  ├─ _load_weights(single_model, self.state_dict)
   │  └─ GraphSpec(module=single_model, name="llama3", input_types=...,
   │               weights=single_model.state_dict())
   │     ├─ trace() → call the Python modules with symbolic inputs
   │     └─ weights_registry() → concrete named values used for INIT binding
   └─ self.model = self.load_model(session)      ← initialized engine Model
      └─ self.model.execute(*model_inputs.buffers)
         Runs the compiled decoder with this batch's real buffers.

Hugging Face configuration: architecture name "LlamaForCausalLM"
└─ MAX architecture registration selects Llama3Model for this family.
   The Python Llama3 class is shared implementation code configured here for Llama 2 7B.
</pre>

SOURCE · [[arch|name="LlamaForCausalLM"|architecture registration]] · [[model|single_model = Llama3(model_config)|Python model construction]] · [[model|self.model = self.load_model(session)|compiled model attribute]] · [[spec|def weights_registry(|GraphSpec's named values]].

<h3>2 · The layer hierarchy · expand decoder block 7</h3>

<pre class="tree">
single_model: Llama3 (inherits Transformer)
│
├─ config: Llama3Config
│  hidden_size=4096; num_hidden_layers=32; heads=KV_heads=32; head_dim=128
│  intermediate_size=11008; vocab_size=32000; one device; BF16 example
├─ embed_tokens: Embedding
│  └─ weight: Weight[32000,4096] → token ID selects one row
├─ layers: LayerList                         ← 32 separate TransformerBlock objects
│  └─ layers[7]: TransformerBlock            ← eighth block, zero-based index
│     ├─ input_layernorm: RMSNorm
│     │  ├─ weight: Weight[4096]              ← this site's gamma declaration
│     │  └─ eps, weight_offset, multiply_before_cast → scalar settings
│     ├─ self_attn: AttentionWithRope
│     │  ├─ n_heads=32; num_key_value_heads=32; hidden_size=4096
│     │  ├─ kv_params → head/cache metadata; scale=1/sqrt(128); mask_variant
│     │  ├─ rope → shared rotary-embedding object; freqs supplied to __call__
│     │  ├─ qkv_proj: StackedLinear
│     │  │  ├─ _names=[q_proj,k_proj,v_proj]; _stacked=False in this checkpoint path
│     │  │  ├─ q_proj: Linear → weight: Weight[4096,4096]
│     │  │  ├─ k_proj: Linear → weight: Weight[4096,4096]
│     │  │  └─ v_proj: Linear → weight: Weight[4096,4096]
│     │  └─ o_proj: Linear → weight: Weight[4096,4096]
│     ├─ post_attention_layernorm: RMSNorm
│     │  └─ weight: Weight[4096]              ← separate object and separate gamma
│     └─ mlp: MLP
│        ├─ gate_proj: Linear → weight: Weight[11008,4096]
│        ├─ up_proj: Linear   → weight: Weight[11008,4096]
│        └─ down_proj: Linear → weight: Weight[4096,11008]
├─ norm: RMSNorm → weight: Weight[4096]       ← final site's separate gamma
├─ lm_head: Linear → weight: Weight[32000,4096] (untied in this example)
├─ rope → same rotary object supplied when constructing the attention objects
└─ kv_params, return_logits, dim, n_heads, other scalar/configuration attributes

create_norm() is called twice per block and once for the final norm.
Each call constructs another RMSNorm object; their gamma declarations are distinct.
</pre>

SOURCE · [[llama|layers = [|construct the blocks]] · [[transformer|self.layers = LayerList(layers)|attach the Transformer children]] · [[attention|self.qkv_proj = StackedLinear(|attach the attention children]] · [[linear|class MLP(|MLP children]]. `config.stacked_qkv` is finalized from the loaded checkpoint names; if it is true, `qkv_proj` declares one joined weight `[12288,4096]` instead. See [[config|self.stacked_qkv = (|checkpoint-dependent setting]] and the joined QKV branch of this tree.

<h3>3 · What does <code>self</code> refer to at each call?</h3>

<pre class="tree">
single_model(...)                         self = the Llama3 / Transformer object
└─ self._process_hidden_states(h,...)
   └─ layer = self.layers[7]; layer(...)
      └─ TransformerBlock.__call__(...)   self = block7
         ├─ self.input_layernorm(h)       self = block7's first RMSNorm inside its call
         │  └─ ops.rms_norm(h, self.weight, self.eps, ...) → symbolic normalized X
         └─ self.self_attn(..., X, ...)   self = block7's AttentionWithRope in that call
            ├─ self.qkv_proj(X)          self = its StackedLinear inside its call
            │  ├─ self.stacked_weight → child declarations joined as graph operands
            │  └─ linear(X, w) → ops.matmul(X, w.T)
            ├─ RoPE / KV / attention graph calls
            └─ self.o_proj(attn_out)     self = its output Linear inside its call

Returning from a child call restores the caller's own self binding.
X, qkv and attn_out are local TensorValue results, not new child Modules.
</pre>

| Method / expression | Object referred to by `self` | Important attribute or result |
|---|---|---|
| `LlamaModelBase.execute(...)` | Pipeline-model wrapper | `self.model` is the compiled engine Model |
| `Transformer.__call__(...)` | Python Llama3 object | `self.embed_tokens`, `self.layers`, `self.norm`, `self.lm_head` |
| `TransformerBlock.__call__(...)` | One decoder block | Its attention, MLP and two norm objects |
| `AttentionWithRope.__call__(...)` | That block's attention | `self.qkv_proj`, `self.o_proj`, head/cache settings |
| `StackedLinear.__call__(...)` | The QKV container | `_names`, `_stacked`, child Weight declarations |
| `RMSNorm.__call__(...)` | One particular norm | `self.weight`, `self.eps`, `self.weight_offset` |
| `Graph.add_weight(...)` | Active graph builder | `self._weights`, `_graph_body`, `device_chains` |

SOURCE · [[transformer|self.self_attn = attention|block attributes]] · [[attention|qkv = self.qkv_proj(x)|attention call]] · [[norm|def __call__(|norm call]]. The Mojo adapter receives typed tensor views and scalar parameters; the Python objects in this table are not passed to GPU threads.

<h3>4 · Declarations, loaded values and graph references</h3>

| Structure | Holds | Example / purpose |
|---|---|---|
| `Module._sublayers` | Attribute names → child Module objects | A block records `self_attn`, `mlp`, and both norm children |
| `Module._layer_weights` | Weight names → Weight declarations owned by that module | A Linear records its weight's dtype, shape, device and name |
| `Module._weight_values` | Full weight names → concrete loaded values | `load_state_dict` associates data with matching declarations |
| `Module._shared_weights` | Shared Weight declarations | Used when model settings intentionally tie weights |
| `GraphSpec.weights` / `weights_registry()` | Full names → concrete DLPack-compatible values | External tensor values supplied when loading the compiled graph |
| `Graph._weights` | Name → `_GraphWeight(weight, weight_tensor)` | Declaration + symbolic tensor reference; deduplicates repeated uses |

<pre class="diagram">
Object attribute path:
single_model.layers[7].self_attn.qkv_proj.q_proj.weight
                                 │          │
                            container     Linear's Weight

Unstacked registry key:
layers.7.self_attn.q_proj.weight
       └─ qkv_proj container name is omitted by _omit_module_attr_name

Declaration              Loaded value                  Symbolic use
Weight(name,shape,...)    state_dict[name] → Buffer     mo.constant_external(name)
         │                      │                              │
         └─ graph._weights[name] stores declaration + IR value ┘
                                │
                  INIT resolves name → loaded Buffer
                                │
                  placement/copy → GPU tensor view → kernel operands
</pre>

SOURCE · [[nn_layer|def __setattr__(|Module attribute registration]] · [[nn_layer|self._weight_values[full_weight_name] = data|associate loaded values]] · [[graph|self._weights[weight.name] =|symbolic graph cache]]. A layer may declare many weights stored across checkpoint shards; neither the layer object nor its Weight declaration is a shard-file handle. See the checkpoint-loading calls in the shared setup branch for host mapping and buffer lifetime.

<h3>5 · Inside the Graph object</h3>

<pre class="tree">
Graph(name="llama3", forward=..., input_types=...)
│
├─ _module: builtin.ModuleOp               ← MLIR container
│  └─ _mlir_op: graph operation
│     └─ region → first block = _graph_body
│        ├─ block arguments → graph.inputs (typed Value / TensorValue wrappers)
│        │  tokens[T], offsets[B+1], KV buffer leaves and other controls
│        ├─ mo.constant_external(name) → symbolic weight result
│        ├─ transfer / gather / norm / matmul / custom RoPE / attention / MLP ops
│        └─ graph outputs → declared logits / configured returned values
├─ _current_block → insertion block used while tracing
├─ _params → ordered symbolic dimension names, e.g. T
├─ _weights → name-to-declaration/symbolic-tensor cache
├─ _kernel_library → implementation declarations known to the graph
├─ device_chains → per-device side-effect dependency values
│  └─ custom mutable KV op consumes old chain and returns the next chain
└─ _always_ready_chain → root for operations safe without per-device sequencing
   Host→device staging can depend on this root while its consumers depend on its result.

Graph.current → this active graph inside the tracing context.
A TensorValue wraps an IR result or block argument and has a type/shape/device.
Concrete activation bytes will be supplied/produced later by execution.
</pre>

SOURCE · [[graph|self._module = (|module/graph construction]] · [[graph|self._weights = {}|graph-owned bookkeeping]] · [[graph|self._always_ready_chain = _ChainValue(|initial chain]]. `input_types` declare argument contracts; they do not allocate the token or KV payload. The compiler branch shows how these operations become accessors, typed implementation calls, buffers and dependencies.

<h3>6 · Object tree versus tensor dependencies · one decoder block</h3>

<pre class="diagram">
OBJECT TREE                              GRAPH DATAFLOW
block7                                   x [T,4096]
├─ input_layernorm                        ├───────────────────────────┐
├─ self_attn                              ▼                           │ residual x
├─ post_attention_layernorm              RMSNorm → QKV → RoPE/KV      │
└─ mlp                                             → attention → WO  │
                                                     │              │
                                                     └──── add ◄────┘
                                                           │ h
                                         ┌─────────────────┴─────────┐
                                         ▼                           │ residual h
                                        RMSNorm → gate/up → SiLU×up  │
                                                        → Wdown      │
                                                           └─ add ◄──┘
                                                               │
                                                      next block input

The Module tree describes ownership. The graph records producer/consumer edges.
Two edges can reuse one result; retaining x or h does not imply copying its matrix.
The compiler decides legal buffer reuse, aliases, fusion and lifetimes.
</pre>

SOURCE · [[transformer|h = x + attn_out|attention residual]] · [[transformer|return h + mlp|FFN residual]]. In the GEX diagrams, read tensor edges as typed values, chain edges as dependencies, and runtime buffer edges as storage references. Keep these meanings separate while following the compiler and runtime branches.

<!-- section:setup -->

<p class="takeaway"><b>Follow the owner separately from the view.</b> A checkpoint mapping owns/retains host bytes; a Weight declares a named tensor; a TensorValue represents graph IR; runtime tensor views carry pointers, shapes and strides.</p>

<pre class="tree">
SETUP · host objects and named buffers
│
├─ TextGenerationPipeline → pipeline_model(...) → LlamaModelBase.load_model(...)
│  ├─ checkpoint loader opens the model's weight files
│  │  └─ safetensors / selected mmap path → typed host view → Buffer
│  │     WQ_host.shape=[4096,4096], BF16 → 32 MiB of payload.
│  │     K and V have separate names/views; joined QKV payload is 96 MiB.
│  │     Dtype conversion / quantization / layout preparation can create new storage.
│  ├─ normalized state_dict maps checkpoint names to loaded weight data
│  │  └─ [[nn_layer|self._weight_values|Module stores the concrete named weight values]]
│  │     Layer objects and Weight declarations are not file handles.
│  └─ Llama3(config) constructs embedding, 32 blocks, final norm and untied lm_head
│     ├─ input_layernorm.gamma[4096] and post_attention_layernorm.gamma[4096] differ
│     ├─ qkv_proj children declare WQ/WK/WV; MLP declares gate/up/down weights
│     └─ each declaration has name, dtype, dimensions, target device and alignment
│
├─ GRAPH PREPARE · forward(symbolic inputs)
│  ├─ tokens[T], offsets[B+1], KV leaves and host controls become typed placeholders
│  ├─ [[graph|def add_weight(|Graph.add_weight]] registers mo.constant_external(name)
│  │  ├─ graph._weights caches the declaration and symbolic tensor for that name
│  │  ├─ .to(GPU(0)) → ops.transfer_to records a CPU→GPU transfer if needed
│  │  └─ no learned array is pasted into the graph; no token dot product runs here
│  └─ forward records embedding → norm → QKV → RoPE/KV → attention → FFN → logits
│     shapes such as [T,4096] are symbolic contracts; T=512 is this run's example
│
└─ COMPILED INIT · bind names to storage
   ├─ GraphSpec weights[name] / model registry resolves external references
   ├─ compiled init establishes device contexts and persistent model resources
   ├─ eligible weight placement / concat preparation is moved out of execution
   └─ runtime allocates/reuses device storage and submits required copies
      The graph says WHAT must be placed; INIT/driver work performs the move.
      Never infer a fresh cuda allocation from every Buffer or TileTensor view.
</pre>

SOURCE · [[weights_safetensors|class SafetensorWeights|safetensors loader]] · [[graph_weight|class Weight|Weight declaration]] · [[graph|def add_weight(|external reference and placement]] · [[mef|ExecutableModel::execute(|retained model resources]]. The connected tree includes the detailed embedding/QKV loader, compiler and initialization callers at their shared lifecycle positions.

<pre class="diagram">
checkpoint storage     Python/runtime names           compiler IR             GPU view
mapped host pages ──► Buffer / WeightData ──► state_dict[name] ──► external(name)
                                                   │                        │
                                              registry at INIT ◄────────────┘
                                                   │ allocation/copy plan
                                                   ▼
                                         device buffer ──► pointer + shape + stride
                                                           │
                                     MatmulGPU / Gather / RMSNorm adapters
                                                           │
                                               selected kernel arguments
</pre>

<!-- section:compiler -->

<p class="takeaway"><b>The compiler changes representations.</b> Shapes describe the same mathematical result across stages; new IR handles, accessor bodies and runtime buffers serve different jobs. Use the GEX deck's operation → access → call → buffer progression.</p>

<pre class="tree">
COMPILE · [[spec|compiled = session.compile_reusing_mefs(|GraphSpec → session.compile_reusing_mefs]]
│
├─ FRONTEND ENTRY · [[engine|def compile_async(|compile_async]]
│  ├─ retain expected weight metadata; import/seed registered Mojo declarations
│  ├─ native compilation works on its owned graph representation
│  ├─ a compatible full-model MEF cache hit can skip the lowering below
│  └─ cache miss → [[frontend|MOFContext::compileToBinary|compileToBinary]] → graph pass pipeline
│
├─ RMO → MO · [[compiler|createLegalizeRMOOps|LegalizeRMOOps]]
│  ├─ RMO expresses flexible rank/broadcast/reshape forms
│  ├─ specialize/legalize them into supported MO contracts
│  └─ 2D projection: rmo.matmul(X, WT) → mo.matmul(X, WT)
│     Before: %c_old : [T,12288]     After: %c_new : [T,12288]
│     replaceAllUsesWith reconnects consumers; it does not copy C's numerical data.
│
├─ MO · tensor semantics / symbolic dimensions / device contracts
│  ├─ canonicalization + CSE remove redundant expressions
│  ├─ shape inference / symbolic optimization propagate dimensions
│  │  T may stay dynamic; WQ[4096,4096] fixes contraction/output dimensions
│  │  concat axis0: [4096,4096] × 3 → [12288,4096]
│  │  matmul: [T,4096] × [4096,12288] → [T,12288]
│  ├─ fallback shape functions / shape packing handle applicable dynamic contracts
│  ├─ infer layouts, validate devices, apply enabled pattern rewrites
│  │  Example: eligible residual + RMSNorm → fused two-output norm operation
│  │  Direct custom attention is already a fused algorithm at the Python boundary.
│  ├─ hoist stable parameter expressions; remove unused operations
│  └─ [[compiler|createMarkStableTensorsPass|mark stable tensors]] → [[compiler|createMOToMAP|MOToMAP]]
│
├─ MAP · explicit accesses and fusion regions
│  ├─ elementwise op → foreach coordinates + loads + scalar/SIMD body + stores
│  │  Z[t,f] = silu(G[t,f]) * U[t,f] becomes access + arithmetic at (t,f)
│  ├─ transpose/slice/reshape may become index functions or strided views
│  │  WT is a logical transposed operand; it need not be a standalone transposed copy
│  ├─ [[compiler|MAP::createFuseKernels|FuseKernels]] composes eligible producers/consumers
│  │  A fused output accessor can apply arithmetic before the final store.
│  │  This MatmulGPU ABI has plain A/B input tensors and a fused output contract.
│  │  Legal fusion depends on use counts, access patterns, aliasing and ABI support.
│  ├─ outline structured kernel bodies; simplify / hoist eligible view indexing
│  └─ [[compiler|MAP::createMAPToMOGG|MAPToMOGG]] lowers access/call regions
│
├─ MOGG · typed calls / outlined routines / ABI conformance
│  ├─ select registered implementation and its compile-time parameters
│  │  dtype, static dimensions, transpose flags, mask, target and callback signatures
│  ├─ [[compiler|createConformCallOperands|ConformCallOperands]] matches tensor/scalar/context operands
│  ├─ [[compiler|createOutlineRoutines|OutlineRoutines]] gives routines callable boundaries
│  └─ input/output accessors retain pointers, dimensions, strides and captured operands
│     No Python RMSNorm, AttentionWithRope or MLP object crosses into a GPU kernel.
│
├─ MGP · destination buffers, shapes, devices, dependencies and lifetimes
│  ├─ [[compiler|createMOGGToMGP|MOGGToMGP]] forms model init/execute and runtime resources
│  ├─ materialize runtime dimensions and required shape assertions
│  ├─ createOutputStorage / buffer allocation operations make storage explicit
│  │  kernel calls receive an output destination; mathematical results do not imply fresh buffers
│  ├─ chains order mutable cache writes, dependent reads, transfers and other side effects
│  ├─ [[compiler|createExecInvariantCodeMotionPass|ExecInvariantCodeMotion]] moves eligible stable work to INIT
│  ├─ concat-in-place, simple buffer reuse and dynamic memory planning examine lifetimes
│  │  reuse is allowed after the required last use, while preserving aliases/dependencies
│  ├─ defer allocations / simplify chains / verify model arguments
│  ├─ optional device-graph planning is a separate configured path
│  └─ sequence fusion / async outlining / resource handling → emission-ready host routines
│
├─ MOJO + MACHINE CODE · [[compiler|createEmitMojo|EmitMojo]] → [[compiler|createJitCompileKernels|JitCompileKernels]]
│  ├─ generated host wrapper unwraps runtime values, builds typed views and calls adapters
│  ├─ adapter dispatch specializes the selected numerical implementation
│  ├─ host object code and accelerator image are different compiled resources
│  └─ driver later resolves/prepares device function handles used by enqueue_function
│     Compiling a kernel does not launch it or execute its matrix instructions.
│
└─ MEF · [[compiler|convertMGPToMEF(|convertMGPToMEF]]
   ├─ serialize the executable primitive/dependency/resource representation
   ├─ model INIT binds current registry/device resources to the compiled artifact
   └─ model EXECUTE receives each batch's token/offset/KV/control buffers
      Shape [T,12288] can survive the whole process while its representation changes.
</pre>

| Boundary | What you can point to | What it means in this example |
|---|---|---|
| Python / MO | `TensorValue`, `%c_old`, `[T,12288]` | Named symbolic result and shape |
| MAP | indexed loads/stores + compute body | How coordinates access the inputs/output |
| MOGG | typed call + callback captures | How the implementation receives operands |
| MGP | buffer + tensor specification + chain | Where bytes live and when work may use them |
| Device launch | pointer/scalar argument packet | What the GPU function receives |

<pre class="diagram">
Same stage, increasing implementation detail

MO     C = matmul(X, WT)
                │
MAP    input accessors / output accessor / permitted fusion
                │
MOGG   MatmulGPU.execute(C_view, X_view, W_view, ctx)
                │
MGP    output storage + dimensions + device context + dependencies
                │
MEF    ready host primitive → generated callable → ctx.enqueue_function(kernel)
                │
GPU    block/warp/thread work → stores into C's device storage
</pre>

SOURCE · [[compiler|void M::MO::buildMapPipeline|MAP pass order]] · [[compiler|createDynamicMemoryPlanningPass|buffer/lifetime pass order]]. PDF reading: <a href="../../../ModularTeamTechTalkPdf/GEX%20Overview.pdf#page=9" target="_blank">GEX pp. 9–11 · representation boundaries</a>, <a href="../../../ModularTeamTechTalkPdf/GEX%20Overview.pdf#page=14" target="_blank">pp. 14–24 · transformation example</a>. The diagrams are source-based teaching sketches, not IR captured from this Llama run.

<h3>One concrete transformation · joined weights → matmul operand</h3>

<pre class="diagram">
<mark class="hl-graph">Recorded expression</mark>
  WQ[4096,4096], WK[4096,4096], WV[4096,4096]
     └─ concat(axis=0) → Wstack[12288,4096]
                           └─ transpose → WT[4096,12288]
                                             └─ matmul(X[512,4096], WT)

<mark class="hl-compiler">Access interpretation</mark>
  logical WT[k,n] reads stored Wstack[n,k].
  For n=5000, read WK[5000−4096,k]=WK[904,k].
  Transpose changes the index interpretation; it need not move 96 MiB of weights.

<mark class="hl-compiler">Typed implementation</mark>
  MatmulGPU.execute(C_view, X_view, Wstack_view, ctx), transpose_b=True
  transpose_b tells the kernel how to interpret the stored right operand.

<mark class="hl-memory">Storage / initialization</mark>
  The three BF16 checkpoint views each describe 32 MiB.
  Joined weight storage, if materialized, describes 96 MiB.
  A transfer of one WQ[4096,4096] moves that matrix's 32 MiB.
  Weight concatenation and output allocation are separate decisions.
  ConcatInPlace / invariant code motion / memory planning can alter destinations
  and move stable preparation to INIT. Only a captured plan proves actual copies.

<mark class="hl-result">Per-batch result</mark>
  C[512,12288] describes 12 MiB in BF16; RoPE/KV consumes that device result.
  An IR result handle, a buffer allocation and a device store are different events.
</pre>

SOURCE · [[reg_linalg|struct MatmulGPU|matmul operand ABI]] · [[compiler|MAP::createAllocateAccumulatingBuffers|give fused-output epilogues store pointers]] · [[compiler|MAP::createLoopInvariantViewMotion|hoist invariant view calculations]] · [[compiler|createConcatInPlacePass|consider joined destinations]] · [[compiler|createSimpleBufferReusePass|reuse after invariant code motion]]. These pass names describe supported transformations; they do not assert every optimization fires in this example.

<!-- section:runtime -->

<p class="takeaway"><b>Host readiness, GPU completion and host visibility are three different points.</b> An AsyncValue can hold a device buffer descriptor whose pending device work is tracked by stream/event state.</p>

<pre class="tree">
EXECUTE · prepared IDs + offsets + KV buffers + controls
│
├─ [[model|self.model.execute(|Llama3Model → engine Model.execute]]
│  └─ native validate inputs → prepareInput → [[mef|ExecutableModel::execute(|ExecutableModel.execute]]
│     ├─ prepend retained INIT chain, context, weight registry and device resources
│     └─ MEFInvokable.invoke → a new executor for this invocation
│
├─ ASYNCRT / MEF · host work becomes runnable from operand readiness
│  ├─ [[invokable|numOperandsNotReady(numOperandsBeforeExecuting + 1)|PrimitiveInfo remaining-input counter]]
│  │  An extra construction guard prevents early callbacks during table setup.
│  ├─ [[invokable|numOperandsNotReady.fetch_sub(1)|last required dependency → counter reaches zero]]
│  ├─ [[async|andThenAsync|andThenAsync]] queues a continuation; andThenSync may execute inline
│  │  A waiter records what to do later; this is not a spinning GPU thread.
│  └─ [[primitive|mgp_generic_execute(|mgp_generic_execute]] selects a compiled host callable
│     ├─ retain operands, output slots, resources and DeviceContext
│     ├─ getKernelInputs packages addresses of runtime reference slots
│     └─ CompiledKernelAsyncABIFn invokes host code; outputs are published after cleanup
│
├─ HOST KERNEL ADAPTER · typed views and dispatch
│  ├─ ReduceRMSNorm / MatmulGPU / fused attention / generated foreach
│  ├─ actual tensor addresses + shape/stride metadata + scalar settings
│  └─ ctx.enqueue_function(selected_kernel, ..., grid_dim, block_dim)
│     The specific selected function is named at its launch in the tree.
│     Host dispatch may also submit storage/copy/event operations.
│
├─ DRIVER · [[cuda|CUDADeviceFunction::cudaCallKernelDirect(|CUDADeviceFunction.cudaCallKernelDirect]]
│  ├─ create launch configuration: grid, block, dynamic shared bytes, stream
│  ├─ pack device-layout pointers/scalars (different from the host AsyncValue ABI)
│  └─ [[cuda|cuLaunchKernelEx(|cuLaunchKernelEx]] submits the prepared GPU function
│     Submission success means work was queued; it does not mean stores are complete.
│
├─ DEVICE · blocks → warps → threads → instructions
│  ├─ each block has its own shared allocation; threads have private register state
│  ├─ async-copy wait protects reads from pending staged copies
│  ├─ barrier() makes the participating block rendezvous at the required point
│  └─ output stores normally write DEVICE memory for the next device consumer
│     A kernel output_fn is not automatically a device-to-host copy.
│
└─ COMPLETION / NEXT CONSUMER
   ├─ stream order / event dependencies make downstream device uses valid
   ├─ runtime publishes output Buffer handles and propagates errors
   └─ host staging copy + tracked host read is used when CPU needs token values
      Follow the host-result branch for generated token → NumPy → response.
</pre>

<pre class="diagram">
Host caller       AsyncRT / MEF          DeviceContext / stream       GPU
    │ model.execute     │                         │                    │
    ├──────────────────►│ ready inputs            │                    │
    │                   ├─ host adapter ─────────►│ enqueue kernel      │
    │                   │                         ├───────────────────►│
    │                   │ other host work         │               compute/store
    │                   │                         │◄── completion ─────┤
    │ request readback  │                         │                    │
    ├────────────────────────────────────────────►│ device→host copy    │
    │ to_numpy waits for tracked use              │                    │
    │◄────────────────────────────────────────────┤ host-readable ID   │
</pre>

SOURCE · [[execution|extractDriverResults(|result extraction]] · [[pipeline|generated_tokens_host.to_numpy()|tracked host read]]. PDF: <a href="../../../ModularTeamTechTalkPdf/GEX%20Overview.pdf#page=38" target="_blank">GEX pp. 38–47 · AsyncValue/MEF</a> and <a href="../../../ModularTeamTechTalkPdf/GEX%20Overview.pdf#page=51" target="_blank">pp. 51–55 · DeviceContext</a>.

<h3>Readiness counter · why the next host primitive can run</h3>

<pre class="diagram">
Illustrate THREE prerequisites of a strict host primitive:

  X buffer reference ────────┐
  W buffer reference ────────┼──► matmul host primitive ──► result reference
  context / dependency ─────┘

After executor construction, teaching counter: 3 required values not ready
    X available       → 3 becomes 2
    W available       → 2 becomes 1
    dependency ready  → 1 becomes 0 → primitive may run

Actual operand count comes from the compiled primitive. During construction
the source adds an extra guard count, then releases it after installing waiters.
No worker needs to sit in a loop waiting for these values.

<mark class="hl-sync">AsyncValue ready</mark>         host code can obtain its contained value/reference
<mark class="hl-sync">Device dependency satisfied</mark> GPU consumer can safely use produced device bytes
<mark class="hl-result">Tracked host read completes</mark> CPU can read the copied token values

Those are different events. Device buffers retain their driver dependency state.
Non-strict control-flow primitives can use a different required-input rule.
</pre>

SOURCE · [[invokable|numOperandsNotReady(numOperandsBeforeExecuting + 1)|initial count plus construction guard]] · [[invokable|numOperandsNotReady.fetch_sub(1)|decrement and scheduling]] · [[async|andThenAsync|register a continuation]]. The three-edge sketch explains the rule; it is not an observed operand count for this compiled matmul.

<!-- section:stage-00 -->

<p class="takeaway">HOST setup/request work prepares IDs and views. <mark class="hl-memory">batch_inplace_copy(destination_views, host_views)</mark> submits the input copies; the views retain the staging/device arenas they address.</p>

The request branch retains the tokenizer lifecycle and its buffer examples. For the single-request prefill, token IDs have `T=512`, row offsets are `[0,512]`, and the prefix length starts at zero. Host tokenization itself is not a Mojo GPU kernel. The `_make_inputs` object retains tokens, offsets, KV leaves and control metadata until the model consumes them.

<!-- section:stage-01 -->

<p class="takeaway">A mapped embedding weight becomes a named registry Buffer, then a device tensor view. The gather callback reads <mark class="hl-memory">E[token_id, channel]</mark> and stores a hidden-state value; it does not copy the entire vocabulary table for each token.</p>

The embedding calls are integrated into the common setup, trace, compiler and execution branches. Their existing source links and highlights are retained. Example: `E[32000,4096]` BF16 occupies **250 MiB**; the prefill result `[512,4096]` occupies **4 MiB** if materialized in BF16. Storage preparation belongs to setup/INIT; the request gather reads the already prepared table.

<!-- section:stage-02 -->

Site-specific watch: `layers.7.input_layernorm.weight[4096]`, epsilon from the model configuration, input/output `[512,4096]`. One gamma vector is reused across all token rows at this site. The first RMSNorm call contains the full adapter and numerical subtree. Later norm sites reuse that implementation with different objects/weights and input row counts.

<!-- section:stage-03 -->

<p class="takeaway">The QKV calls retain the mmap/registry explanation, concat reasoning, compiler phases, dispatch, shared slots, kernel enqueue and GPU body at the matching points of this shared lifecycle. K and V are output regions of this same joined matmul.</p>

Watch `X[512,4096]`, `Wstack[12288,4096]`, `C[512,12288]`. Stacked weight storage is 96 MiB of BF16 values; the materialized joined output is 12 MiB. The diagram's transpose belongs to the **logical right operand** `[4096,12288]`; stored weight rows still number 12288.

<!-- section:stage-04 -->

<pre class="tree">
04 · K projection · part of joined QKV
├─ SETUP: k_proj.weight declares [4096,4096]; registry key identifies this layer's WK
├─ GRAPH: StackedLinear reads child weights in Q,K,V order
│  └─ concat axis0 → Wstack[12288,4096]; linear(X,Wstack) → C[512,12288]
├─ COMPILER: mo.matmul shares the same registered MatmulGPU path as stage03
│  └─ placement/concat preparation and output storage follow the compiled plan
├─ HOST: selected matmul dispatch enqueues the chosen entry once for the joined result
│  └─ generic route: ctx.enqueue_function(multistage_gemm_kernel, ...)
└─ DEVICE: K features occupy C[:,4096:8192]
   C[301,4096+d] = Σ(k=0…4095) X[301,k] × WK[d,k]
   The subsequent RoPE/KV operation reads this region directly; no second K-only
   matmul is implied by the architecture row's separate mathematical label.
</pre>

SOURCE · [[linear|return ops.matmul(x, weight.T|linear matmul]] · [[attention|qkv = self.qkv_proj(x)|joined projection caller]]. The weight-joining calls are expanded in the graph-preparation branch.

<!-- section:stage-05 -->

<pre class="tree">
05 · V projection · part of joined QKV
├─ SETUP: v_proj.weight[4096,4096] has its own named Buffer and learned values
├─ GRAPH: third child contributes Wstack rows8192…12287
├─ COMPILER / HOST: the same joined projection is compiled and dispatched
└─ DEVICE: C[301,8192+d] = Σ(k=0…4095) X[301,k] × WV[d,k]
   └─ RoPE/split/store reads this V region and writes it without rotation
      Q and K are rotated; V retains its learned projection values.
</pre>

SOURCE · [[attention|qkv = self.qkv_proj(x)|joined QKV result]] · [[rope_kernel|# V region: store directly|V store branch]].

<!-- section:stage-06 -->

<p class="takeaway">The host enqueues <mark class="hl-launch">a _GridStrideKernel instance k</mark> on the selected elementwise route. Its device <code>__call__</code> invokes <code>rope_split_store_fn[width,alignment](idx)</code>. The callback itself is not a second launch.</p>

<pre class="tree">
06 · deeper host/device view · keep the original full tree below
│
├─ GRAPH / COMPILE
│  ├─ freqs_cis coefficients have shape [2*max_seq_len,128]; cast/place on QKV's device
│  ├─ custom op captures QKV, offsets, freqs, layer index and flattened cache operands
│  ├─ output Q[T,4096] is separate from mutable KV storage
│  └─ output chain replaces graph.device_chains[device] for subsequent dependent work
│     The chain records the ordering requirement, not a CPU spin or a GPU block barrier.
│
├─ HOST ADAPTER · Struct_rope_split_store_ragged_paged.execute
│  ├─ generic_get_paged_cache → typed views over existing kv_blocks + metadata
│  ├─ get_key_cache(layer_idx) / get_value_cache(layer_idx) select layer/KV views
│  └─ rope_split_store_paged_ragged → elementwise(callback, (T,12288), ctx)
│     └─ [[llama_elementwise_gpu|def _elementwise_impl_gpu_grid_stride|grid-stride host dispatcher]]
│        ├─ pick SIMD width, target block size and grid from the shape/target limits
│        ├─ k = _GridStrideKernel(func=rope_split_store_fn, shape, packed_count, tail, ...)
│        └─ ctx.enqueue_function(k, grid_dim=num_blocks, block_dim=block_size, ...)
│
└─ DEVICE · [[llama_elementwise_gpu|struct _GridStrideKernel|_GridStrideKernel.__call__]]
   ├─ tid = thread_idx.x + block_size*block_idx.x
   ├─ stride = block_size*grid_dim.x; process packed groups at this grid stride
   ├─ scalar offset = packed_idx*W → Coord(token_row, joined_column)
   └─ rope_split_store_fn[W,alignment](Coord(...))
      ├─ find request bi from offsets; ti = token_row-offsets[bi]
      ├─ cache_pos = cache_lengths[bi] + ti
      ├─ Q: col&lt;4096 → head=col//128, head_channel=col%128
      │  ├─ load the two channels belonging to each rotary pair
      │  ├─ rotate (a,b) → (a*cos−b*sin, a*sin+b*cos)
      │  └─ store Q at this token row; later reshape [T,32,128]
      ├─ K: 4096≤col&lt;8192 → local_col=col−4096 → rotate → k_cache.store(...)
      └─ V: 8192≤col&lt;12288 → local_col=col−8192 → v_cache.store(...)
         These are device stores into the Q output and KV pool.
         Threads do independent groups of values; this elementwise callback does
         not require a GEMM-style shared-tile barrier between independent outputs.
</pre>

<pre class="diagram">
One token row QKV[301,:]
    Q columns 0…4095       K columns 4096…8191       V columns 8192…12287
              │                        │                        │
        rotate per head          rotate per head           preserve values
              │                        │                        │
              ▼                        ▼                        ▼
       Q[301,head,dim]       K-cache[layer,position]     V-cache[layer,position]

Split-half head2/pair0:
  Q columns256 and320       K columns4352 and4416
  same position's cos/sin; different learned Q/K input values
</pre>

**Grid watch, source-derived A100 defaults:** the dispatcher computes block size from the target register budget and warp rounding, with compile-time override support. With that A100 record, the default is 256 threads. **If W=8**, packed groups are `512*12288/8=786432`; coverage gives 3072 blocks before the source's grid cap is applied. W=8 is the teaching width here; a real specialization must be inspected to establish W. See the original launch Q&A below for the complete qualification.

SOURCE · [[llama_elementwise_gpu|comptime default_block_size|block-size calculation]] · [[llama_elementwise_gpu|var num_blocks: Int = clamp|coverage and cap]] · [[rope_kernel|def rope_split_store_fn|callback body]].

<!-- section:stage-07 -->

<p class="takeaway">The cache pool already exists. <mark class="hl-memory">get_key_cache / get_value_cache</mark> select two views of its storage; constructing these views does not allocate another pool.</p>

<pre class="tree">
07 · KV append · a store inside the stage06 GPU callback
├─ HOST SETUP: KV manager owns the device pool and assigns physical pages
│  ├─ kv_blocks → payload storage
│  ├─ lookup_table[request,logical_page] → physical page ID
│  └─ cache_lengths[request] → prefix token count before this call
├─ GRAPH: kv_blocks is mutable; cache write and later attention read have dependencies
├─ HOST VIEW: PagedKVCacheCollection → layer-specific K and V views
│  ├─ K selector kv_idx=0; V selector kv_idx=1
│  └─ same owner/pool, different layer/KV offsets and typed load/store operations
└─ DEVICE STORE: PagedKVCache.store(request,position,head,channel,value)
   ├─ logical_page, slot = divmod(position,page_size)
   ├─ physical_page = lookup_table[request,logical_page]
   ├─ layout maps page + K/V + layer + slot + head + channel into an address
   └─ write only this call's token positions; retain earlier prefix rows
      No device-to-host copy occurs at this append.
</pre>

<pre class="diagram">
Example metadata                    One logical view of the shared pool
page_size=128                       physical_page
request0: prefix=0, T=512               ├─ K selector0
lookup[0,:]=[3,1,5,2]                  │   └─ layer7 → slot → head → channel
watch token301 → page2, slot45         └─ V selector1
lookup[0,2]=5                             └─ layer7 → slot → head → channel

K store → [page5, K, layer7, slot45, head2, channel0]
V store → [page5, V, layer7, slot45, head2, channel0]

Ragged example: offsets=[0,3,5], lengths=[7,11], global_row=4
  bi=1 (second request), ti=4−3=1, position=11+1=12
</pre>

SOURCE · [[kv_types|struct PagedKVCacheCollection|collection/view contract]] · [[kv_types|var lut_block_idx, tok_in_block_idx = divmod|page address calculation]]. Cache dimensions in the architecture are logical per-request views; the pooled physical allocation may have unused capacity.

<!-- section:stage-08 -->

<p class="takeaway">The combined original 08–10 tree follows a selected NVIDIA FA2 prefill path. <mark class="hl-launch">ctx.enqueue_function[kernel]</mark> submits a specialization of <code>mha</code>; its GPU body calls <code>mha_single_batch</code>.</p>

<pre class="tree">
08 · QK scores · one block's query/head work
├─ HOST: Python records mo.mha.ragged.paged(Q, KV views, offsets, scale, mask, ...)
├─ COMPILE: registered adapter receives typed views and writes attention output
│  └─ conceptual S[1,32,512,512] need not have full global-memory storage
├─ HOST DISPATCH: choose target/config; supported A100 example → NVIDIA FA2 prefill
│  ├─ grid=(ceildiv(max_prompt_len,BM), num_heads, batch_size)
│  ├─ block=(config.num_threads(),1,1); dynamic shared bytes from config
│  └─ ctx.enqueue_function[kernel](...) where kernel=mha[...]
└─ GPU: mha → mha_single_batch
   ├─ identify request, head, query tile, prefix and paged K/V views
   ├─ initialize rowmax, rowsum and output_reg_tile once for the query tile
   └─ for each allowed key tile:
      ├─ clear current score fragments p_reg_tile
      ├─ stage Q/K channels; wait for copies and synchronize required participants
      ├─ multistage_mma(transpose_b=True) reduces 128 head channels
      ├─ stage09 scales/masks/exponentiates those SAME score fragments
      └─ stage10 uses the exponentials to update the SAME output accumulators
</pre>

<pre class="diagram">
Teaching tiles: BM=64 queries, BN=128 keys, BK=32 channels

query block rows256…319       K positions0…127
Q[64,128] × K[128,128].T → scores[64,128]
        four BK32 channel chunks contribute to those same scores
                 │
                 ▼
scale/mask → E[64,128] × V[128,128] → add output[64,128]
                 │
                 └─ move to next key tile; keep output and row statistics

grid for this illustrative BM: (ceil(512/64),32,1)=(8,32,1), 256 blocks
Actual dispatcher configuration may differ; this is not a captured launch.
</pre>

SOURCE · [[mha|comptime BM = config.block_m()|FA2 launch]] · [[mha|def mha_single_batch|GPU body]]. A warp's tensor-core fragments cover portions of the score/output tile; one thread is not permanently assigned one complete scalar score. The original tree below supplies the exact callee chain and both PV operand routes.

<!-- section:stage-09 -->

<p class="takeaway">The softmax update rescales <mark class="hl-sync">both the old denominator and the old weighted-V numerator</mark> when a later tile raises the maximum. Otherwise combining tiles would produce the wrong answer.</p>

<pre class="tree">
09 · inside the attention GPU kernel · watch query301/head2, prefix0
├─ scale dot products by 1/sqrt(128)
├─ causal mask: key j is visible when j≤301
│  ├─ fully future tile may be skipped
│  └─ partial tile masks individual score lanes with the source's finite sentinel
├─ reduce current row maximum across fragments/lanes/warps as required
├─ m_new = max(m_old, tile_max)
├─ alpha = exp(m_old−m_new); E = exp(scores−m_new)
├─ rowsum_new = alpha*rowsum_old + sum(E)
├─ output_old *= alpha
└─ stage10: output += E @ V; keep state for the next key tile
   Actual source uses exp2 with log2(e)-scaled scores; these equations use exp.
</pre>

| Key positions | Visible values for query301 | Illustrative natural score | `V[...,0]` |
|---|---:|---:|---:|
| 0–127 | 128 | 0 | 10 |
| 128–255 | 128 | ln(2) | 20 |
| 256–301 | 46 | ln(4) | 40 |
| 302–511 | 0 | masked | excluded |

<pre class="diagram">
after tile0: m=0       rowsum=128  numerator[0]=1280
after tile1: m=ln2     alpha=1/2
             rowsum=128/2+128=192
             numerator[0]=1280/2+128*20=3200
after tile2: m=ln4     alpha=1/2
             rowsum=192/2+46=142
             numerator[0]=3200/2+46*40=3440
final channel: 3440/142 = 24.225352112676…
</pre>

SOURCE · [[llama_softmax|def _online_softmax_iter_for_mma_output|online reduction/correction]] · [[llama_mask|struct CausalMask|causal coordinates]]. These values are synthetic exact-arithmetic teaching inputs, not trained model activations or BF16 parity results.

<!-- section:stage-10 -->

<pre class="tree">
10 · weighted values + head merge · continuation of stage08's same GPU launch
├─ HOST: V view selects this layer's unrotated cached values
├─ GPU, each key tile:
│  ├─ load V rows from the paged cache into shared staging
│  ├─ async_copy_commit_group → wait → barrier before consumers read them
│  ├─ num_warps_n&gt;1 → stage score exponentials for cooperating warps
│  ├─ otherwise → TileTensorIter reuses their register fragments
│  └─ multistage_mma(transpose_b=False): output_reg_tile += E × V
│     QK reduced 128 HEAD CHANNELS; this PV operation reduces KEY POSITIONS.
├─ after all visible tiles: output_reg_tile /= rowsum
├─ BF16 path: copy_local_to_shared → barrier → copy_sram_to_dram
│  └─ write O[512,32,128] to DEVICE output storage
└─ Python graph's following reshape merges head/channel axes
   O[301,2,0] → merged[301,2*128+0] = merged[301,256]
   This is a view/axis merge, not a sum across heads.
</pre>

SOURCE · [[mha|# load V tile into smem|V staging]] · [[mha|# Apply softmax denumerator.|final division]] · [[attention|attn_out = ops.reshape(|head merge]]. Other partitioned attention paths have additional reduction launches; this selected FA2 example has no separate split-partial combine launch.

<!-- section:stage-11 -->

<pre class="tree">
11 · output projection · attention vectors → residual-width update
├─ SETUP: self_attn.o_proj.weight[4096,4096] → named host Buffer → INIT placement
├─ GRAPH: self.o_proj(merged[512,4096])
│  └─ Linear → linear → ops.matmul(merged, WO.T)
├─ COMPILER: rmo.matmul → mo.matmul → typed MatmulGPU call → planned output storage
│  └─ eligible output arithmetic may enter the epilogue; preserve cast/alias contracts
├─ HOST: dispatch selects implementation for M=512,N=4096,K=4096
│  └─ generic route: ctx.enqueue_function(multistage_gemm_kernel, ...)
└─ GPU: each output block reduces K chunks into accumulator fragments, then stores
   D[301,100] = Σ(k=0…4095) merged[301,k] * WO[100,k]
   Output[512,4096] now feeds the attention residual; it is not a host readback.
</pre>

SOURCE · [[attention|return self.o_proj(attn_out)|output projection caller]] · [[reg_linalg|struct MatmulGPU|typed matmul adapter]]. With the illustrative BM=BN=128 and BK=32, grid=(32,4,1), 128 blocks, 128 K chunks. These settings are a comparison with the QKV walkthrough, not the dispatcher's measured selection.

<!-- section:stage-12 -->

<pre class="tree">
12 · attention residual
├─ GRAPH: TransformerBlock retains original x while computing attention_output
│  └─ h = x + attn_out; both have shape [512,4096]
├─ COMPILER: mo.add can lower to generated elementwise access/body/store
│  ├─ eligible fusion can put addition into a producer's output accessor
│  └─ eligible residual + next RMSNorm can become a two-output fused norm
├─ HOST, standalone elementwise route:
│  └─ generated _foreach → elementwise → ctx.enqueue_function(k)
│     k is _GridStrideKernel carrying the generated add callback
└─ DEVICE: h[t,d] = x[t,d] + attn_out[t,d]
   No reduction across d; no shared GEMM tile is required for this scalar addition.
   The old x storage must stay valid until its required last use.
</pre>

SOURCE · [[transformer|h = x + attn_out|residual graph]] · [[reg_elementwise|struct Add(ElementwiseBinaryOp)|Add SIMD body]] · [[rms_fusion|struct RMSNormResidualAddPattern|eligible norm fusion]]. The existence of Add's standalone registration does not establish a separate launch in a compiled graph.

<!-- section:stage-13 -->

Site-specific watch: `layers.7.post_attention_layernorm.weight[4096]` scales `h[512,4096]` before gate/up projection. It is a different gamma Buffer from stage02. Its result is the FFN input `A`, while original `h` remains live for stage18. Follow the first RMSNorm numerical subtree for the same implementation; this call has its own input and gamma.

<!-- section:stage-14 -->

<p class="takeaway">Gate and up share the same normalized input. The ordinary supported MLP path joins their weights and performs <mark class="hl-launch">one matrix multiplication</mark>, then splits the result.</p>

<pre class="tree">
14 · FFN gate · joined gate/up implementation
├─ SETUP: gate_proj.weight[11008,4096] and up_proj.weight[11008,4096]
│  ├─ each retains its named checkpoint Buffer; both are 86 MiB in BF16
│  └─ _can_used_fused_mlp chooses the supported joined route
├─ GRAPH: _concat_or_max_gate_up_weights → concat axis0 → Wjoined[22016,4096]
│  ├─ linear(A,Wjoined) → joined[512,22016]
│  └─ split(axis1,[11008,11008]) → G[512,11008], U[512,11008]
├─ COMPILE / INIT: named weight placement/joining → selected matmul specialization
│  └─ graph split is an access operation; standalone copy or fusion depends on lowering
├─ HOST: M=512,N=22016,K=4096 → dispatch → selected kernel enqueue
└─ GPU: joined[:,0:11008] is gate output
   G[301,f] = Σ(k=0…4095) A[301,k] * Wgate[f,k]
   Each block stages K chunks, waits before reads, accumulates fragments, then stores.
</pre>

<pre class="diagram">
Wjoined stored [22016,4096]     A[512,4096] × Wjoined.T[4096,22016]
┌──────────────────────┐                           │
│ gate rows 0…11007    │                           ▼
├──────────────────────┤                joined [512,22016]
│ up rows11008…22015  │                  [ G | U ]
└──────────────────────┘                    │   │
                                  SiLU only│   │unchanged
                                           └─×─┘ → Z
</pre>

SOURCE · [[linear|def _can_used_fused_mlp|join guard]] · [[linear|def _concat_or_max_gate_up_weights|weight concat]] · [[linear|gate_out, up_out = ops.split|split outputs]]. `StackedMLP` is an alternate object path when the checkpoint already supplies joined weights; quantization guards can select different implementations.

<h3>Follow the joined FFN path through the same boundaries as QKV</h3>

<pre class="tree">
14–17 · one block's MLP · Python → compiler → Mojo host → GPU
│
├─ PYTHON OBJECTS / VALUES · block7.mlp is an MLP object
│  ├─ gate_proj.weight and up_proj.weight are declarations, each [11008,4096]
│  ├─ load_state_dict associates the names with their concrete loaded Buffers
│  │  layers.7.mlp.gate_proj.weight → Wgate_host
│  │  layers.7.mlp.up_proj.weight   → Wup_host
│  └─ post_attention_layernorm(h) creates symbolic input A[512,4096]
│     h stays live for the later FFN residual; A is the normalized value.
│
├─ TRACE · [[linear|if not self._can_used_fused_mlp():|MLP.__call__ branch]]
│  ├─ BF16 / no quantization encoding / quant_config=None → joined route
│  ├─ [[linear|def _concat_or_max_gate_up_weights|_concat_or_max_gate_up_weights()]]
│  │  ├─ TensorValue(gate_proj.weight), TensorValue(up_proj.weight)
│  │  │  └─ Weight._mlir_value → Graph.add_weight → named external + placement ops
│  │  └─ ops.concat((gate_weight, up_weight)) along output-feature rows
│  ├─ linear(A, joined_weight) → ops.matmul(A, joined_weight.T)
│  │  Input A[512,4096]; stored Wjoined[22016,4096]; result J[512,22016].
│  ├─ bias absent here → feed_forward_length=11008 → ops.split(J,[11008,11008],axis=1)
│  ├─ gate_out = activation_function(gate_out) → SiLU(G)
│  └─ self.down_proj(gate_out * up_out)
│     The joined path does not call gate_proj.__call__ and up_proj.__call__ separately.
│
├─ COMPILER / INIT · same pass families, different shapes
│  ├─ RMO matmul legalizes to MO; joined weight's transpose is an access contract
│  ├─ MAP examines split/SiLU/product accesses and eligible fusion
│  ├─ MOGG conforms the MatmulGPU tensor/callback ABI
│  ├─ MGP plans J / Z / final output storage and the live residual h
│  └─ stable named weight transfers and eligible concatenation can move to INIT
│     Two 86 MiB BF16 source matrices; joined materialization is 172 MiB.
│     A graph split does not itself prove two new device allocations/copies.
│
├─ HOST · MatmulGPU.execute(c,a,b,ctx) → linalg.matmul → _matmul_impl
│  ├─ c describes J; a describes normalized A; b describes the joined stored weights
│  ├─ _matmul_gpu → _matmul_gpu_impl checks target/vendor/tuning/config branches
│  └─ generic, no split-K example → _multistage_gemm_runtime_impl
│     ├─ no output callback: gemm_kernel_type = multistage_gemm_kernel[...]
│     ├─ store callback: multistage_gemm_kernel_epilogue_fn[...]
│     ├─ compute callback: multistage_gemm_kernel_compute_fn[...]
│     └─ ctx.enqueue_function[gemm_kernel_type](c,a,b,...,
│           grid_dim=runtime_config.grid_dim(M,N),
│           block_dim=runtime_config.block_dim(),
│           shared_mem_bytes=runtime_config.shared_mem_usage())
│        Callback branches also pass host_args=(the_callback,).
│        A runtime-selected split-K route allocates workspace and launches its reducer;
│        that is a different branch from the z=1 walkthrough below.
│
└─ GPU · selected entry → _multistage_gemm_kernel_impl
   ├─ get logical output tile after block_swizzle; warp_id → warp_y,warp_x
   ├─ external_memory(.SHARED) addresses this block's launch-provided dynamic shared area
   │  ├─ a_smem_iter → circular A slots; b_smem starts after A's region
   │  └─ accumulator fragments are private register state distributed across the warp
   ├─ multistage_mma
   │  ├─ fill input stages using _copy_tile_to_sram → async_copy_commit_group
   │  ├─ wait for needed copies; barrier before shared-memory consumers
   │  ├─ TensorCore.load_a / load_b → register fragments
   │  ├─ _mma → TensorCore.mma → NVIDIA matrix instruction updates accumulators
   │  └─ advance K input views; safely reuse circular slots; retain running output sums
   └─ finish output through the selected conversion/store or fused callback path
      Plain BF16 example: copy_local_to_shared → barrier → copy_sram_to_dram.
      J is device data; stage16 reads matching gate/up features from it.
</pre>

SOURCE · [[reg_linalg|struct MatmulGPU|typed adapter]] · [[llama_matmul|def _matmul_impl[|common matmul body]] · [[llama_matmul_gpu|def _multistage_gemm_runtime_impl[|actual enqueue branches and split-K allocation]] · [[llama_gemm_multistage|def _multistage_gemm_kernel_impl[|GPU block body]]. This expands the generic route for comparison; an A100 tuning-table hit can choose other tile sizes before generic scoring.

<pre class="diagram">
Same illustrative tiles as QKV: BM=128, BN=128, BK=32, WM=WN=64, four stages

J[512,22016] → 4 row tiles × 172 column tiles = 688 blocks
  column tiles0…85    → gate (86*128=11008 columns)
  column tiles86…171  → up

Choose logical block at rows256…383, gate columns384…511:
  each K chunk j:
    A[256:384,32j:32j+32] × Wgate[384:512,32j:32j+32].T
                   [128,32] × [32,128] → contribution[128,128]

  warp0: rows256…319, cols384…447    warp1: rows256…319, cols448…511
  warp2: rows320…383, cols384…447    warp3: rows320…383, cols448…511

  G[301,500] belongs to warp1's 64×64 output tile.
  Its distributed accumulator receives 32 terms per chunk, for 128 chunks.
  The corresponding up feature is J[301,11008+500]=J[301,11508], in an up block.
  Stage16 pairs those two values at (token301,feature500).

Shared input staging: 4*((128*32)+(128*32))*2 = 65536 bytes/block.
The full 172 MiB joined weight lives in device global memory; only current chunks
occupy shared slots. 32 threads cooperate on each warp's tile via fragment instructions.
</pre>

<!-- section:stage-15 -->

<pre class="tree">
15 · FFN up · second output region of the joined matmul
├─ GRAPH: U = joined[:,11008:22016]
├─ HOST: the joined route shares stage14's selected matmul enqueue
└─ DEVICE: U[301,f] = Σ(k=0…4095) A[301,k] * Wup[f,k]
   └─ stage16 multiplies U[301,f] by SiLU(G[301,f])
      Up and gate do not share learned values; they share the input and launch.
</pre>

| Same illustrative tile choices | M | N | K | Grid `(ceil(N/128),ceil(M/128),1)` | BK32 chunks |
|---|---:|---:|---:|---|---:|
| Joined QKV | 512 | 12288 | 4096 | `(96,4,1)` | 128 |
| Joined gate/up | 512 | 22016 | 4096 | `(172,4,1)` | 128 |
| FFN down | 512 | 4096 | 11008 | `(32,4,1)` | 344 |

SOURCE · [[linear|gate_out, up_out = ops.split|joined route and branch ordering]]. These grids compare coverage with fixed BM/BN/BK; the tuning table/dispatcher can pick different tiles, warp layouts and stages for each operation.

<!-- section:stage-16 -->

<p class="takeaway">The two multiplies are per element: <mark class="hl-graph">g × sigmoid(g)</mark>, then <mark class="hl-graph">SiLU(g) × u</mark>. There is no sum over FFN features in this stage.</p>

<pre class="tree">
16 · scalar/SIMD body and possible generated elementwise kernel
├─ GRAPH: gate_out = activation_function(G); Z = gate_out * U
├─ COMPILER: mo.silu + mo.mul → MAP accesses and elementwise computation
│  ├─ compatible operations may share one generated callback/foreach traversal
│  └─ do not assume this implies fusion into the following down-projection input
├─ HOST, standalone generated route: _foreach → elementwise → _GridStrideKernel(k)
│  └─ ctx.enqueue_function(k, grid_dim=..., block_dim=...)
└─ GPU callback for coordinate(t,f), SIMD width W
   ├─ load matching G[t,f:f+W] and U[t,f:f+W]
   ├─ SiLU promotes arithmetic to its accumulation dtype as specified
   ├─ silu_g = g * (1/(1+exp(-g))); cast according to the registered contract
   └─ multiply by u; store Z through the output accessor
      Z[301,500] uses only G[301,500] and U[301,500].
</pre>

SOURCE · [[llama_activations|def silu[|SiLU numerical body]] · [[reg_elementwise|@extensibility.register("mo.mul")|multiply registration]] · [[reg_linalg|struct MatmulGPU|matmul input/output fusion contract]]. The graph and compiler branches show how the scalar arithmetic becomes an elementwise callback.

<!-- section:stage-17 -->

<pre class="tree">
17 · FFN down · compress FFN features back to the residual width
├─ SETUP: Wdown[4096,11008], BF16 payload86 MiB → named registry → device placement
├─ GRAPH: down_proj(Z) → ops.matmul(Z,Wdown.T)
│  Z[512,11008] × Wdown.T[11008,4096] → D[512,4096]
├─ COMPILER: same matmul adapter family; different N/K and possible epilogue
├─ HOST: dispatcher chooses target/config for M=512,N=4096,K=11008
│  └─ generic route → ctx.enqueue_function(multistage_gemm_kernel, ...)
└─ DEVICE: D[301,100] = Σ(k=0…11007) Z[301,k] * Wdown[100,k]
   ├─ with teaching BK32, 344 chunks update the same output tile
   ├─ circular shared slots are reused only after required consumers finish
   ├─ async-copy wait + block synchronization protect shared-memory staging
   └─ accumulator fragments are converted/staged/stored through the selected epilogue
      The sum reduces 11008 features; QKV reduced 4096.
</pre>

SOURCE · [[linear|return self.down_proj(gate_out * up_out)|down projection caller]] · [[llama_gemm_multistage|def multistage_mma|generic K pipeline]]. The joined QKV branch expands the shared matmul adapter and GPU pipeline.

<!-- section:stage-18 -->

<pre class="tree">
18 · FFN residual · next decoder block input
├─ GRAPH: retain h from stage12 while norm/gate/up/product/down execute
│  └─ return h + mlp
├─ COMPILER: eligible elementwise/epilogue/residual-norm fusion may change boundaries
│  └─ h's lifetime and final value are preserved by storage/dependency planning
├─ HOST, standalone route: generated foreach → ctx.enqueue_function(k)
└─ DEVICE: X_next[t,d] = h[t,d] + D[t,d]
   └─ next decoder layer uses its own gamma/attention/MLP weights and KV layer slice
      Repeat stages02…18 for 32 layers; completed activations normally stay on device.
</pre>

SOURCE · [[transformer|return h + mlp|block output]] · [[transformer|for idx, layer in enumerate(self.layers)|32-block loop]] · [[reg_elementwise|struct Add(ElementwiseBinaryOp)|SIMD addition]].

<!-- section:stage-19 -->

<pre class="tree">
19 · LAST_TOKEN row selection · after the final decoder block
├─ GRAPH: indices = input_row_offsets[1:] − 1
│  ├─ one request offsets=[0,512] → indices=[511]
│  └─ two requests offsets=[0,3,5] → indices=[2,4]
├─ gather(final_hidden, indices, axis0) → last_h[B,4096]
├─ COMPILER: lower/fuse the gather according to consumer accesses
├─ HOST, materialized gather route: Gather adapter → elementwise kernel enqueue
└─ DEVICE: last_h[b,d] = final_hidden[indices[b],d]
   └─ only then final RMSNorm and vocabulary head
      This selects the last current row of each request, not a KV-cache row.
</pre>

SOURCE · [[transformer|last_h = ops.gather|last-row operation]] · [[reg_gather_scatter|@extensibility.register("mo.gather")|gather adapter]]. LAST_TOKEN is the selected return policy; ALL/VARIABLE logits branches have different row selection.

<!-- section:stage-20 -->

Site-specific watch: the model's final norm uses its own `norm.weight[4096]`. With one request and LAST_TOKEN, the input is now `[1,4096]`, not `[512,4096]`. The graph still uses the RMSNorm contract, but runtime row count may change the selected rowwise launch. The first norm subtree expands the shared algorithm; the actual row count and gamma here are different.

<!-- section:stage-21 -->

<pre class="tree">
21 · untied LM head · one logit per vocabulary entry
├─ SETUP: lm_head.weight[32000,4096] has its own named payload, 250 MiB in BF16
│  └─ this Llama configuration does not tie it to the embedding table
├─ GRAPH: norm(last_h)[B,4096] × Whead.T[4096,32000] → logits[B,32000]
│  └─ cast logits to FP32 for the configured downstream sampler interface
├─ COMPILE: matmul / cast / eligible epilogue → typed calls and output storage
├─ HOST: B=1 is a small-row matmul; dispatch can choose a different path from prefill QKV
│  └─ selected GEMM/GEMV/vendor/hardware route supplies its own actual kernel launch
└─ DEVICE: logits[0,v] = Σ(k=0…4095) norm_last[0,k] * Whead[v,k]
   └─ FP32 [1,32000] is 128000 bytes; result remains device data until consumed/read back
      The sampler can consume it directly on the selected sampling device.
</pre>

SOURCE · [[transformer|last_logits = ops.cast|norm/head/cast order]] · [[llama|output = Linear|head declaration]]. Do not reuse QKV's 512-row grid for this one-row operation.

<!-- section:stage-22 -->

<p class="takeaway">Sampling has its own graph and policy tensors. It consumes logits and produces token IDs; the newly generated token gets its K/V entries only when the next decoder execution processes it.</p>

<pre class="tree">
22 · sampler graph → selected Mojo implementation → next token
├─ SETUP: load sampler graphs using the model's session and chosen sampler device
├─ GRAPH: logits + temperature/top_k/top_p/min_p/seed (+ optional masks/penalties)
│  └─ topk_fused_sampling → sampler.fused_token_sampling
├─ COMPILE: registered sampling adapter + its policy/dtype/target specializations
├─ HOST: Struct_fused_token_sampling.execute → fused_token_sampling_gpu
│  └─ topk_topp_sampling_from_prob(..., from_logits=True) selects a sampler route
│     ├─ A100 route: coop=1; ctx.enqueue_create_buffer[.int32](1) makes scratch storage
│     ├─ vec_size=gcd(8,vocabulary_size); vocabulary32000 → vec_size8
│     └─ launch_kernel → ctx.enqueue_function[kernel](...)
│        kernel = TopKTopPSamplingFromProbKernel[...]
│        grid_dim=batch_size*coop_size; block_dim=block_size chosen by the host path
│        coop_size=1 here → one block per sampled row; no multi-block AMD cooperation
└─ DEVICE: cooperative row statistics / candidate mass / RNG or greedy selection
   ├─ follow configured filtering/temperature; do not assume a full vocabulary sort
   ├─ selected geometry may use shared/workspace synchronization between participants
   └─ write output token ID(s) into generated_tokens_device
      HOST readback follows as a separate copy/read operation in the tree.
</pre>

SOURCE · [[pipeline|def load_sampler_graphs(|sampler graph setup]] · [[kernels|def topk_fused_sampling(|graph operation]] · [[llama_topk|def fused_token_sampling_gpu|GPU adapter]] · [[llama_topk_fi|def topk_topp_sampling_from_prob|selected common sampler]]. Exact launch branches depend on selected output/policy options.

<!-- section:host-result -->

<p class="takeaway">Device output stores become host-readable values only through the appropriate tracked readback. <mark class="hl-result">generated_tokens_host.to_numpy()</mark> waits for the tracked copy in this pipeline.</p>

<pre class="tree">
FINAL RESULT · [[pipeline|sampler_device = self._sampler_device|sampling output handoff]]
│
├─ generated_tokens_device = sampling_processor.generated_tokens
│  └─ the sampler wrote IDs on the selected device; logits need not all return to CPU
├─ sampler_device = self._sampler_device
├─ generated_tokens_host = Buffer(shape=..., dtype=..., device=sampler_device,
│                                usage=Usage.STAGING)
│  Usage.STAGING requests host staging associated with the selected sampler device.
│  On an accelerator this permits async readback; it is not another GPU result allocation.
├─ generated_tokens_host.inplace_copy_from(generated_tokens_device)
│  Device→host copy for accelerator sampling; a host sampler already holds host data.
├─ generated_tokens_np = generated_tokens_host.to_numpy()
│  The staging Buffer stays tracked (no UNTRACKED); this read waits for its pending copy.
├─ [[response_utils|def update_context_and_prepare_responses|update_context_and_prepare_responses]]
│  ├─ append selected IDs / update per-request progress and finish conditions
│  └─ prepare response objects for the serving caller
└─ tokenizer/detokenizer converts ID stream → text fragments → response stream
   ├─ UTF-8 / stop conditions may require buffered tokens
   └─ if unfinished, the next decoder pass stages generated IDs as new inputs
      Existing KV prefix remains; the new token's K/V is created by that next pass.
</pre>

<pre class="diagram">
GPU                                     host staging             host application
generated_tokens_device ── copy ──────► generated_tokens_host ──► generated_tokens_np
              │                             │ tracked completion          │
              └─ may also feed decode       └─ to_numpy waits              ▼
                                                               token → text → response

GPU stores (embedding / norm / GEMM / attention) → usually the NEXT GPU consumer
GPU→host copy (final ID path above)              → CPU-visible token values
</pre>

SOURCE · [[pipeline|generated_tokens_host = Buffer(|staging Buffer]] · [[pipeline|generated_tokens_host.inplace_copy_from|copy submission]] · [[pipeline|generated_tokens_host.to_numpy()|host visibility]] · [[kernel_detokenizer|class|streaming decoder]].

<!-- section:references -->

| Material | Concepts used here | Local PDF |
|---|---|---|
| GEX Overview | Operation/access/call/buffer transformations; typed wrappers; destination passing | <a href="../../../ModularTeamTechTalkPdf/GEX%20Overview.pdf#page=9" target="_blank">pp. 9–24</a> |
| GEX Overview | AsyncValue, waiters, MEF executor, DeviceContext | <a href="../../../ModularTeamTechTalkPdf/GEX%20Overview.pdf#page=38" target="_blank">pp. 38–55</a> |
| MAX Framework | Tensor/graph/buffer separation and pipeline components | <a href="../../../ModularTeamTechTalkPdf/MAX%20Framework.pdf#page=6" target="_blank">pp. 6–21</a> · <a href="../../../ModularTeamTechTalkPdf/MAX%20Framework.pdf#page=48" target="_blank">pp. 48–49</a> |
| Token execution across the MAX stack | Host/device compilation, graph/runtime, KV and serving sequence | <a href="../../../ModularTeamTechTalkPdf/Token%20execution%20across%20the%20MAX%20stack-v3.pdf#page=31" target="_blank">pp. 31–47</a> |
| Kernel Tech Talk | Layouts, tensor fragments, kernel registration and fusion | <a href="../../../ModularTeamTechTalkPdf/Kernel%20Tech%20Talk%202026-10-07.pdf#page=12" target="_blank">pp. 12–17</a> |
| MAX Serve Tech Talk | Request scheduling, model work and response boundaries | <a href="../../../ModularTeamTechTalkPdf/MAX%20Serve%20Tech%20Talk.pdf" target="_blank">Complete deck</a> |

The PDF page numbers refer to the PDF viewer pages. Some deck diagrams describe newer or broader architecture; implementation links on each tree identify the checked repository path. Future-roadmap slides are not treated as enabled features. No trained weights, captured GPU profiles or generated execution artifacts are embedded in this page.

**Tree assembly:** the detailed tokenizer, embedding, RMSNorm, QKV, RoPE and attention call subtrees are reused under one shared startup/trace/compiler/request lifecycle. Later norm sites point to the same implementation with their own inputs and gamma. FFN, residual, tail and sampling calls continue in decoder order. Inline comments hold the diagrams and worked examples. Common wrappers are joined so the page does not restart model setup for each architecture row.

<a href="full_call_stack_inventory.json">Connected-call inventory and source-section hashes</a> · <a href="../../evidence/full_call_stack_validation.md">Validation evidence</a>.
