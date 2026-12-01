"""Focused, source-linked P1 explanations; shared offline reader rendering."""
import html

from startup_llama_files import FILES, package_inputs, source


def core_lesson(sources, repo, md):
    def L(alias, needle=None, label=None):
        return source(sources,alias,needle,label)

    text = '<nav class="in-page"><a href="build_startup.html#q7">← Startup P1</a><a href="#prep">Package preparation</a><a href="#stages">Llama stages</a><a href="#cache">KV buffers</a><a href="#file-map">Every mapped file</a><a href="startup_llama_device_kernels.html">Device / encoding variants →</a></nav>'
    text += md(f'''
**P1 is the reusable production package set.** Its build includes the implementations below before a checkpoint is served. The Llama graph then selects and specializes a subset using its operation names, tensor types, shapes and target. The 32 decoder layers reuse implementation families with different named weights and cache-layer indices.

**Scope · SOURCE:** the pinned shared Llama implementation, one device, compatible resolved **unquantized** weights, ordinary causal attention, no per-head Q/K norm. The saved `meta-llama/Llama-2-7b-hf` checkpoint is FP16; this revision’s architecture support gate must pass before any of the downstream graph paths occur. [Inspect that gate](build_startup.html#q9). Dimensions below describe Llama 2 7B; they do not prove that the literal CLI invocation ran.

```text
                  REUSABLE PACKAGE PREPARATION
 //max/python/max/_entrypoints:pipelines
       ├─ Python deps → architecture catalog / serve / graph / engine
       └─ mojo_deps = PROD_MOJOPKGS
             │ aliases → real mojo_library targets + transitive deps
             ▼
        *.mojo + package __init__.mojo + BUILD source/dependency lists
             │ mojo precompile (parametric implementation code)
             ▼
        *.mojoc + MojoInfo → runfiles / installed import paths  [P1]
             │
             │                 LLAMA-SPECIFIC STARTUP
             │           config + named weights → Llama module
             │                      │ trace
             │                      ▼
             └──► KernelLibrary / Analysis / MojoRegistry ◄── G1 ops
                          │ match implementation + specialize
                          ▼
                  host/device code + MEF execution plan [C1]
                          │ initialize named weights with S1 devices
                          ▼
                    initialized decoder [M1]
                          │ request rows + page pool / lookup / lengths
                          ▼
                  AsyncRT readiness → driver → selected device kernels
```

{L('build','mojo_deps = PROD_MOJOPKGS','Launcher P1 dependency')} · {L('package_aliases','PROD_MOJOPKGS =','Generated production set')} · {L('graph','class KernelLibrary','KernelLibrary')} · {L('graph_analysis','M::Graph::Python::Analysis::ensureModule()','Analysis imports built-ins')} · {L('mojo_registry','MojoRegistry','Native registry')}
''')
    text += '<section id="prep"><h2>What “prepare the package” does, step by step</h2>'
    text += md(f'''
| Step | Input → result | Complete source |
|---|---|---|
| 1 · Generate labels | `MODULE.bazel` invokes `mojo_aliases`; the generated `@mojo//:mojo.bzl` provides `PROD_MOJOPKGS` | {L('module_build','mojo_aliases(','Repository invocation')} · {L('package_aliases','PROD_MOJOPKGS =','Generated template')} |
| 2 · Resolve package targets | `//max:<alias>` resolves to real package libraries; their `srcs` and `deps` determine the closure | {L('package_aliases','def max_aliases(','Alias definitions')} · package BUILD table below |
| 3 · Precompile code | Source, import paths and required code/bitcode inputs enter `mojo precompile`; the rule emits `.mojoc` | {L('mojo_rule_patch','mojo_precmp_file =','Declared .mojoc output')} · {L('mojo_library_rule','Precompiles sources into a mojoc file.','Rule contract')} |
| 4 · Propagate dependency information | `MojoInfo` carries direct/transitive import/dependency information and C++ link dependencies | {L('mojo_deps_aspect','MojoInfo','Mojo dependency aspect')} |
| 5 · Attach P1 to launcher | `modular_py_binary` combines explicit `mojo_deps` with MojoInfo reached through Python deps | {L('py_binary_rule','collect_transitive_mojoinfo(','Python dependency collection')} |
| 6 · Make code discoverable | The generated environment stages packages, tools/shared libraries and import paths; installed `_core` also finds a distribution’s `lib/mojo` root | {L('mojo_env_rule','mojo_test_environment','Runfile import environment')} · {L('core_module','std::optional<std::filesystem::path> find_package_root()','Installed-root discovery')} |
| 7 · Compile this graph | Registered operation name and device qualifier select a wrapper; shape/dtype/target/fusion parameters specialize its imported implementations | {L('registration_api','def register(','Decorator selection contract')} · [MO → MAP](mo_to_map.html) · [Mojo code generation](mojo_codegen.html) |

**Source preparation versus runtime tensor preparation:** `.mojoc` contains reusable implementation code and dependencies. Weight concatenation, dtype conversion, CPU weight packing and encoded-weight repacking are graph/compiler/initialization work when needed. Request cache pages are live device buffers. A source glob does not allocate these tensors or produce one precompiled kernel for every Llama layer.

**Default package inputs:** the table uses the default alias mapping in this checkout. `max_mojo` resolves to the library named `max`, whose `:max_srcs` filegroup supplies the Mojo glob. Its BUILD file also identifies a HAL overlay selected by `--config=hal-device-context`; that alternate source selection needs its own build configuration audit. An installed wheel’s exact contents require that distribution’s manifest; this table establishes the repository build route.
''')
    text += '<div class="llama-file-table"><table><thead><tr><th>Alias → library / source root</th><th>Prepared source input</th><th>Declared dependencies / complete source</th></tr></thead><tbody>'
    for name in ['builtin_kernels','extensibility','nn','linalg','algorithm','kv_cache','layout','builtin_primitives','max_mojo','weights_registry','quantization']:
        item = package_inputs(repo,sources,name)
        relevant = sum(row['package']==name for row in FILES)
        deps = ' · '.join('<code>'+html.escape(dep)+'</code>' for dep in item['deps'])
        text += (f'<tr data-prepared-package="{name}"><td><code>{item["label"]}</code><br>'
                 f'<code>{html.escape(item["root"])}</code><br>library <code>{item["library_name"]}</code></td>'
                 f'<td>{len(item["files"])} <code>.mojo</code> files in the source input; {relevant} mapped below<br>'
                 f'<code>{html.escape(item["source_spec"])}</code><br>'
                 f'<a href="startup_prepared_{name}.json">Complete prepared file list</a></td>'
                 f'<td>{deps}<br>'+L('pkg_'+name+'_build','name = "'+item['library_name']+'",','BUILD.bazel')
                 +' '+L('pkg_'+name+'_exports','', '__init__.mojo')+'</td></tr>')
    text += '</tbody></table></div>'
    text += md('''
Read a dependency arrow as “this package can import/link that package.” The `nn` glob also prepares convolution, MLA, recurrent-model and other implementations. The `linalg` glob includes device/precision variants. Those inputs enter the reusable package build, but the ordinary Llama graph selects its own operations. [All 26 direct production labels and every registered operation](startup_packages.html) remain available separately.

```text
builtin_kernels ──► nn ───────────► linalg ──► target matmul / vendor bindings
       │            ├────────────► algorithm ──► CPU / GPU rowwise
       │            ├────────────► kv_cache + layout ──► page/tensor views
       │            └────────────► max_mojo ──► device context / runtime
       ├───────────► extensibility ──► registration + input/output/fusion ABI
       └───────────► builtin_primitives ──► allocations / copies / buffer plan

These are selected explanatory edges. The table gives every declared deps edge.
```
''')
    text += '</section><section id="stages"><h2>The model stages and their implementation chains</h2>'
    text += md(f'''
For one 512-token initial prefill, `T=512`; for one ordinary decode, `T=1`. Ragged batches flatten current rows to `T=Σ Q_b`. Hidden width `D=4096`, query heads `H=32`, KV heads `Hkv=32`, head width `d=128`, FFN width `I=11008`, vocabulary `V=32000`, layers `L=32`. Decode attends to the existing cache plus the newly appended K/V row.

| Stage | Input → output | Exact graph / numerical chain |
|---|---|---|
| 00 · Tokenizer | text → `(T,)` IDs | Python tokenizer + checkpoint tokenizer assets; outside the Mojo numerical package |
| 01 · Embedding | `(T,)` → `(T,4096)` | `Embedding → mo.gather → builtin_kernels/gather_scatter → nn/gather_scatter` |
| 02 · Pre-attention RMSNorm ×32 | `(T,4096)` → same | `RMSNorm → mo.reduce.rms_norm → rowwise_normalization → algorithm.rowwise` |
| 03 · Q/K/V projection ×32 | `(T,4096)` → `(T,12288)` | `StackedLinear → linear → mo.matmul → linalg.matmul → device dispatch` |
| 04 · RoPE + split + cache write ×32 | flat QKV → `Q′(T,32,128)` + retained K′/V | `mo.rope_split_store.ragged.paged → nn/rope_split_store + rotary helpers + KV views` |
| 05 · Cached causal attention ×32 | Q′ + layer K′/V pages → `(T,32,128)` | `mo.mha.ragged.paged → cache adapter → nn/kv_cache_ragged → CPU/GPU MHA` |
| 06 · O projection + residual ×32 | `(T,4096)` → same | `Linear → matmul`; `mo.add → elementwise` |
| 07 · Pre-FFN RMSNorm ×32 | `(T,4096)` → same | Same rowwise RMSNorm code with the second layer gamma |
| 08 · Gate/up + SiLU/product ×32 | `(T,4096)` → `(T,22016)` → `(T,11008)` | Unquantized MLP joins gate/up weights → matmul → split → SiLU(gate) × up |
| 09 · Down + residual ×32 | `(T,11008)` → `(T,4096)` | `Linear → matmul`; `mo.add → elementwise` |
| 10 · Last-row selection + final norm | `(T,4096)` → `(B,4096)` | `gather(offsets[1:]-1)` followed by rowwise RMSNorm |
| 11 · Untied LM head | `(B,4096)` → `(B,32000)` | Separate `lm_head.weight → Linear → matmul`; logits cast to FP32 |
| 12 · Sampling | `(B,32000)` + policy → `(B,1)` token IDs | `TopKSampler → sampler.fused_token_sampling → nn.topk → CPU/GPU sampling` |

{L('llama',label='Llama module and class selection')} · {L('config',label='Config and stacked flags')} · {L('attention',label='Actual attention call order')} · {L('linear','def _can_used_fused_mlp','Gate/up fusion gate')} · {L('transformer',label='Last-row / norm / head order')}

**QKV and gate/up are already joined at the Python graph level on the ordinary unquantized route.** `stacked_qkv=False` means the checkpoint stores separate weights; `StackedLinear` still concatenates them for its matmul. Similarly, `stacked_mlp=False` selects `MLP`, whose `_can_used_fused_mlp()` returns true when both encoding and quant config are absent. The logical Q/K/V and gate/up branches remain distinct slices, even when they share one projection.
''')
    text += '<section id="embedding"><h3>01 · Embedding: indexed reads, then general tensor machinery</h3>'
    text += md(f'''
```text
token IDs (T,) + embedding weight E(32000,4096)
    → Embedding: gather(E, IDs, axis=0)
    → mo.gather / Gather.execute
    → nn.gather_scatter.gather → elementwise target dispatch
    → X(T,4096), where X[t,j] = E[ID[t],j]
```

{L('llama_embedding',label='Embedding graph')} → {L('reg_gather_scatter',label='Registered gather')} → {L('llama_gather',label='Indexed read implementation')} → {L('llama_functional',label='CPU/GPU elementwise mapper')}

The embedding is an indexed row read, so its mathematical operation has no matrix-contraction MACs. The same gather implementation family selects the last hidden row of each request before final norm/head. Encoded embeddings add dequantization explicitly; [inspect the encoded branch](startup_llama_device_kernels.html#encoding).
''')
    text += '</section><section id="rmsnorm"><h3>02 / 07 / final · RMSNorm: reduce, then scale</h3>'
    text += md(f'''
```text
hidden row x[4096] ───────────────┐
      │ cast to accumulation type│ retain/reload row values
      ▼                          ▼
 sum(x[j]^2) → /4096 → +eps → rsqrt → inv_rms
                                  │
 gamma[4096] ──────────────────────┤
                                  ▼
                      y[j] = x[j] * inv_rms * gamma[j]
```

{L('norm',label='Python RMSNorm')} → {L('reg_reductions',label='ReduceRMSNorm wrapper')} → {L('reg_rowwise_normalization',label='Actual rowwise RMSNorm body')} → {L('llama_rowwise',label='Row reduce/map')} → {L('llama_row_cpu',label='CPU launch')} / {L('llama_row_gpu',label='GPU launch')}

`ReduceRMSNorm` checks equal input/output shape, binds input/output fusion functions and passes the known width 4096 as a compile-time coordinate when available. The body accumulates squares in `get_accum_type[dtype]`, divides by width, adds epsilon, applies reciprocal square root and learned scaling. Its `multiply_before_cast` parameter controls whether gamma multiplication precedes the cast back to input dtype. Static width can enable cached row values instead of a second global read; that is a source capability, not a measured traffic guarantee.

There are 64 per-layer norm applications plus final norm. Their gamma weights differ; the numerical code is shared. This route reaches **`builtin_kernels/rowwise_normalization.mojo`**, which imports `algorithm.rowwise`. The separate `nn/normalization.mojo` file appears in sampling dependencies; it is not the decoder RMSNorm body on this route.
''')
    text += '</section><section id="qkv"><h3>03 · QKV: three checkpoint matrices, one logical projection</h3>'
    text += md(f'''
```text
checkpoint Wq(4096,4096) ─┐
checkpoint Wk(4096,4096) ─┼─ concat rows → Wqkv(12288,4096)
checkpoint Wv(4096,4096) ─┘                    │
                                             ▼
normed X(T,4096) ────────────────► X @ Wqkv.T → QKV(T,12288)
                                             │
                      [ Q:4096 | K:4096 | V:4096 ] per token
```

{L('llama_stacked','def _concat_child_weights(','Concatenate child weights')} → {L('llama_stacked','def __call__(self, x: TensorValue)','StackedLinear call')} → {L('linear',label='linear')} → {L('reg_linalg','struct MatmulGPU','GPU wrapper')} / {L('reg_linalg','struct MatmulCPU','CPU wrapper')} → {L('llama_matmul',label='Target matmul entry')} → [device implementation files](startup_llama_device_kernels.html#matmul)

The contraction is `T × 4096 × 12288 = 3T × 4096²` MACs per layer. Joining weights changes how the graph groups projections, not this mathematical count. Weight concatenation can be folded/prepared with graph constants; the exact placement depends on compilation/initialization. A checkpoint already storing `qkv_proj.weight` skips child concatenation.

**The actual next operation is RoPE/split/store.** `AttentionWithRope.__call__` does not directly invoke the older `fused_qkv_ragged_matmul` helper on this ordinary unquantized route. The registered `mo.fused_qkv_matmul.ragged.paged` family is available in P1 for paths that emit it; its presence is not proof that this graph uses it. [Inspect alternatives and fusion conditions](startup_llama_device_kernels.html#encoding).
''')
    text += '</section><section id="rope-store"><h3>04 · RoPE/split/store: one input, query output plus cache side effects</h3>'
    text += md(f'''
```text
QKV(T,12288) + input_row_offsets + freqs_cis + layer index
   │ current token → request b → absolute position p = old_cache_length[b] + t
   │ paired rotary math: [a,b] → [a*cos-b*sin, b*cos+a*sin]
   ├─ Q → rotate → Q′(T,4096) → view (T,32,128)       [transient output]
   ├─ K → rotate → K′[layer,p,head,depth] ──► KV page [retained write]
   └─ V ─────────► V [layer,p,head,depth] ──► KV page [retained write]
```

{L('kernels',label='Python custom-op contract')} → {L('reg_kernels','mo.rope_split_store.ragged.paged"','Registered wrapper')} → {L('rope_kernel',label='Paged ragged launch')} → {L('llama_fused_rope',label='Paired rotary math')} / {L('llama_rope_math',label='Rotary index convention')} / {L('llama_ragged_utils',label='Request lookup')} / {L('kv_types',label='Paged storage view')}

The input is a flat joined QKV buffer. The explicit returned tensor contains rotated Q; K and V become retained cache writes. Llama’s safetensors ordering selects the matching rotary pairs. V is not rotary-transformed. `freqs_cis` is cast/moved to the appropriate tensor type/device by the Python caller. The `fuse` parameter and layout define how the source combines rotation and storage; runtime cache buffers and their keepalive ownership remain external to the parametric package.
''')
    text += '</section><section id="attention-math"><h3>05 · Paged attention: fused tiled QK → softmax → PV</h3>'
    text += md(f'''
```text
Q′(Q,32,128)          layer K′/V views, S = old cached positions + Q
       │                         │ page lookup + masked tile reads
       └────────────┬────────────┘
                    ▼
       score tile = Q′ @ K′.T / sqrt(128)
                    │ causal mask: key_position <= query_position
                    ▼
       online softmax: running maximum m, denominator l
                    │ probability tile @ V
                    ▼
       running numerator o → normalize o/l → output(Q,32,128)
```

{L('kernels','def flash_attention_ragged(','Python MHA custom operation')} → {L('reg_attention',label='Registered paged MHA')} → {L('reg_kernels',label='Flat-operand cache adapter')} → {L('ragged_kernel',label='Typed cache attention')} → {L('ragged_kernel','def _flash_attention_dispatch[','Layer K/V + mask dispatch')} → {L('mha',label='GPU selection')} / {L('llama_mha_cpu',label='CPU implementation')}

The teaching matrix for a fresh 512-token request is `(32,512,512)` scores; decode after 512 cached positions has `(32,1,513)`. The flash implementation works on tiles with running statistics/numerators rather than requiring a separately materialized full score/probability matrix. Mask, layer, valid lengths and page mapping affect which keys each query may read. The two mathematical contractions cost `2 × H × d × visible_query_key_pairs` MACs per layer; initial causal prefill has `512×513/2` visible pairs per head.

The CPU/GPU adapter obtains `get_key_cache(layer)` and `get_value_cache(layer)` from the same typed collection written by RoPE/store. Decode dispatch metadata carries relevant query/cache lengths and partition hints. The selected backend may use split-K partial buffers and a combine step; [see the device file map](startup_llama_device_kernels.html#attention). [Animate the attention arithmetic](architecture_math.html) and [inspect physical KV addressing](kv_cache.html).
''')
    text += '</section><section id="ffn"><h3>06–09 · Output projection, residuals and joined gate/up FFN</h3>'
    text += md(f'''
```text
X ───────────────────────────────► + ─► R (attention residual)
    pre-attn norm → attention → O ─┘      │
                                         ├──────────────────────────────┐
                                         ▼                              │
                                  pre-FFN RMSNorm                       │
                                         │                              │
                          matmul with joined Wgate/up(22016,4096)        │
                                         │                              │
                            split [ gate(11008) | up(11008) ]           │
                                         │                              │
                                  SiLU(gate) * up                       │
                                         │                              │
                            Wdown(4096,11008) projection ─────────────► +
                                                                      next X
```

{L('linear','def _can_used_fused_mlp','MLP fusion gate')} → {L('linear','gate_out, up_out = ops.split(','Joined output split')} → {L('reg_elementwise',label='SiLU wrapper')} → {L('llama_activations',label='SiLU arithmetic')} · {L('reg_elementwise','@extensibility.register("mo.mul")','Gate product')} · {L('reg_elementwise','@extensibility.register("mo.add")','Residual add')}

O uses `T×4096×4096` MACs. Gate/up jointly use `T×4096×22016`, or `2T×4096×11008`; down uses `T×11008×4096`. SiLU and multiply/add are elementwise work outside that contraction count. The normal unquantized MLP joins gate/up because its fusion eligibility guard passes; encoded paths may instead emit separate projections.

The elementwise wrappers provide scalar/SIMD functions and tensor-access contracts. The graph compiler can fuse compatible functions into projection epilogues or rowwise loads/stores, subject to dependency and access rules. A residual add or split in the logical graph therefore does not automatically mean a separate kernel launch or intermediate allocation. [Follow fusion and the output ABI](map_to_mogg.html).
''')
    text += '</section><section id="tail"><h3>10–12 · Last row, final norm, head and separately compiled sampling</h3>'
    text += md(f'''
```text
32nd layer hidden rows H(T,4096)
   + input_row_offsets(B+1)
   → gather(H, offsets[1:]-1) → last_h(B,4096)
   → final RMSNorm → separate lm_head weight projection → logits(B,32000)
   → cast to FP32 → decoder output handed to sampling graph
   → policy tensors: temperature / top-k / top-p / min-p / seed
   → fused token sampling → token IDs(B,1) → scheduler / next decode
```

{L('transformer',label='Exact decoder tail')} · {L('llama','if config.tie_word_embeddings:','Conditional weight tying')} · {L('sampler',label='TopKSampler graph')} → {L('kernels','def topk_fused_sampling(','Sampling custom-op builder')} → {L('reg_kernels','struct Struct_fused_token_sampling:','Registered sampler')} → {L('llama_topk',label='CPU/GPU sampler dispatch')} → {L('llama_sampling_exports',label='Sampling API dispatcher')} → {L('llama_topk_fi',label='Actual fused logits sampler')}

Ordinary Llama 2 has an untied output head. The shared implementation only ties it when config/weight resolution requests it. Normal next-token logits use one last row per request, so the head contraction is `B×4096×32000`, including during prefill; optional full/additional logits change the row count. Sampling runs in its own compiled graph using the same session/device. It is not necessarily a CPU step: the wrapper selects CPU or GPU by target. On CPU, `max_k==1` selects argmax; on GPU, `nn.topk` forwards policy values to the common fused sampler.

The ordinary GPU call uses `from_logits=True`, fusing temperature scaling, softmax, min-p and top-k/top-p rejection sampling without a full intermediate probability matrix. The sampling API dispatches this non-distribution-emitting call to `topk_fi`; cluster helpers have an additional distribution-output gate. Cooperative row reductions use {L('llama_sampling_coop',label='coop_row workspace and synchronization')} when that launch geometry is selected.

Optional penalties and vocabulary bitmasks add their own operations and state: {L('llama_sampling',label='Penalty/frequency implementation')} · {L('llama_gather','def apply_packed_bitmask[','Packed vocabulary masking')}. Their presence in P1 does not enable those policies by itself. [Sampling and scheduling lesson](sampler_serving.html).
''')
    text += '</section></section><section id="cache"><h2>Which buffers live where?</h2>'
    text += md(f'''
```text
P1 implementation code     named model weights          request cache pool
   *.mojoc / imports       E, Wqkv, Wo, Wgate/up, ...     [blocks,2,L,page,Hkv,d]
   reusable / shared       retained by initialized M1   retained across decode
           │                       │                            │
           └────────────► specialized code reads weights        │
                                   │                            │
request tokens/offsets → current hidden/QKV/Q rows ───────────────┤
                        transient activations      write K′/V + read past K′/V
                                   │                            │
                                   └────────► output logits / next token

cache metadata: lookup[request,logical_page] + old lengths + dispatch lengths
cache lifetime: assign page → write current layer K′/V → attend → retain
               → next decode append → release/reuse when manager policy permits
```

{L('kv_types',label='6D cache collection and external buffer lifetime')} · {L('reg_primitives',label='Allocation/view/copy primitives')} · {L('llama_buffer_plan',label='Buffer plan')} · [KV manager ownership](build_startup.html#q14) · [AsyncRT execution](asyncrt_execution.html)

| Resource | Concrete Llama example | Source / lifetime rule |
|---|---|---|
| Cache payload | Logical dense axes `[blocks,2,32,page_size,32,128]`; `2` distinguishes K/V | `PagedKVCacheCollection` provides per-layer views; runtime retains the owning buffers externally |
| Token address | `logical_page = position // page_size`; `slot = position % page_size`; physical block comes from request lookup | Cache view computes physical strides/indexing; page stride may include padding |
| Per-token KV at 2 bytes | `2×32 layers×32 heads×128 depth×2 bytes = 524288 bytes = 0.5 MiB` | Analytical payload, excluding metadata, padding and any encoded scales |
| 512 valid tokens | `512×0.5 MiB = 256 MiB` per request | At page size 128, four request-assigned pages cover these tokens |
| Decode token at position 512 | Payload becomes `513×0.5 = 256.5 MiB`; five pages cover 640 slots = 320 MiB capacity | A cache manager assigns/reserves a fifth page from the pool; this does not imply a fresh allocator call for each token |
| Current Q | `(T,32,128)` | Temporary query output; K′ and V are the retained attention inputs |
| Past keys and values | Previously written K′/V at every layer | Decode recomputes the new token’s projections, then reads retained past K′/V |
| Projection scratch / attention partials | Target/fusion/partition-dependent | Kernel wrappers and backend source expose additional allocations; exact peak memory needs compiled plan or measurement |

The CPU fused matmul wrapper explicitly documents its dtype-dependent scratch behavior. The GPU matmul wrapper has distinct epilogue/compute-fusion paths. Thus the architecture’s logical tensors and payload arithmetic are not a complete allocator/traffic trace. {L('reg_linalg','var c_buf = Optional[DeviceBuffer[dtype]]()','CPU fused output scratch')} · [Memory-planning lesson](mgp_plan.html).
''')
    text += '</section><section id="runtime"><h2>How these files connect to AsyncRT and the driver</h2>'
    text += md(f'''
```text
S1 device/runtime context + initialized M1
    → execute(request buffers, cache inputs)
    → MEF graph/readiness plan invokes registered primitives and kernels
    → inputs ready? ─ no → retain dependencies / schedule continuation
              │ yes
              ▼
      host wrapper → DeviceContext → enqueue selected device work
              │ device completion / ready output
              ▼
      output async values → sampling → response / next decode
```

{L('reg_primitives','from max.runtime.async_value import AnyAsyncValueRef','Primitive AsyncValue imports')} · {L('llama_async_value',label='Mojo AsyncValue bridge')} · {L('llama_device_context',label='DeviceContext API')} · {L('llama_asyncrt',label='CPU runtime queries')} · {L('invokable','MEFInvokable','Native MEF executor')} · {L('async','class AsyncValue','Native readiness value')}

`builtin_primitives` supplies buffer allocation, planned-buffer access, tensor views and host/device copies. `max_mojo` exposes device/runtime APIs; native AsyncRT and driver libraries propagate as link/runtime dependencies. AsyncRT coordinates ready/error values and CPU work; the device driver submits GPU work. A GPU kernel’s internal TMA/barrier pipeline is a separate mechanism from host AsyncRT scheduling. [AsyncRT](asyncrt_execution.html), [driver submission](driver.html) and [lifetimes](lifetime.html) contain the full boundary walkthroughs.
''')
    return text+'</section>'


def device_lesson(sources, repo, md):
    def L(alias, needle=None, label=None):
        return source(sources,alias,needle,label)

    text = '<nav class="in-page"><a href="startup_llama_kernels.html">← Llama stage/file map</a><a href="build_startup.html#q7">Startup P1</a><a href="#matmul">Projection dispatch</a><a href="#attention">Attention dispatch</a><a href="#encoding">Encoding branches</a><a href="#file-map">Backend files</a></nav>'
    text += md('''
**SOURCE · Selectable implementations, with their gates.** These files are prepared by reusable `linalg`, `nn` and related packages. The caller’s operation, target, dtype, shapes and fusion contract determine which path is reached. The page describes source conditions; a compiler dump or trace is needed to identify the exact generated specialization or launch sequence of a concrete run.

```text
one prepared package set P1
    │
    ├─ device: CPU / NVIDIA / AMD / Apple
    ├─ encoding: unquantized / supported encoded path
    ├─ shape: prefill rows / decode rows / cache length / head width
    ├─ fusion: ordinary output / epilogue / computed output
    └─ defines + hardware capability + dispatch acceptance
            ▼
        selected implementation and parameters → specialized host/device code
```
''')
    text += '<section id="matmul"><h2>Projection dispatch: actual M/N/K, then target gates</h2>'
    text += md(f'''
Weights are stored as `(out_dim,in_dim)` and the projection evaluates `X @ W.T`. The logical contraction is `M×K` times `K×N`. For one request, ordinary prefill has `M=512`; decode has `M=1`. A batched decode has `M=B`, so “decode always uses GEMV” is incorrect.

| Projection | M | N | K | Per-layer mathematical MACs |
|---|---|---|---|---|
| Joined QKV | current rows | 12288 | 4096 | `M×4096×12288` |
| Attention O | current rows | 4096 | 4096 | `M×4096×4096` |
| Joined gate/up | current rows | 22016 | 4096 | `M×4096×22016` |
| FFN down | current rows | 4096 | 11008 | `M×11008×4096` |
| Last-row LM head | B requests | 32000 | 4096 | `B×4096×32000`; once after all layers |

```text
mo.matmul → MatmulCPU / MatmulGPU → linalg.matmul._matmul_impl
    │
    ├─ CPU → cpu.matmul → impl._matmul_cpu_dispatch
    │         ├─ applicable GEMV / Apple Accelerate
    │         └─ baseline or CPU-feature tile kernel + scratch/packing
    │
    └─ GPU → _matmul_gpu_impl
              ├─ applicable Apple small-M GEMV / simdgroup matmul
              ├─ explicit vendor define → vendor BLAS
              ├─ Blackwell → default SM100 dispatch
              ├─ H100 → SM90 dispatch if accepted
              ├─ compatible multistage route → tuned / generic tiles
              ├─ if not already returned: M==1 or N==1 → GEMV (non-FP8)
              └─ remaining compatible vendor / naive fallback
```

{L('reg_linalg','struct MatmulGPU','GPU wrapper')} → {L('llama_matmul',label='Shared entry')} → {L('llama_matmul_gpu',label='GPU decision source')} · {L('llama_matmul_cpu_impl',label='CPU decision source')}

| Source decision | What it means for this model |
|---|---|
| Runtime M, static N/K where available | The same model can select different launch geometry at prefill and decode |
| `multi_gemm_cond` | Includes row count, N alignment, K alignment/size and backend-specific checks; it is not only a “prefill” flag |
| Ampere tuned shapes | On A100, matching half-precision transposed-weight shapes may use a tuned config; generic multistage configurations remain available |
| H100 dispatch status | A false acceptance result falls through to other supported paths; the model name does not guarantee a particular Hopper kernel |
| Blackwell target | SM100 default matmul dispatch runs earlier than the generic GEMV fallback, so single-row decode can still reach target-specific matmul logic |
| Apple gates | Small-batch GEMV and simdgroup matmul have explicit size/dtype/precision checks |
| AMD gates | Format/alignment and gfx950 static-shape conditions select structured, four-wave, split-K or generic paths |
| `MODULE_USE_VENDOR_BLAS` | Explicitly selects vendor-backed projection work when enabled |
| Remaining vendor fallback | Requires supported operand/output dtypes and target/define checks; vendor matmul may need a separate epilogue pass |

{L('llama_matmul_gpu','var multi_gemm_cond =','GEMM geometry gate')} · {L('llama_matmul_gpu','if n == 1 or m == 1:','Later GEMV fallback')} · {L('llama_matmul_gpu','MODULE_USE_VENDOR_BLAS','Vendor define')} · {L('llama_vendor_matmul',label='Vendor tensor adapter')} · {L('llama_vendor_blas',label='BLAS calls')}

`//max:linalg` declares dependencies on `//max:_cublas` and `//max:_rocblas`. Their Mojo APIs and native libraries are separate from the reusable matmul source package. {L('pkg_linalg_build','name = "linalg",','linalg BUILD')} · {L('pkg__cublas_build','mojo_library(','cuBLAS BUILD')} · {L('pkg__rocblas_build','mojo_library(','rocBLAS BUILD')}. The target selection determines which binding is used.

**Precision:** a float32 graph is not an automatic guarantee of IEEE FP32 GPU multiply. The shared GPU entry permits TF32 by default for compatible paths; `use_tf32=False` tightens that entry’s contract. CPU FP32 uses IEEE FP32. Float32, BF16 and low-precision branches must be described using their actual source checks. {L('llama_matmul','use_tf32: Bool = True','Matmul precision parameter')}.
''')
    text += '</section><section id="attention"><h2>Attention dispatch: same 128-wide heads, different current/cache lengths</h2>'
    text += md(f'''
```text
ordinary Llama: 32 query heads / 32 KV heads / depth 128
               group = query_heads / KV_heads = 1
                         │
           mo.mha.ragged.paged + mask + lengths + cache view
                         ▼
          nn.kv_cache_ragged → GPU mha.flash_attention_dispatch
                         ├─ CPU target uses CPU MHA through earlier adapter
                         └─ GPU target
                              ├─ NVIDIA generic / Hopper / Blackwell
                              ├─ AMD structured / streaming / RDNA
                              └─ Apple enabled prefill / decode / fallback

initial prefill: Q=512, cache-before=0,   visible keys grow 1..512
ordinary decode: Q=1,   cache-before=512, visible keys=513
```

{L('ragged_kernel','def _launch_flash_attention_with_mask[','CPU/GPU adapter')} · {L('mha',label='GPU dispatch tree')} · {L('llama_decode_partitions',label='Decode partition heuristics')}

| Target source branch | Selection conditions / role |
|---|---|
| Generic NVIDIA attention | Supported attention dtype/depth/capability and configuration; fused tile loops and decode partition paths are in `gpu/mha.mojo` |
| Hopper prefill | H100, applicable half-precision route, mask/valid-length conditions and configured flash algorithm select `sm90/mha.mojo` |
| Blackwell FA4 | SM10x + a mask safe outside valid bounds + supported dtype/ragged-valid-length conditions selects the FA4 dispatch; both prefill and decode can use it |
| Deep-head special path | The shared code has depth 256/512 carveouts. Llama’s `d=128` does not enter that deep-head carveout |
| AMD | Device family, query lengths, dtype/depth and backend config choose structured prefill, decode, streaming or RDNA implementations |
| Apple | Enable flags, supported depth/dtype/device checks choose the separate prefill/decode kernels or fallback |
| Decode split-K | Selected paths partition the historical K/V range for parallelism; partition partials are combined with correct softmax rescaling |

{L('mha','comptime fa4_route =','Blackwell mask/dtype gate')} · {L('mha','comptime if depth == 256 or depth == 512:','Deep-head carveout')} · {L('llama_attn_sm90',label='Hopper dispatch')} · {L('llama_attn_sm100_dispatch',label='Blackwell dispatch')}

**Blackwell file roles form one cooperating kernel.** `dispatch.mojo` chooses/launches; `kernel.mojo` coordinates warp roles; `load_warp.mojo` stages Q/K/V; `mma_warp.mojo` computes QK/PV; `softmax_warp.mojo` updates probabilities/statistics; `correction_warp.mojo` rescales and normalizes output; `smem.mojo` describes shared storage/barriers. These are source modules, not seven mandatory independent device launches.

```text
selected FA4 kernel
    load warp ─► staged Q/K/V ─► MMA warp: QK scores
                                     │
                               softmax warp: m,l,P
                                     │
                               MMA warp: P@V partial o
                                     │
                           correction: rescale + normalize → output
    shared memory / tensor memory / barriers synchronize the warp roles
```

For a selected FA4 workspace split-K route, the source stores **locally normalized** outputs plus fused **log2-domain LSE** values. The combine consumes these buffers directly:

```text
o_partial   [P, current_query_rows, 32 heads, 128 depth] = local O_r / l_r
lse_partial [P, current_query_rows, 32 heads]           = log2(l_r) + m_r

m_star = max_r(lse_r)
global_lse = log2(sum_r(exp2(lse_r - m_star))) + m_star
weight_r = exp2(lse_r - global_lse)
final_output = sum_r(weight_r * o_partial_r)
```

{L('llama_attn_sm100_combine',label='FA4 combine implementation')} · {L('llama_attn_sm100_softmax',label='Online softmax file')} · {L('llama_attn_sm100_correct',label='Output correction file')}. Its `exp2/log2` domain matches the producer; natural-exponential formulas cannot consume these stored values unchanged. Partition count/workspace/grids are backend-specific. In the SM100 FA4 path, the main MHA source documents which supplied dispatch metadata fields are consumed and that FA4 sizes its own automatic partition count. [Run the existing attention math animation](architecture_math.html).
''')
    text += '</section><section id="encoding"><h2>Encoded-weight branches: what changes after the support gate</h2>'
    text += md(f'''
The exact supported encodings in this pinned Llama architecture are `gptq`, `q4_k`, `q4_0`, `q6_k`, `float32`, `bfloat16`, `float8_e4m3fn`, `float4_e2m1fnx2`. Files and devices must also pass resolution checks. These are distinct checkpoint/graph paths; package preparation itself does not quantize arbitrary FP16 weights.

{L('config','SUPPORTED_ENCODINGS','Encoding support set')} · {L('model_config','if encoding not in supported_encodings:','Actual acceptance guard')} · [Complete validation order](build_startup.html#q9).

| Resolved model path | Python / registered operation connection | Prepared numerical files |
|---|---|---|
| Unquantized | `AttentionWithRope → StackedLinear → mo.matmul`; `MLP` joins gate/up when allowed | Ordinary matmul + rowwise norm + RoPE/store + cached MHA files in [the main map](startup_llama_kernels.html) |
| GGUF Q4/Q6 | `GGUFQAttentionWithRope` emits separate encoded Q/K/V cache-aware projections; packing/repacking preserves the encoded format’s contract | `nn/kv_cache_ragged`, `quantization/qmatmul`, `qmatmul_k`, applicable quantized wrappers |
| GPTQ | `GPTQAttentionWithRope` emits quantized cache-aware QKV with group-size/scales and optional activation-permutation repacking | `builtin_kernels/quantization`, `quantization/qmatmul_gpu`, `nn/kv_cache_ragged` |
| FP8 / block-scaled low precision | Quant config, scale layout and hardware checks choose scaled matmul/quantization routes | `linalg/fp8_quantization`, `block_scaled_quantization` and applicable target-specialized sources |
| Encoded embedding/head | Embedding explicitly gathers then dequantizes when its weight encoding requests it; the output projection follows its own encoded linear path | Gather + registered dequant/matmul wrappers; dtype/encoding may differ by component |

{L('llama','attention_cls = functools.partial(','Attention class selection')} · {L('attention','class GGUFQAttentionWithRope(','GGUF class')} · {L('attention','class GPTQAttentionWithRope(','GPTQ class')} · {L('kernels','"mo.unfused_qkv_matmul.ragged.paged.gguf_quantized"','GGUF operation')} · {L('kernels','GPTQ_gpu_repack_b4_g128','GPTQ repacking call')} · {L('reg_quantization',label='Encoded registered wrappers')}

```text
P1 precompile: packed-matmul / dequant / repack implementation code
                            │
resolved encoded checkpoint bytes + scale/zero-point/permutation metadata
                            │ graph / compiler / initialization if needed
                            ▼
                  target-compatible packed weight buffers
                            │ every execution
                            ▼
                selected encoded matmul → floating activation output
                            │
                  applicable RoPE/store + cache-aware attention
```

The plain `mo.fused_qkv_matmul.ragged.paged` family is also reusable package code: its wrapper adapts cache buffers and calls `generic_fused_qkv_matmul_kv_cache_paged_ragged`. It differs from the ordinary current `StackedLinear → RoPE/split/store` call sequence. It must be emitted by a caller or a proved compiler rewrite to claim it is selected. {L('reg_attention','mo.fused_qkv_matmul.ragged.paged"','Plain fused cache-QKV registration')} · {L('ragged_kernel','def generic_fused_qkv_matmul_kv_cache_paged_ragged[','Cache-aware QKV implementation')}.

Scaled, quantized, MoE, MLA, convolution, state-space, distributed and speculative-decoding implementations may share these source packages. Their preparation is reusable platform coverage. The ordinary single-device Llama 2 graph does not acquire those model mechanisms merely because their files appear in a package glob.
''')
    return text+'</section>'
