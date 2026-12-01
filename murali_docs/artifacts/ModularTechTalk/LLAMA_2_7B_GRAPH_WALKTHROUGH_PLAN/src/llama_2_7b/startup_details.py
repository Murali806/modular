"""Source-backed explanations for every branch of the startup call tree."""
from functools import lru_cache

from catalog import load_sources, resolve
from content import ref as R, section as Q


@lru_cache(maxsize=1)
def evidence():
    return load_sources()


def link(alias, needle, label, occurrence=1):
    point = resolve(evidence(), alias, needle, occurrence)
    return f'[{label}](sources.html?file={alias}&line={point["line"]})'


def expand(c):
    assert c['slug'] == 'build_startup' and len(c['sections']) == 4
    c['sections'] += [
        Q('Architecture catalog + Python serve dependencies: two different catalogs', f'''
```text
BUILD.bazel
  load all_arches.bzl → ALL_ARCHITECTURES (Python build labels)
  deps = ALL_ARCHITECTURES + entrypoint / pipeline / engine / serve libraries
       │ imports are available in the launcher environment
       ▼
architectures/__init__.py → register_all_models() → lazy registry entries
       │ checkpoint architectures + requested task select a runtime entry
       ▼
llama3/arch.py → llama_arch (SupportedArchitecture)
```

| Content | Comes from | What it supplies |
|---|---|---|
| Build architecture catalog | {link('all_arches','ALL_ARCHITECTURES =','all_arches.bzl · full list')} | Python target labels for Llama, BERT, DeepSeek, Gemma, Qwen, image/audio models and other built-ins; dependencies available to the binary |
| Runtime architecture catalog | {link('architecture_catalog','def register_all_models','architectures/__init__.py')} | Lazy architecture imports and registration in `PIPELINE_REGISTRY`; build availability alone does not select a model |
| Selected Llama contract | {link('arch','llama_arch =','llama3/arch.py')} | `LlamaForCausalLM` → `Llama3Model`, `Llama3Config`, `TextTokenizer`, `TextContext`, text-generation task, `Llama3BatchProcessor`, `PagedMemoryPlanner`, supported encodings and safetensors/GGUF adapters |
| CLI / orchestration | {link('build','name = "_entrypoints"','_entrypoints library')} | Entry-point modules and dependencies such as Click, Pydantic, Hugging Face Hub, transformers, requests, sentencepiece, uvicorn and uvloop; see the complete dependency list |
| Launcher-specific libraries | {link('build','name = "pipelines"','pipelines binary')} | `_entrypoints`, allocator, native `_core`, engine, pipelines/context/lib, profiling, serve configuration/telemetry, artifacts, interpreter operations and CLI helpers |
| Conditional dependencies | Same `BUILD.bazel` | Bazel `select(...)` controls platform/backend additions; every listed optional path is not active in this single-device Llama route |

The `llama3` directory name identifies MAX's shared implementation. The checkpoint's `architectures = ["LlamaForCausalLM"]` selects that registered contract; the model name does not force Llama 3 dimensions onto Llama 2.

| Binary attribute | Meaning at build / launch |
|---|---|
| `srcs = ["pipelines.py"]` | Python program source |
| `deps = ALL_ARCHITECTURES + [...]` | Python import graph, including dependencies reaching native bindings |
| `data = [...]` | Runtime files such as NVSHMEM host library; Linux branches stage jemalloc preload |
| `env = ...` | Launcher environment, including relevant platform preload behavior |
| `mojo_deps = PROD_MOJOPKGS` | Production precompiled Mojo packages and their transitive runtime dependencies |
''', [R('build','name = "pipelines"'),R('all_arches','ALL_ARCHITECTURES ='),R('architecture_catalog','def register_all_models'),R('arch','llama_arch =')],open=True),
        Q('Native engine / driver bindings: Python wrappers and the C++ boundary', f'''
```text
pipelines binary → max.engine + max.driver → max._core native extension
                        │                  │
                        │                  ├─ Device / Buffer bindings
                        │                  └─ native device-context references
                        └─ InferenceSession wrapper
                             → native _InferenceSession
                             → Engine::Context
                             → shared CPUDevice / AsyncRT + device contexts
```

| Layer | Source | Contents / result |
|---|---|---|
| Python engine dependency | {link('engine_build','name = "engine"','engine/BUILD.bazel')} | Engine API depends on `_core`, driver, graph, profiler, validation hooks, Mojo/Python interop and NumPy |
| Python driver dependency | {link('driver_build','name = "driver"','driver/BUILD.bazel')} | Driver wrappers depend on `_core`, core types, dtype and NumPy |
| Native extension target | {link('core_build','name = "_core.bindings"','max/BUILD.bazel · _core.bindings')} | Nanobind extension `module_name = "_core"`, source `_core.cpp`, linked module libraries and AsyncRT Python bindings; generated `_core` stubs describe the same APIs |
| Native module registration | {link('core_module','NB_MODULE(_core, m)','_core.cpp · NB_MODULE')} | Registers `mlrt`, `driver`, `engine`, `graph`, dtype, profiler, safetensors and other submodules; performs package/config discovery at import |
| Native module implementations | {link('core_modules_build','name = "modules"','modules/BUILD.bazel')} | `driver.cpp`, `engine.cpp`, `graph.cpp` and supporting modules link `DriverPython`, `EnginePython`, `GraphPython`, AsyncRT and MAX native library targets |
| Session wrapper | {link('engine','self._impl = _InferenceSession(','engine/api.py')} | Normalizes devices/options; creates native session implementation and retains it |
| Session binding | {link('session_native','InferenceSession::InferenceSession(','InferenceSession.cpp')} | Converts device specs/context references into driver configs and creates the native engine context |
| Driver device binding | {link('device_native','DeviceContext','Device.cpp')} | Python device handles connect to native device contexts |
| Driver buffer binding | {link('buffer_native','Buffer','Buffer.cpp')} | Buffer shape, dtype, device allocation, copies and lifetime enter native APIs |
| Engine/runtime context | {link('engine_context','Engine::Context::create','EngineContext.cpp')} | Connects compiler/runtime configuration, CPU runtime and device resources |

Native bindings are callable infrastructure. P1 supplies parametric operation implementations. A `.mojoc` package is not the `_core` shared library, and creating a session is not executing the decoder. The [session reader](session.html), [AsyncRT values](asyncrt_values.html) and [driver reader](driver.html) expand those boundaries.
''', [R('engine_build','name = "engine"'),R('driver_build','name = "driver"'),R('core_build','name = "_core.bindings"'),R('core_module','NB_MODULE(_core, m)'),R('session_native','InferenceSession::InferenceSession('),R('engine_context','Engine::Context::create')]),
        Q('PROD_MOJOPKGS → P1: origin, complete package list, source and packaging', f'''
```text
MODULE.bazel: mojo_aliases(name="mojo")
    │ repository rule in bazel/mojo_aliases.bzl writes @mojo//:mojo.bzl
    ▼
PROD_MOJOPKGS
    ├─ @mojo//:std                   → Mojo/stdlib/std
    ├─ 23 //max:<package> aliases    → real kernels/src or mojo/max targets
    ├─ //max/driver/.../_hal         → hardware interfaces
    └─ //max/driver/.../machine      → machine/device support
          │ each real BUILD: mojo_library(srcs, deps, ...)
          ▼
mojo precompile → <target>.mojoc + MojoInfo(import paths, mojodeps, ccdeps)
          │ Python rule collects direct AND transitive MojoInfo
          ▼
runfiles + import directories + compiler/linker + needed shared libraries
          │ environment makes these discoverable by the launched process
          ▼
P1 = reusable installed/launch-accessible implementation package set
```

**26 default direct labels**, derived from the source. [Open the complete package table and kernel inventory](startup_packages.html): every package has a one-line role, exact source root, complete `BUILD.bazel` and `__init__.mojo` links.

**Llama 2 7B kernel files:** [Package preparation → every model stage → file-by-file jobs and complete source](startup_llama_kernels.html#prep). Follow [prefill/decode device dispatch and encoded alternatives](startup_llama_device_kernels.html) for the selection conditions. The focused map connects the model to projection, rowwise norm, rotary/cache, attention, sampling, buffer and AsyncRT files; complete prepared source lists are linked per package.

| Question | Exact mechanism / source |
|---|---|
| Where is the constant? | {link('package_aliases','PROD_MOJOPKGS =','mojo_aliases.bzl · generated template')} writes `@mojo//:mojo.bzl`; it is generated Starlark, not a hand-maintained file under `max/` |
| Which packages are excluded? | `python`, `test_utils`, and test-only MAX `testdata` are excluded from the direct production set; a Python dependency may separately reach Mojo/Python interop transitively |
| Are there internal additions? | `INTERNAL_KERNEL_MOJOPKGS` is appended; the repository-rule attribute defaults to `[]` in this open-source invocation. `_hal` and `machine` are included source-built packages despite the variable name `INTERNAL_PACKAGES` |
| What do aliases resolve to? | `max_aliases()` maps `//max:<name>` to the corresponding real package directory; optional overrides change that mapping |
| What is the artifact? | {link('mojo_library_rule','Precompiles sources into a mojoc file.','mojo_library wrapper')} and {link('mojo_rule_patch','mojo_precmp_file =','pinned rules_mojo patch')} establish `.mojoc`, built with `mojo precompile`; `P1` is a teaching identity for the set |
| What is in a package? | Reusable Mojo code/type/registration information and imported dependencies. Optional `bitcode_libs` embeds LLVM bitcode for later links. C++ link dependencies propagate separately |
| How does Python receive it? | {link('py_binary_rule','collect_transitive_mojoinfo(','modular_py_binary')} scans Python `deps`; `mojo_test_environment(data=mojo_deps + [transitive_mojo_deps])` stages the closure |
| How is runtime discovery configured? | `MODULAR_MOJO_MAX_IMPORT_PATH`, driver, compiler-runtime, linker/LLD, shared-library and system-library variables come from the computed toolchain/runfile environment |
| How does an installed package discover P1? | {link('core_module','std::optional<std::filesystem::path> find_package_root()','_core package-root discovery')} checks wheel/Conda roots using `bin/mojo`, then config override setup supplies `<root>/lib/mojo` as the default Mojo import path; existing environment/config choices have defined precedence |
| Which native libraries travel with it? | {link('mojo_env_rule','CompilerRT comes in via','mojo_test_environment')} collects toolchain tools and C++ shared-library deps: CompilerRT through `std`, AsyncRT bindings through MAX |
| When is this built? | Package build/installation or Bazel runfile preparation precedes serving. A request reuses initialized code and state; it does not rebuild the launcher or every package |

**Packaging boundary:** this source proves the Bazel launcher/runfiles route. An installed distribution must provide the corresponding packages and libraries; the exact wheel layout requires that distribution's build manifest. No wheel or package binary is generated by this documentation task.

**Kernel connection:** P1 includes `builtin_kernels`, which registers graph-operation wrappers. Those wrappers import `nn`, `linalg`, `algorithm`, `kv_cache`, layouts and optional vendor/quantization modules through BUILD dependencies. `builtin_primitives` registers allocation/copy/readiness operations separately. [Browse all registered entries by module](startup_packages.html#registrations), then [follow Llama-specific operations](#q15).
''', [R('module_build','mojo_aliases('),R('package_aliases','PROD_MOJOPKGS ='),R('py_binary_rule','collect_transitive_mojoinfo('),R('mojo_env_rule','CompilerRT comes in via'),R('mojo_library_rule','Precompiles sources into a mojoc file.')],open=True),
        Q('Metadata / task / encoding resolution: inputs, origins and outputs', f'''
```text
CLI flags + config defaults
    │ PipelineArgs.from_flat_kwargs → PipelineConfig.from_args
    ├─ model repo / local directory → config.json → Hugging Face config
    ├─ architectures + task flag    → PIPELINE_REGISTRY → llama_arch
    ├─ files / tensor metadata     → inferred or explicitly requested encoding
    └─ generation/tokenizer files  → tokenizer and sampling defaults
          ▼
resolved architecture, task, weight paths, cast policy and device specs
          ▼
memory plan + bound pipeline factory (constructor runs in model worker)
```

| Item | Where it comes from | What is carried forward |
|---|---|---|
| Model ID and user policy | {link('entrypoint','def cli_serve(','pipelines.py · cli_serve')} | `--model`, task/devices/encoding flags, runtime/sampling/KV options; `PipelineArgs.from_flat_kwargs` creates structured input |
| Model metadata | {link('hf_config_loader','def load_huggingface_config(','_hf_config.py')} | `AutoConfig.from_pretrained` from the model repo or local directory; a process-wide metadata cache avoids repeated loads |
| Llama dimensions | Checkpoint `config.json` read by the loader | Architecture, hidden/intermediate size, layers, attention/KV heads, vocab, RoPE and norm parameters; later model config uses these values |
| Architecture selection | {link('registry','def architecture_for_config(','PipelineRegistry')} and {link('arch','llama_arch =','llama_arch')} | `LlamaForCausalLM` + text-generation task selects the shared Llama implementation and its adapters/planner |
| Task inference | {link('serve_entry','PIPELINE_REGISTRY.retrieve_pipeline_task','serve entry')} | When task is undefined, infer from architecture registration. Ambiguous/unknown names follow registry errors; explicit task selects the matching contract |
| Generation policy | {link('model_config','def _make_generation_config(','MAXModelConfig generation loader')} | `generation_config.json` through `GenerationConfig.from_pretrained`, with defined fallback behavior; feeds sampling defaults |
| Tokenization | {link('registry','model_path=pipeline_config.model.model_path,','registry text-tokenizer arguments')} | Selected tokenizer receives model path, revision, trust-remote-code policy, max length and chat template; its assets come from the model repo |
| Weight repo/files | {link('hf','class HuggingFaceRepo','HuggingFaceRepo')} + resolved model config | Model and weight repositories can differ; explicit paths or discovery select compatible files; actual weight loading occurs later |
| Encoding inference | {link('model_config','def _infer_quantization_encoding(','_infer_quantization_encoding')} | Reads user choice, filename/weight metadata and repo/config information; returns encoding and any allowed dtype-cast bookkeeping |
| Final resolver output | {link('model_config','def _resolve_weights_and_encoding(','_resolve_weights_and_encoding')} | `(encoding, (cast_from, cast_to), weight_paths, device_specs)` after support/file/device checks |

Metadata and installed architecture code have separate origins: metadata describes the checkpoint; registry code describes MAX's supported behavior. Live device capacity and cache occupancy are supplied by planning/runtime accounting.
''', [R('entrypoint','def cli_serve('),R('hf_config_loader','def load_huggingface_config('),R('serve_entry','PIPELINE_REGISTRY.retrieve_pipeline_task'),R('model_config','def _resolve_weights_and_encoding(')],open=True),
        Q('Supported encoding? → error OR continue: the actual checks', f'''
```text
_select_encoding_and_dtype_cast(config, default_encoding)
   │ encoding + optional allowed cast
   ▼
encoding ∈ llama_arch.supported_encodings?
   ├─ NO → ValueError("quantization_encoding of ... not supported ...")
   └─ YES
       ├─ discover compatible files when paths are absent
       ├─ validate final architecture / model / weight paths
       ├─ derive effective device specs (CPU-only encoding can route to CPU)
       └─ encoding supported on each selected device?
            ├─ NO → device/encoding ValueError
            └─ YES → resolved tuple → planned factory → worker construction
```

The exact support guard is in {link('model_config','if encoding not in supported_encodings:','model_config.py · support guard')}; `PipelineConfig._model_with_resolved_weights` supplies the architecture's supported/default encodings and weight format.

| Source contract | Value in this pinned revision |
|---|---|
| Supported Llama encodings | `gptq`, `q4_k`, `q4_0`, `q6_k`, `float32`, `bfloat16`, `float8_e4m3fn`, `float4_e2m1fnx2` |
| Architecture default | `q4_k`; used in resolution, not an instruction to quantize arbitrary files |
| Explicit dtype-cast directions | `float32 ↔ bfloat16`, additionally checked against device support |
| Original saved checkpoint metadata | FP16; `float16` is absent from the supported set, so the downstream successful route is conditional |
| Passing the first guard | Further checks still require compatible files, valid model paths and device support |

{link('config','SUPPORTED_ENCODINGS','Complete supported-encoding declaration')} · {link('model_config','def _resolve_dtype_cast(','Complete cast validator')} · [Original checkpoint gate](#q2).
''',[R('model_config','if encoding not in supported_encodings:'),R('pipeline_config','def _model_with_resolved_weights('),R('config','SUPPORTED_ENCODINGS'),R('model_config','def _resolve_dtype_cast(')],open=True),
        Q('Planning and worker setup: what crosses the process boundary', f'''
```text
parent / supervisor
  PipelineConfig + selected architecture
    → MemoryEstimator.plan(...)
    → MemoryPlan + tokenizer + bound factory
    → ServingTokenGeneratorSettings
    → multiprocessing "spawn"
        │ serialized config / factory arguments / bound plan
        ▼
model worker (fresh process)
  model_factory()
    → TextGenerationPipeline.__init__
    → S1 + initialized decoder + cache manager + sampler
    → worker warm-up / capture / scheduler / readiness sequence
```

| Object / work | Source and owner |
|---|---|
| Memory plan | {link('registry','memory_plan = MemoryEstimator.plan(','registry planning')} uses the selected architecture and {link('planner','class PagedMemoryPlanner','PagedMemoryPlanner')}; plan holds effective device specs, planned batch/length limits, cache budget and reservations |
| Bound factory | {link('registry','factory_kwargs: dict[str, Any] =','registry factory binding')} binds pipeline config, model class, format adapters, tokenizer and memory plan; obtaining the factory is distinct from invoking it |
| API settings | {link('serve_entry','pipeline_settings = ServingTokenGeneratorSettings(','serve setup')} carries the model factory/config/tokenizer/plan into serving startup |
| Worker construction | {link('model_worker','multiprocessing.get_context("spawn")','spawn boundary')} creates a fresh process; parent object addresses and metadata-cache identity are not shared |
| Actual pipeline instance | {link('model_worker','pipeline = model_factory()','worker factory invocation')} constructs the worker-owned pipeline and native runtime state |

For the API/supervisor/IPC sequence, open the [parent startup reader](../../max_serve_llama2_7b_startup_call_stack.html). For memory origins and page ownership, follow [KV cache](kv_cache.html) and [lifetime](lifetime.html).
''',[R('registry','memory_plan = MemoryEstimator.plan('),R('serve_entry','pipeline_settings = ServingTokenGeneratorSettings('),R('model_worker','pipeline = model_factory()'),R('model_worker','multiprocessing.get_context("spawn")')]),
        Q('TextGenerationPipeline.__init__: complete construction order', f'''
Inputs come from the registry's bound factory: `pipeline_config`, selected `pipeline_model`, `weight_adapters`, `tokenizer`, and `memory_plan`. The constructor retains the request-serving objects listed below.

| Order | Source action / contents | Result / ownership |
|---|---|---|
| 01 | Retain config; read `planned_max_batch_size`; require Hugging Face config | Worker pipeline has effective batch/config limits; missing model config raises an error |
| 02 | `load_devices(memory_plan.require_device_specs())`; retain tokenizer | Concrete device handles and tokenizer reference |
| 03 | Construct structured-output helper and obtain vocab size | Tokenizer-derived constraints/vocabulary used by auxiliary graphs |
| 04 | Create `InferenceSession` with devices and precompiled/export MEF policy | `self.session = S1`; details in [session creation](#q12) |
| 05 | Create `BatchLabelScorer`, then `configure_session(session)` | Auxiliary scoring helper and compiler/runtime settings |
| 06 | Resolve weight paths; require `PipelineModelWithKVCache`; enter initialization validator | Weight-file selection and KV-capable model contract |
| 07 | Construct model with S1, devices, KV config, `load_weights`, adapter, logits policy and plan | Decoder weights/config/spec/compile/init; details in [model construction](#q13) |
| 08 | Read finalized `kv_params`; call `load_kv_manager` with cache budget and limits | `self._kv_manager`; details in [KV and sampler](#q14) |
| 09 | Optional vision cache when model supports vision encoding | Branch exists in shared text-generation code; plain Llama 2 has no vision encoder |
| 10 | Choose CPU sampler if `sample_on_host`, otherwise first model device | Explicit sampler device handle |
| 11 | Compile ordinary sampler and optional constraint-bitmask sampler | Retained initialized auxiliary engine models |
| 12 | Merge decoder and sampler `compiled_modules` | Graph-role → compiled callable registry |
| 13 | Optional pinned generated-token buffer and identity logit offsets | Reusable per-worker sampling/copy resources |

```text
TextGenerationPipeline (model worker owns it)
├─ pipeline_config / memory-plan-derived limits / tokenizer / devices
├─ session S1 ───────── compile / initialize policy and native contexts
├─ _pipeline_model ─── finalized config + compiled decoder / M1
├─ _kv_manager ─────── retained cache pool + request/page accounting
├─ _sampler_* ──────── initialized sampler model(s)
└─ structured-output / label-scoring / optional reusable staging buffers
```

{link('pipeline','class TextGenerationPipeline(','Complete class and constructor source')} is the exact class declaration; `TextGenerationPipelineInterface` is a separate interface. [Follow constructor events](#animation).
''',[R('pipeline','class TextGenerationPipeline('),R('pipeline','session = InferenceSession('),R('pipeline','self._pipeline_model = pipeline_model('),R('pipeline','self._kv_manager = load_kv_manager('),R('pipeline','self.compiled_modules = {')],open=True),
        Q('InferenceSession → S1: inputs, normalization and native context', f'''
```text
pipeline: concrete devices + runtime MEF options
    ▼
InferenceSession.__init__
    ├─ validate mutually constrained artifact options / configure MefStore
    ├─ normalize device list; preserve first occurrence; ensure host CPU
    ├─ create native _InferenceSession from device/context references
    └─ retain Python wrapper + native implementation
          ▼
native session → engine driver configs → Engine::Context
          ├─ compiler / Mojo kernel-library configuration
          ├─ shared CPU runtime / AsyncRT access
          └─ retained device-context references
```

| Item | Comes from / contains | Source |
|---|---|---|
| Devices | `MemoryPlan` effective specs → loaded driver devices, then passed by the pipeline | {link('pipeline','devices=[*self._devices],','constructor arguments')} |
| Artifact policy | Runtime `precompiled_mefs` / `export_mefs` | Same call site; Python session validates and configures MEF store policy |
| Host CPU | Session ensures a CPU device even when user devices are GPUs | {link('engine','host_cpu = CPU()','host CPU normalization')} |
| Native session | `_InferenceSession` constructed from normalized devices and runtime/compiler options | {link('engine','self._impl = _InferenceSession(','Python → native call')} |
| Native engine context | Device specs and context refs, driver configs, shared initialization context and CPUDevice | {link('session_native','InferenceSession::InferenceSession(','native constructor')} and {link('engine_context','Engine::Context::create','engine context creation')} |
| Pipeline retention | `self.session`; same S1 passed to decoder, KV setup and sampler loader | {link('pipeline','self.session = session','S1 retention')} |
| Post-creation settings | `PipelineConfig.configure_session`: debug/compiler/runtime options and defines | {link('pipeline_config','def configure_session(','session configuration')} |

At the constructor return, session identity exists; decoder weights, compiled C1, initialized M1 and request activations are later resources. The session uses the shared CPU runtime; the diagram does not promise a private per-session thread pool. [Open the full S1 walkthrough](session.html).
''',[R('pipeline','session = InferenceSession('),R('engine','host_cpu = CPU()'),R('session_native','InferenceSession::InferenceSession('),R('pipeline_config','def configure_session(')]),
        Q('Pipeline model → weights / config / GraphSpec: exact origin chain', f'''
```text
pipeline: resolved weight_paths → load_weights(paths) → Weights
    │ selected format adapter from llama_arch.weight_adapters
    ▼
Llama3Model → base setup → load_model(S1) → load_graphs(S1)
    ├─ _load_state_dict() → named WeightData dictionary
    ├─ _create_model_config() → initialize + finalize Llama3Config
    ├─ graph_specs(config) → single / tensor-parallel / data-parallel branch
    │    └─ single: Llama3(config) → _load_weights → GraphSpec(...)
    ├─ compile_and_init_graphs(S1, specs)
    │    └─ trace G1 → compile/reuse MEF C1 → initialize weights → M1
    └─ wire batch processor → retained decoder and compiled_modules
```

| Product | Contents and origin | Complete source |
|---|---|---|
| `Weights` | File-backed named tensors from `resolved_weight_paths()` and `load_weights`; format chooses safetensors or GGUF adapter | {link('pipeline','weights=load_weights(weight_paths),','pipeline load arguments')} |
| State dictionary | Adapter converts checkpoint names/data to MAX names; safetensors removes `model.` prefix; format-specific casts/quantized transforms follow their explicit branches | {link('adapter','LLAMA_SAFETENSOR_MAPPING =','weight_adapters.py')} and {link('model','def _load_state_dict(','model state loader')} |
| Base model state | Config, memory plan, devices/device refs, KV policy, weight loader, adapter, return-logits policy and batch processor | {link('pipeline_model_base','class PipelineModel(','PipelineModel base')} |
| Initialized config | `Llama3Config.initialize` reads pipeline policy, dtype/device/KV options and effective max length | {link('model','def _finalized_config(','_finalized_config')} |
| Finalized config | `finalize` combines Hugging Face dimensions, actual state dictionary, RMSNorm/bias/logits policy; resolves weight-dependent implementation details | {link('config','def finalize(','Llama3Config.finalize')} |
| Single-device module | `Llama3(config)` builds embedding, 32 checkpoint-described transformer layers, final norm and head; `_load_weights` binds named tensors | {link('model','def _single_device_spec(','single-device spec')} |
| `GraphSpec` | Module, graph name `llama3`, symbolic input tree bound to batch processor, named weights; explicit custom extensions default empty | {link('spec','class GraphSpec','GraphSpec definition')} |
| Traced graph G1 | Typed symbolic token inputs, row offsets, logits count, KV inputs, operations and weight references | {link('spec','def trace(','GraphSpec.trace')} and [graph scaffold](graph_scaffold.html) |
| Compilation + init | `compile_and_init_graphs` compiles/reuses MEFs, initializes bindings and returns role-keyed compiled callables | {link('spec','def compile_and_init_graphs(','compiler/init helper')} |
| Retained decoder | `load_graphs` stores `compiled_modules`, extracts engine models, optionally releases host-weight references, wires batch processor and returns decoder M1 | {link('model','def load_graphs(','load_graphs complete flow')} |

The effective max sequence length comes from the bound memory plan. Configuration finalization reads metadata and actual tensor state; it does not replace runtime cache allocation. `GraphSpec`, G1, C1 and M1 have distinct roles and identities. Follow [decoder trace](decoder_trace.html), [compile/cache routes](compile_cache.html) and [initialization](initialization.html).
''',[R('pipeline','weights=load_weights(weight_paths),'),R('adapter','LLAMA_SAFETENSOR_MAPPING ='),R('model','def _finalized_config('),R('model','def _single_device_spec('),R('spec','def compile_and_init_graphs(')],open=True),
        Q('KV manager + sampler: separate memory, metadata and executable graphs', f'''
```text
finalized decoder kv_params + MemoryPlan.available_cache_memory
    ▼
load_kv_manager → validate budget / batch / page size
    ├─ compile-only virtual device → fake manager; no GPU allocation
    ├─ default Jenga → JengaKVCacheManager.create(...)
    └─ allowed legacy opt-out → page-count calculation → PagedKVCacheManager
          │ owns device cache allocation and request/page bookkeeping
          ▼
per-request logical token positions → physical cache blocks
          │ batch metadata addresses these buffers; model stores/reads K and V
          ▼
decoder logits → sampler graph(s) → generated-token buffer → response update
```

| KV input | Origin / purpose |
|---|---|
| `kv_params` | Finalized model config: cache layout/dtype, layer/head dimensions, page size, devices and leaf/group structure |
| `max_batch_size`, `max_seq_len` | Memory-plan-derived batch and model length limits |
| `available_cache_memory` | Planned cache budget after model/workspace/reservations; not checkpoint metadata |
| `session` | Same S1 supplied by the pipeline; used where cache support needs compiled/runtime work |
| DI/model/input-token policy | Runtime config and model name supplied to manager selection; explicit feature branches |

{link('kv_registry','def load_kv_manager(','Complete manager loader')} checks nonempty planned budget, positive batch size and page size at least 128 and divisible by 128. {link('kv_registry','def _use_jenga_kv_cache(','Manager-selection policy')} selects Jenga by default; `MODULAR_USE_LEGACY_KV_CACHE=1` requests the compatible legacy branch. This is the policy in the pinned revision, not an assertion that every historic MAX version uses Jenga.

{link('jenga_manager','class JengaKVCacheManager','Jenga manager source')} and {link('legacy_manager','class PagedKVCacheManager','legacy manager source')} contain allocation/page/prefix bookkeeping. Legacy sizing reserves its null block and requires one max-length request to fit. KV payload remains on its allocated device; host bookkeeping is not a copy of every cached K/V tensor. [Cache buffers and addressing](kv_cache.html) explain the memory contract.

| Sampler action | Contents / source |
|---|---|
| Device choice | CPU if `sample_on_host`, otherwise `self._devices[0]`; {link('pipeline','self._sampler_device: Device =','sampler device selection')} |
| Graph construction | {link('pipeline','def load_sampler_graphs(','load_sampler_graphs')} constructs `TopKSampler` from sampling policy, device, bitmask flag and tokenizer vocab size |
| Graph variants | Ordinary `GraphRole.SAMPLER`; add `SAMPLER_BITMASK` when constraints may fire |
| Compile and initialize | Each sampler becomes a `GraphSpec`; `compile_and_init_graphs` uses S1; sampler models are separate from decoder M1 |
| Retained output objects | `_sampler_without_bitmask`, optional `_sampler_with_bitmask`, merged `compiled_modules`, optional reusable pinned generated-token buffer and identity logit offsets |
| Request use | Decoder logits → configured logits processing/sampling → token IDs → staged host copy if needed → context/response and KV step |

{link('sampler','class TopKSampler','Complete sampling implementation')} · [Sampling/response path](sampler_serving.html) · [Prefill/decode reuse](prefill_decode.html). The KV manager preserves history; the sampler chooses the next token. Both are retained by the worker pipeline and reused across iterations.
''',[R('pipeline','self._kv_manager = load_kv_manager('),R('kv_registry','def load_kv_manager('),R('kv_registry','def _use_jenga_kv_cache('),R('pipeline','def load_sampler_graphs('),R('sampler','class TopKSampler')],open=True),
        Q('Which packaged implementations connect to this Llama serving path?', f'''
```text
Llama Python operation
   → graph op name + typed operands / attributes
   → KernelLibrary / native Analysis / MojoRegistry
   → registered wrapper + applicable device qualifier
   → nn / linalg / algorithm implementation and specialization
   → compiled code + MEF plan → init → AsyncRT → driver launch
```

| Llama computation | Graph operation / wrapper family | One-line purpose / connected source |
|---|---|---|
| Embedding and row selection | Gather wrappers | Select embedding/logit rows; {link('reg_gather_scatter','@extensibility.register("mo.gather")','gather implementation')} |
| RMSNorm | `mo.reduce.rms_norm` | Normalize each hidden row by RMS and learned scale; {link('reg_reductions','mo.reduce.rms_norm','normalization wrapper')} |
| Q/K/V, O and FFN projections; LM head | `mo.matmul` CPU/GPU variants | Multiply activation rows by projection weights; {link('reg_linalg','struct MatmulGPU','GPU matmul wrapper')} / {link('reg_linalg','struct MatmulCPU','CPU variant')} |
| Ordinary unquantized Q/K/V | `StackedLinear → linear → mo.matmul` | Concatenate separate checkpoint Q/K/V weights for one projection, then RoPE/split/store; {link('llama_stacked','class StackedLinear(','actual projection path')} |
| Alternative cache-aware Q/K/V | `mo.fused_qkv_matmul.ragged.paged` family | Available for callers that emit it; distinguish this family from the ordinary current projection path; {link('reg_attention','mo.fused_qkv_matmul.ragged.paged"','registered alternative')} |
| RoPE + split + KV-store | `mo.rope_split_store.ragged.paged` | Rotate Q/K at token positions, split heads and write new KV; {link('reg_kernels','mo.rope_split_store.ragged.paged"','wrapper')} → {link('rope_kernel','def rope_split_store_paged_ragged[','lower computation')} |
| Cached causal attention | `mo.mha.ragged.paged` | Compute attention using current query rows and paged historical K/V; {link('reg_attention','mo.mha.ragged.paged"','wrapper')} → {link('reg_kernels','def _execute_mha_ragged_paged_scalar_args[','cache-view adapter')} → {link('ragged_kernel','def generic_flash_attention_kv_cache_ragged[','attention dispatch')} |
| SwiGLU / residuals | Elementwise/composite implementations | Apply SiLU-gating, product and residual add; {link('reg_elementwise','@extensibility.register("mo.silu")','SiLU wrapper')} and {link('reg_elementwise','@extensibility.register("mo.add")','residual-add wrapper')} |
| Next-token selection | Sampling implementation + graph kernels | Process logits and sample configured next-token IDs; {link('sampler','class TopKSampler','sampler module')} |
| Allocation, copies and readiness | `@register_internal` primitive functions | Manage buffer/view/async dependencies around numerical kernels; {link('reg_primitives','@register_internal(','runtime primitive source')} |

These are source-connected families, not a captured exact launch list. QKV stacking, fusion, shapes, dtype and target settings determine which registered variants survive compilation. Quantization, MLA, convolution, state-space and distributed entries in P1 remain cataloged but are not thereby active in this single-device unquantized Llama walkthrough.

[Open the complete Llama stage and kernel-file map](startup_llama_kernels.html#stages): it explains joined QKV, joined gate/up FFN, rowwise RMSNorm, paged K/V writes/reads, final-row logits and CPU/GPU sampling with exact source chains. [Inspect backend files and selection gates](startup_llama_device_kernels.html#file-map).

{link('graph','class KernelLibrary','KernelLibrary Python')} creates native `Analysis`. {link('graph_analysis','M::Graph::Python::Analysis::ensureModule()','Analysis::ensureModule')} imports built-in declarations even with no user paths; `MojoRegistry` indexes them. {link('registration_api','def register(','Registration selection source')} defines `type`, `api`, `arch`, `model` matching and precedence. [MO → MAP selection](mo_to_map.html), [MAP → MOGG](map_to_mogg.html), [Mojo code generation](mojo_codegen.html) and [AsyncRT execution](asyncrt_execution.html) follow the remaining transformations.
''',[R('graph','class KernelLibrary'),R('graph_analysis','M::Graph::Python::Analysis::ensureModule()'),R('registration_api','def register('),R('reg_linalg','struct MatmulGPU'),R('reg_attention','mo.mha.ragged.paged"')])
    ]
