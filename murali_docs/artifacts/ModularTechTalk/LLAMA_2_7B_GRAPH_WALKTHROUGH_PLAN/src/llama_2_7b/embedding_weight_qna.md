<p class="embedding-scope"><b>SOURCE</b> · This follows the reader’s single-device, unquantized Llama configuration through the shared <code>Llama3</code> implementation and a safetensors checkpoint. The geometry is Llama 2 7B, <code>E.shape = (32000, 4096)</code>. GPU calls below describe the CUDA backend in the source.</p>

**Yes. The downloaded checkpoint is stored as a file on disk. The loader exposes its numerical tensor data through host memory. During compiled-model initialization, the runtime allocates GPU storage and schedules the host-to-GPU copy. The embedding kernel subsequently reads that GPU table.** [Download path](source:download) · [Host tensor storage](source:mapped-storage) · [Embedding initialization contract](source:embedding)

<div class="weight-values"><p><b>Green text identifies storage containing the actual trained numbers.</b> For this example, the complete E payload contains 131,072,000 values. At two bytes per value, that is 262,144,000 bytes, or 250 MiB.</p></div>

```values
Hugging Face checkpoint
         │ download selected weight files
         ▼
DISK / SSD / HDD / mounted filesystem
  checkpoint file → tensor entry model.embed_tokens.weight
  [ actual serialized E values, shape (32000,4096) ]
         │ map file and access its tensor byte range
         ▼
HOST RAM / system DRAM, commonly DDR
  E_host → mapped checkpoint pages or a converted host buffer
  [ actual E values accessible through a host pointer ]
         │ compiled model INIT → allocate + enqueue H→D copy
         ▼
GPU MEMORY / VRAM, typically HBM or GDDR on a discrete GPU
  E_device → retained GPU buffer
  [ actual E values used by the embedding gather ]
         │ current IDs select rows on every execution
         ▼
GPU ACTIVATION X, shape (number_of_input_tokens,4096)
```

The arrows describe the model’s storage lifecycle. An operating-system page cache can already hold the downloaded file’s pages in RAM. Mapping the file provides a virtual-memory view, and pages become resident as needed. A dtype conversion can create additional host storage. The diagram’s host and GPU boxes describe a discrete-GPU deployment. [Native mapping](source:mapped-storage) · [Adapter conversion](source:adapter) · [GPU copy](source:cuda-copy)

<nav class="embedding-qna-nav" aria-label="Embedding questions">
<a href="#embedding-vocabulary">Vocabulary and E</a>
<a href="#embedding-disk">Checkpoint on disk</a>
<a href="#embedding-host">Host RAM</a>
<a href="#embedding-constructor">Weight constructor</a>
<a href="#embedding-bind">Bind trained values</a>
<a href="#embedding-graph">Graph.add_weight</a>
<a href="#embedding-compiler">Compiler passes</a>
<a href="#embedding-gpu">Exact GPU transfer</a>
<a href="#embedding-reuse">Inference and lifetime</a>
</nav>

<h3 id="embedding-vocabulary">01.1 · What exactly are the vocabulary and the embedding matrix?</h3>

| Object | Contents | How serving uses it |
|---|---|---|
| Tokenizer vocabulary and rules | Text pieces, integer IDs, special-token and encoding rules | Convert a prompt into IDs |
| Trained embedding parameter E | A dense numerical matrix with 32000 rows and 4096 columns | ID `i` selects row `E[i, :]` |
| `Weight` Python object | Name, dtype, shape, intended device and optional encoding metadata | Declare the parameter while building the model |
| Concrete host/device buffer | Serialized or in-memory numerical payload | Supply the values for the compiled lookup |

Your “vocab dict of embedding vectors” corresponds mathematically to **token ID → a 4096-value learned vector**. The checkpoint stores this as a named tensor. The tokenizer owns the text-to-ID mapping. The row index joins the two. [Tokenizer](source:tokenizer) · [Embedding](source:embedding)

```text
prompt text → tokenizer → IDs [1, 15043, 3186]   (illustrative IDs)
                               │     │    │
                               ▼     ▼    ▼
E has 32000 rows          row 1  row 15043  row 3186
Each selected row has 4096 trained coordinates.
```

```values
                       4096 learned coordinates per row
                      ┌────────────────────────────────┐
token ID     0         │ E[0,0]       ...     E[0,4095]   │
token ID     1         │ E[1,0]       ...     E[1,4095]   │
                      │               ...              │
token ID 31999         │ E[31999,0]   ... E[31999,4095]   │
                      └────────────────────────────────┘
                      Complete trained matrix E
```

<h3 id="embedding-disk">01.2 · Does E arrive as a binary artifact and get stored on a hard disk first?</h3>

**Yes, for the download path.** The numerical parameters arrive inside checkpoint files. A safetensors file contains a metadata header and a binary tensor-data payload. A large model can use several checkpoint shards. The embedding is one named tensor among the model’s parameters. Its entry identifies its dtype, shape and byte offsets. [Safetensors loader](source:safetensors-load) · [Tensor byte range](source:mapped-storage)

In this checkout, `load_weights()` accepts **`.safetensors` and `.gguf`**. A Hugging Face repository may also contain a PyTorch `.bin` checkpoint, but this loader’s supported extensions determine which files MAX can consume. Here, follow the `.safetensors` path. [Supported checkpoint formats](source:weights-load)

```text
TextGenerationPipeline.__init__(...)
└─ resolve model weight paths
   └─ model_config.resolved_weight_paths()
      ├─ online model repository
      │  └─ download_weight_files(model_id, selected_filenames, revision)
      │     ├─ existing local paths → use those paths
      │     ├─ all files in HF cache → use cached paths
      │     └─ cache miss → hf_hub_download(...) → local file paths
      └─ local model repository → paths under its local directory

load_weights(paths)
└─ SafetensorWeights(paths) for this example
```

“Disk” means the filesystem backing those local paths. It can be an SSD, HDD or mounted storage. An existing cached checkpoint can be reused on later starts. Downloading completes before this path opens the selected weight files. [Pipeline caller](source:pipeline-load) · [Path resolution](source:paths) · [Download and cache checks](source:download)

An illustrative shard layout is shown below. The actual filename depends on the selected checkpoint.

```text
model-00001-of-00002.safetensors
├─ header
│  └─ model.embed_tokens.weight
│     ├─ dtype          F16 or BF16 for a two-byte example
│     ├─ shape          [32000, 4096]
│     └─ data_offsets   [start, end] within tensor-data payload
└─ binary tensor-data payload
   ├─ ... other parameter byte ranges ...
   └─ E byte range, 250 MiB for the two-byte example
```

The byte range belongs to the file on disk. The next step exposes those bytes to the running process. [File mapping and sub-buffer calculation](source:mapped-storage)

<h3 id="embedding-host">01.3 · When do the actual values become available in host DDR/RAM?</h3>

**Who calls these functions? Is it called from `TextGenerationPipeline.__init__(...)`?**

**Yes. Both happen while `TextGenerationPipeline.__init__(...)` is running.** It creates the checkpoint reader first, then the Llama pipeline model’s constructor triggers access to the individual tensors. [Pipeline startup source](source:pipeline-startup)

The relevant constructor call contains these arguments, with other arguments omitted here.

```python
self._pipeline_model = pipeline_model(
    # Other configuration arguments...
    weights=load_weights(weight_paths),
    adapter=weight_adapters.get(weights_format(weight_paths)),
)
```

Python evaluates `load_weights(weight_paths)` **before entering `pipeline_model(...)`**. For this Llama path, `pipeline_model` is `Llama3Model`, and the safetensors adapter is `convert_safetensor_state_dict`. [Architecture registration](source:arch-adapter)

**The first part creates the checkpoint reader and retains the file mappings.**

```text
TextGenerationPipeline.__init__(...)
│
├─ weight_paths = model_config.resolved_weight_paths()
│
├─ evaluate weights=load_weights(weight_paths)
│  └─ load_weights(paths)
│     └─ format is safetensors
│        └─ SafetensorWeights(paths)
│           └─ SafetensorWeights.__init__(...)
│              ├─ inspect tensor keys in each file
│              ├─ remember tensor name → file index
│              └─ safe_open(filepath)
│                 └─ retain mapped file handles
│
└─ enter Llama3Model(..., weights=that_reader, adapter=...)
```

The returned `SafetensorWeights` object provides access to the named checkpoint tensors. Its constructor builds the file/key bookkeeping and retains the opened files. [Format selection](source:weights-format-select) · [Reader constructor](source:safetensors-load)

**The second part accesses tensor data while constructing the Llama pipeline model.**

```text
Llama3Model.__init__(...)
└─ LlamaModelBase.__init__(...)
   ├─ parent initialization
   │  ├─ self.weights = supplied SafetensorWeights reader
   │  └─ self.adapter = supplied Llama adapter
   │
   └─ self.load_model(session)
      └─ self.load_graphs(session)
         └─ self._load_state_dict()
            └─ parent _load_state_dict()
               └─ parse_state_dict_from_weights(...)
                  ├─ dict(weights.items())
                  │  └─ named SafetensorWeights views
                  │
                  └─ convert_safetensor_state_dict(...)
                     └─ _convert_safetensor_with_model_config(...)
                        └─ for each checkpoint parameter
                           └─ value.data()
                              └─ SafetensorWeights.data()
                                 └─ self._load_tensor()
                                    ├─ locate tensor's file
                                    ├─ get_buffer(self.name)
                                    ├─ cache the Buffer
                                    └─ return the Buffer
```

`LlamaModelBase.__init__` explicitly calls `self.load_model(session)`. `load_graphs()` then calls `_load_state_dict()` before constructing and compiling the graph. [Llama constructor and loading](source:llama-init) · [State-dictionary loading](source:pipeline-state-parser) · [State-dictionary parser](source:parse-weights)

For the embedding entry, the adapter’s loop reaches the following situation.

```text
safetensor_name = "model.embed_tokens.weight"

value
└─ a SafetensorWeights view for this particular tensor
   ├─ name = "model.embed_tokens.weight"
   └─ shares the original reader's file handles and buffer cache

max_name = "embed_tokens.weight"

new_state_dict[max_name] = value.data()
                           │
                           └─ WeightData
                              ├─ data  → host Buffer containing/accessing E
                              ├─ dtype → checkpoint element type
                              └─ shape → (32000,4096)
```

The adapter iterates over the checkpoint parameters, including E, and calls `value.data()` for each entry. The named views share the original file handles. [Adapter loop](source:adapter-loop) · [Named views](source:safetensors-items)

Therefore, **the immediate caller of `_load_tensor()` is `SafetensorWeights.data()`**. Its upstream caller is the Llama weight adapter, reached through the model constructor inside `TextGenerationPipeline.__init__`. At this point E is available through the host buffer. The GPU transfer follows later during compiled-model initialization. [Immediate caller](source:safetensors-data-call) · [Later initialization](source:compile-init)

<h4>The host memory view returned by the loader</h4>

The safetensors loader opens each file with `safe_open(filepath)`. This binding defaults to a **CPU device**. Native `SafeTensor::get()` maps the file through `device->memmapFile(path)`. A selected tensor is exposed as a sub-buffer over its byte range. [CPU default](source:safetensors-native) · [Native mapping](source:mapped-storage)

```text
SafetensorWeights.data()
├─ tensor = self._load_tensor()
│  ├─ locate the checkpoint file for model.embed_tokens.weight
│  ├─ file_handle.get_buffer("model.embed_tokens.weight")
│  │  └─ SafeTensor.getTensorMemory(info)
│  │     └─ parentBuffer.createSubBuffer(
│  │           8 + headerLength + tensor_data_offset,
│  │           tensor_byte_size)
│  ├─ cache the Buffer in _st_weight_map
│  └─ return the Buffer
└─ return WeightData(tensor, name, dtype, shape)
```

<div class="weight-values"><p><b>The actual trained values now live in the host-addressable buffer’s backing pages.</b> A Buffer object holds the reference and tensor metadata. The numbers are accessed through its memory pointer. Mapped pages are backed by the checkpoint file and serviced through the operating system’s memory system.</p></div>

A memory mapping can expose the full 250 MiB address range while physical page residency changes over time. Reading or copying the matrix causes the required pages to be accessed. An adapter cast, when selected, produces a buffer with the requested numerical representation. [Buffer loading and caching](source:safetensors-data) · [Adapter](source:adapter)

```values
checkpoint tensor byte range
              │ file-backed mapping
              ▼
       HOST VIRTUAL ADDRESS p_host
              │ maps to resident host memory pages
              ▼
       [ E[0,0] E[0,1] ... E[31999,4095] ]
              ▲
              │ Buffer / WeightData retain access to this storage
              │
       Python and native owners keep the buffer usable
```

Your term “on-device DDR in the host machine” is clearer as **host RAM / system DRAM** at this stage. A discrete GPU has its own device memory. Section 01.8 shows the copy between them.

<h3 id="embedding-constructor">01.4 · What does Weight.__init__ create, and why is it called?</h3>

The Llama graph-building code constructs its Python model with `Llama3(config)`. That constructs layers, including `Embedding`, whose constructor creates `self.weight`. The embedding declaration uses the model’s vocabulary size, hidden size, resolved dtype and device. [Llama model construction](source:single-model) · [Embedding constructor](source:embedding)

```python
self.weight = Weight(
    name or "weight",
    dtype,
    shape=(vocab_size, hidden_dim),
    device=device,
    quantization_encoding=quantization_encoding,
)
```

`Weight.__new__` creates a Python declaration that can exist outside a graph context. `Weight.__init__` stores its metadata. **The 250 MiB payload is supplied through the checkpoint-loading path described above.** [Weight construction](source:weight-init)

<!-- embedding-declaration -->

| Constructor field | Meaning for E |
|---|---|
| `name` | Parameter identifier. Model association assigns the full name, such as `embed_tokens.weight`. |
| `dtype` | Declared element type, such as BF16 in a compatible resolved configuration. |
| `shape` | Logical dimensions `(32000,4096)`. |
| `device` | Intended execution device, such as GPU 0. The graph uses this to request placement. |
| `quantization_encoding` | Optional packed representation metadata. The encoding path determines storage and dequantization. |
| `align` | Required byte alignment for the supplied parameter pointer. |
| `sharding_strategy` | Optional distribution across devices. This example uses one device. |
| `_placeholder` | Internal flag forwarded into external-constant handling. |
| `_has_alias` | Signals externally aliased storage, affecting placement and initialization-hoisting assumptions. |

These fields let graph construction and compilation reason about a parameter’s interface. The model’s host buffers supply its numerical content. [Weight fields](source:weight-init) · [Graph registration](source:add-weight)

<h3 id="embedding-bind">01.5 · Where is the host buffer associated with the model’s embedding?</h3>

The adapter maps checkpoint names into the Python model’s namespace. For the ordinary safetensors mapping, removing `model.` converts `model.embed_tokens.weight` into `embed_tokens.weight`. `model.load_state_dict()` checks the supplied values and retains the concrete array/buffer under that name. [Adapter mapping](source:adapter) · [Association](source:load-state)

The single-device startup path performs the name conversion, then associates the resulting host buffer with the model’s parameter.

```text
TextGenerationPipeline.__init__(...)
├─ weight_paths = model_config.resolved_weight_paths()
├─ evaluate weights=load_weights(weight_paths)
│  └─ SafetensorWeights(paths) → checkpoint reader + file mappings
└─ pipeline_model(...) → Llama3Model.__init__(...)
   └─ LlamaModelBase.__init__(...)
      ├─ parent initialization retains self.weights and self.adapter
      └─ self.load_model(session)
         └─ self.load_graphs(session)
            │
            ├─ self._load_state_dict()
            │  └─ PipelineModelWithKVCache._load_state_dict()
            │     └─ parse_state_dict_from_weights(...)
            │        └─ convert_safetensor_state_dict(...)
            │           └─ _convert_safetensor_with_model_config(...)
            │              ├─ model.embed_tokens.weight → embed_tokens.weight
            │              ├─ value.data() → WeightData holding E_host
            │              └─ new_state_dict["embed_tokens.weight"] = WeightData
            │     returned dictionary is retained as self.state_dict
            │
            ├─ model_config = self._create_model_config(state_dict)
            ├─ self._init_distributed_runtime(session, model_config)
            │
            ├─ specs = self.graph_specs(model_config)
            │  └─ self._single_device_spec(model_config)
            │     ├─ single_model = Llama3(model_config)
            │     │  └─ Llama3.__init__(config)       [embedding branch]
            │     │     ├─ resolve embedding dtype + encoding from config
            │     │     ├─ embedding_layer = Embedding(...)
            │     │     │  └─ Embedding.__init__(32000, 4096, dtype, device, ...)
            │     │     │     ├─ Module.__init__() → create empty registries
            │     │     │     ├─ self.device = device
            │     │     │     └─ self.weight = Weight("weight", dtype, ...)
            │     │     │        ├─ Weight.__new__() → create Python object
            │     │     │        ├─ Weight.__init__(...)
            │     │     │        │  └─ retain name, dtype, shape=(32000,4096),
            │     │     │        │     device, encoding and default flags
            │     │     │        └─ Module.__setattr__("weight", declaration)
            │     │     │           └─ self._layer_weights["weight"] = declaration
            │     │     │
            │     │     └─ Transformer.__init__(..., embedding=embedding_layer)
            │     │        ├─ Module.__init__() → retain/create model registries
            │     │        └─ self.embed_tokens = embedding
            │     │           └─ Module.__setattr__("embed_tokens", embedding_layer)
            │     │              └─ self._sublayers["embed_tokens"] = embedding_layer
            │     │
            │     ├─ _load_weights(single_model, self.state_dict)
            │     │  └─ single_model.load_state_dict(state_dict, ...)
            │     │     ├─ self._iter_named_weights() → traverse module registries
            │     │     ├─ full_weight_name = "embed_tokens.weight"
            │     │     ├─ data = state_dict[full_weight_name]
            │     │     ├─ _array_from_weight_loader(...).data → E_host Buffer
            │     │     ├─ apply/check alignment
            │     │     ├─ self._weight_values[full_weight_name] = data
            │     │     │  └─ HOST BUFFER ASSOCIATED HERE
            │     │     └─ weight.name = full_weight_name
            │     │
            │     └─ GraphSpec(..., weights=single_model.state_dict())
            │
            └─ compile_and_init_graphs(session, specs)
               └─ trace graph → compile → initialize device weights
```

[Pipeline constructor](source:pipeline-startup) · [Llama startup order](source:llama-load) · [State-dictionary parser](source:parse-weights) · [Adapter loop](source:adapter-loop) · [Single-device model construction](source:single-model) · [`_load_weights` helper](source:load-weight-helper) · [Exact buffer association](source:retain-weight)

<h4>Inside the expanded constructor branch</h4>

**1 · Llama chooses the embedding arguments.** `config.vocab_size` supplies `32000`, `config.hidden_size` supplies `4096`, and `config.devices[0]` supplies the intended execution device. The dtype starts as `config.dtype`, and the encoding starts as `config.model_quantization_encoding`. This reader follows the unquantized route, where the encoding is `None`. The constructor also handles GPTQ by choosing BF16 embedding weights with no embedding quantization; a configured `embedding_output_dtype` override is applied afterward. [Argument resolution and Embedding call](source:llama-embedding-construct)

**2 · Embedding declares its parameter.** `Embedding.__init__` first calls `Module.__init__`, which creates `_sublayers`, `_layer_weights`, `_weight_values` and `_shared_weights` dictionaries. It retains the device and constructs `Weight("weight", dtype, shape=(32000, 4096), device=device, quantization_encoding=...)`. Llama passes no explicit embedding name, so `name or "weight"` selects `"weight"`. `Weight.__new__` permits construction outside a graph; `Weight.__init__` retains the metadata described in 01.4. Assigning the result to `self.weight` invokes `Module.__setattr__`, which records the same declaration in `_layer_weights["weight"]`. [Module initialization](source:module-init) · [Weight declaration](source:embedding-weight-declaration) · [Weight construction](source:weight-init) · [Attribute registration](source:module-setattr)

**3 · Transformer gives the embedding its place in the model.** `Llama3` passes `embedding_layer` to its parent `Transformer.__init__`. The parent assigns `self.embed_tokens = embedding`. Here `self` is the new Llama model. `Module.__setattr__` retains this child in `_sublayers["embed_tokens"]`. Both attribute access and the module registries now lead to the same objects. [Parent assignment](source:transformer-embedding) · [Child registration](source:module-setattr)

```text
After single_model = Llama3(model_config) returns

single_model                       (Llama3 / Transformer / Module)
├─ embed_tokens ──────────────► embedding_layer
│                              ├─ weight ───────────────► Weight declaration
│                              └─ _layer_weights["weight"] ──► same declaration
├─ _sublayers["embed_tokens"] ──► same embedding_layer
└─ _weight_values = {}          (values will be attached by _load_weights)

Python access path             single_model.embed_tokens.weight
Declaration's current name     "weight"
Name built by module traversal "embed_tokens." + "weight"
                               = "embed_tokens.weight"
```

**4 · The following `_load_weights` call joins the declaration to the values.** `_iter_named_weights()` combines the registered child path with its local weight key. It yields `("embed_tokens.weight", declaration, embedding_layer)`. `load_state_dict()` uses that full name to find the already-loaded checkpoint entry, validate it, retain its host buffer in the root model’s `_weight_values`, and then set `declaration.name = "embed_tokens.weight"`. The Python `Weight` object describes E; its trained numerical payload is supplied by that host buffer. [Full-name traversal](source:named-weights) · [Buffer association and declaration rename](source:retain-weight)

`Embedding.__init__` runs during Python model construction. `Embedding.__call__` runs later during graph tracing, when token IDs become the input to the embedding gather. Compilation and device initialization follow that tracing step; the constructor’s `device` field records the intended device. [Tracing and lookup](source:embedding-call) · [Compile/init order](source:compile-init)

**Inside `single_model.load_state_dict(...)`, `self` is the `single_model` object.** For this iteration, `weight` is its embedding’s `Weight` declaration, `full_weight_name` is `"embed_tokens.weight"`, and `data` is the validated host buffer. The assignment below retains that buffer reference and gives the declaration its matching full name. [Validation and assignment](source:retain-weight)

```python
self._weight_values[full_weight_name] = data
weight.name = full_weight_name
```

<div class="weight-values"><p><b>The dictionary’s value is a reference to the real host array/buffer containing E.</b> Its backing memory holds the 131,072,000 numerical values. The dictionary associates a name with that storage.</p></div>

```text
checkpoint name                 model parameter name
model.embed_tokens.weight ───► embed_tokens.weight
                                      │
                   ┌──────────────────┴────────────────────┐
                   ▼                                       ▼
          Weight declaration                     concrete host Buffer
       shape / dtype / device                   pointer → trained values
                   │                                       │
            graph._weights                        module._weight_values
                   │                                       │
        named graph reference                      module.state_dict()
                                                           │
                                              GraphSpec.weights_registry()
                                                           │
                                             session.init_all(..., weights)
```

| Mapping / API | What its entry contains |
|---|---|
| `module._weight_values[name]` | Reference to numerical array/buffer |
| `module.state_dict()` | The concrete parameter values used for initialization |
| `module.raw_state_dict()` | The `Weight` declarations |
| `graph._weights[name]` | The declaration and the original symbolic external value |
| Native weights registry | Parameter name → pointer into concrete numerical storage |

`load_state_dict()` also validates dtype, shape and alignment, including supported conversion/encoding handling. The normal Llama flow associates these values **before graph tracing**. The optional `state_dict(auto_initialize=True)` API can zero-initialize missing values when explicitly requested. Pretrained serving supplies checkpoint values through `_load_weights()`. [Module dictionaries](source:state-dict) · [Validation and association](source:load-state) · [Llama ordering](source:single-model)

<h3 id="embedding-graph">01.6 · When does __call__ run, and what exactly does Graph.add_weight register?</h3>

**“Symbolic token IDs” means a graph reference to the token tensor that a future execution will supply. “Recording operations” means constructing typed computation nodes and their connections in the compiler’s intermediate representation (IR).** The Python methods run now to build this graph; the compiled embedding gather reads actual token IDs and trained vectors later. [Graph input references](source:graph-inputs) · [Operation builder](source:graph-op-build) · [Compile/init caller](source:compile-init)

<h4>1 · What is known about the tokens during tracing?</h4>

`Llama3.input_tree()` obtains a description of the model inputs from the ragged-batch helper. Its token input has this type. `device_ref` is the first configured device; in this page’s GPU example it is GPU 0. [Llama input tree](source:llama-input-tree) · [Token input type](source:token-input-type)

```python
TensorType(DType.int64, shape=["total_seq_len"], device=device_ref)
```

| Property | During graph construction | Example at execution |
|---|---|---|
| Element type | `int64` | Each token ID occupies an int64 element. |
| Rank | One-dimensional | A packed token buffer of shape `(3,)`. |
| Length | Symbolic dimension `total_seq_len`, called `N` below | `N = 3` for this example batch. |
| Device | Declared input device, here GPU 0 | The batch’s token buffer is staged to that device. |
| Token contents | Supplied through a graph input when executed | `[1, 15043, 3186]` — illustrative IDs. |
| Python object | `TensorValue` referencing a graph input | Execution supplies numerical buffers to the compiled model. |

The graph constructor creates an input argument for this type. `Graph.inputs` wraps that argument in a `Value`; the Llama tracing adapter accesses `tokens.tensor` as a `TensorValue`. This object holds a reference to an IR value, with a type describing its shape, dtype and device. It contains no request’s token array. [Input wrapping](source:graph-inputs) · [Llama adapter](source:llama-trace) · [TensorValue implementation](source:tensor-value)

```text
Trace time
  %tokens : int64[N] on GPU 0
      │
      └─ graph input reference: “use the token buffer supplied here”

Execution A                     Execution B
  N = 3                           N = 1
  tokens = [1, 15043, 3186]        tokens = [29901]
      │                               │
      └──── bind the token input ──────┘
             of the compiled graph
```

`%tokens` is an illustrative IR label. **Symbolic contents and symbolic shape are separate concepts:** even an input declared with fixed shape `(512,)` would still receive its 512 actual IDs at execution. `N` is the total number of active tokens packed into this invocation, across the selected requests. One-request prefill may use `N=512`; one-request decode normally uses `N=1`. The row offsets and KV inputs accompany these tokens. [Input declaration](source:token-input-type) · [Concrete batch packing](source:stage-tokens)

<h4>2 · Who calls Embedding.__call__ with that reference?</h4>

This Llama class overrides the generic `Module.trace()` to reconstruct its KV arguments. The precise route is below; the final model call uses the inherited `Transformer.__call__`. [GraphSpec dispatch](source:spec-trace) · [Llama trace override](source:llama-trace) · [Graph constructor calls forward](source:graph-forward) · [Transformer embedding call](source:transformer-lookup)

```text
compile_and_init_graphs(session, specs)
└─ GraphSpec.trace()
   └─ single_model.trace(*input_types, ...) → Llama3.trace(...)
      ├─ define forward(tokens, row_offsets, return_n_logits, *kv_inputs)
      └─ Graph(name, forward, input_types=...)
         ├─ create typed graph input arguments
         ├─ with graph active: forward(*graph.inputs)
         │  ├─ reconstruct the KV input collection
         │  └─ self(tokens.tensor, kv_collection, ...)
         │     └─ Transformer.__call__(tokens, ...)
         │        ├─ h = self.embed_tokens(tokens)
         │        │  └─ Embedding.__call__(indices=%tokens)
         │        │     ├─ resolve symbolic token/weight placement
         │        │     └─ ops.gather(...) → symbolic result %X
         │        └─ _process_hidden_states(h=%X, ...)
         │           └─ build the remaining transformer computations
         └─ register the returned graph outputs
```

<h4>3 · What exactly does “record the operations” do?</h4>

The embedding’s Python body runs these three lines while the graph is active. Each `TensorValue` refers to an input, external parameter or operation result. [Embedding forward](source:embedding-call)

```python
indices = TensorValue(indices).to(self.device)
weight = TensorValue(self.weight).to(self.device)
result = ops.gather(weight, indices, axis=0)
```

| Python expression | Effect while tracing |
|---|---|
| `TensorValue(indices)` | Wrap/reuse the existing graph reference for the token input. |
| `.to(self.device)` for indices | Reuse the value when already on that device; otherwise build a transfer operation. This input is already declared on the embedding device. |
| `TensorValue(self.weight)` | Register the named external parameter and obtain its graph reference through `Graph.add_weight`. |
| `.to(self.device)` for the weight | Ensure target placement in the graph. `Graph.add_weight` already represents the ordinary host-to-device weight transfer; a same-device `.to()` adds no second transfer. |
| `ops.gather(weight, indices, axis=0)` | Create a gather operation with two input references, the attribute `axis=0`, and a typed output reference. |

[TensorValue wrapping](source:tensor-value) · [Placement behavior](source:graph-transfer) · [Weight registration](source:add-weight) · [Gather builder](source:gather-build)

For an encoded embedding, the following branch also records `ops.dequantize(...)`. The ordinary unquantized example follows the gather directly. Here is the actual graph-building chain for the gather. [Embedding forward](source:embedding-call) · [Gather construction](source:gather-build) · [IR insertion and verification](source:graph-op-build)

```text
ops.gather(E_reference, token_reference, axis=0)
├─ obtain the inputs' symbolic shapes
├─ validate axis; check both inputs are on the same device
├─ infer output_shape = E.shape[:0] + tokens.shape + E.shape[1:]
│                      = [] + [N] + [4096] = [N,4096]
└─ Graph.current._add_op_generated(rmo.MoGatherOp, ...)
   ├─ insert a typed operation into the active graph block
   │  ├─ operands: references to E and tokens
   │  ├─ attribute: axis = 0
   │  └─ result type: E.dtype, shape [N,4096], target device
   ├─ verify the operation
   └─ wrap the operation's result as a TensorValue → %X
```

This records **one tensor-level gather**, expressing `X[i,j] = E[tokens[i],j]` for `0 ≤ i < N` and `0 ≤ j < 4096`. The builder can derive `[N,4096]` from the input types before the token contents arrive. The next layer consumes `%X` and adds its own operations, creating the graph’s data dependencies. Kernel selection and lowering follow during compilation, as described in 01.7. [Gather shape rule](source:gather-build) · [Next model stages](source:transformer-lookup)

<h4>4 · How does the embedding table enter this graph?</h4>

```text
Embedding.__call__(indices=%tokens)
├─ TensorValue(indices).to(device)
│  └─ input reference + required input placement
├─ TensorValue(self.weight)
│  └─ Weight._mlir_value
│     └─ _add_weight_to_graph(weight)
│        └─ Graph.add_weight(weight, force_initial_weight_on_host=True)
│           ├─ resolve name and Weight identity
│           ├─ create external CPU tensor reference
│           ├─ remember declaration + original external reference
│           └─ represent CPU → target-device transfer
└─ ops.gather(weight, indices, axis=0)
   └─ symbolic X, shape (N,4096)
```

The ordinary weight path sets `force_initial_weight_on_host = not weight._has_alias`. Here `_has_alias` is false. [Lazy registration](source:weight-register)

| Inside `Graph.add_weight` | Result |
|---|---|
| Search `self._weights` by name | Reusing the same `Weight` object reuses its external reference. A different object with the same registered name raises an error. |
| Choose initial device | CPU when `force_initial_weight_on_host` is true. |
| Build `TensorType` | Records dtype, shape and initial placement. |
| Emit `mo.constant_external` through the Python builder | Creates a named external tensor reference with alignment and internal flags at the beginning of the graph block. |
| Store `_GraphWeight(weight, weight_tensor)` | Keeps the original external reference in the graph’s mapping. |
| Apply `.to(weight.device)` when placement differs | Returns a symbolic value on the requested device and places its transfer after the external reference. |

[Complete `Graph.add_weight` implementation](source:add-weight)

```text
Graph after tracing, schematic

external reference "embed_tokens.weight"   (CPU, 32000×4096)
                       │
                       ▼
                transfer to GPU 0
                       │
                       ├──────────► E_gpu symbolic value
                       │                   │
token input %tokens ──────────────────────► gather(axis=0)
                                           │
                                           ▼
                                      X(N,4096)
```

**The actual trained values are still supplied by the host buffer and registry.** The graph carries a name and type that refer to them. Calling graph `.to()` constructs a transfer operation. Identical source and target devices are a no-op. CPU↔device transfers use an always-ready chain so eligible weight setup can move into model initialization. [Transfer construction](source:graph-transfer)

<h4>5 · What happens when actual token IDs arrive?</h4>

The batch processor packs the actual token IDs and stages device input buffers. Execution passes these buffers, row offsets and KV inputs to the compiled model. The embedding portion then selects rows from the initialized GPU table. The numerical relationship below uses the real embedding dimensions and illustrative token IDs; it is not a captured GPU result. [Batch staging](source:stage-tokens) · [Compiled model execution](source:llama-execute)

```values
Initialized E_device has shape [32000,4096] and real trained values.

Invocation A: token buffer [1, 15043, 3186] → N = 3
  X[0, 0:4096] = E_device[1,     0:4096]
  X[1, 0:4096] = E_device[15043, 0:4096]
  X[2, 0:4096] = E_device[3186,  0:4096]
  Actual activation shape: [3,4096]

Invocation B: token buffer [29901] → N = 1
  X[0, 0:4096] = E_device[29901, 0:4096]
  Actual activation shape: [1,4096]
```

Both invocations can use the same compiled dynamic-input graph when the input and serving limits are satisfied. New token contents supply new operands for execution; they do not require rebuilding this Python embedding graph. The complete decoder consumes the resulting activation and ultimately returns its configured outputs, such as logits. [Input types](source:token-input-type) · [Compiled execution](source:llama-execute) · [Transformer computation](source:transformer-lookup)

| Phase | Work |
|---|---|
| Trace | Run Python graph-building methods; create symbolic inputs and typed operations. |
| Compile | Transform those operations into executable implementations. |
| Initialize | Bind trained weights and perform compiled model setup. |
| Execute | Supply concrete token/KV buffers and compute numerical results. |

[Trace dispatch](source:spec-trace) · [Compile and initialize](source:compile-init) · [Execute](source:llama-execute)

<h3 id="embedding-compiler">01.7 · How do the compiler passes use this graph?</h3>

For full input/output examples, follow **buildMapPipeline** onward in the [combined call tree, section 0.0](embedding.html#embedding-call-stack). It distinguishes eligible MAP arithmetic fusion from later runtime sequence fusion, shows why the ordinary embedding's residual use matters, and tracks a conditional fused writer through storage planning, code generation and execution.

The compiler receives the traced graph. It knows E’s name, dimensions, dtype and placement contract. The runtime receives the external numerical values through the weights registry. The external-constant and transfer operations are explicitly excluded from the MO constant-folding candidate set. [Constant-folding rule](source:constant-fold) · [External-constant lowering](source:external-lower)

| Compiler stage | Work relevant to this embedding | Consequence for storage/execution |
|---|---|---|
| MO processing | Validates and simplifies tensor-level operations using their types and attributes. | E remains an external parameter reference. |
| MO → MAP, then MAP processing | Lowers tensor computations into mapping/kernel forms and applies eligible simplification and fusion. | The gather’s indexed reads become implementable work. Exact fusion depends on the compiled graph. |
| MAP → MOGG, then MOGG processing | Forms implementation calls, conforms operands and outlines routines. | Establishes kernel interfaces for the selected target. |
| MOGG → MGP for E | Computes payload byte size, carries name/alignment/flags and emits an external-buffer lookup. | Compiled code will obtain the host pointer from the registry when initialized. |
| MOGG → MGP for the transfer | Creates destination storage and emits host-to-device transfer and lifetime dependencies. | Compiled code contains allocation/copy operations for E. |
| `ExecInvariantCodeMotionPass` | Analyzes execution-input dependencies, mutation and cacheable results. Moves eligible stable setup into INIT. | Ordinary immutable E setup is reusable. Gathering depends on current token IDs and stays in EXECUTE. |
| Buffer reuse, dynamic memory planning, deferred allocation | Plan storage and allocation lifetimes after invariant-code motion. | Persistent E and request activations follow their respective lifetimes. |
| JIT and executable construction | Produce callable code and executable INIT/EXECUTE plans. | Runtime can invoke setup and later execute inference. |

[Compiler pipeline order](source:compiler-pipeline) · [MGP pass order](source:mgp-pipeline) · [Transfer lowering](source:transfer-lower)

The external-constant lowering computes the byte count from the tensor type. It emits the operation that will later call `weights_registry_lookup_mojo_string`. That runtime lookup retrieves the supplied pointer, checks alignment, and wraps it with `TensorBufferRef::createWithNonTrackedMemory(...)`. This wrapper references the existing payload. [Lowering](source:external-lower) · [Runtime registry lookup](source:registry-lookup)

```text
Before invariant-code motion, schematic
  external lookup → allocate E_gpu → H→D copy → gather(current IDs)

After eligible setup is moved, schematic
  INIT
    external lookup → allocate E_gpu → H→D copy
                                │
                                └─ retained buffer / readiness state
                                               │
  EXECUTE, once per selected model batch        ▼
    current IDs ────────────────────────────► gather → X
```

The pass rejects external constants marked `hasAlias`, and tracks operations whose values depend on execution arguments or effects that must occur per call. This page’s ordinary immutable E follows the initialization route. The diagrams express the source-backed transformation, and the final instructions and fusion choices depend on compilation. [Hoisting conditions](source:hoist)

| When | Why the Python method is called |
|---|---|
| `Embedding.__init__` / `Weight.__init__` | The Python model constructor declares layers and parameters before tracing. |
| `Embedding.__call__` during tracing | Python records E’s graph reference, placement and gather operation. |
| Compiler passes | Consume the resulting IR and produce executable setup and computation. |
| Compiled INIT / EXECUTE | Run the generated runtime and kernel code using bound numerical buffers. |

This is the relationship between your `__init__` / `__call__` question and the passes. Python construction supplies the declaration, Python tracing supplies IR, compilation prepares the executable, and initialization supplies the device-resident numerical parameter. [Model construction](source:single-model) · [Tracing contract](source:trace) · [Compilation and initialization](source:compile-init)

<h3 id="embedding-gpu">01.8 · Exactly where is E transferred from host RAM to GPU memory?</h3>

**The serving call is `session.init_all(compiled, weights_registry=weights)`.** It initializes the compiled graph after tracing and compilation. Native `loadAll()` constructs the pointer registry, then `load()` calls `runtimeContext->initModel(...)`. Model setup invokes the compiled INIT function. [Python initialization call](source:compile-init) · [Native session](source:native-init) · [INIT invocation](source:model-setup)

```text
compile_and_init_graphs(session, specs)
├─ spec.trace()                         → Python builds graph
├─ session.compile_reusing_mefs(...)    → compiled artifact
└─ session.init_all(compiled, weights_registry=weights)
   └─ native InferenceSession::loadAll(...)
      ├─ buildWeightsFromDict(...)
      │  └─ "embed_tokens.weight" → p_host + retained owner
      └─ InferenceSession::load(...)
         └─ runtimeContext->initModel(model, registry)
            └─ AsyncRT CPU worker → createExecutableModel(...)
               └─ Model::setup(...)
                  └─ initFn->invoke(initArgs, cpuDevice)
                     ├─ look up E_host in the registry
                     ├─ allocate device buffer for E
                     ├─ enqueue E_host → E_device copy
                     └─ retain setup outputs for later EXECUTE calls
```

[Registry ownership](source:registry-build) · [AsyncRT initialization task](source:runtime-init) · [Model setup](source:model-setup)

The copy is represented at several levels. These are successive representations of the same host-to-device work.

| Point | Source operation | What happens |
|---|---|---|
| Graph construction | `Graph.add_weight` → graph `.to(device)` | Records the transfer requirement. |
| Compiler lowering | `lower(MO::TransferOp)` → `createOutputStorage` and `bufferTransferFromHost` | Emits destination-storage and copy operations. |
| MGP operation | `BufferHostToDeviceOp` / `mgp.buffer.host_to_device` | Describes a copy from the host buffer into the GPU buffer. |
| Runtime allocation | `mgp_buffer_alloc` → `dev_context.enqueue_create_buffer` | Obtains device storage through the driver/allocator. Allocation planning can affect the surrounding storage operations. |
| Runtime copy | `mgp_buffer_host_to_device` → `dev_ctx.enqueue_copy` | Enqueues the byte transfer into the allocated destination. |
| Native binding | `AsyncRT_DeviceContext_HtoD_async` → `enqueueCopyToDevice` | Forwards source pointer and destination buffer to its device context. |
| CUDA backend | `CUDADeviceContext::enqueueCopyToDevice` → `cuMemcpyHtoDAsync_v2(dst, src, byteSize, stream_)` | Submits the actual host-to-GPU copy on the CUDA stream. |

[Transfer lowering](source:transfer-lower) · [MGP copy construction](source:buffer-builder) · [Operation emission](source:copy-emission) · [Allocation primitive](source:alloc-primitive) · [Copy primitive](source:copy-primitive) · [Native binding](source:copy-binding) · [CUDA driver call](source:cuda-copy)

<div class="weight-values"><p><b>At the runtime copy, the source is p_host pointing to actual E values in host memory. The destination is p_gpu pointing to GPU storage. Once the transfer completes, E_device contains the trained table that the GPU gather reads.</b> For the unquantized two-byte example, the logical table payload is 250 MiB.</p></div>

```values
INIT for a discrete CUDA GPU

HOST RAM                            GPU MEMORY
p_host                              p_gpu
┌────────────────────────┐          ┌────────────────────────┐
│ trained E values       │  H→D     │ destination E storage  │
│ 32000 × 4096 × 2 bytes │ ───────► │ 32000 × 4096 × 2 bytes │
└────────────────────────┘          └────────────────────────┘
          │                                    │
          └── keep source alive through copy ──┘
                                               │ completion / stream order
                                               ▼
                                     retained E_device
                                               │
                                     gather(current IDs)
```

**Enqueueing and completing the copy are separate events.** `bufferTransferFromHost()` emits a synchronization dependency and extends the source buffer’s lifetime through that dependency. Work on the same device context uses stream ordering. The native session awaits model initialization, and model execution carries the retained readiness state and buffers. These dependencies govern safe consumption and lifetime. [Copy lifetime and ordering](source:buffer-builder) · [Session initialization wait](source:native-init) · [Retained INIT outputs](source:model-setup)

The CUDA function above is source evidence for the copy boundary. The diagrams describe the code path for this configuration, without a recorded GPU timeline or measured transfer duration.

<h3 id="embedding-reuse">01.9 · What happens on the first request, decode, and later requests?</h3>

The initialized E buffer is a model resource. Each execution supplies its own token IDs and produces an activation tensor. The gather reads the selected rows. [Embedding operation](source:embedding-call)

```text
Retained GPU E                       Request IDs
(32000,4096)                         [1, 15043, 3186]
       │                                      │
       └──────────────────┬───────────────────┘
                          ▼
                      gather(axis=0)
                          │
                          ▼
                   X has shape (3,4096)
                   X[0,:] = E[1,:]
                   X[1,:] = E[15043,:]
                   X[2,:] = E[3186,:]
```

For a contiguous, row-major two-byte E, a channel read has the address below. This calculation illustrates how a row lookup accesses the retained numerical payload.

```text
address(E[token_id, j]) = p_gpu + 2 × (token_id × 4096 + j)

One selected row       = 4096 × 2 bytes       = 8 KiB
512-token prefill X    = 512 × 4096 × 2 bytes = 4 MiB
One-token decode X    =   1 × 4096 × 2 bytes = 8 KiB
Complete E            = 32000 × 4096 × 2     = 250 MiB
```

These are tensor payload sizes for the two-byte example. A compiled implementation may use fusion or different temporary storage. Quantized layouts have their own packed payload and scale data. [Embedding and dequantization branch](source:embedding-call)

| Resource | Lifetime in this path |
|---|---|
| Checkpoint file on disk | Persists in the model directory/cache until removed. |
| Host mapping or converted host E | Kept alive by loading/state/registry owners as required. Native DLPack wrappers retain shared ownership. Read-only NumPy input uses a borrowed pointer whose producer must stay alive. |
| GPU E | Retained by the initialized executable for repeated inference. |
| Token IDs and X | Belong to the current model execution and its downstream work. |

After initialization, this checkout provides an opt-in `MODULAR_MAX_RELEASE_HOST_WEIGHTS=1` path that releases host references and file mappings for supported GPU models. Its default path retains them. CPU execution uses host weights in place. Thus host storage can coexist with the GPU copy throughout serving. [Host-release implementation](source:host-release) · [Native ownership](source:registry-build)

The full startup order connects the questions above.

```text
1. Resolve/download checkpoint files                    → disk paths
2. Open weights and load/convert the Llama state dict   → E_host
3. Construct Llama3 → Embedding → Weight                → declarations
4. _load_weights → model.load_state_dict                → name ↔ E_host
5. GraphSpec.trace → Embedding.__call__ → add_weight     → tensor graph
6. session.compile_reusing_mefs                         → compiled artifact
7. session.init_all → compiled INIT                     → retained E_device
8. Scheduled prefill/decode → compiled EXECUTE          → selected rows in X
```

[Pipeline weight loading](source:pipeline-load) · [Llama startup order](source:llama-load) · [Graph compilation and initialization](source:compile-init)
