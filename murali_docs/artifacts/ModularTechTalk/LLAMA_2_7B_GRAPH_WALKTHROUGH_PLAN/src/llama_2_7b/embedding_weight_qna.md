**For 4:** `Embedding.__call__` registers the weight’s **graph reference** and builds the lookup operation. Loading the trained vectors from the checkpoint happens through a separate startup path.

**For 5:** The model associates checkpoint arrays with its parameters during startup, then initializes the executable with those arrays. Requests subsequently **read selected rows** from the initialized embedding table.

Below is the complete explanation, including all six points. The numbering describes concepts; section 5 shows their actual execution order.

**1. What `Embedding` creates**

The embedding constructor creates a `Weight` declaration:

```python
self.weight = Weight(
    name or "weight",
    dtype,
    shape=(vocab_size, hidden_dim),
    device=device,
    quantization_encoding=quantization_encoding,
)
```

For Llama 2 7B, the embedding table’s logical shape is:

```text
E = embedding weight matrix

                  4096 learned coordinates per token
                 ┌──────────────────────────────────┐
token ID     0   │ E[0,0]    E[0,1]    ... E[0,4095] │
token ID     1   │ E[1,0]    E[1,1]    ... E[1,4095] │
                 │                ...               │
token ID 31999   │ E[31999,0]          ...            │
                 └──────────────────────────────────┘

E.shape = (32000, 4096)
```

The tokenizer maps text to integer IDs. The embedding table provides the trained vector corresponding to each ID.

At construction, `Weight` describes that table using its name, shape, dtype and device. The learned numerical values are supplied separately. See [Embedding construction](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/nn/embedding.py:77).

**2. What happens during construction**

The constructor accepts:

```python
Weight(
    name,
    dtype,
    shape,
    device,
    quantization_encoding=None,
    align=None,
    sharding_strategy=None,
    _placeholder=False,
    _has_alias=False,
)
```

Its implementation follows this sequence:

```text
Weight(...)
├─ __new__
│  └─ create the Python object without staging a graph value
└─ __init__
   ├─ retain name
   ├─ retain dtype, shape and device
   ├─ retain quantization encoding and alignment
   ├─ configure optional sharding information
   └─ retain internal flags
```

This allows a model’s layers and parameters to be declared before entering a graph-building context. The constructor performs no checkpoint read, numerical tensor initialization or device transfer. See [Weight constructor](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/graph/weight.py:784).

For example, an unquantized two-byte embedding table would contain:

```text
32000 × 4096                     = 131,072,000 values
131,072,000 × 2 bytes             = 262,144,000 bytes
                                 = 250 MiB
```

Declaring its shape does **not** allocate that 250 MiB payload. That calculation applies to FP16/BF16 storage; quantized storage has a different size.

**3. What each constructor argument means**

| Argument | Meaning |
|---|---|
| `name` | Identifier used to match the graph parameter with its numerical array. Initially `"weight"` here; model loading assigns its fully qualified name. |
| `dtype` | Declared element type, such as BF16 or FP16. |
| `shape` | Parameter dimensions; the embedding’s logical dimensions are `(32000, 4096)`. |
| `device` | Device where the parameter is intended to be used. Recording it does not immediately transfer data. |
| `quantization_encoding` | Optional encoding information used when interpreting quantized weights. Setting this field alone does not quantize an array. |
| `align` | Required byte alignment of the supplied data. |
| `sharding_strategy` | Optional instructions for distributing the parameter across devices. |
| `_placeholder` | Internal flag carried into graph registration. |
| `_has_alias` | Internal flag for aliased weights; affects assumptions about their initial device placement. |

These are parameter metadata, distinct from the checkpoint array. See [Weight fields and initialization](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/graph/weight.py:793).

**4. When does it become an actual graph value?**

When graph tracing reaches the embedding layer, Python executes:

```python
def __call__(self, indices):
    indices = TensorValue(indices).to(self.device)
    weight = TensorValue(self.weight).to(self.device)

    result = ops.gather(weight, indices, axis=0)

    if self.weight.quantization_encoding is not None:
        result = ops.dequantize(
            self.weight.quantization_encoding, result
        )

    return result
```

**At this point, those statements build graph operations.** The numerical lookup runs when the compiled model executes later. See [Embedding.__call__](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/nn/embedding.py:110).

The registration chain is:

```text
GraphSpec.trace()
└─ model trace / forward
   └─ Embedding.__call__(symbolic_token_ids)
      ├─ TensorValue(indices).to(device)
      │  └─ represent input IDs and any required transfer
      │
      ├─ TensorValue(self.weight).to(device)
      │  └─ Weight._mlir_value
      │     └─ _add_weight_to_graph(...)
      │        └─ Graph.add_weight(...)
      │           ├─ register the named external constant
      │           └─ represent any required device transfer
      │
      ├─ ops.gather(weight, indices, axis=0)
      │  └─ add the row-lookup operation
      │
      └─ optional ops.dequantize(...)
         └─ add the decoding operation
```

`Graph.add_weight()` creates a `mo.constant_external` operation identified by the weight’s name and tensor type. The same registered `Weight` object can be reused within the graph. See [lazy graph registration](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/graph/weight.py:853) and [Graph.add_weight](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/graph/graph.py:1619).

A concrete serving example:

```text
During startup / tracing:

symbolic token_ids: (N,) ────────────────┐
                                       ▼
named external E: (32000,4096) ──────► GATHER(axis=0)
                                       │
                                       ▼
                              symbolic X: (N,4096)
```

Here, `N` represents the number of input tokens. There need not be a real user prompt during tracing.

The graph now expresses:

```text
"For each input token ID, return the corresponding row of E."
```

It does **not** ask `Embedding.__call__` to open the model directory and retrieve trained vectors. Therefore, your statement is correct **for graph registration**, while checkpoint loading is a separate event.

**5. Where do the learned numbers come from?**

They come from the pretrained checkpoint, through the model’s weight loader and adapter.

In this repository’s single-device Llama path, the actual startup order is:

```text
LlamaModelBase.load_graphs(session)
│
├─ _load_state_dict()
│  └─ checkpoint weights → loader / adapter → state_dict
│
├─ create model configuration
│
├─ _single_device_spec(config)
│  ├─ Llama3(config)                 [shared Llama implementation]
│  │  └─ construct layers and Weight declarations
│  │
│  ├─ _load_weights(model, state_dict)
│  │  └─ model.load_state_dict(...)
│  │     ├─ match parameter names with checkpoint entries
│  │     ├─ validate / convert supplied values
│  │     ├─ _weight_values[full_weight_name] = data
│  │     └─ weight.name = full_weight_name
│  │
│  └─ GraphSpec(..., weights=model.state_dict())
│
└─ compile_and_init_graphs(session, specs)
   ├─ spec.trace()
   │  └─ Embedding.__call__ → graph registration from section 4
   │
   ├─ session.compile_reusing_mefs(...)
   │
   └─ session.init_all(..., weights_registry=weights)
      └─ initialize the executable with the supplied parameters
```

The source explicitly calls `_load_weights()` **before** tracing the graph. See [Llama startup](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/pipelines/architectures/llama3/model.py:254), [single-device weight association](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/pipelines/architectures/llama3/model.py:316), and [compile and initialization](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/pipelines/lib/graph_specs.py:236).

There are three related mappings:

| Location | What it associates |
|---|---|
| Module `_weight_values` | Parameter name → concrete array/buffer |
| Graph `_weights` | Parameter name → graph reference and declaration |
| Engine `weights_registry` | Parameter name → concrete array supplied for executable initialization |

`load_state_dict()` retains the numerical array under its parameter name. `state_dict()` returns those values for initialization. See [load_state_dict](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/nn/layer/layer.py:535).

For an illustrative parameter name:

```text
Checkpoint numerical array E
              │
              ▼
module._weight_values["embed_tokens.weight"] = E
              │
              ▼
weights_registry["embed_tokens.weight"] = E
              │
              ▼
Engine initialization binds E to the named graph parameter
```

The exact prefix depends on the module hierarchy and checkpoint adapter.

So, **“start storing values as and when needed” needs a correction:** the serving startup associates the model parameters and initializes them for execution. Each request then selects the rows it needs; it does not progressively populate the trained embedding table.

One separate API behavior: `state_dict(auto_initialize=True)` can initialize missing parameter values to zeros. That is a fallback in `state_dict()`, not behavior of the `Weight` constructor and not a substitute for pretrained embeddings. See [state_dict initialization](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/nn/layer/layer.py:591).

**6. How embedding uses the bound weight**

Suppose a request supplies these illustrative token IDs:

```text
token_ids = [1, 15043, 3186]
shape     = (3,)
```

At execution, gather logically produces:

```text
X[0, :] = E[1, :]
X[1, :] = E[15043, :]
X[2, :] = E[3186, :]

X.shape = (3, 4096)
```

The buffer relationship is:

```text
Initialized embedding parameter E
shape: (32000,4096)
┌─────────────────────────────────────┐
│ row     1: 4096 trained coordinates │────┐
│ row 15043: 4096 trained coordinates │──┐ │
│ row  3186: 4096 trained coordinates │┐ │ │
│ ... remaining vocabulary rows ...  ││ │ │
└─────────────────────────────────────┘│ │ │
                                      ▼ ▼ ▼
Request output X
┌─────────────────────────────────────┐
│ X[0,:] ← E[1,:]                     │
│ X[1,:] ← E[15043,:]                 │
│ X[2,:] ← E[3186,:]                  │
└─────────────────────────────────────┘
shape: (3,4096)
```

A later request uses the same initialized table with different input IDs. During ordinary single-token decode, one input ID logically produces a `(1,4096)` embedding output. These are examples of the gather behavior implemented in [Embedding.__call__](/prj/adsp-platform/mur/Murali/aisw/Qgen/Confluence_Readings/Modular/max_serve/modular/max/python/max/nn/embedding.py:110).

**What varies per execution is the input IDs and resulting activation tensor. The trained embedding parameter remains the model’s reusable lookup table.**
