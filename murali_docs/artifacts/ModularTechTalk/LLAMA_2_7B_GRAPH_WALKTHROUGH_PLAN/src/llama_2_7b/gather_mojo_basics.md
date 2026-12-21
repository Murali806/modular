<div id="gather"></div>
<div id="graph-insertion"></div>

**We create the model graph and add the gather op in this path:**

```text
SOURCE · single GPU, dense BF16 checkpoint with matching dtype; axis=0.
Amber background = buffer handling. H below is the same activation as h.

[[llama-pipeline-init|TextGenerationPipeline.__init__(...)]]
BUFFERSTART
├─ [1 · E HOST] evaluate [[buffer-load-weights|weights=load_weights(weight_paths)]] before the model constructor
│  └─ SafetensorWeights: [[buffer-shards|retain _st_file_handles[filepath]]]
│     └─ [[buffer-mmap|SafeTensor::get → device->memmapFile(path)]]
│        ├─ map the whole checkpoint shard into HOST virtual memory
│        └─ retain tensor names, shapes, dtypes and byte offsets
│           This is a file mapping; no E_gpu allocation/copy yet.
BUFFEREND
└─ [[llama-pipeline-model|self._pipeline_model = pipeline_model(...)]]
   └─ [[llama-model-init|LlamaModelBase.__init__ → self.load_model(session)]]
      └─ [[llama-load|load_model(...)]] → [[llama-load-graphs|load_graphs(...)]]
BUFFERSTART
         ├─ [1 · E HOST VIEW] [[buffer-state|_load_state_dict()]] → adapter → [[buffer-adapter|value.data()]]
         │  ├─ [[buffer-weight-data|SafetensorWeights.data()]] → [[buffer-load-tensor|_load_tensor()]]
         │  │  ├─ shard = _tensors_to_file_idx["model.embed_tokens.weight"]
         │  │  ├─ filepath = _filepaths[shard]
         │  │  └─ _st_file_handles[filepath].get_buffer(self.name)
         │  │     └─ [[buffer-subview|SafeTensor.getTensorMemory → parentBuffer.createSubBuffer]](
         │  │          8 + headerLength + data_offset, tensor_byte_size)
         │  │        └─ E_host: Buffer view of E's bytes; cache in _st_weight_map
         │  │           +---------------- mapped shard ----------------+
         │  │           | header | other weights | E bytes | ...       |
         │  │           +--------------------------^-------------------+
         │  │                                      | E_host view
         │  │           Sub-buffer = Buffer view. It retains the parent mapping
         │  │           and E's byte range; it does not duplicate the payload.
         │  └─ WeightData.data = E_host; dtype/shape describe those bytes
         │     adapter key: model.embed_tokens.weight → embed_tokens.weight
         │     self.state_dict retains the result. A required dtype conversion
         │     can create different host storage; this example needs no cast.
BUFFEREND
         ├─ [[llama-graph-specs|graph_specs(...)]] → [[llama-single-spec|_single_device_spec(...)]]
BUFFERSTART
         │  ├─ Llama3(config) → [[buffer-bind-weights|module.load_state_dict(...)]]
         │  │  └─ associate embed_tokens.weight with E_host; validate metadata
         │  └─ GraphSpec(name="llama3", weights=single_model.state_dict(), ...)
         │     This mapping supplies concrete buffers, keyed by graph weight name.
BUFFEREND
         └─ [[llama-compile-graphs|compile_and_init_graphs(...)]]
            ├─ [[llama-spec-trace|GraphSpec.trace()]] → [[llama-trace|Llama3.trace(...)]]
            │  └─ [[llama-graph-create|Graph("llama3", forward, input_types=...)]]
            │     ├─ [[graph-enter|with self: activate this graph as Graph.current]]
            │     ├─ [[graph-forward|forward(*self.inputs)]]       ← symbolic model inputs
            │     │  └─ [[llama-forward|self(tokens.tensor, KV, ...)]] → [[llama-transformer-call|Transformer.__call__]]
            │     │     └─ [[llama-lookup|h = self.embed_tokens(tokens)]]
            │     │        └─ [[embedding-entry|Embedding.__call__(indices)]]
BUFFERSTART
            │     │           ├─ [1 · DESCRIBE E] [[buffer-graph-weight|Graph.add_weight(...)]] via TensorValue(weight)
            │     │           │  ├─ external constant named embed_tokens.weight on CPU
            │     │           │  └─ weight_tensor.to(weight.device) → graph transfer node
            │     │           │     Graph description now; the actual copy runs in INIT.
BUFFEREND
            │     │           └─ [[embedding|ops.gather(weight, indices, axis=0)]]
            │     │              └─ [[graph|Graph.current._add_op_generated(rmo.MoGatherOp, ...)]]
            │     │                 ├─ [[graph-insert|OpBuilder(current_block.end)]]
            │     │                 └─ [[graph-construct-op|op_type(builder, location, ...)]] ← INSERT HERE
            │     │                    E[32000,4096] + IDs[N] → h[N,4096]
BUFFERSTART
            │     │                    [2] IDs is a graph input: int64[N], no request IDs yet.
            │     │                    [3] h is a TensorValue: BF16[N,4096], no H buffer yet.
            │     │                    With N=512, runtime H will need 4 MiB of storage.
BUFFEREND
            │     │
            │     │  [[llama-hidden-states|h continues through the transformer and output layers]]
            │     └─ [[graph-output|self.output(result)]]          ← returned decoder outputs
BUFFERSTART
            ├─ [1 / 3 · COMPILE] [[buffer-compile|session.compile_reusing_mefs(traced_graph, ...)]]
            │  ├─ E transfer → describe destination allocation + [[buffer-transfer-lowering|host-to-device copy]]
            │  │  └─ [[buffer-hoist|ExecInvariantCodeMotionPass]] moves eligible immutable setup to INIT
            │  │     E can be reused; gather depends on current IDs and stays in EXECUTE.
            │  └─ materialized gather output → [[buffer-routine|RoutineOp::lowerToAsync]]
            │     └─ [[buffer-output-storage|createOutputStorage]] → [[buffer-output-size|createBuffer]] → bufferAlloc
            │        describe H allocation using N × 4096 × sizeof(BF16)
            │        Compiler emits a plan; it does not allocate/copy GPU bytes here.
            │        The second tree shows this plan executing for an actual batch.
            └─ [1 · INIT RUNS] [[buffer-registry|GraphSpec.weights_registry()]] → named host buffers
               └─ [[buffer-init|session.init_all(compiled, weights_registry=weights)]]
                  ├─ resolve embed_tokens.weight → E_host from the registry
                  ├─ [[buffer-allocate|mgp_buffer_alloc]] → enqueue_create_buffer → E_gpu
                  │  ALLOCATE: 32000 × 4096 × 2 = 262,144,000 bytes = 250 MiB
                  ├─ [[buffer-copy-weight|mgp_buffer_host_to_device(E_host, E_gpu, context)]]
                  │  └─ enqueue_copy → [[buffer-cuda-copy|CUDA enqueueCopyToDevice / cuMemcpyHtoDAsync_v2]]
                  │     READ E_host bytes; WRITE the separate E_gpu destination.
                  │     mapped E_host ── actual byte copy ──► GPU E_gpu
                  └─ readiness + lifetime: [[buffer-transfer-lowering|copyChain / SyncOp / ExtendLifetimeOp]]
                     Keep E_host valid until the copy completes; later same-context
                     work is stream ordered. Copy submission is not GPU completion.
                     Eligible INIT retains E_gpu for later requests: no full-table
                     copy for each token. Gather reads E_gpu without changing it.
                     Host mappings may remain owned after the copy; the optional
                     [[buffer-host-release|host-weight release path]] drops those host owners after load.
BUFFEREND
```

Every operation created inside `forward`, including the embedding gather, therefore goes into this active model graph.

`TensorValue(self.weight)` → `Weight._mlir_value` → `Graph.add_weight()` adds the graph reference to the loaded embedding weight with shape `[32000,4096]`. The small example uses `ops.constant(...)`; the Llama embedding uses this weight path.

The symbolic `tokens` input: **`int64[total_seq_len]`**.

`graph.output(ops.gather(...))` is the small example. In Llama, gather produces the internal activation `h`. The transformer consumes `h`; `Graph.__init__` marks the returned decoder outputs, such as logits, as graph outputs.

`embedding.py: Embedding.__call__(indices)` → `ops.gather()` → this function inserts the gather **graph operation**. The Mojo implementation is registered separately by `@extensibility.register("mo.gather")`.

```text
Embedding.__call__(indices)           Any other example
└─ ops.gather(weight, indices, 0)      └─ ops.gather(x, indices, 0)
                  │                                   │
                  └──────────────┬────────────────────┘
                                 ▼
                   graph/ops/gather.py: gather(...)
```

**SOURCE:** [[weight-lazy-value|Weight._mlir_value]] · [[weight-graph-add|Graph.add_weight caller]] · [[llama-input-tokens|symbolic token type]] · [[registration|Mojo kernel registration]].

<h2 id="caller">max/python/max/graph/ops/gather.py</h2>

```python
def gather(
    input: TensorValueLike, indices: TensorValueLike, axis: int
) -> TensorValue:
```

<div id="tensor-like"></div>

`TensorValueLike` is a Python type alias describing values accepted by tensor-oriented graph APIs. It includes `TensorValue`, a low-level compiler tensor value, `Shape`/`Dim`, objects supporting `__tensorvalue__()`, and numeric types.

<div id="tensor-value"></div>

```text
Graph construction                    After graph construction
──────────────────                    ────────────────────────
g = ops.gather(x, indices, axis=0)      model = InferenceSession().load(graph)
                                      result = model.execute()[0]
g describes the result:               result contains the numbers:
  shape  = [2,2]                        [[1,2],
  dtype  = int32                         [5,6]]
  device = CPU
  value  = gather node's result
```

**SOURCE:** [[gather-definition|gather definition]] · [[tensor-like|TensorValueLike alias]] · [[tensor-value|TensorValue class]].

<div id="input-conversion"></div>

```python
    input, indices = TensorValue(input), TensorValue(indices)
```

In the small example, `input` and `indices` were produced by `ops.constant(...)`, which turns ordinary numerical data into graph values first.

```text
[0, 2]                            Python list of numbers
   │ ops.constant(..., DType.int64, device=device)
   ▼
indices: TensorValue              Graph value with shape [2], dtype int64
   │ passed to gather(...)
   ▼
TensorValue(indices)              Wrap the same compiler value
```

For your example, `TensorValue(...)` creates another Python wrapper around the same graph value. The numbers, dtype, shape and device remain unchanged.

The distinction becomes clearer by following the two calls in order.

`ops.constant()` takes actual numerical data and creates a constant operation in the graph:

```python
x = ops.constant(
    [[1, 2], [3, 4], [5, 6]],
    DType.int32,
    device=DeviceRef.CPU(),
)
```

For this Python-list input, its implementation follows this path:

```text
Python list: [[1,2], [3,4], [5,6]]
│
└─ ops.constant(...)
   ├─ Determine shape: [3,2]
   ├─ Allocate a CPU Buffer with dtype int32
   ├─ Fill that buffer with the actual six numbers
   ├─ Record the data in a constant graph operation
   └─ Return x: TensorValue
      └─ A reference to that operation's tensor result
```

So the numbers become constant data; `x` is the graph reference used by subsequent operations. See [[constant-create|constant.py]].

Later, inside `gather()`:

```python
input, indices = TensorValue(input), TensorValue(indices)
```

Both arguments already came from `ops.constant()`. Consequently, this constructor branch runs:

```python
elif isinstance(value, TensorValue):
    self._mlir_value = value._mlir_value
```

Here `_mlir_value` is the reference to the compiler’s tensor value. See [[tensor-rewrap|TensorValue’s constructor]].

```text
x: original Python wrapper ─────┐
                               ├──► SAME compiler tensor value
input: new Python wrapper ──────┘       int32[3,2], CPU

indices: original wrapper ──────┐
                               ├──► SAME compiler tensor value
indices: new local wrapper ─────┘       int64[2], CPU
```

This wrapping does not create another constant, copy the numbers, or cast `int32` into `int64`. It gives `gather()` a consistent interface for reading `.shape`, `.dtype`, `.device` and connecting graph operands.

The constructor also checks the kind of object supplied. Its behavior depends on that object:

| Input to `TensorValue(...)` | Behavior in your checkout |
|---|---|
| Existing ordinary `TensorValue` | Wraps the same compiler value. |
| Low-level compiler value | Checks that it has tensor type, then wraps it. |
| `Dim`, `Shape`, or a supported conversion object | Uses a conversion helper; this may create graph operations. |
| Raw number, Python list or ordinary NumPy array | Raises `TypeError`; use `ops.constant()` first. |

These branches are visible in the [[tensor-convert|constructor implementation]].

For Llama, there is one relevant extra case: `TensorValue(self.weight)` accesses the weight’s lazy graph reference, which can call `Graph.add_weight()`. By the time `gather()` receives that result, it is an ordinary graph tensor value. See [[weight-lazy-value|Weight._mlir_value]].

<div id="axis"></div>

```python
    shape = input.shape

    if not -input.rank <= axis < input.rank:
        raise IndexError(f"{axis=} out of range for {input=}")
    if axis < 0:
        axis += input.rank
```

`rank` is the number of dimensions. Your `x` has shape `[3,2]`, so `rank = 2`. The check requires `-2 <= axis < 2`. A valid negative axis is then converted to the equivalent nonnegative axis.

| Supplied axis | Check | Axis used | Meaning for `[3,2]` |
|---|---|---|---|
| `0` | Pass | `0` | Select rows. |
| `1` | Pass | `1` | Select columns. |
| `-2` | Pass | `-2 + 2 = 0` | Select rows. |
| `-1` | Pass | `-1 + 2 = 1` | Select columns. |
| `2` | Fail | — | No dimension 2 in a rank-2 tensor. |
| `-3` | Fail | — | Outside the negative-axis range. |

Thus `gather(x, indices, axis=-2)` selects the same dimension as `axis=0`.

Negative axes are accepted so you can say “use the last dimension” without knowing how many dimensions the tensor has. `axis=-1` means the last dimension; `axis=-2` means the second-last.

**SOURCE:** [[gather-axis|axis validation and normalization]] · [[gather-definition|gather API: negative axes]].

<div id="output-shape"></div>

```python
    output_shape = [*shape[:axis], *indices.shape, *shape[axis + 1 :]]
```

Here, `*` means **“unpack the elements into the surrounding list.”**

For example:

```text
a = [10, 20]

[a, 30]     # [[10, 20], 30] — a remains a nested list
[*a, 30]    # [10, 20, 30]   — a's elements enter the new list
```

Your statement joins three groups of dimensions:

```python
output_shape = [
    *shape[:axis],        # Dimensions BEFORE the selected axis
    *indices.shape,      # All dimensions of the indices tensor
    *shape[axis + 1 :],   # Dimensions AFTER the selected axis
]
```

The input dimension at `axis` is removed and replaced by `indices.shape`.

Using your gather example:

```text
input:
    [[1,2],
     [3,4],
     [5,6]]

shape         = [3,2]
indices       = [0,2]   ← actual index VALUES
indices.shape = [2]     ← two entries, therefore shape [2]
axis          = 0
```

Each part evaluates as follows:

| Expression | Meaning | Result |
|---|---|---|
| `shape[:axis]` → `shape[:0]` | Take dimensions before position 0. There are none. | `[]` |
| `indices.shape` | Take the dimensions of the indices tensor. | `[2]` |
| `shape[axis + 1:]` → `shape[1:]` | Take dimensions after position 0. | `[2]` |

Then `*` inserts the elements of those three lists:

```text
output_shape = [*[], *[2], *[2]]
                   │     │
                   2     2

Result: [2,2]
```

That matches the selected rows:

```text
[[1,2],
 [5,6]]   → shape [2,2]
```

For a nonzero axis, the first slice contributes dimensions:

```text
shape = [3,2], axis = 1, indices.shape = [1]

shape[:1]     = [3]
indices.shape = [1]
shape[2:]     = []

output_shape = [*[3], *[1], *[]]
             = [3,1]
```

`*indices.shape` contributes the **shape dimensions**—it does not insert the index values `[0,2]`.

**SOURCE:** [[gather-shape|output_shape construction]].

<div id="tensor-type"></div>

```python
    assert_same_device(input=input, indices=indices)

    return Graph.current._add_op_generated(
        rmo.MoGatherOp,
        result=TensorType(input.dtype, output_shape, input.device),
```

> **what is this TensorType does?**

`TensorType` describes the result’s **element type, dimensions and device**. The constructor stores this description; it does not allocate the output buffer or fill it with values.

| Constructor argument | Value in your example | What it tells the compiler |
|---|---|---|
| `input.dtype` | `DType.int32` | Selected values keep the input’s element type. |
| `output_shape` | `[2,2]` | The result has two rows and two columns. |
| `input.device` | `DeviceRef.CPU()` | The result belongs on the input’s device. |

The indices have dtype `int64`, but the result has dtype `int32`, because it contains values selected from `x`. `TensorType` is the description; `TensorValue` is the reference to a specific graph value with that description.

**SOURCE:** [[gather-result|result type passed to gather]] · [[tensor-type|TensorType class]].

<div id="axis-attribute"></div>

```python
        input=input,
        indices=indices,
        axis=builtin.IntegerAttr(builtin.IndexType(), axis),
```

Here, **“compiler type”** means the type recorded in the compiler’s internal representation of your graph.

Python builds the graph first. The compiler then analyzes that graph and generates executable code. Its internal representation records values together with explicit types.

Your line bridges those two representations:

```python
axis=builtin.IntegerAttr(builtin.IndexType(), axis)
```

For `axis = 0`:

```text
PYTHON
axis = 0
       └─ Python object whose type is int
                │
                │ IntegerAttr(IndexType(), axis)
                ▼
COMPILER'S GRAPH REPRESENTATION
axis = 0 : index                  ← simplified notation
       │   │
       │   └─ Compiler type: index
       └─ Attribute value: 0
```

`IndexType()` creates the compiler’s type named `index`. This is a built-in integer type used for indexing and dimension calculations. `IntegerAttr(...)` then creates a constant attribute containing both that type and the number `0`.

The compiler can therefore interpret and validate the attribute as a typed integer. The attribute’s name, `axis`, tells the gather operation what that integer means: select dimension 0.

These are three separate things in your example:

| Object | Type | Meaning |
|---|---|---|
| Python variable `axis` | Python `int` | Number used while constructing the graph. |
| Gather’s `axis` attribute | Compiler `index` | Fixed dimension selection recorded in the graph. |
| `indices` tensor | Tensor with element dtype `int64` | Contains values such as `[0,2]`, selecting rows within that dimension. |

```text
axis attribute: 0 : index
    └─ Select the ROW dimension.

indices tensor: int64[2], containing [0,2]
    └─ Select rows 0 and 2 along that dimension.
```

So `IndexType()` describes the integer metadata attached to the operation. The dtype of the `indices` tensor is specified separately.

> **why we need Index type specially? why not use uint dtype?**

MLIR’s `index` is **signless**, rather than an unsigned integer type. “Signless” means the type itself does not choose signed or unsigned interpretation; operations make that choice when it matters. (mlir.llvm.org)

There are two differences:

| Compiler type | Width | Signedness |
|---|---|---|
| `ui64` | Always 64 bits | Unsigned |
| `index` | Depends on the target machine | Signless |

`index` exists to represent sizes, dimensions and subscripts without fixing their width prematurely. Even when both types eventually use 64 bits, they remain different compiler types. (mlir.llvm.org)

Here the gather operation expects an **index-typed axis attribute**. `IntegerAttr` is generic: it can hold a value of an integer type or the index type, so the constructor must select which one. (mlir.llvm.org)

```python
builtin.IntegerAttr(builtin.IndexType(), axis)
```

For `axis = 0`, read this as:

```text
IntegerAttr  → create a typed integer attribute
IndexType()  → choose the compiler type: index
0            → supply the value

Result: 0 : index
```

An unsigned 64-bit attribute would instead be `0 : ui64`. The number is identical; the type information is different. `IndexType()` preserves that distinction for the compiler. (mlir.llvm.org)

**SOURCE:** [[gather-axis-attr|IntegerAttr and IndexType in gather.py]] · [[rmo-example|axis attribute in the compiler test]].

<div id="parameter-declarations"></div>

```python
        output_param_decls=kgen.ParamDeclArrayAttr([]),
```

> **What does _add_op_generated() add to the empty output_param_decls list? Can you expand this with examples?**

The entries it adds are **declarations of new symbolic dimensions**. Each declaration contains a **name and a type**, for example:

```text
kgen.ParamDeclAttr("K", si64)
```

This means **“declare a dimension parameter named K, with signed 64-bit integer type.”** It does not supply a numerical value for `K`.

After constructing the operation, `_add_op_generated()` calls `_set_output_param_decls()`. The helper collects symbolic parameters from tensor/buffer result types and compares their names with the graph's known names. The actual helper code constructs those entries:

```text
if new_params := dict.fromkeys(n for n in names if n not in params):
    params.update(new_params)
    si64 = kgen.SIMDType(1, kgen._KGENDType.get_int(64, True))
    # We can't overload the setter yet, so the interface annotation is wrong
    # TODO(MAXPLAT-306): See https://github.com/wjakob/nanobind/discussions/1063
    op.output_param_decls = kgen.ParamDeclArrayAttr(
        [kgen.ParamDeclAttr(name, si64) for name in new_params]
    )
```

Here, `si64` is KGEN’s representation of a one-lane, signed 64-bit integer type. The helper replaces the attribute with a new declaration array; it does not append values to the original Python `[]`.

**SOURCE:** [[output-params-call|_add_op_generated calls the helper]] · [[output-params|collect output parameters]] · [[output-new-params|construct and install new declarations]].

**First, consider your small gather with fixed dimensions.**

```text
Input:                  x[3,2]
Indices:                IDs[2]
Output:                 y[2,2]

Helper examines output type:
└─ Shape [2,2]
   ├─ Both dimensions are fixed numbers.
   ├─ Symbolic parameter names: []
   ├─ New parameter names:      []
   └─ output_param_decls stays empty.
```

There is an output tensor, but no symbolic dimension to declare.

**Now consider Llama’s embedding gather with a variable token count T.**

When the graph is created, it collects symbolic dimension names from its input types. This happens in `Graph.__init__`. Use `T` here as a readable name for the token count.

```text
Graph input:
    token_ids: int64[T]

Graph remembers:
    self._params = {"T": None}
                     │
                     └─ “T is already a known parameter name.”
```

`None` is just a membership placeholder. This dictionary does **not** store the runtime token count.

Then the embedding gather is constructed:

```text
E[32000,4096] + token_ids[T]
                 │
                 ▼
            output[T,4096]

_set_output_param_decls(...)
├─ Output's symbolic parameter names: ["T"]
├─ Graph already knows:               {"T": None}
├─ New names:                         []
└─ output_param_decls remains empty.
```

The output uses `T`, but it does not introduce `T`. The runtime value might be `512`; the helper does not insert `512` into this attribute.

**SOURCE:** [[graph-input-params|Graph.__init__ records input parameter names]] · [[gather-params|gather starts with an empty declaration array]].

**For an example where the list becomes nonempty, consider ops.nonzero.**

This operation returns the coordinates of nonzero elements. Its source explicitly accepts a new output dimension name through `out_dim`:

```text
y = ops.nonzero(x, out_dim="K")
```

For a graph input `x` of shape `[2,2]`, its declared output shape is `[K,2]`: `K` rows of coordinates, with two coordinates per row.

Assume the graph has no symbolic parameters yet:

```text
BEFORE:
    self._params = {}

_add_op_generated(...)
├─ Construct nonzero operation
│  ├─ Result type:          int64[K,2]
│  └─ output_param_decls:   []
│
└─ _set_output_param_decls(op, self._params)
   ├─ Inspect result type int64[K,2]
   ├─ Extract symbolic names → ["K"]
   ├─ Is "K" already known? → No
   ├─ new_params = {"K": None}
   │
   ├─ Update graph's registry:
   │     self._params = {"K": None}
   │
   └─ Replace operation's empty attribute:
         output_param_decls =
             kgen.ParamDeclArrayAttr([
                 kgen.ParamDeclAttr("K", si64)
             ])
```

During execution, an input such as:

```text
x = [[0,7],          nonzero coordinates = [[0,1],
     [9,0]]                               [1,0]]

Two nonzero elements → output shape [2,2] → K = 2
```

The helper declares **the name K and its type during graph construction**. The operation’s data determines the numerical output size during execution.

A later operation using shape `[K,4096]` finds `K` already registered, so its own `output_param_decls` can remain empty.

**SOURCE:** [[nonzero-definition|nonzero and its data-dependent output dimension]] · [[nonzero-result|nonzero constructs its result type and empty declarations]] · [[output-new-params|helper updates the graph registry and operation attribute]].

<div id="tensor-result"></div>

```python
    )[0].tensor
```

<div id="operation-class"></div>

> **does this look for mojoc or P1(mojo package) and try to find 'mo.gather'?**

No. `rmo.MoGatherOp` is the operation class supplied by the native `rmo` compiler bindings. `_add_op_generated` calls that class to construct an operation named `rmo.mo.gather`, using the supplied operands, result type and attributes.

```text
NOW — Python graph construction
Graph.current._add_op_generated(rmo.MoGatherOp, ...)
└─ rmo.MoGatherOp(builder, location, ...)
   └─ Insert rmo.mo.gather into this graph.
      input=input     → edge from the x/weight graph value
      indices=indices → edge from the IDs graph value
      axis=...        → chosen dimension, stored as metadata
      result=...      → type of the output graph value

LATER — compilation, if the gather remains after graph optimization
RMO legalization → MO operation
└─ MO-to-MAP lowering → getMojoKernelAdaptor(registry, op)
   └─ Resolve the registered "mo.gather" implementation.
      └─ @extensibility.register("mo.gather")
         struct Gather: ... execute(...)
```

P1 is the prepared Mojo-package set in this walkthrough. Its implementation code is used by the later compiler path; this Python insertion call does not search `.mojoc` files or execute `Gather.execute`. The constants in your demo also allow compile-time simplification, so the source registration alone does not establish that the demo launches a gather kernel at runtime.

**SOURCE:** [[graph-insert|operation construction]] · [[rmo-legalize|RMO legalization]] · [[kernel-resolution|kernel resolution]] · [[registration|registered Gather implementation]].
