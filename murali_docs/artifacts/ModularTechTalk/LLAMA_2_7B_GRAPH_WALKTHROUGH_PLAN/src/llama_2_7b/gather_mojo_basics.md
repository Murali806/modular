<h2 id="gather">max/python/max/nn/embedding.py</h2>

```python
from max.graph import (
    BufferValue,
    DeviceRef,
    TensorValue,
    TensorValueLike,
    Weight,
    ops,
)
```

**SOURCE:** [[embedding-import|embedding.py: import of ops]].

```python
    def __call__(self, indices: TensorValueLike) -> TensorValue:
        """Embeds the input indices by looking up corresponding vectors.

        Args:
            indices: A tensor of integer indices to look up.
                Each index must be in the range ``[0, vocab_size)``.

        Returns:
            A tensor containing the embeddings corresponding to the input
            indices.
            The result resides on the device specified in :obj:`device`.
        """
        indices = TensorValue(indices).to(self.device)
        weight = TensorValue(self.weight).to(self.device)
        result = ops.gather(weight, indices, axis=0)
        if self.weight.quantization_encoding is not None:
            result = ops.dequantize(self.weight.quantization_encoding, result)
        return result
```

> **what does this max.ops.gather() function does? where is this  max.ops.gather() function defined?**

It selects rows from the embedding weight matrix using the supplied token IDs. In this file, `ops` comes from `max.graph`, so the full name is **`max.graph.ops.gather`**. The Python function is defined in **`max/python/max/graph/ops/gather.py`**.

```text
weight / x              indices       selected rows
row 0: [1, 2] ──────────── 0 ─────────> [1, 2]
row 1: [3, 4]
row 2: [5, 6] ──────────── 2 ─────────> [5, 6]

axis=0 means select along the ROW dimension.
output[t, channel] = weight[indices[t], channel]

Llama: weight[32000,4096] + IDs[512] → output[512,4096]
       Each ID selects one existing vector of 4096 values.
```

Calling this Python function **records that lookup in the graph**. It returns a graph value representing the result; it does not execute the numerical lookup in Python.

**SOURCE:** [[embedding|Embedding.__call__: actual gather call]] · [[gather-definition|gather.py: definition]].

<h2 id="caller">max/python/max/graph/ops/gather.py</h2>

```python
from max._core.dialects import builtin, kgen, rmo

from ..dim import StaticDim
from ..graph import Graph
from ..type import TensorType
from ..value import TensorValue, TensorValueLike
from .validation import assert_same_device


def gather(
    input: TensorValueLike, indices: TensorValueLike, axis: int
) -> TensorValue:
```

> **who calls this or registers this?**

It is an ordinary Python function exposed through `max.graph.ops`. In the embedding path, **`Embedding.__call__` calls it**. In your small example, **your own `ops.gather(...)` expression calls it**. Both happen during graph construction.

```text
Embedding.__call__(indices)           Your example
└─ ops.gather(weight, indices, 0)      └─ ops.gather(x, indices, 0)
                  │                                   │
                  └──────────────┬────────────────────┘
                                 ▼
                   graph/ops/gather.py: gather(...)
```

Defining or importing this Python function does not register `Gather.execute`. The `@extensibility.register("mo.gather")` declaration supplies that separate compiler registration.

**SOURCE:** [[embedding|embedding caller]] · [[gather-example|example caller]] · [[gather-definition|Python callee]] · [[registration|Mojo registration]].

<div id="tensor-like"></div>

> **TensorValueLike means?**

`TensorValueLike` is a **Python type alias** describing values accepted by tensor-oriented graph APIs. It includes a `TensorValue`, a low-level compiler tensor value, `Shape`/`Dim`, objects supporting `__tensorvalue__()`, and numeric types. The annotation itself performs no conversion.

**SOURCE:** [[tensor-like|TensorValueLike alias and its member types]].

<div id="tensor-value"></div>

> **TensorValue means?**

A `TensorValue` is a **Python wrapper around one tensor value in the compiler graph**. It carries a reference to that value and exposes its shape, dtype and device. Later operations can consume that reference while the graph is being built.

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

**SOURCE:** [[tensor-value|TensorValue class]].

<div id="graph-insertion"></div>

```python
    """Selects elements out of an input tensor by index.

    .. code-block:: python

        from max.dtype import DType
        from max.engine import InferenceSession
        from max.graph import DeviceRef, Graph, ops

        device = DeviceRef.CPU()
        with Graph("gather") as graph:
            x = ops.constant(
                [[1, 2], [3, 4], [5, 6]], DType.int32, device=device
            )
            indices = ops.constant([0, 2], DType.int64, device=device)
            # Select rows 0 and 2, producing [[1, 2], [5, 6]].
            graph.output(ops.gather(x, indices, axis=0))

        model = InferenceSession().load(graph)
        result = model.execute()[0]

    Args:
        input: The input symbolic tensor to select elements from.
        indices: A symbolic tensor of ``int32`` or ``int64`` index values
            on the same device as ``input``.
        axis: The dimension that ``indices`` indexes into ``input``. If
            negative, indexes relative to the end of the input tensor. For
            example, ``gather(input, indices, axis=-1)`` indexes against the
            last dimension of ``input``.

    Returns:
        A ``TensorValue`` representing the selected elements. Its shape is
        ``input.shape`` with the dimension at ``axis`` replaced by
        ``indices.shape``.

    Raises:
        IndexError: If ``axis`` is out of range for ``input``.
        ValueError: If ``indices`` isn't integral or isn't on the same
            device as ``input``.
    """
```

> **where is this kid of   gather kernel registered with Graph - in the Llama 2B path?**

For this page's **single-device, unquantized Llama 2 7B path**, the gather node is added **during startup tracing of the full model graph**. The exact insertion is still `ops.gather(...)` → `Graph.current._add_op_generated(rmo.MoGatherOp, ...)`. Here `Graph.current` is the model graph named **`llama3`**. The snippet above is a standalone example inside `gather()`'s docstring; serving does not execute that example.

The `llama3` name comes from this checkout's shared implementation: the [[llama-architecture|LlamaForCausalLM architecture entry selects Llama3Model]], and its [[llama-single-spec|single-device GraphSpec uses the name "llama3"]]. The model's configuration and loaded weights supply the Llama 2 7B dimensions and values.

```text
[[llama-pipeline-init|TextGenerationPipeline.__init__(...)]]
└─ [[llama-pipeline-model|self._pipeline_model = pipeline_model(...)]]
   └─ [[llama-model-init|LlamaModelBase.__init__ → self.load_model(session)]]
      └─ [[llama-load|load_model(...)]] → [[llama-load-graphs|load_graphs(...)]]
         ├─ [[llama-graph-specs|graph_specs(...)]] → [[llama-single-spec|_single_device_spec(...)]]
         │  └─ Llama3(config) + loaded weights → GraphSpec(name="llama3", ...)
         └─ [[llama-compile-graphs|compile_and_init_graphs(...)]] → [[llama-spec-trace|GraphSpec.trace()]]
            └─ [[llama-trace|Llama3.trace(...)]]
               └─ [[llama-graph-create|Graph("llama3", forward, input_types=...)]]
                  ├─ [[graph-enter|with self: activate this graph as Graph.current]]
                  ├─ [[graph-forward|forward(*self.inputs)]]       ← symbolic model inputs
                  │  └─ [[llama-forward|self(tokens.tensor, KV, ...)]] → [[llama-transformer-call|Transformer.__call__]]
                  │     └─ [[llama-lookup|h = self.embed_tokens(tokens)]]
                  │        └─ [[embedding-entry|Embedding.__call__(indices)]]
                  │           └─ [[embedding|ops.gather(weight, indices, axis=0)]]
                  │              └─ [[graph|Graph.current._add_op_generated(rmo.MoGatherOp, ...)]]
                  │                 ├─ [[graph-insert|OpBuilder(current_block.end)]]
                  │                 └─ [[graph-construct-op|op_type(builder, location, ...)]] ← INSERT HERE
                  │                    E[32000,4096] + IDs[N] → h[N,4096]
                  │
                  │  [[llama-hidden-states|h continues through the transformer and output layers]]
                  └─ [[graph-output|self.output(result)]]          ← returned decoder outputs
```

`Graph.__init__` enters its own `with self:` context before calling `forward`. That is the model-path equivalent of your explicit `with Graph("gather") as graph:`. Every operation created inside `forward`, including the embedding gather, therefore goes into this active model graph.

| In the small example | In this Llama model path |
|---|---|
| `Graph("gather")` | `Graph("llama3", forward, input_types=...)`, created by `Llama3.trace`. |
| `x = ops.constant([[1,2],[3,4],[5,6]], ...)` | A graph reference to the loaded embedding weight `embed_tokens.weight`, with shape `[32000,4096]`. |
| `indices = ops.constant([0,2], ...)` | The symbolic `tokens` input: `int64[total_seq_len]`. Actual token IDs are supplied when the model executes. |
| `DeviceRef.CPU()` | The configured model device; `Embedding.__call__` uses `.to(self.device)` for its symbolic weight and indices. |
| `graph.output(ops.gather(...))` | Gather produces the **internal activation `h`**. The transformer consumes `h`; `Graph.__init__` marks the returned decoder outputs, such as logits, as graph outputs. |

Here **`N = total_seq_len`** is the number of active token IDs packed into the batch. For one 512-token prefill, the gather result is `[512,4096]`; for a single-sequence, one-token decode step, it is `[1,4096]`. Tracing records the lookup. Later, [[llama-stage-tokens|_stage_ragged_token_inputs]] supplies request token buffers and [[llama-execute|LlamaModelBase.execute]] runs the compiled model.

The **Mojo kernel implementation** is registered by [[registration|@extensibility.register("mo.gather") above struct Gather]] in `max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo`. During compilation, [[kernel-resolution|kernel resolution connects the model's operation to that implementation]]. This registration supplies the reusable implementation; the `ops.gather(...)` call above inserts its use into this particular model graph.

**SOURCE:** The tree links each call site. [[llama-input-tokens|Model token-input type]] · [[llama-single-spec|Graph name and loaded-weight binding]] · [[graph-forward|Automatic graph context and output handling]].

<div id="input-conversion"></div>

```python
    input, indices = TensorValue(input), TensorValue(indices)
    shape = input.shape
```

> **TensorValue() - does this check some format? or does it convert to some format? what does ops.constant() does and how is it related to this TensorValue() ?**

This line gives `gather()` a **consistent Python interface to both symbolic tensor operands**. What the constructor does depends on the supplied object. **In your example, `ops.constant(...)` already returned two `TensorValue` objects, so both calls wrap the same existing compiler values.**

For an ordinary `TensorValue`, the [[tensor-rewrap|constructor branch]] assigns `self._mlir_value = value._mlir_value`. Here `_mlir_value` means **a reference to a tensor value in the compiler graph**. A new Python wrapper is created; it refers to the same graph result:

```text
x: caller's wrapper ────────────┐
                               ├──> same constant result: int32[3,2], CPU
input: gather's new wrapper ────┘

indices: caller's wrapper ──────┐
                               ├──> same constant result: int64[2], CPU
indices: gather's new wrapper ──┘

The assignment changes gather's local variable bindings.
The underlying graph values and their types stay the same.
```

For these existing values, this line creates **no additional constant or gather node, numerical copy, dtype cast, reshape, or device transfer**. In particular, `input` stays `int32` and `indices` stays `int64`; it does not convert them to a common numerical format. `shape = input.shape` then reads the input's graph type, giving `[3,2]` without reading its six numbers.

**`ops.constant()` is where the literal numbers enter the graph.** Follow the earlier matrix expression:

```text
[[1,2], [3,4], [5,6]]                         Python list: actual numbers
└─ [[constant-create|ops.constant(..., DType.int32, device=DeviceRef.CPU())]]
   ├─ Infer rectangular shape [3,2]; require explicit dtype/device for literals.
   ├─ [[constant-literal|Allocate a CPU Buffer and fill it with the literal values.]]
   │  The buffer now contains actual int32 numbers: 1,2,3,4,5,6.
   ├─ TensorType(int32, [3,2], CPU) describes that constant's graph result.
   ├─ [[constant-insert|array_attr(...) + Graph.current._add_op_generated(_mo.ConstantOp, ...)]]
   │  Record the constant data and insert its producer operation into the graph.
   └─ [0].tensor → x: TensorValue                 reference to that result

[0,2] → ops.constant(..., int64, CPU) → indices: TensorValue

LATER IN THE SAME GRAPH CONSTRUCTION:
ops.gather(x, indices, axis=0)
├─ TensorValue(x), TensorValue(indices)            wrap those existing results
└─ Add the gather operation consuming them.
   Its symbolic result has shape [2,2], dtype int32.
```

Thus the constant's **numerical payload exists during graph construction**, while `x` is the Python reference used to connect that payload's graph result to later operations. `ops.constant()` returns a `TensorValue`; calling `TensorValue(x)` again does not repeat constant creation. Computing or compiler-folding the gather result is a later step.

**The constructor does check which kind of object it receives.** It adapts supported graph representations; it is not a general numerical-array converter:

| Supplied object | What `TensorValue(...)` does in this checkout |
|---|---|
| Ordinary `TensorValue` | Wraps its existing `_mlir_value`. This is the branch used for both operands in your demo. |
| Low-level compiler `_Value` | Asserts that its type is `mo.TensorType`, then wraps it. |
| `Weight` | Uses the `TensorValue` branch because `Weight` is a subclass. Reading its lazy `_mlir_value` can add/reuse a named external-weight reference through `Graph.add_weight`. |
| `Dim`, `Shape`, or an object implementing `__tensorvalue__()` | Uses the corresponding conversion helper or protocol. These conversions may create graph operations. |
| Raw number, Python list, or ordinary NumPy array | Raises `TypeError`. First use `ops.constant(...)` with the required dtype/device. |

For example, `TensorValue([0,2])` fails, while `ops.constant([0,2], DType.int64, device=DeviceRef.CPU())` creates the constant and returns its `TensorValue`. `TensorValueLike` is a broader shared type annotation; this constructor's actual branches determine what succeeds here. Wrapping a value also does not check whether its numerical token IDs are valid vocabulary rows.

**In the Llama embedding path, these same concepts apply to a weight and a runtime input:**

```text
Embedding.__call__(indices)
├─ TensorValue(indices).to(self.device)
│  └─ Wrap the symbolic token-input value, then request device placement.
├─ [[weight-lazy-value|TensorValue(self.weight).to(self.device)]]
│  └─ lazy Weight._mlir_value → [[weight-graph-add|_add_weight_to_graph → Graph.add_weight]]
│     Obtain the named weight's graph value, then request device placement.
└─ ops.gather(weight, indices, axis=0)
   └─ TensorValue(input), TensorValue(indices)
      Both operands are now ordinary graph tensor values: wrap them again.
```

The `.to(self.device)` calls handle graph placement separately when needed. The request's token IDs arrive at model execution. The earlier literal-constant example supplies fixed IDs for demonstration; the model uses a symbolic input whose values vary by request.

**SOURCE:** [[tensor-convert|Full TensorValue constructor]] · [[constant-create|Full ops.constant implementation]] · [[gather-convert|gather's operand normalization]] · [[embedding-entry|Embedding.__call__ and its separate .to calls]].

<div id="axis"></div>

```python
    if not -input.rank <= axis < input.rank:
        raise IndexError(f"{axis=} out of range for {input=}")
    if axis < 0:
        axis += input.rank
```

> **explain this with examples**

`rank` is the number of dimensions. Your `x` has shape `[3,2]`, so **`rank = 2`**. The check requires **`-2 <= axis < 2`**. A valid negative axis is then converted to the equivalent nonnegative axis.

| Supplied `axis` | Check | Axis used | Meaning for `[3,2]` |
|---|---|---|---|
| `0` | Pass | `0` | Select rows. |
| `1` | Pass | `1` | Select columns. |
| `-2` | Pass | `-2 + 2 = 0` | Select rows. |
| `-1` | Pass | `-1 + 2 = 1` | Select columns. |
| `2` | Fail | — | No dimension 2 in a rank-2 tensor. |
| `-3` | Fail | — | Outside the negative-axis range. |

Thus `gather(x, indices, axis=-2)` selects the same dimension as `axis=0`. The f-string's `=` prints the variable name as well as its value: for example, `axis=2 out of range for input=TensorValue(...)`. **This check validates the dimension choice, not the row/column numbers stored in `indices`.**

**SOURCE:** [[gather-axis|axis check and normalization]].

<div id="output-shape"></div>

```python
    output_shape = [*shape[:axis], *indices.shape, *shape[axis + 1 :]]
    assert_same_device(input=input, indices=indices)
```

> **explain this with examples**

Replace **one selected input dimension** with **all dimensions of the indices tensor**. The `*` unpacks each group of dimensions into one flat list.

```text
output_shape = [dimensions BEFORE axis]
             + [all dimensions of indices]
             + [dimensions AFTER axis]

Your example:
  shape         = [3,2]
  indices       = [0,2]     ← VALUES: which rows?
  indices.shape = [2]       ← SHAPE: how many selections?
  axis          = 0

  shape[:0]    indices.shape    shape[1:]
      []      +     [2]      +    [2]    = [2,2]
```

| Input shape | Indices and their shape | Axis | Calculation → output shape |
|---|---|---|---|
| `[3,2]` | `[0,2]`, shape `[2]` | `0` | `[] + [2] + [2]` → `[2,2]` |
| `[3,2]` | `[1]`, shape `[1]` | `1` | `[3] + [1] + []` → `[3,1]` |
| `[32000,4096]` | Two rows of three token IDs, shape `[2,3]` | `0` | `[] + [2,3] + [4096]` → `[2,3,4096]` |

In the second example, column 1 is selected: `[[2],[4],[6]]`. In the third, each of the six token IDs selects a 4096-value vector. Shape calculation uses the **dimensions**, without reading the trained vector values.

**SOURCE:** [[gather-shape|output_shape construction and device check]].

<div id="operation-class"></div>

```python
    return Graph.current._add_op_generated(
        rmo.MoGatherOp,
```

> **does this look for mojoc or P1(mojo package) and try to find 'mo.gather'?**

**No. `rmo.MoGatherOp` is the operation class supplied by the native `rmo` compiler bindings.** `_add_op_generated` calls that class to construct an operation named **`rmo.mo.gather`**, using the supplied operands, result type and attributes.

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

P1 is the prepared Mojo-package set in this walkthrough. Its implementation code is used by the later compiler path; **this Python insertion call does not search `.mojoc` files or execute `Gather.execute`**. The constants in your demo also allow compile-time simplification, so the source registration alone does not establish that the demo launches a gather kernel at runtime.

**SOURCE:** [[graph-insert|operation construction]] · [[rmo-example|rmo.mo.gather spelling in a compiler test]] · [[rmo-legalize|RMO legalization pass]] · [[kernel-resolution|kernel resolution during lowering]] · [[registration|registered Gather implementation]] · [[constant-subgraphs|constant-subgraph compilation]].

<div id="tensor-type"></div>

```python
        result=TensorType(input.dtype, output_shape, input.device),
```

> **what is this TensorType does?**

`TensorType` describes the result's **element type, dimensions and device**. The constructor stores this description; it does not allocate the output buffer or fill it with values.

| Constructor argument | Value in your example | What it tells the compiler |
|---|---|---|
| `input.dtype` | `DType.int32` | Selected values keep the input's element type. |
| `output_shape` | `[2,2]` | The result has two rows and two columns. |
| `input.device` | `DeviceRef.CPU()` | The result belongs on the input's device. |

The indices have dtype `int64`, but the result has dtype **`int32`**, because it contains values selected from `x`. `TensorType` is the description; `TensorValue` is the reference to a specific graph value with that description.

**SOURCE:** [[gather-result|result type passed to the operation]] · [[tensor-type|TensorType constructor and to_mlir]].

<div id="axis-attribute"></div>

```python
        input=input,
        indices=indices,
        axis=builtin.IntegerAttr(builtin.IndexType(), axis),
```

> **explain this line??**

It turns the Python axis number into a **typed compiler attribute**—metadata attached to the gather operation.

```text
axis = 0                         Python integer
   │
   ├─ builtin.IndexType()        Compiler's index type
   └─ builtin.IntegerAttr(...,0) Integer attribute: type=index, value=0
                │
                ▼
       gather operation's axis attribute
       "select dimension 0"
```

`IntegerAttr(type, value)` needs both the type and the value. Here `IndexType()` specifies the compiler's type for an index/dimension attribute. **It does not specify the dtype of the `indices` tensor.** `axis=0` selects the row dimension; `indices=[0,2]` selects rows 0 and 2 within that dimension. The axis is fixed in this graph operation, while input tensor contents can vary between executions when supplied as graph inputs.

**SOURCE:** [[gather-axis-attr|IntegerAttr construction]] · [[rmo-example|axis attribute on rmo.mo.gather]].

<div id="parameter-declarations"></div>

```python
        output_param_decls=kgen.ParamDeclArrayAttr([]),
```

> **what this kgen does?**

Here `kgen` is the imported compiler-dialect bindings namespace, used to construct compiler metadata. **`ParamDeclArrayAttr` holds a list of named parameter declarations.** For these graph operations, `output_param_decls` tracks newly introduced symbolic parameters in output types, such as a symbolic dimension name.

`[]` creates an **empty declaration list initially**. It does not mean “no output tensor,” “no output dimensions,” or “no numerical result.”

```text
Your result has static shape [2,2]:
  result type        = TensorType(int32, [2,2], CPU)
  output_param_decls = []    ← no new symbolic dimension names
  tensor results     = one  ← the gathered tensor still exists

Inside _add_op_generated, after creating the operation:
└─ _set_output_param_decls(op, self._params)
   ├─ Inspect symbolic parameters in result tensor/buffer types.
   ├─ Compare their names with the graph's already-known parameters.
   └─ Add declarations only for names not already known.
```

For an embedding result `[T,4096]`, if `T` is already declared through an input, it is reused and does not need a new declaration here. Gather normally derives its result dimensions from its inputs. This line builds metadata; it does not generate or launch the numerical kernel.

**SOURCE:** [[gather-params|empty declarations supplied by gather]] · [[output-params-call|helper called after operation creation]] · [[output-params|how symbolic declarations are filled]].

<div id="tensor-result"></div>

```python
    )[0].tensor
```

At the end of `gather()`, `_add_op_generated(...)` returns a **list of graph result wrappers**. **`[0]` selects the first result; `.tensor` exposes it as a `TensorValue`.** `[0]` does not select the first row of the matrix, and `.tensor` does not copy data to the CPU.

**SOURCE:** [[graph-insert|list of operation results]] · [[tensor-accessor|Value.tensor accessor]].
