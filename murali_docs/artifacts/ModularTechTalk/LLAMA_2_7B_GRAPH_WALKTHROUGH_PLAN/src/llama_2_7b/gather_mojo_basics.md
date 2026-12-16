<h2 id="gather">Q1</h2>

max/python/max/nn/embedding.py => what does this max.ops.gather() function does? where is this  max.ops.gather() function defined?

```python
ops.gather(weight, indices, axis=0)
```

**A.** It selects rows from the embedding weight matrix using the supplied token IDs. In this file, `ops` comes from `max.graph`, so the full name is **`max.graph.ops.gather`**. The Python function is defined in **`max/python/max/graph/ops/gather.py`**.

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

**SOURCE:** [[embedding-import|embedding.py: import of ops]] · [[embedding|Embedding.__call__: actual gather call]] · [[gather-definition|gather.py: definition]].

<h2 id="graph-insertion">Q2</h2>

In ops.gather(weight, indices, axis=0)

```text
        device = DeviceRef.CPU()
        with Graph("gather") as graph:
            x = ops.constant(
                [[1, 2], [3, 4], [5, 6]], DType.int32, device=device
            )
            indices = ops.constant([0, 2], DType.int64, device=device)
            # Select rows 0 and 2, producing [[1, 2], [5, 6]].
            graph.output(ops.gather(x, indices, axis=0))    => where is this kid of   gather kernel registered with Graph?
```

**A.** The operation is added **inside `gather()`**, at `Graph.current._add_op_generated(rmo.MoGatherOp, ...)`. Python evaluates the inner `ops.gather(...)` call before calling `graph.output(...)`.

```text
with Graph("gather") as graph
└─ Make this graph the active Graph.current.
   ├─ ops.constant(...) → x:       graph value, int32 [3,2]
   ├─ ops.constant(...) → indices: graph value, int64 [2]
   └─ graph.output(ops.gather(x, indices, axis=0))
      ├─ FIRST: ops.gather(...)
      │  └─ Graph.current._add_op_generated(rmo.MoGatherOp, ...)
      │     ├─ Create a builder at the end of the graph's current block.
      │     ├─ Construct + insert + verify the gather operation.
      │     └─ Return its result: TensorValue, int32 [2,2].
      └─ THEN: graph.output(result)
         └─ Mark that value as the graph's output and finalize construction.
```

The **Mojo implementation registration** is separate: `@extensibility.register("mo.gather")` above `struct Gather` in `max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo`. The compiler uses that implementation when lowering a remaining gather operation to executable code. Adding a node to this graph does not register a new kernel implementation.

**SOURCE:** [[graph-enter|activate the graph]] · [[graph-insert|insert the operation]] · [[graph-output|set the graph output]] · [[registration|register the Mojo implementation]].

<h2 id="caller">Q3</h2>

max\python\max\graph\ops\gather.py =>

```text
def gather(   => who calls this or registers this?
```

**A.** It is an ordinary Python function exposed through `max.graph.ops`. In the embedding path, **`Embedding.__call__` calls it**. In your small example, **your own `ops.gather(...)` expression calls it**. Both happen during graph construction.

```text
Embedding.__call__(indices)           Your example
└─ ops.gather(weight, indices, 0)      └─ ops.gather(x, indices, 0)
                  │                                   │
                  └──────────────┬────────────────────┘
                                 ▼
                   graph/ops/gather.py: gather(...)
```

Defining or importing this Python function does not register `Gather.execute`. The `@extensibility.register("mo.gather")` declaration shown above supplies that separate compiler registration.

**SOURCE:** [[embedding|embedding caller]] · [[gather-example|example caller]] · [[gather-definition|Python callee]] · [[registration|Mojo registration]].

<h2 id="tensor-like">Q4</h2>

```text
    input: TensorValueLike, indices: TensorValueLike, axis: int   => TensorValueLike means?
```

**A.** `TensorValueLike` is a **Python type alias** describing values accepted by tensor-oriented graph APIs. It includes a `TensorValue`, a low-level compiler tensor value, `Shape`/`Dim`, objects supporting `__tensorvalue__()`, and numeric types. The annotation itself performs no conversion.

This particular function normalizes its arguments here:

```python
input, indices = TensorValue(input), TensorValue(indices)
```

For the two values produced by `ops.constant(...)`, this wraps their existing compiler values. **Use `ops.constant(...)` to turn ordinary numerical data into graph values first.** In this implementation, `TensorValue(2)`, `TensorValue([0, 2])`, and a direct NumPy array are rejected by the constructor, despite the broader shared type alias.

```text
[0, 2]                            Python list of numbers
   │ ops.constant(..., DType.int64, device=device)
   ▼
indices: TensorValue              Graph value with shape [2], dtype int64
   │ passed to gather(...)
   ▼
TensorValue(indices)              Wrap the same compiler value
```

**SOURCE:** [[tensor-like|TensorValueLike alias and its member types]] · [[tensor-convert|TensorValue constructor: accepted and rejected inputs]] · [[gather-convert|gather's normalization]].

<h2 id="tensor-value">Q5</h2>

```text
) -> TensorValue:   => TensorValue means?
```

**A.** A `TensorValue` is a **Python wrapper around one tensor value in the compiler graph**. It carries a reference to that value and exposes its shape, dtype and device. Later operations can consume that reference while the graph is being built.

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

At the end of `gather()`, `_add_op_generated(...)` returns a **list of graph result wrappers**. **`[0]` selects the first result; `.tensor` exposes it as a `TensorValue`.** `[0]` does not select the first row of the matrix, and `.tensor` does not copy data to the CPU.

**SOURCE:** [[tensor-value|TensorValue class]] · [[graph-insert|list of operation results]] · [[tensor-accessor|Value.tensor accessor]] · [[gather-example|load/execute in the complete example]].

<h2 id="axis">Q6</h2>

```text
    if not -input.rank <= axis < input.rank:
        raise IndexError(f"{axis=} out of range for {input=}")     => explain this with examples
    if axis < 0:
        axis += input.rank
```

**A.** `rank` is the number of dimensions. Your `x` has shape `[3,2]`, so **`rank = 2`**. The check requires **`-2 <= axis < 2`**. A valid negative axis is then converted to the equivalent nonnegative axis.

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

<h2 id="output-shape">Q7</h2>

```text
    output_shape = [*shape[:axis], *indices.shape, *shape[axis + 1 :]] => explain this with examples
```

**A.** Replace **one selected input dimension** with **all dimensions of the indices tensor**. The `*` unpacks each group of dimensions into one flat list.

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

<h2 id="operation-class">Q8</h2>

```text
    return Graph.current._add_op_generated(
        rmo.MoGatherOp,       => does this look for mojoc or P1(mojo package) and try to find 'mo.gather'?
```

**A.** **No. `rmo.MoGatherOp` is the operation class supplied by the native `rmo` compiler bindings.** `_add_op_generated` calls that class to construct an operation named **`rmo.mo.gather`**, using the supplied operands, result type and attributes.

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

<h2 id="tensor-type">Q9</h2>

```text
        result=TensorType(input.dtype, output_shape, input.device),   => what is this TensorType does?
```

**A.** `TensorType` describes the result's **element type, dimensions and device**. The constructor stores this description; it does not allocate the output buffer or fill it with values.

| Constructor argument | Value in your example | What it tells the compiler |
|---|---|---|
| `input.dtype` | `DType.int32` | Selected values keep the input's element type. |
| `output_shape` | `[2,2]` | The result has two rows and two columns. |
| `input.device` | `DeviceRef.CPU()` | The result belongs on the input's device. |

The indices have dtype `int64`, but the result has dtype **`int32`**, because it contains values selected from `x`. `TensorType` is the description; `TensorValue` is the reference to a specific graph value with that description.

**SOURCE:** [[gather-result|result type passed to the operation]] · [[tensor-type|TensorType constructor and to_mlir]].

<h2 id="axis-attribute">Q10</h2>

```text
        axis=builtin.IntegerAttr(builtin.IndexType(), axis),   explain this line??
```

**A.** It turns the Python axis number into a **typed compiler attribute**—metadata attached to the gather operation.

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

<h2 id="parameter-declarations">Q11</h2>

```text
        output_param_decls=kgen.ParamDeclArrayAttr([]),  what this kgen does?
    )[0].tensor
```

**A.** Here `kgen` is the imported compiler-dialect bindings namespace, used to construct compiler metadata. **`ParamDeclArrayAttr` holds a list of named parameter declarations.** For these graph operations, `output_param_decls` tracks newly introduced symbolic parameters in output types, such as a symbolic dimension name.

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

For an embedding result `[T,4096]`, if `T` is already declared through an input, it is reused and does not need a new declaration here. Gather normally derives its result dimensions from its inputs. This line builds metadata; it does not generate or launch the numerical kernel. Finally, `[0].tensor` returns the one graph tensor result as explained in your `TensorValue` question.

**SOURCE:** [[gather-params|empty declarations supplied by gather]] · [[output-params-call|helper called after operation creation]] · [[output-params|how symbolic declarations are filled]] · [[tensor-accessor|returned .tensor]].
