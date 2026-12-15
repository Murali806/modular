**SOURCE · Companion to A/B in [gather.html](gather.html#gather-file-b).**
We will read the actual `Gather` implementation one decision at a time.
You only need the lookup rule **X[t,j] = E[IDs[t],j]** to begin.
All source excerpts come from revision `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
They are excerpts of the repository implementation, not standalone programs.

[A · When code runs](#lifecycle) · [B1 · Signature](#signature) ·
[B2 · Tensor metadata](#tensors) · [B3 · Captures](#callbacks) ·
[B4 · Three accessors](#accessors) · [B5 · SIMD/alignment](#lanes) ·
[B6 · Call and shape entry](#shape) · [Check your understanding](#check)

<h2 id="lifecycle">A · Why does a simple lookup need several files?</h2>

**Each file answers a different question.** The Python layer describes a graph;
the registration file connects a graph name to an implementation; the numerical
file maps coordinates to data. A call tree can show all three, but they do not
all execute every time a token is looked up.

```text
BUILD / PACKAGE
[[build|builtin_kernels BUILD target]]
└─ prepares reusable Mojo implementations in P1
   WHY: the same implementation can serve many checkpoints.
   IN: source definitions. OUT: packaged implementation code.
   E's 250 MiB of trained numbers come from model weights, not this package.

MODEL GRAPH CONSTRUCTION / COMPILATION
[[embedding|Embedding.__call__]]
└─ [[graph|ops.gather(weight, indices, axis=0) → mo.gather]]
   ├─ symbolic input E: "the model weight with shape [32000,4096]"
   ├─ symbolic input IDs: "the request IDs supplied when this model runs"
   └─ symbolic result X: "the [T,4096] result of that lookup"
      WHY: recording the relationship lets the compiler plan/specialize it.
      It does not require knowing that a future IDs[1] will equal 42.

REGISTERED IMPLEMENTATION
[[registration|@extensibility.register("mo.gather")]]
├─ [[shape|gather_shape_fn]] → output dimensions, when shape preparation needs them
└─ [[execute|Gather.execute]] → typed reader/writer setup and numerical gather
   └─ compiled host/device work runs when the model executes with real tensors
      WHY: current IDs choose different rows without rereading Python source.
```

This is a **source relationship diagram**. Inlining or graph fusion can remove
physical call frames. It is not a captured runtime stack. For compiler-pass and
weight-transfer detail, return to the
[embedding lifecycle](embedding.html#embedding-call-stack).

<h2 id="signature">B1 · Read the declaration as a sentence</h2>

EXCERPT:signature

Read it as: **“Register a gather implementation; specialize it for a target and
axis; when called, use these tensor accessors and this device context.”**

| Exact syntax | Meaning here | Why it is useful / concrete example |
|---|---|---|
| `@extensibility.register("mo.gather")` | A graph-compiler registration, attached to the following struct. | Associates the graph name with its implementation. It does not execute gather or allocate E. See [[register-api|the registration contract]]. |
| `struct Gather:` | A named Mojo type containing the implementation method. This struct declares no instance data fields. | Groups the operation's implementation under a stable name. You do not need a `Gather()` object for this method. |
| `@staticmethod` | Call the method without an instance or `self`. | The required state is supplied by `output`, `input`, `indices`, and `ctx`. |
| `def execute` | Defines a Mojo method. | The compiler compiles its body; reading this declaration does not run the lookup. |
| `[target, _trace_name, axis]` | Compile-time parameters. | `axis=0` selects vocabulary rows; the backend can specialize code. |
| `(output, input, indices, ctx)` | Runtime arguments; their types carry additional compile-time information. | Token values and buffer access belong to the actual invocation. |
| `raises` | The call may propagate an error. | Invalid axis/shape or a reported CPU index error can reach the caller. It does not mean every invocation throws. |
| No `-> ...` after `raises` | No returned numerical tensor value; the effective return is `None`. | Results are delivered through `output`, a writer to the model's result storage/expression. |

**`StaticString` and `Int` do not by themselves decide when something is known.**
Here `target: StaticString` and `axis: Int` appear inside `[...]`, so they are
parameters. Deeper down, `Axis` is passed inside `(...)` as an argument. The
compiler may propagate a known axis, but the numerical helper supports an
argument-level axis.

```text
                   BEFORE EXECUTION                     DURING EXECUTION
                   choose a specialization              supply changing data
                   +-----------------------+             +------------------+
execute[ ... ]  ←   | target / axis / types |             | E, IDs, X, ctx   | → execute(...)
                   +-----------------------+             +------------------+

callback input_fn[width=4, element_alignment=1](coords)
                  └──────── known settings ─────┘ └ actual coordinate ┘

Example request A: IDs[1] = 42  → read row 42
Example request B: IDs[1] = 17  → read row 17
The selected row changes through data. It need not be a new specialization.
```

The square brackets in the **mathematical notation** `E[42,128]` mean indexing.
The brackets in the **Mojo function call** `input_fn[width, alignment](coords)`
mean compile-time parameters. Distinguish them by what is being used.
`_trace_name` is accepted by this wrapper's interface but not read in its body.
Its leading underscore does not magically trigger tracing.

<h2 id="tensors">B2 · What is actually inside “input”?</h2>

**A typed access wrapper describes how to reach the numbers.** It is not the
entire embedding table stored inside a local struct.
The [[fused-types|fused tensor aliases]] lead to
[[tensor-view|ManagedTensorSlice]], whose documentation explicitly says it does
not own the underlying allocation or extend that allocation's lifetime.

```text
TYPE / COMPILE-TIME CONTRACT           RUNTIME ACCESS                 PAYLOAD
dtype = BF16 (illustrative)       +-------------------------+    +------------------+
rank = 2                         | pointer/access metadata | →  | trained E values |
input / output role              | runtime layout pieces   |    | [32000,4096]     |
fusion accessor types            | reader/writer captures  |    | 250 MiB at 2 B   |
                                 +-------------------------+    +------------------+
                                  wrapper/view                  retained allocation

shape  = [32000,4096]  : how many entries lie along each axis?
rank   = 2            : how many axes?
strides= [4096,1]     : how many ELEMENTS do we advance along each axis?
dtype  = BF16         : how are an element's bits interpreted?
value  = E[42,128]    : what trained number is at that location?
```

The stride example assumes contiguous row-major storage. Different layouts have
different strides. Static shape/stride information can live in the type; only
dynamic pieces need runtime storage. The diagram is conceptual, not a claim
about a fixed wrapper byte size or ABI.

| Wrapper in `execute` | What the body is allowed to do | Why the declaration looks like this |
|---|---|---|
| `output: FusedOutputTensor` | Write selected values through a compiler-supplied output accessor. | Result storage and a possible fused consumer can share this interface. |
| `input: FusedInputTensor[dtype=output.dtype, ...]` | Read embedding values of the output's element type. | A copy-style lookup preserves value type. The `...` leaves unspecified type parameters to be inferred, rather than changing the data. |
| `indices: FusedInputTensor` | Read index values. | IDs have an integer dtype, independent of E's floating-point dtype. The numerical call passes both dtypes separately. |
| `ctx: DeviceContext` | Supply the selected execution context to the numerical backend. | Dispatch needs device execution services. This argument is not the E buffer and does not itself copy E to the GPU. |

`FusedInputTensor`, `Coord`, `TileTensorable` and `DeviceContext` are library
types/contracts. `struct`, `def`, `var`, `out`, and `comptime` are language
constructs. This distinction helps when deciding which source definition to open.

<h2 id="callbacks">B3 · Why are there functions inside execute?</h2>

**Gather determines the addresses. The callbacks determine how those addresses
are read or written.** A callback is simply a function handed to another function
so the receiver can call it at the appropriate time.

```text
[[execute|Gather.execute]] defines three functions
├─ [[input|input_fn]]   : source coordinate → E values
├─ [[indices|indices_fn]] : ID coordinate     → integer ID
└─ [[output|output_fn]]  : result coordinate + values → output effect
              │ pass these functions as ordinary call arguments
              ▼
[[callbacks|gather(callbacks)]] → [[impl|_gather_impl]] → elementwise traversal
              │ for an output coordinate such as (1,128)
              ├─ CALL indices_fn at (1) → 42
              ├─ CALL input_fn at (42,128) → selected channels
              └─ CALL output_fn at (1,128) with those channels
```

Defining `input_fn` creates/prepares the accessor; it does not immediately read
every row. Reading happens when downstream work invokes that accessor. The
names `input_fn` and `indices_fn` are ordinary identifiers; the `_fn` suffix
is a naming convention, not a separate Mojo feature.

**Why `{var input}`?** The nested function uses `input` from its surrounding
scope. The braces list that captured value; `var` requests a by-value copy
capture. The closure owns that copied wrapper and its access metadata.
It does not deep-copy the allocation referenced by that wrapper.

```text
Outer invocation                         Callback environment
+------------------------+               +------------------------+
| input view/accessor    | --capture----> | view/accessor value    |
| pointer + metadata     |               | pointer + metadata     |
+-----------+------------+               +-----------+------------+
            |                                        |
            +------------------+---------------------+
                               ▼
                     SAME E allocation [32000,4096]

Captured wrapper ownership ≠ ownership of 250 MiB of E.
MAX's runtime/buffer lifetime machinery must keep the storage valid.
```

This is also a portability concern: [[concat-capture|the concat wrapper's own
source comment]] explains why it copy-captures tensor descriptors instead of
leaving a device kernel with a pointer to a host-side capture. That is concrete
evidence for the pattern; it is not a claim that gather has the same bug.

| Convention | Meaning to recognize in these files | Where it matters |
|---|---|---|
| Default function argument | Immutable borrow of the wrapper value. | `input` can be inspected without copying the allocation. |
| `var` in a capture list | The closure owns its captured wrapper value. | `{var input}`, `{var indices}`, `{var output}`. |
| `var name = ...` in a body | Declare a local variable. | `var data_index = ...` stores the ID loaded for this work item. |
| `mut` | Mutable access through a reference. | Allows updating an existing object where an API requests it. |
| `out self` in an initializer | Initialize a previously uninitialized instance. | `Axis.__init__` sets its `axis` field; this is not the output activation tensor. |

An immutable borrow of a **wrapper** does not make its pointed-to output storage
read-only. The output type's write capability governs `_lambda_store`.
Likewise, capturing `output` by value does not allocate a second X buffer.

<h2 id="accessors">B4 · Follow each accessor into its implementation</h2>

<h3 id="input-accessor">1. input_fn: read selected embedding channels</h3>

EXCERPT:input

```text
[[input|input_fn[W,A](coords)]]
├─ IN: source coords=(42,128), W=4 for illustration, A=1 conservative alignment
├─ [[lambda-load|input._lambda_load[width=W, element_alignment=A](coords)]]
│  ├─ check coordinate rank against this tensor's rank
│  ├─ adapt coordinates to the internal index representation
│  └─ call in_fusion.load using this tensor's dtype/rank and requested W/A
└─ OUT: four values, e.g. [0.5, -1, 2, 0.25]
   WHY: one accessor preserves the compiler-supplied reader expression.
   For an ordinary dense reader, these are E[42,128], E[42,129], E[42,130], E[42,131].
```

`_lambda_load` requires the fusion-reader contract and directly invokes its
`load`. It does not itself choose a generic fallback load. A supplied reader
can express a plain load; the method name alone does not prove another graph
operation was fused into embedding.

<h3 id="indices-accessor">2. indices_fn: read the ID before reading E</h3>

EXCERPT:indices

```text
[[indices|indices_fn[1]((1))]]        explanatory coordinate notation
└─ [[fused-load|indices._fused_load[width=1](coords)]]
   ├─ if the tensor has an input-fusion accessor → call its load
   └─ otherwise → ordinary managed-tensor SIMD load
      OUT: integer vector of width 1, containing 42
      WHY: one row choice is shared by all channels handled in this work item.
```

This explains the different accessor spelling: `_fused_load` has a conditional
accessor/plain-load path; `_lambda_load` requires the supplied fusion reader.
In this registered wrapper, `indices` has the fused-input type, so its call uses
that reader contract. The fallback branch describes the accessor's general
capability, not a different route selected for these registered indices.
Do not infer a matrix multiplication from either name. Both produce values
through a reading interface.

<h3 id="output-accessor">3. output_fn: deliver values at the original output coordinate</h3>

EXCERPT:output

```text
[[output|output_fn[W,A](coords, val)]]
├─ IN: coords=(1,128); val=[0.5,-1,2,0.25]
├─ rebind[SIMD[output.dtype,W]](val)
│  WHY: reconcile the expected compile-time SIMD type at this generic boundary.
│  Values and element encoding remain the same; this is not FP32 → BF16 conversion.
└─ [[lambda-store|output._lambda_store[width=W, element_alignment=A](coords, val)]]
   └─ require output-store fusion contract → call out_fusion.store
      EFFECT for a plain writer: X[1,128:132] becomes [0.5,-1,2,0.25].
      WHY: the writer can implement storage or an eligible consumer expression.
```

**`rebind` and `.cast[...]()` solve different problems.** Here `rebind` presents
the already compatible value under the exact type expected by the writer;
it is not a general numerical conversion. In the numerical index-normalization
helper, `.cast[out_type]()` actually converts the integer value's element type.
Do not use `rebind` to turn arbitrary BF16 data into FP32 numbers.

<h2 id="lanes">B5 · What do width, alignment and inline mean?</h2>

`SIMD[dtype, width]` is a fixed-width vector value. `SIMDLength` constrains a
valid SIMD lane count. Its dtype and width are compile-time type information;
its lanes hold runtime numbers. A vector can be lowered differently on CPU and
GPU. **Four lanes do not mean four GPU threads, four tokens or four attention
heads.**

```text
Full tensors remain E[32000,4096] and X[512,4096].
Zoom into FOUR adjacent channels of ONE selected row:

channel j                  128       129       130       131
                         +---------+---------+---------+---------+
E, source row 42         |  0.5    |  -1     |  2      |  0.25   |
                         +----+----+----+----+----+----+----+----+
                              |         |         |         |
 input_fn returns SIMD        +---------+---------+---------+
                              |         |         |         |
                         +----v----+----v----+----v----+----v----+
X, output row 1          |  0.5    |  -1     |  2      |  0.25   |
                         +---------+---------+---------+---------+

One selected ID: 42. Four copied numerical values. No summation across lanes.
```

**Why a width parameter?** The same accessor can load/store one value or a group,
as chosen by elementwise traversal and backend constraints. Hard-coding one
machine's preferred width would make the accessors less reusable. Width 4 here
only makes the diagram readable; [the dispatch lesson](gather_mojo_execution.html#dispatch)
shows where the source requests its actual target width.

**Why an alignment parameter?** Vector memory instructions can require an
address alignment. `element_alignment` describes a guarantee in element units
passed to the accessor; it does not move data into an aligned buffer. With
2-byte elements, a guaranteed 4-element alignment means an 8-byte boundary.
An offset divisible by 8 is insufficient by itself: the allocation's base
address must also satisfy the alignment. The example uses A=1, making no
stronger guarantee.

```text
address(E[42,128]) = base(E) + (42*4096+128)*2
                  = base(E) + 344320 bytes

promise: A=4 elements → the FULL address must be divisible by 8 bytes
wrong promise       → cannot be repaired by merely writing A=4 in the call
```

**Why `@inline(.always)`?** These callbacks are small. Inlining lets their bodies
be incorporated into the caller so type information and coordinate arithmetic
remain visible to optimization. It does not execute them at compile time, make
the numbers constant, or establish the number of GPU launches.
The data-dependent row selection still occurs when work processes the IDs.

<h2 id="shape">B6 · The numerical call and the separate shape callback</h2>

EXCERPT:call

```text
[[gather-call|gather[output.dtype, indices.dtype, target=target](...)]]
├─ dtype pair: e.g. BF16 values + int64 token IDs
│  WHY two types: integer IDs address floating-point rows.
├─ [[axis|Axis(axis, input.rank)]]
│  └─ __init__(out self, axis, rank) normalizes/checks the axis
│     axis=0, rank=2  → 0; axis=-2, rank=2 → 0; axis=2 is invalid.
│     WHY: later code can use a validated axis, not a vocabulary ID.
├─ shapes: [32000,4096], [T], [T,4096]
│  WHY: traversal needs geometry as well as data-access callbacks.
├─ input_fn / indices_fn / output_fn: function VALUES passed by name
│  WHY: defining an accessor and handing it off is different from calling it now.
└─ context=ctx: execution context passed to the numerical implementation
   Continue with the [[callbacks|callback overload]] in nn/gather_scatter.mojo.
```

EXCERPT:shape

**Why a second entry?** A caller may need output dimensions for planning before
it needs output values. This separate registration describes how to calculate
that shape. Static cases may be resolved earlier; do not assume a new shape
kernel runs on every token. The `execute` body above never calls
`gather_shape_fn` directly.

```text
[[shape|gather_shape_fn[output_rank,axis](input,indices)]]
├─ Some[TileTensorable]: accept a concrete type with this capability
│  WHY: [[tile-trait|TileTensorable]] promises to_tile_tensor(); the exact wrapper can vary.
│  "Some" does not mean optional/None; "trait" is a required interface.
├─ to_tile_tensor(): expose a tensor view of existing data/layout
│  WHY: the current shape helper consumes this view API; it does not copy E.
└─ [[shape-body|gather_shape]]
   ├─ output_rank must equal input_rank + indices_rank - 1
   ├─ normalize axis
   └─ assemble the dimensions
      [input axes BEFORE axis] + [ALL indices axes] + [input axes AFTER axis]

Llama axis 0:  [] + [512] + [4096] = [512,4096]
Decode axis 0: [] + [1]   + [4096] = [1,4096]
OUT: IndexList[2] containing two dimension values.
The trained floating-point elements are untouched by this shape computation.
```

Why does the helper use one compile-time loop with branches rather than three
variable-bound loops? The source explicitly records an unrolling constraint:
its KGEN unrolling works with strictly static loop bounds here.

EXCERPT:shape-loop

`comptime for` unfolds the **two dimension positions**, not 512 tokens or 4096
channels. Within those positions, conditions involving runtime shape/axis
values can remain runtime work. `IndexList[output_rank]` is the representation
used in this pinned implementation; it is a short dimension list, not an
allocation for every output element.

<h2 id="check">Check your understanding before following the numbers</h2>

| Question | Answer |
|---|---|
| Does defining `input_fn` load all 32000 rows? | No. The downstream traversal invokes the accessor for selected coordinates. |
| Does `{var input}` copy the whole trained table? | No. It captures the wrapper value. The allocation has a separate owner/lifetime. |
| Does width 4 change hidden size 4096? | No. It describes four channels handled by one callback invocation in the illustration. |
| Does `rebind` dequantize or convert values? | No. It reconciles the type at this boundary. |
| Does shape `[512,4096]` contain actual output numbers? | The shape is metadata; X's payload contains 2,097,152 numerical elements. |
| Where do I follow the next actual call? | [The numerical overload and coordinate walkthrough](gather_mojo_execution.html). |

The explanations and diagrams here are original. The
[reading notes](gather_mojo_helpers.html#reading) credit Modular and independent
authors for teaching approaches; the linked repository source determines this
kernel's behavior.
