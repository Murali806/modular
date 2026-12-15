**SOURCE · Companion to D/E in [gather.html](gather.html#gather-file-d).**
The same file contains shape arithmetic, views, scatter updates and several
other registered operations. They are available alternatives, not a sequence
that all runs for Llama's embedding. This reader explains the language patterns
and gives every registration a reason and a small example.

[D1 · Shape buffers](#helpers) · [D2 · GPU shape helpers](#shape-gpu) ·
[D3 · Views and copies](#views) · [D4 · Remaining syntax](#syntax) ·
[E · All 37 examples](#operations) · [Blogs and teaching sources](#reading)

<h2 id="helpers">D1 · Why manipulate a buffer containing a shape?</h2>

There are two different things you may see called a “shape”: a tensor's
metadata, and a small tensor whose **values** encode another tensor's shape.

```text
ACTIVATION BUFFER                       SHAPE-VECTOR BUFFER
metadata shape [512,4096]                metadata shape [2]
payload 2,097,152 floating-point values  payload TWO integers
+----------------------------+          +-------------+-------------+
| X[0,0], X[0,1], ...         |          |     512     |    4096     |
| ... X[511,4095]             |          +-------------+-------------+
+----------------------------+

Editing the right-hand buffer edits a description.
It does not itself transpose/copy/delete the left-hand activation values.
```

**Why retain pointer and stride arguments?** A shape vector can be a view with
non-unit stride. Reading its j-th logical entry then uses `j * stride` elements
from its base. The functions accept this access information instead of assuming
every shape list is contiguous.

```text
Pointer[Scalar[dtype], MutAnyOrigin]
        └ one element's type ┘ └ origin/provenance category for access ┘

pointer     : how to address existing storage; the pointer is not its payload
Scalar[dtype]: one numerical lane of the chosen element dtype
stride      : distance between logical entries, measured in elements
unsafe_offset: explicit unchecked offset access; validation belongs elsewhere

physical entries [512, unused, 4096, unused], stride=2
logical entry 0 → pointer[unsafe_offset=0*2] → 512
logical entry 1 → pointer[unsafe_offset=1*2] → 4096
```

Origin annotations describe reference provenance/access rules. They do not
choose CPU versus GPU memory or allocate a buffer. In these helpers the caller
must supply live, appropriate storage and valid dimensions.

```text
VALIDATE THE LIST OF AXIS POSITIONS
[[check-shapes|_check_shape_indices(indices,stride,count,rank)]]
└─ for each j → [[check-one|_check_shape_index(...)]]
   ├─ read the index at j*stride
   ├─ normalize a negative position against rank
   ├─ assert 0 <= normalized position < rank
   └─ compare with earlier normalized positions; assert uniqueness
      WHY: one dimension cannot be removed twice or inserted twice at the same position.
      Example rank=3: [0,-3] names position 0 twice, so it is a duplicate.

Membership query: [[listed|_is_shape_index_listed(...,position)]]
└─ scan the short list and compare normalized positions
   WHY: callers ask "should I skip/insert at THIS position?"
```

The [[imports|import line]] aliases `_unsafe_normalize_neg_index` to the shorter
name `normalize_neg_index` in this registration file. That local spelling
does not add bounds validation. The shape-index helper supplies its own
assertions, while the imported `Axis` constructor uses its numerical module's
validated normalization route. Always follow the import when two similarly
named helpers appear.

```text
REMOVE A DIMENSION ENTRY — [[squeeze|_squeeze_shape]]
IN: shape values [1,512,4096], remove positions [0]
├─ validate positions; final_rank = 3 - 1 = 2
├─ input position 0 is listed → skip value 1
├─ input position 1 not listed → output[0] = 512
└─ input position 2 not listed → output[1] = 4096
   OUT: values [512,4096]
   WHY: compact surviving dimension entries while preserving their order.

INSERT A DIMENSION ENTRY — [[unsqueeze|_unsqueeze_shape]]
IN: shape values [512,4096], insert positions [0]
├─ final_rank = 2 + 1 = 3; validate positions against this OUTPUT rank
├─ output position 0 listed → write singleton value 1
├─ output position 1 not listed → copy next input value 512
└─ output position 2 not listed → copy next input value 4096
   OUT: values [1,512,4096]
   WHY: new singleton axes go between existing dimensions without consuming an input entry.
```

The source also has bounds protections for cases where assertions are compiled
out. Those protections prevent particular overruns; they are not a supported
semantics for invalid or duplicate shape-index lists.

**Why two `check_axis_in_range` overloads?**
[[axis-static|One receives the axis as a parameter]] and
[[axis-runtime|one receives it as an argument]]. Call sites differ in whether
the axis is available at compile time. Both check the range
`-rank <= axis < rank`. For rank 2, valid choices are -2, -1, 0 and 1.
Do not confuse this range with 32000 vocabulary rows.

<h2 id="shape-gpu">D2 · Why are there separate GPU functions for tiny shape vectors?</h2>

**Dynamic shape values can reside on the device.** The wrappers have CPU loops
and GPU helpers so they can perform the shape operation on the corresponding
storage. A GPU shape helper is different from the large embedding gather.

```text
[[squeeze-gpu|squeeze_shape_gpu]] / [[unsqueeze-gpu|unsqueeze_shape_gpu]]
├─ prepare launch arguments: pointers, strides, counts
│  WHY Int32 arguments: the source notes Int is not DevicePassable here.
├─ use the file's _SHAPE_BLOCK = 64
│  WHY: these helpers choose this block size; it is not gather's block size.
└─ enqueue [[squeeze-kernel|_squeeze_shape_kernel]] or [[unsqueeze-kernel|_unsqueeze_shape_kernel]]
   ├─ global_idx.x → one candidate shape-entry position
   ├─ position outside logical rank? → return
   ├─ validate a listed index where this thread is assigned that validation
   ├─ [[count|_count_listed_at_or_below]] → (number below, whether equal)
   └─ compute its own destination/source position; load/store one dimension value
      WHY: each thread can scan the short list independently.
      No shared-memory exchange, barrier or warp reduction is needed in these helpers.
```

Follow squeeze with shape values `[1,512,4096]`, removing position 0:

```text
thread's input position   count below it   is it removed?   action
0                         0                yes              skip
1                         1                no               write input[1] to output[1-1]
2                         1                no               write input[2] to output[2-1]
3..63                     —                —                return (position >= rank)

output[0]=512, output[1]=4096
```

For unsqueeze, each thread owns an **output** position. It writes `1` at an
insertion position, otherwise reads input position `output_position - count_below`.
`_count_listed_at_or_below` counts distinct normalized positions; its duplicate
handling helps keep addressing consistent with CPU loops when assertions are
absent. Valid input still requires unique positions.

The internal `@__name(t"...")` decoration supplies a generated kernel symbol
name containing specialization information. It is not another step that moves
shape data. The `t"...{value}..."` notation formats an interpolated string.

The launch reads as `ctx.enqueue_function[kernel[dtype, indices_type]](...)`:
the bracketed part selects the specialized code; the parentheses carry its
runtime pointers/counts and launch dimensions. Here `ceildiv(rank,64)` rounds
up the number of blocks: 3 positions need 1 block, 65 need 2. The helper uses
at least one block even for a zero count; position bounds make excess threads
return. This describes these small shape helpers, not embedding's dispatch.

<h2 id="views">D3 · Why make a view and then sometimes copy it?</h2>

**A view answers “how should these coordinates address existing storage?” A
copy answers “where should the resulting values be materialized?”** Keeping
those separate gives the compiler a chance to reuse or fuse the view when legal.

```text
[[view|StaticBroadcastTo.input_view]]
├─ IN: x storage/access, desired output shape
├─ build new strides
│  ├─ expanded or newly introduced dimension → stride 0
│  └─ retained non-singleton dimension       → preserve its stride
└─ OUT: pointer + shape + strides for the view
   WHY: repeated logical rows can refer to the same source row.

Example x shape [1,4096] → view shape [512,4096], strides [0,1]
address(view[t,j]) = base(x) + (t*0 + j*1)*element_bytes
                           ↑
                   changing t does not advance the source pointer

[[view|StaticBroadcastTo.execute → input_view]] → view_copy_impl, if this execute path remains
└─ read through that view into destination z
   WHY: a consumer requiring a materialized z needs actual result storage.
```

The source uses the explicit `output_shape` argument to `input_view`; its
comment explains that substituting `z.shape` would interfere with fusion.
Thus a metadata API choice can affect compiler optimization even when the
numerical shape looks identical.

```text
SAME SOURCE STORAGE [1,2,3,4,5,6]
├─ [[reshape|StaticReshape.input_view]]
│  [2,3] → [3,2], for compatible row-major data
│  logical result [[1,2],[3,4],[5,6]]
│  WHY: reorganize coordinate geometry without changing linear value order.
├─ [[transpose|Transpose.input_view]]
│  [2,3], strides [3,1] → [3,2], strides [1,3]
│  logical result [[1,4],[2,5],[3,6]]
│  WHY: transpose changes which axis advances by which stride.
└─ [[slice|Slice.input_view]]
   adjust starting address, extent and stride for starts/stops/steps
   WHY: selecting every second element is a stride change, not just a smaller shape.

Each view description → possible view_copy_impl materialization.
Compiler folding/fusion and downstream use determine which copies survive.
```

`out result` in a view method is an output initialization convention. An
aggregate return such as `{pointer, shape, strides}` initializes that expected
wrapper; it is not a Python dictionary of numerical values. `Self` refers to
the enclosing specialized Mojo type, allowing its methods/constants to agree
about the same static metadata.

<h2 id="syntax">D4 · The remaining syntax, explained where it is used</h2>

| Syntax / pattern | What it means in this file | Why this form was chosen |
|---|---|---|
| `from module import name` | Make another module's definition available by name. | Registration wrappers reuse the numerical implementations rather than reproducing them. |
| `from ... import x as y` | Rename a referenced definition locally. | Follow aliases: `normalize_neg_index` here names the unsafe normalizer, while other modules may use a validated function. |
| `comptime logger = Logger()` | A compile-time binding to the logger used by the source. | Declaring it is not a gather numerical work item. |
| `comptime if` | Select a code branch during specialization. | CPU/GPU policies and static-rank cases can leave only the applicable code. |
| Plain `if` inside `comptime for` | A runtime condition in an unrolled position, unless later optimized. | Static positions can still depend on an axis or shape value received at runtime. |
| `comptime assert` | Require a compile-time condition. | Reject unsupported ranks/types before execution; advanced indexing rejects Boolean indices this way. |
| `assert` / `debug_assert` | Check runtime conditions subject to their configured assertion semantics. | Check shape positions or device index bounds; do not equate all assertions with unconditional host exceptions. |
| `raise Error(...)` | Explicitly report a runtime failure through a raising function. | Dynamic broadcast/reshape wrappers deliberately fail if an unexpected direct execute path reaches them. |
| `//` in `[...]` | Parameters before it are inferred from other information. | Dtype/rank need not be repeated at each call. This is a signature separator, not integer division. |
| `*` separator in a signature | Following parameters/arguments are keyword-only. | Calls spell `target=...`, `input_fn=...`, and other settings explicitly. |
| `StaticTuple[T,N]` | A tuple containing N elements of a specified type. | [[split-tuple|Split assembles output views]] for a known number of outputs. Those views are descriptors, not copied tensor payloads. |
| `TypeList[Trait=Tensor, ...]` | A compile-time list of types satisfying the tensor contract. | [[concat-shape|Concat's shape entry]] can process differently shaped inputs while checking shared dtype. |
| `TensorTuple[*Ins]` | Expand the type list into a tensor-tuple contract. | The `*` expands a list of types here; it is not multiplication and not the keyword-only separator. |
| `InputVariadicTensors` / `OutputVariadicTensors` | A group of input/output tensor wrappers. | Concat has many inputs; split has many outputs; shard-and-stack has both. |
| `to_tile_tensor[.int64]()` on a legacy `ManagedTensorSlice` | The explicit parameter is named `coord_dtype`, not the element dtype. | [[tensor-project|This method's body]] returns the existing pointer and runtime layout. It does not convert BF16 values into int64 values. The newer `TileTensorable` trait has a different signature, so follow the receiver's definition. |
| A local `reduce_fn` | A callback specifying how an existing destination and update combine. | Scatter multiply/min/max can share indexing and atomic-update machinery. |
| An `elementwise` method that returns its input | Identity value transformation. | [[mutable|MutableStore]] still has a store effect supplied by the compiler path. |

**Why atomic updates?** Suppose two work items add 3 and 4 to an initial value
20. Without a coordinated update, both could read 20 and write 23 or 24,
losing one contribution. An atomic addition combines the updates without that
lost-update behavior. Floating-point order/rounding is a separate issue.

```text
[[scatter-update|ScatterNDAdd.execute]]
└─ scatter_nd_generator with _atomic_add
   ├─ index tuple chooses destination
   ├─ update value supplies the contribution
   └─ atomic add combines at that destination

20 --add 3--> 23 --add 4--> 27
or
20 --add 4--> 24 --add 3--> 27   (these small integers are exact)

ScatterNDMul/Min/Max: same addressing family, different local reduction function.
[[runtime-scatter|ScatterAdd]]: one selected axis, supplied as a runtime operand in this wrapper.
```

This explains the repeated wrapper patterns: change the operation contract or
reduction policy while reusing the bulk of the index/dispatch implementation.

<h2 id="operations">E · Every registration: reason, source and worked example</h2>

These **37 examples are illustrative**, not a recorded Llama execution. Small
arrays are used only for unrelated generic operations so their semantics fit
in one diagram; ordinary embedding examples retain `[32000,4096]`.
Each operation links its registration and `execute`. Where available, the BODY
link opens its numerical callee. A SHAPE link is a separate registered callback,
not a promise that `execute` calls it.

OPERATION_EXAMPLES

<h2 id="reading">Blogs and teaching sources used for this explanation</h2>

Reviewed on **December 15, 2026**. The explanations and diagrams in these readers
are original and are checked against the pinned repository. The resources below
helped shape the teaching: start with a concrete operation, explain the syntax
used to express it, then show why the abstraction helps.

**Independent authors**

| Resource | Teaching approach used here | Where to see it in this reader |
|---|---|---|
| [Ferdinand Schenck — Parameters in Mojo](https://fnands.com/blog/2023/mojo-parameters/) · October 25, 2023 | Contrast compile-time settings with changing runtime inputs through a concrete call. Its old `fn`/`let` examples are historical; our source excerpts retain this checkout's syntax. | [B1: parameters and arguments](gather_mojo_basics.html#signature). |
| [Kaká — Unlocking SIMD: A Hands-On Guide with Matrix Operation in Mojo](https://kaka.bearblog.dev/unlocking-simd-a-hands-on-guide-with-matrix-op-in-mojo/) · page updated November 10, 2026 | Make individual lanes visible before discussing vectorized code. We adapt that method to gather; no benchmark numbers or speedup claims are borrowed. | [B5: four channels within the real Llama tensors](gather_mojo_basics.html#lanes). |
| [Indukumar Vellapillil-Hari — Mojo By Example: Struct](https://ruhati.net/mojo/_struct.html) | Explain a declaration and method through small concrete examples before generalizing. This is an independent tutorial/book rather than a blog post. | [B1: struct/static method](gather_mojo_basics.html#signature) and [B3: conventions](gather_mojo_basics.html#callbacks). |

**Modular articles and language documentation**

| Resource | Teaching approach or check used here |
|---|---|
| [Ash Vardanian — Understanding SIMD: Infinite Complexity of Trivial Problems](https://www.modular.com/blog/understanding-simd-infinite-complexity-of-trivial-problems) · guest article on Modular, October 25, 2024 | Start with a familiar mathematical operation, then explain the data-access and hardware constraints. We use gather's lookup rule and alignment example, not its cosine-similarity algorithm. |
| [Fabio Riccardi / Modular Kernel Team — Structured Mojo Kernels, Part 2: The Three Pillars](https://www.modular.com/blog/structured-mojo-kernels-part-2-the-three-pillars) · March 11, 2026 | Give each component a distinct responsibility and connect them with a data-flow diagram. Here that motivates separating coordinate selection, accessors and traversal; gather is not claimed to be this article's TileIO/TilePipeline/TileOp matmul implementation. |
| [Mojo Manual — Parameterization](https://mojolang.org/docs/manual/parameters/) | Verify the compile-time parameter versus runtime argument distinction. |
| [Mojo Manual — Functions](https://mojolang.org/docs/manual/functions/) | Check function declarations, parameters, arguments and return behavior. |
| [Mojo Manual — Closures](https://mojolang.org/docs/manual/functions/closures/) | Check nested functions and explicit capture lists. The pinned source determines the spelling used in the excerpts. |
| [Mojo Manual — Ownership](https://mojolang.org/docs/manual/values/ownership/) | Check argument ownership conventions; distinguish wrapper ownership from the lifetime of separately managed tensor storage. |

The learning pages and pinned-source explorer work offline. These optional
reading links open external websites when chosen; no remote scripts, fonts or
article copies are needed to render the lesson.

[Back to the original file map](gather.html#gather-file-walkthrough) ·
[Revisit syntax and callbacks](gather_mojo_basics.html) ·
[Revisit the execution trace](gather_mojo_execution.html).
