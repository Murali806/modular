**SOURCE · Companion to C in [gather.html](gather.html#gather-file-c).**
Follow **X[1,128] ← E[42,128]** from the registered wrapper to its final writer.
E remains `[32000,4096]`; prefill X remains `[512,4096]`.
The example token IDs and floating-point values are illustrative, not checkpoint
samples or a GPU measurement.

[1 · Overload and dispatch](#dispatch) · [2 · Coordinates](#coordinates) ·
[3 · Bounds and errors](#errors) · [4 · Buffers and traffic](#buffers) ·
[5 · Fusion](#fusion) · [6 · Full call sequence](#sequence)

<h2 id="dispatch">C1 · Which gather overload actually runs?</h2>

**Overloading means several functions share a name but accept different
signatures.** Read the arguments at the call site to choose the right one.
The registered wrapper supplies three callbacks and shapes, so it selects the
callback overload below.

```text
[[execute|Gather.execute]]
└─ [[gather-call|gather(..., input_fn=input_fn, indices_fn=indices_fn, output_fn=output_fn)]]
   └─ [[callbacks|callback gather overload]]
      └─ [[impl|_gather_impl]]
         ├─ [[no-prefetch|has_prefetch=False]]
         └─ prefetch_fn=_no_prefetch
            WHY: this overload passes an explicit compile-time policy.
            Its prefetch branch is omitted when this specialization is compiled.

DIFFERENT ENTRY, shown only to avoid following the wrong definition
[[tensor-overload|gather(output TileTensor, input TileTensor, indices TileTensor, ...)]]
└─ constructs its own callbacks and can choose a software-prefetch path
   This is not the signature used by Gather.execute above.
```

`has_prefetch=False` disables that **explicit software-prefetch callback**. It
does not disable hardware caches, hardware prefetching, or memory coalescing.
`_no_prefetch` has a `pass` body: a valid function that does nothing.

The long callback-type declarations express requirements rather than more
runtime math:

```text
InputFnType: ImplicitlyCopyable & RegisterPassable & def[W,A](Coord) → SIMD[dtype,W]
             └ wrapper value ┘   └ calling ABI ┘   └ callable shape / result ┘

WHY: the generic helper needs a callable with this signature and a representation
     that its execution helpers can pass/capture.
"&" combines required traits/capabilities; it is not tensor multiplication.
Copying this callback value need not copy the memory that its captured view references.
```

**Why calculate the target SIMD width here?** The numerical implementation can
choose a width suitable for the target and dtype without hard-coding those
choices into the graph wrapper.

```text
[[impl|_gather_impl]]
├─ [[target-width|comptime target_simd_width = ...]]
│  ├─ CPU → query with CompilationTarget.current()
│  └─ other selected target → query with context.target
│  WHY: lane width depends on target and value type, not vocabulary size.
├─ [[guards|gather_guards(axis, input_shape, indices_shape, output_shape)]]
│  IN: axis=0; [32000,4096], [512], [512,4096]
│  ├─ dimensions before axis: none in this example
│  ├─ inserted indices dimensions: output[0] must equal 512
│  └─ dimensions after axis: output[1] must equal 4096
│     WHY: validate geometry before the traversal uses its addresses.
│     Bad example: output [512,4095] is incompatible with 4096-channel rows.
├─ Trace("gather", task_id=...) scopes the work for tracing
│  WHY: attribute this region to the operation; a trace label does not move data.
├─ if input or indices has zero elements → return
│  WHY: valid empty work has no element to read or write.
├─ [[error-slot|prepare CPU error slot and the nested gather_elementwise_fn]]
│  WHY: traversal needs a callback, and CPU errors must be reported outside it.
└─ [[elementwise|elementwise(..., Coord(output_shape), context)]]
   ├─ axis is last input axis? → request simd_width=1
   └─ otherwise               → request simd_width=target_simd_width
      Llama: axis 0 of rank 2 → second branch.
      WHY: adjacent channels in one selected E row are contiguous in our layout.
```

**Why scalar when gathering on the last axis?** Adjacent output positions can
select unrelated elements. For a generic axis-1 gather, indices `[8,100,3]`
would select columns 8, 100 and 3. One contiguous load starting at column 8
would instead read 8, 9 and 10. The scalar branch avoids that mistake.
For the Llama axis-0 case, selected row 42 still has consecutive columns
128, 129, 130 and 131.

```text
row selection (Llama axis 0)     → one ID, consecutive channels → may vectorize
column selection (last axis)    → different IDs for columns    → scalar path here
```

`elementwise` owns traversal/dispatch. Its backend and edge handling determine
the work-item mapping and actual vector width. This wrapper does not specify
a fixed CUDA block size, a warp count, or one launch per graph operation.

<h2 id="coordinates">C2 · Build the source coordinate without losing the output coordinate</h2>

At one callback invocation, remember these variable meanings:

| Variable | Example value | Question it answers |
|---|---|---|
| `coords` | `(1,128)` | Where is the result going in X? |
| `axis` | `0` | Which axis of E is replaced by IDs? |
| `indices_index` | `(1)` | Which position in the IDs tensor supplies the row? |
| `data_index` | `42` | Which vocabulary row does that position name? |
| `normalized_coords` | `42` | What is the nonnegative version of this row index? |
| `data_indices` | `(42,128)` | Where are the corresponding values in E? |
| `data` | `[0.5,-1,2,0.25]` for illustrative width 4 | What values were read? |

Parenthesized coordinates in diagrams are explanatory notation. In particular,
`(1)` means the one-component coordinate in IDs; these diagrams are not Mojo
programs to paste into a compiler.

```text
[[coordinate|gather_elementwise_fn_wrapper(..., coords)]]
├─ [[rank-check|comptime rank assertions]]
│  ├─ coords.rank == output_shape.size                 → 2 == 2
│  └─ output_rank == input_rank + indices_rank - 1      → 2 == 2 + 1 - 1
│     WHY: coordinate structure must match the shape contract.
├─ create DynamicCoord for indices_index, with indices_rank components
│  OUT initially: space for one component, because IDs has rank 1.
├─ [[coordinate-loop|extract the indices-coordinate portion from coords]]
│  output coords=(1,128), axis=0, indices_rank=1
│  └─ indices_index[0] gets coords[0] → (1)
│     WHY: 1 chooses a token position; 128 chooses a channel, not another ID.
├─ [[load-index|data_index = indices_fn[1](indices_index)]]
│  OUT: [42], one integer lane.
│  WHY width 1: all channels in this vector group use the same selected row.
├─ create data_indices with input_rank=2 components
│  └─ comptime skip_factor = indices_rank - 1 → 0 here
│     WHY: inserting several indices axes can shift later output positions.
├─ for each input dimension i
│  ├─ i == axis → [[normalize|normalize the loaded ID]], validate it, insert it
│  │  Here i=0 → data_indices[0]=42.
│  ├─ i > axis → copy coords[i + skip_factor]
│  │  Here i=1 → data_indices[1]=coords[1]=128.
│  └─ i < axis → preserve the corresponding leading coordinate
│     No such leading dimensions for Llama axis 0.
├─ [[load-value|input_fn[simd_width,element_alignment](data_indices)]]
│  Reads selected channels at (42,128); OUT is the SIMD value.
└─ [[store-value|output_fn[simd_width,element_alignment](coords,data)]]
   Writes through the output accessor at the ORIGINAL (1,128).
   WHY: 42 is the vocabulary row; 1 is the destination token row.
```

**Why the unusual nested `comptime for` loops?** The implementation explicitly
records that a dynamic subscript of `coords` would force it out of registers
and through memory. It therefore enumerates possible component positions at
compile time, while retaining a runtime predicate where the axis requires it.

EXCERPT:coord-loop

For Llama, the loop is easy to unfold:

```text
indices rank = 1 → i is only 0
output rank  = 2 → j is 0 or 1

compile-time expansion              runtime decision when axis=0
if 0 == 0 + axis: use coords[0]  →  true  → indices_index[0] = 1
if 1 == 0 + axis: use coords[1]  →  false → skip

Only two component cases. This is not a loop over all 512 tokens at compile time.
```

`DynamicCoord` fixes how many components there are while allowing their values
to change. `replace_dynamic[i](...)` writes the component selected by static
position `i`. `comptime if` later in the source excludes invalid component
references in generic rank cases, even if a runtime axis test would never take
that branch.

**Why keep `skip_factor` for a case where it is zero?** This is a general gather
implementation. A rank-2 indices tensor inserts two axes where one input axis
used to be. The following small **shape-only generic example** explains that
case; it does not replace the Llama geometry used above.

```text
input shape [2,3,4], indices shape [2,2], axis=1
output shape = [2] + [2,2] + [4] = [2,2,2,4]
skip_factor = 2 - 1 = 1

output coords:   (1, 0, 1, 3)
                 |  +--+  |
                 |    |   +---------- original trailing channel
                 |    +-------------- indices_index=(0,1); assume IDs[0,1]=2
                 +------------------- preserved leading coordinate

input coords:    (1, 2, 3)
trailing input dimension i=2 uses output coords[i+skip_factor]=coords[3].
```

<h2 id="errors">C3 · Why normalize and then check bounds?</h2>

**Normalization changes a supported negative index into a nonnegative one.
Validation decides whether that resulting address is legal.** The helper named
`_unsafe_normalize_neg_index` deliberately does only the first job.

```text
[[normalize|_unsafe_normalize_neg_index(q,32000)]]
├─ q.lt(0)                → one Boolean lane for this loaded ID
├─ q.cast[out_type]()     → convert integer representation used for indexing
└─ mask.select(q+32000,q) → use the adjusted value only when q is negative

raw q      normalized q     result
42         42               valid: row 42
-1         31999            valid generic gather: last row
-32000     0                valid generic gather: first row
32000      32000            invalid: one past the end
-32001     -1               invalid: still below zero

valid raw range: [-32000, 32000)
required normalized range: [0, 32000)
```

`.lt(0)` produces a SIMD Boolean comparison result. `.select(a,b)` chooses
between the two values per lane. Here width is 1, so it is the scalar-sized
instance of that vector operation. Tokenizer IDs in the ordinary model path
are nonnegative; negative-ID examples teach the general helper's contract.

```text
[[cpu-error|bounds check inside the elementwise callback]]
├─ CPU specialization
│  ├─ invalid? → write ORIGINAL bad ID to error_index_ptr; return from this item
│  └─ [[error-report|after elementwise completes]] → raise an error if a bad ID was recorded
│     WHY: the callback's type does not permit throwing; outer _gather_impl raises.
│     The original ID gives a more helpful message than its normalized derivative.
└─ GPU specialization
   └─ safe debug assertion on the normalized ID
      WHY: the source uses a device assertion/trap rather than a Python-style
           exception raised from each GPU work item.
```

The CPU slot starts at `-1` and is wrapped in an optional pointer. CPU code
populates that pointer; compile-time CPU checks prevent using it as the CPU
error channel in the GPU specialization. `OptionalReg` represents an optional
value here. `MutPointer` permits updating the pointed-to slot, and `.value()`
accesses the present pointer. The assertion behavior is source evidence;
invalid IDs are not a supported inference input to depend on.

Shapes and index values are checked for different reasons: `[512,4096]` can be
a valid output shape while `IDs[1]=32000` is still an invalid row choice.

<h2 id="buffers">C4 · What moves in memory for one value, a row and a whole request?</h2>

Assume contiguous row-major BF16/FP16 values, two bytes per value, and a plain
materialized output writer. These are analytical payload calculations.

```text
                                   request inputs
E allocation, retained             IDs[512]               X allocation
+--------------------------+       +----------+           +---------------------+
| 32000 rows × 4096 values  |       | ...      |           | 512 × 4096 values   |
|                          |       | [1] = 42 |           |                     |
| row 42, column 128 = 0.5  | <-----+----------+           | row 1, col 128      |
+-------------+------------+                              +----------^----------+
              | read 2 bytes                                        | write 2 bytes
              +----------------> value 0.5 --------------------------+
                                 in work-item state

source element offset = 42*4096+128 = 172160
source byte offset    = 172160*2   = 344320
output element offset =  1*4096+128 =   4224
output byte offset    = 4224*2     =   8448
```

The actual address adds each allocation's own base pointer. These offsets do
not imply X and E share storage. A raw memory view does not perform a transfer;
the load/store accessors produce the data movement for this operation.

| Quantity | Calculation | Result |
|---|---|---|
| Retained embedding table | `32000 × 4096 × 2` | 262,144,000 bytes = 250 MiB |
| Selected output row | `4096 × 2` | 8192 bytes = 8 KiB |
| 512-token prefill X | `512 × 4096 × 2` | 4,194,304 bytes = 4 MiB |
| One-token decode X | `1 × 4096 × 2` | 8 KiB |
| Logical value reads + writes for materialized prefill | `2 × 512 × 4096 × 2` | 8 MiB, before index/metadata traffic |
| Logical value reads + writes for materialized decode | `2 × 1 × 4096 × 2` | 16 KiB, before index/metadata traffic |
| Pure gather multiply-accumulates | It selects/copies values; it does not dot-product them. | 0 MACs; integer address work still exists. |

**Logical traffic is not measured DRAM traffic or bandwidth.** Repeated IDs,
caches, vectorization, and fusion can change physical memory transactions and
intermediate stores. The source can invoke `indices_fn` repeatedly for a token's
channel groups, so the ID-buffer size alone is not a measurement of index traffic.
Bandwidth in bytes/second also needs an execution time, which these diagrams
do not measure.

```text
Repeated IDs within one prefill:
IDs[0]=7  → X[0,:] gets E[7,:]
IDs[1]=42 → X[1,:] gets E[42,:]
IDs[2]=7  → X[2,:] gets E[7,:] again

E's values stay unchanged. X has separate destination rows.
Repeated source rows may benefit from caching; this is not a promised cache hit.

Decode after a prompt:
IDs shape [1], current ID e.g. 314 → X[0,:] gets E[314,:]
The current output row is 0, not the prompt's previous length.
```

E's initial host-to-device copy belongs to the
[model initialization/weight-transfer path](embedding.html#embedding-gpu).
This gather walkthrough starts with the appropriate input storage available
to the chosen backend. Capturing `input` and calling `input.shape()` do not
download a new checkpoint or transfer all of E per token.

<h2 id="fusion">C5 · Why do accessors allow fusion, and what would change?</h2>

There are two distinct facts to keep separate:

1. **SOURCE:** this registered wrapper uses compiler-supplied input/output
   accessors. [[lambda-load|_lambda_load]] and
   [[lambda-store|_lambda_store]] invoke those accessors.
2. **Illustration:** if a graph had `Y = 2 * gather(E, IDs)` and the compiler
   selected a compatible fused output expression, the writer could scale a
   value before storing Y. This is not a claim that ordinary Llama embedding
   has that scale or that a particular fusion was measured.

```text
SAME coordinate rule, DIFFERENT writer

UNFUSED illustration: intermediate X is materialized
source E[42,128] = 0.5
    → gather load → store X[1,128]=0.5
    → scale consumer loads X[1,128] → multiply by 2 → store Y[1,128]=1.0

ELIGIBLE FUSED illustration: the writer incorporates that consumer
source E[42,128] = 0.5
    → gather load → output_fn((1,128),0.5)
                      └─ writer expression: multiply by 2 → store Y[1,128]=1.0

For illustrative W=4:
read values       [0.5, -1, 2, 0.25]
plain writer      [0.5, -1, 2, 0.25]
scale-by-2 writer [1.0, -2, 4, 0.50]
```

**Why is that useful?** Where a separate X buffer and pass can be eliminated,
the compiler can avoid writing X and reading it back. This depends on
legality, consumers, layout, target and the selected compiler passes. Merely
seeing `FusedOutputTensor` proves the interface supports supplied expressions;
it does not establish the final launch count or that X disappears.
The coordinate mapper still sends row 42's data to destination row 1.

The file also registers an explicit
[gather-plus-sum operation](gather_mojo_helpers.html#op-mo-gather-sum).
That is a distinct operation with reduction semantics. Ordinary `mo.gather`
does not become a sum just because both implementations are in the same file.

For the pass-by-pass evidence, use the existing
[embedding compiler/fusion tree](embedding.html#embedding-call-stack) and
[MO → MAP → MOGG → MGP explanation](gather_pipeline.html).
These beginner pages explain the Mojo side of that boundary.

<h2 id="sequence">C6 · One complete callback round trip</h2>

The following source-level sequence combines setup and a single work item.
On a GPU, backend dispatch launches the compiled work that invokes these
inlined accessors; it does not call back into Python for every element.

```text
Gather wrapper       Numerical helper         Elementwise work        Accessors / storage
     |                       |                       |                         |
     |-- shapes + callbacks->|                       |                         |
     |                       |-- validate geometry   |                         |
     |                       |-- dispatch traversal->|                         |
     |                       |                       | coords=(1,128)          |
     |                       |                       |-- indices_fn((1)) ----->| IDs[1]
     |                       |                       |<------------------------| 42
     |                       |                       | normalize/check 42      |
     |                       |                       | build (42,128)          |
     |                       |                       |-- input_fn((42,128)) -->| E channels
     |                       |                       |<------------------------| values
     |                       |                       |-- output_fn((1,128),v)->| X / writer
     |                       |                       |                         |
     |                       |<-- CPU completion ----|                         |
     |                       |    report CPU error slot if needed              |
     |                       |                                                 |
     |                       | GPU readiness/completion is handled by runtime dependencies
```

The sequence separates CPU completion/error reporting from GPU enqueue and
completion. A device-context call can schedule work whose result becomes ready
later; the return from a host helper alone is not a universal proof of completed
GPU writes. Continue to [AsyncRT execution](../asyncrt_execution.html) and
[buffer lifetime](../lifetime.html) for those dependencies.

[Back to C in the original call tree](gather.html#gather-file-c) ·
[Continue to helpers and the other operations](gather_mojo_helpers.html).
