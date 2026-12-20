Can you explain this gather API and ABI with examples?
What do ImplicitlyCopyable, &, RegisterPassable and def[...] mean?
Why are there three callback types, two * markers, and a context argument?

SOURCE · [[api-overload|gather overload]] · [[registered|Gather.execute caller]]
Implementation statements follow this checkout. Numbers and memory diagrams
are illustrative; this is not a measured GPU launch or captured machine ABI.

This signature describes a gather algorithm whose memory access is supplied
by three callbacks: read an index, read input values, write output values.
Its constraints tell the compiler how those callback objects may be copied,
passed and called.

[[pink|One correction: ctx is also a runtime argument in Gather.execute.]]
In that caller, target, _trace_name and axis appear in [...].
ctx: DeviceContext appears in (...), just like context in this callee.

Use this embedding example throughout:

  Embedding E:  float16[32000,4096]
  Token IDs:    int64[512]
  Output H:     float16[512,4096]

  IDs[5] = 42
  E[42,128:132] = [1,-2,3,-4]

  Therefore:
  H[5,128:132] = [1,-2,3,-4]

The numerical values, FP16 storage and SIMD width four are illustrative.

[[pink|API describes how you call the function; ABI concerns compiled passing.]]
API = Application Programming Interface.
ABI = Application Binary Interface.

  Aspect               Meaning in this example
  API                  Supply shapes, axis, three callbacks and context.
                       The callbacks must satisfy the declared contracts.
  ABI                  How compiled callback objects, coordinates and SIMD
                       values are represented and passed between functions.
  ImplicitlyCopyable   Permission to insert an implicit copy when needed.
  RegisterPassable     A representation/passing property used by the compiler.
  def[...] (...) ->    The callable interface the supplied object must support.

  SOURCE API
      gather(..., input_fn=my_reader, ...)
                  │
                  ▼
  COMPILATION
      Infer my_reader's concrete type.
      Check all three required capabilities.
      Specialize the gather implementation.
                  │
                  ▼
  COMPILED EXECUTION
      Pass the callback's captured access information.
      Invoke or inline its read operation.

The signature does not specify exact physical registers, byte offsets or a
stable C-compatible ABI. [[api-abi|The compiler's register-passing overview]] explains
the SSA-value versus address-passing distinction.

[[pink|InputFnType names a type; input_fn is a value of that type.]]
The parameter declaration is:

  InputFnType: [[pink|ImplicitlyCopyable]]
  & [[pink|RegisterPassable]]
  & [[pink|def]][width: [[pink|Int]], element_alignment: [[pink|Int]]]([[pink|Coord]]) -> [[pink|SIMD]][dtype,width]

The runtime argument declaration is:

  input_fn: InputFnType

  InputFnType                         input_fn
  ├─ What concrete callback type?     ├─ Actual callback object for this use.
  └─ Determined during compilation.   └─ Can carry captured access metadata:
                                         pointers, shapes, strides, etc.

Example:
  Callback type: EmbeddingReaderType
    knows how to perform an embedding read.

  Object A: that type, carrying access information for allocation E_A.
  Object B: that type, carrying access information for allocation E_B.

Different runtime addresses do not inherently require different callback
types. A closure packages behavior with captured data; the compiler represents
that combination as a type with storage. The [[loaders|registered callbacks]] capture
their respective input, indices and output access objects.

At [[model-call|the gather call]], callback types are inferred from the supplied functions.
Only the element dtypes and target are explicitly supplied in gather[...].

[[pink|ImplicitlyCopyable permits an implicit copy when an owned value is needed.]]
It does not mean "copy on every mention". It grants permission to insert
copies where required; the type's copy implementation defines their behavior.
SOURCE · [[api-copyable|ImplicitlyCopyable trait and example]]

For a simple value:

  point = {x:5, y:10}
       │ implicit copy
       ▼
  another_point = {x:5, y:10}

  After changing another_point.x:
      point         = {x:5,  y:10}
      another_point = {x:99, y:10}

The standard library provides this concrete type example:

  @fieldwise_init
  [[pink|struct]] Point([[pink|ImplicitlyCopyable]]):
      [[pink|var]] x: [[pink|Int]]
      [[pink|var]] y: [[pink|Int]]

For the callback, the copied object is an access wrapper:

  Original callback                    Copied callback
  ┌──────────────────────┐             ┌──────────────────────┐
  │ Access pointer: E ───┼──────┐      │ Access pointer: E ───┼──┐
  │ Shape / strides      │      │      │ Shape / strides      │  │
  └──────────────────────┘      │      └──────────────────────┘  │
                               ▼                                │
                      Existing E allocation ◄───────────────────┘
                      [32000,4096] trained values

Copying this non-owning access information does not copy the entire embedding
table. The surrounding execution must still keep the allocation alive.

Why is this capability required here? [[api-captures|_gather_impl captures the callbacks]]:

  _gather_impl receives input_fn / indices_fn / output_fn
  └─ Creates gather_elementwise_fn
     └─ Capture list includes:
          [[pink|var]] input_fn
          [[pink|var]] indices_fn
          [[pink|var]] output_fn

Those captures need their own callback values. The constraint permits the
implicit copies used by this implementation. It is this implementation's
contract, not a rule that all callable objects everywhere must be copyable.

[[pink|The & combines requirements: the type must satisfy every one.]]
Read the InputFnType constraint as:

  [[pink|ImplicitlyCopyable]]
           AND
  [[pink|RegisterPassable]]
           AND
  the specified callable interface

  Candidate                         Copyable?  Reg-passable?  Callable?  Accept?
  Ordinary Int value                yes        yes            no         no
  Callback with wrong return dtype  possibly   possibly       wrong      no
  Callback forbidding implicit copy no         possibly       yes        no
  Callback meeting all contracts    yes        yes            yes        yes

"Copyable?" here means implicitly copyable, as required by this signature.
The & neither copies data nor calls a function; it combines type constraints.

[[pink|RegisterPassable concerns representation and passing of the callback value.]]
SOURCE · [[api-register|RegisterPassable trait]] · [[api-abi|compiler ABI explanation]]

Mojo distinguishes register-passable values from types requiring an
addressable memory representation at a call boundary. For the relevant
argument conventions, register-passable values use compiler SSA values.
These commonly become machine registers, but physical register allocation
can still use memory; this is not a no-spilling guarantee.

  Register-passable callback state:
      {pointer, shape information, stride information}
                          │
                          ▼
               Pass values through compiled calls.

  Indirect representation:
      Addressable object in memory
                 ▲
                 │
          Pass its address to another function.

These are conceptual diagrams, not a measured layout of this callback.
For the embedding example:

  Potential callback state:
      E's address and access metadata.

  Still stored in the tensor allocation:
      All 32000 × 4096 trained embedding values.

RegisterPassable does not put the embedding table into registers. It also
does not independently grant copying permission: a register-passable type
can choose whether it is copyable. That is why both traits are required.

  ImplicitlyCopyable: May the compiler copy this object implicitly?
  RegisterPassable:   Which representation/passing rules can it use?
  Callable contract: How may the algorithm invoke this object?

[[pink|The def callable contract specifies parameters, arguments and result.]]
Here def[...] does not define the input-reading implementation. It specifies
which call a supplied callback must support:

  [[pink|def]]
  ├─ [width: Int, element_alignment: Int]
  │    Compile-time parameters accepted by the callback.
  ├─ (Coord)
  │    One runtime coordinate argument.
  └─ -> SIMD[dtype,width]
       Return width values of element type dtype.

Conceptual invocation for our example:

  [[green|input_fn]][width=4, element_alignment=1](coordinates [42,128])
  ├─ width=4:
  │    Return four adjacent embedding values.
  ├─ element_alignment=1:
  │    Supply the one-element alignment guarantee to the access code.
  ├─ coordinates:
  │    Start at embedding row 42, column 128.
  └─ return SIMD[float16,4]:
       [1,-2,3,-4]

The [[api-read-store|actual worker]] invokes the interface as:

  [[pink|var]] data = [[green|input_fn]][simd_width, element_alignment](data_indices)

The callback must support this parameterized interface; it is not merely a
function hard-coded to return four values.

[[pink|IndicesFnType has the same copy/pass needs but a different call shape.]]
Its job is to obtain an integer selection:

  [[pink|def]][width: [[pink|Int]]]([[pink|Coord]]) -> [[pink|SIMD]][indices_type,width]

  [[green|indices_fn]][width=1](coordinates [5])
  ├─ Read IDs[5].
  └─ Return SIMD[int64,1] containing 42.

  Output coordinates: [5,128]
                          │
                          ├─ indices_fn([5]) -> 42
                          ▼
  Input coordinates:  [42,128]

The [[api-indices|worker explicitly calls indices_fn with width one]]. One ID selects adjacent
embedding channels, so the index load can have width one while the embedding
load has width four. Width four is not four token IDs.

Why all three constraints again?

  It is an object captured/copied by this implementation
      -> ImplicitlyCopyable
  It is passed through the compiled callback machinery
      -> RegisterPassable
  The worker invokes it to obtain integer IDs
      -> def[width](Coord) -> SIMD[indices_type,width]

Its interface has no element_alignment parameter. The gather caller therefore
does not supply one to this callback. That does not mean index loads have no
alignment requirements: the registered indices_fn delegates to _fused_load
with that helper's default alignment behavior.

[[pink|OutputFnType takes values and stores them; it returns no output tensor.]]
Its required signature is:

  [[pink|def]][width: [[pink|SIMDLength]], element_alignment: [[pink|Int]]](
      [[pink|Coord]], [[pink|SIMD]][dtype,width]
  ) -> [[pink|None]]

  [[green|output_fn]][width=4, element_alignment=1](
      output coordinates [5,128],
      values [1,-2,3,-4]
  )
  └─ Write H[5,128:132] = [1,-2,3,-4].

-> None means there is no numerical return value from this callback.
Its useful result is the effect on output storage. See [[api-output|the registered output_fn]].

The three callback types remain separate because their contracts differ:

  Callback    Coordinates  Additional runtime input  Result
  indices_fn  [5]          none                      integer ID 42
  input_fn    [42,128]     none                      SIMD [1,-2,3,-4]
  output_fn   [5,128]      SIMD [1,-2,3,-4]           store effect; None

They capture different access objects: IDs, E and H respectively.
Swapping input_fn and indices_fn would break the required dtype/signature;
output_fn also requires a second runtime argument and has a different result.

[[pink|Why SIMDLength here, while the input width uses Int?]]
[[api-width|SIMDLength]] represents a SIMD vector's length. In this signature it serves
the same conceptual purpose as width: Int: specify the number of lanes.
This checkout supplies conversions from Int and integer literals, allowing
the worker's width to be used by the output callback.

  Worker simd_width = 4
      -> input callback width 4
      -> output callback width 4
      -> four values read, then four values stored.

[[pink|The two bare * markers require names at the call site.]]
SOURCE · [[api-keyword|keyword-only marker for parameters and arguments]]

Inside [...]:

  *,
  target: [[pink|StaticString]] = "cpu",

An explicitly supplied target must use target="cuda", not an unnamed
positional target. Omitting it uses the declared "cpu" default.

Inside (...):

  *,
  input_fn: InputFnType,
  indices_fn: IndicesFnType,
  output_fn: OutputFnType,
  context: [[pink|DeviceContext]],

These arguments must be supplied by name:
  input_fn=...  indices_fn=...  output_fn=...  context=...

The bare * is a separator, not multiplication, dereferencing or an argument
value. It makes roles visible and prevents positional ordering mistakes.

The [[model-call|actual caller]] shows both rules:

  [[green|gather]][
      output.dtype,
      indices.dtype,
      target=target,
  ](
      [[green|Axis]](axis, input.rank),
      [[green|input.shape]](),
      [[green|indices.shape]](),
      [[green|output.shape]](),
      input_fn=input_fn,
      indices_fn=indices_fn,
      output_fn=output_fn,
      context=ctx,
  )

  context = ctx
     │       └─ Caller's runtime object.
     └───────── Callee's argument name.

The first four runtime arguments appear before *, so this call supplies them
positionally. The three callback types are inferred from the named values.

[[pink|target selects compiled implementation; context supplies runtime resources.]]
The caller and callee both receive the context in (...):

  Gather.execute[                    gather[
      target,                            dtype,
      _trace_name,                       indices_type,
      axis                               inferred callback types,
  ](                                     target
      output,                        ](
      input,                             axis wrapper,
      indices,                           shapes,
      ctx                                callback objects,
  )                                      context
                                     )

  Compile-time target: "cuda"
      -> Generate the relevant CUDA-targeted implementation.

  Runtime context: an execution context for a particular GPU
      -> Supply device/runtime resources used for execution.

Two compatible GPUs can use the same target-specific code with different
runtime contexts:

  Same compiled target: "cuda"
  Invocation A -> context for GPU 0
  Invocation B -> context for GPU 1

Contexts and buffers must be appropriate for each invocation. The
[[api-context|DeviceContext implementation]] manages execution resources and provides enqueue
operations. Passing context does not itself enqueue the work at this line.

The caller's axis DOES change representation:

  Caller: axis: Int in [...] -> compile-time parameter
                │
                ▼
  Call expression: Axis(axis,input.rank)
                │
                ▼
  Callee: axis: Axis in (...) -> ordinary argument

For axis=0, the compiled program can supply an Axis containing zero.
Optimization can retain and exploit that known value. ctx, however, is an
ordinary argument at both levels.

[[pink|The complete example joins the three contracts.]]
SOURCE · [[worker|gather_elementwise_fn_wrapper]]

  Compile/specialize:
  ├─ dtype = float16
  ├─ indices_type = int64
  ├─ Infer InputFnType / IndicesFnType / OutputFnType.
  ├─ Check copying, passing and callable requirements.
  └─ Select the target-specific implementation.

  Execute an output access beginning at [5,128]:
  ├─ [[green|indices_fn]][1]([5])
  │  └─ Return integer ID 42.
  ├─ Form source coordinates [42,128].
  ├─ [[green|input_fn]][4,alignment]([42,128])
  │  └─ Return SIMD[float16,4]: [1,-2,3,-4].
  └─ [[green|output_fn]][4,alignment]([5,128],values)
     └─ Store H[5,128:132] = [1,-2,3,-4].

[[pink|@inline(.always)]] requests inlining of this small forwarding function.
These logical calls may disappear as separate machine-code call boundaries;
the decorator does not execute gather at compile time.
The source definition also ends with [[pink|raises]], allowing implementation errors
to propagate. No output allocation occurs in this forwarding function.

This is the overload selected by Gather.execute: shapes plus callback objects.
The earlier overload accepts TileTensor objects directly. Argument types and
signatures select the overload; the registered wrapper supplies these callbacks.
