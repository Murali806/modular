RegisterPassable, closure — can you expand more on these, with examples and diagrams?

SOURCE · [[api-register|RegisterPassable]] · [[closure-guide|Mojo closures]]
Examples and diagrams explain the source; they are conceptual representations,
not captured machine code or measured GPU behavior.

[[pink|RegisterPassable describes how a value can be represented and passed.]]
[[green|A closure combines callable behavior with captured values.]]
In this gather code, the closure is the callback, and RegisterPassable is one
of the requirements on its type.

[[pink|1 · RegisterPassable: passing a value without requiring stable identity]]

A processor's registers hold values used directly by instructions. For suitable
types, passing their constituent values directly can avoid passing the address
of a separate object.

RegisterPassable tells the compiler that a type supports this treatment.
Its stored fields must also be register-passable, and moving the value must
work without a custom move constructor. Copying is a separate capability.

  Caller                           Callee
  ┌─────────────────┐              ┌─────────────────┐
  │ value: axis = 0 │ ── pass ───► │ receives 0      │
  └─────────────────┘              └─────────────────┘

  The compiler can pass the value itself. It does not need to preserve
  the identity/address of one particular Axis object.

This is permission to use such a representation. It does not guarantee that
the value occupies a particular physical register throughout execution.
Register allocation and optimization still determine the generated code.
SOURCE · [[api-abi|Register-passing compiler overview]]

Your Axis type declares:

  [[pink|struct]] [[green|Axis]](Indexer, Intable, TrivialRegisterPassable):
      [[pink|var]] axis: Int

It carries one integer. TrivialRegisterPassable is a stronger promise: values
support automatic bitwise copying and require no custom cleanup.
SOURCE · [[closure-axis|Axis declaration]] · [[closure-trivial|TrivialRegisterPassable]]

  Trait                     Question it answers
  ────────────────────────  ──────────────────────────────────────────────
  RegisterPassable          Can the compiler use register-passable
                            representation with trivial movement?
  ImplicitlyCopyable        May the compiler insert copies automatically?
  TrivialRegisterPassable   Can the value be register-passable, copied as
                            bits, and discarded without custom cleanup?

A plain RegisterPassable type does not automatically become copyable.
SOURCE · [[api-copyable|Implicit copying definition]]

[[pink|2 · A closure packages a function with the outer values it needs]]

Consider this illustrative Mojo example:

  [[pink|def]] [[green|demo]]():
      [[pink|var]] multiplier = 3

      [[pink|def]] [[green|scale]](x: Int) {[[pink|var]] multiplier} -> Int:
          [[pink|return]] x * multiplier

      multiplier = 10
      print(scale(5))  # 15: the closure captured 3

scale gets its information from two places:
  x           arrives each time you call it.
  multiplier  is captured when the closure is created.

Here, {var multiplier} makes an owned copy of the outer value. Changing the
outer variable afterward does not change the captured copy.

  When the closure is created
  ──────────────────────────
  outer multiplier = 3
            │
            │ {var multiplier}: copy
            ▼
  ┌─────────────────────────────────┐
  │ Closure: scale                  │
  │                                 │
  │ Captured state: multiplier = 3  │
  │ Behavior: return x * multiplier │
  └─────────────────────────────────┘

  Later
  ─────
  outer multiplier = 10             ← separate value now

  scale(5)
     │
     ├─ ordinary argument: x = 5
     ├─ captured value: multiplier = 3
     └─ result: 5 × 3 = 15

This is a conceptual representation; the compiler can optimize it. Mojo
describes closures as types containing both behavior and captured storage.
SOURCE · [[closure-guide|Closure explanation and capture examples]]

[[pink|3 · The capture convention determines what the closure retains]]

  Capture       What the closure receives    Effect
  ────────────  ───────────────────────────  ─────────────────────────────
  {imm value}   An immutable reference       Reads the outer value.
  {mut value}   A mutable reference          Can update the outer value.
  {var value}   An owned copy                Has its own captured value.

For example, {mut total} lets an accumulator update the surrounding total;
{var total} gives it a separate copy.

[[green|Copying a tensor view copies its access information.]]
It does not automatically copy the tensor storage the view refers to.
ManagedTensorSlice explicitly describes itself as a non-owning view.
SOURCE · [[closure-view|Tensor-view definition and ownership contract]]

[[pink|4 · Your input_fn is precisely such a closure]]

The gather wrapper contains:

  [[pink|def]] [[green|input_fn]][
      width: Int, element_alignment: Int
  ](coords: Coord) {[[pink|var]] input} -> SIMD[output.dtype, width]:
      [[pink|return]] input.[[green|_lambda_load]][
          width=width, element_alignment=element_alignment
      ](coords)

Read its three input channels separately:

  input_fn[
      width, element_alignment       ← compile-time parameters
  ](
      coords                         ← argument supplied for each call
  ) {
      var input                      ← captured tensor accessor
  }

The body uses the captured accessor to load values at the supplied coordinates.
Defining the closure prepares that behavior; calling it performs the load.
SOURCE · [[loaders|Registered callback definitions]]

Its captured state is conceptually:

  ┌─────────────────────────────────────────┐
  │ input_fn closure                        │
  │                                         │
  │ Behavior: input._lambda_load(coords)     │
  │                                         │
  │ Captured input accessor                 │
  │ ├─ pointer / access to tensor storage ───────────┐
  │ ├─ runtime layout information           │      │
  │ └─ fusion access information            │      │
  └─────────────────────────────────────────┘      │
                                                  ▼
                                    ┌─────────────────────────┐
                                    │ Existing E buffer       │
                                    │ trained embedding data  │
                                    │ shape [32000,4096]       │
                                    └─────────────────────────┘

{var input} copies the accessor; trained values remain in the existing
allocation. The view does not extend that allocation's lifetime. The
surrounding runtime must keep the allocation alive for all its uses.
SOURCE · [[closure-fields|Accessor fields]] · [[closure-view|Ownership contract]]

[[pink|5 · Why both traits appear beside the closure type in gather]]

Your source requires:

  InputFnType: [[green|ImplicitlyCopyable]]
  & [[green|RegisterPassable]]
  & [[pink|def]][width: Int, element_alignment: Int](Coord) -> SIMD[dtype, width]

The & means all these requirements must hold:

  InputFnType
  ├─ ImplicitlyCopyable
  │  └─ Callback values may be copied automatically.
  │
  ├─ RegisterPassable
  │  └─ Callback representation must satisfy register-passable rules.
  │
  └─ def[...](Coord) -> SIMD[...]
     └─ Must be callable with the stated parameters,
        coordinate argument, and result type.

InputFnType describes the callback's type. input_fn: InputFnType is the
actual callback value passed to gather.
SOURCE · [[api-overload|Gather signature]]

For one illustrative embedding element:

  Wanted output: h[1,3]
  Assume IDs[1] = 42

  gather worker
  ├─ indices_fn → read IDs[1]       → 42
  ├─ input_fn   → read E[42,3]      → selected value
  └─ output_fn  → write that value → h[1,3]

Each callback carries the accessor needed for its job. The worker supplies
coordinates and controls the order of calls; the callbacks provide the
tensor-specific reads and writes.
SOURCE · [[worker|Gather coordinate worker]]
