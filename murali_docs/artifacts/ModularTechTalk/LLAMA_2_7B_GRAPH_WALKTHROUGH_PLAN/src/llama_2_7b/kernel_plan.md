# Research and teaching design

The new course uses **13 stage pages and 28 shared operation guides**, plus this
plan, an index and a Mojo reading primer. The plan is implemented in the pages;
verification evidence is recorded separately. Source behavior is pinned to
`610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.

## The reading route

```text
model stage: what changes, actual dimensions, caller, retained state
       ↓
operation: one output's equation + buffer/ownership contract
       ↓
source steps: Python caller → graph name → wrapper ABI → numerical body
       ↓
implementation: coordinates → participants → arithmetic → sync → output
       ↓
precision / fusion / prefill-vs-decode / dispatch gates
       ↓
complete unchanged source windows + existing full-size math animation
```

The stage pages preserve the model view. Shared operation pages prevent the
same matmul, gather and norm explanation from diverging across repeated rows.
The operation pages still link every stage that uses them. The source-reading
stepper changes the contract/working state at an exact source location; the
separate existing math animation performs arithmetic on actual model dimensions.

## Primary research and the design decisions it informs

References were checked on December 1, 2026. Online references explain concepts;
the pinned source proves MAX's actual implementation. URLs are printed here so
this page has no required network navigation or runtime dependency.

| Primary reference | Applied decision | Limits |
|---|---|---|
| Modular Mojo parameterization: `https://mojolang.org/docs/manual/parameters.md` | Explain square-bracket compile-time parameters before runtime buffer arguments; then show the exact historical signature | Modern syntax does not replace pinned code |
| Modular Mojo ownership: `https://mojolang.org/docs/manual/values/ownership.md` | Give every buffer an owner/lifetime and distinguish a typed cache view from owning storage | Raw-pointer cache keepalive facts come from PagedKVCacheCollection |
| Zhang and Sennrich, RMSNorm: `https://arxiv.org/abs/1910.07467` | Draw reduction-of-squares → inverse RMS → gamma map; distinguish row statistics from per-element arithmetic | Numerical order/casts/cache tiers come from this revision's rowwise implementation |
| Su et al., RoFormer: `https://arxiv.org/abs/2104.09864` | Explain one rotary pair and absolute position, then restore the actual 128-channel layout | Safetensors/interleaved pairing and cache writes come from the pinned caller/body |
| Dao et al., FlashAttention: `https://arxiv.org/abs/2205.14135` | Explain tiled QK → online normalization → PV through buffer/state changes | Does not prove this MAX route's exact backend, tiles, workspace or launches |
| Existing Example 04 source readers and local authoring recipe | Keep full-width light scenes, exact source windows, portable diagrams, deterministic Step/Back/seek/Reset and no autoplay | The new walkthrough follows Llama's actual source route rather than copying a small-example operation chain |

## Coverage against Example 04

| Existing depth | New kernel reader treatment |
|---|---|
| Build / P1 | Link prepared code packages separately from initialized weight data; each exact source file remains shared offline |
| G1 / caller | Start every operation with its model/graph caller and preserve logical tensor dimensions |
| S1 | Link session/device/runtime ownership from the model view; no fictional per-kernel session |
| Compiler / C1 | Explain wrapper ABI, static parameters, fusion/epilogue and the memory-plan boundary; link detailed lowering readers |
| M1 / execution | Separate retained initialized weights/cache from current-call activations and outputs |
| Driver / AsyncRT | Link host readiness and submission; distinguish device-internal barriers from AsyncRT scheduling |
| Numerical explanation | Use actual D=4096, I=11008, H=Hkv=32, d=128, V=32000 and 32 layers |
| Sources / interaction | Complete unchanged pinned files, exact lines, held windows, current-source step links, geometry controls and no-JS/print reading |

## Storyboard: RoPE/split/store

| Source moment | Concrete thing the reader sees | Invariant to verify |
|---|---|---|
| Custom op receives joined QKV | QKV(T,12288), offsets and retained pool | Ordinary route is joined projection → RoPE/split/store |
| Layer views are formed | K and V refer to this layer in the same pool | Views borrow; runtime retains owning storage |
| Packed row is resolved | b, local t and p=C[b]+t | Decode p=512 after 512 cached tokens |
| Q region is processed | 128-channel head pairs rotate into transient Q′ | Safetensors pair i with i+64; all 64 pairs accounted for |
| K region is processed | Rotated K′ reaches the assigned page/layer slot | Earlier K′ prefix remains retained |
| V region is processed | V reaches the corresponding cache slot without rotation | V is not rotary-transformed |
| Attention follows | Same layer views are read under causal/valid masks | Assigned capacity does not imply initialized/visible tokens |

## Verification criteria

- Every original table row has a stage destination; every operation has an
  implementation destination. Repeated aliases link to the appropriate shared guide.
- Literal anchors and line numbers resolve against complete source with pinned
  hashes. Paged cache anchors must not accidentally select continuous-cache overloads.
- No embedded source changes; no full-model checkpoint, MEF, profiler capture or
  large probability/score tensor is written to Git.
- Every generated file is below 100 KiB. Shared code/source assets are reused
  from the parent reader; nesting must not break `file://` source chunks or links.
- Actual browser checks cover Step/Back/seek/Reset, both geometry routes,
  Play/Pause, source cards/full files, mobile width, reduced motion and print/no-JS.
- Retain all existing source readers, architecture calculations and original
  transcript Q&A. No diagram is labelled measured MAX/GPU execution.

## Scope boundaries

The successful numerical walkthrough assumes a compatible resolved unquantized
configuration. The saved FP16 checkpoint fails the pinned architecture's
supported-encoding gate; the new pages retain the existing gate explanation.
Target-specific file presence is availability, not proof of a chosen launch.
Useful mathematical MACs, analytical payload/traffic and actual issued work are
distinct. Measurement would require a separately requested compiler/runtime run.
