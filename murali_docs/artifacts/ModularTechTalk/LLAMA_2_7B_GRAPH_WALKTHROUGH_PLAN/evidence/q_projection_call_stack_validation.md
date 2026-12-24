# Q projection section 00 — complete lifecycle tree

SOURCE · Catalog revision `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`; documentation working tree based on `7628ad4d89`. Model context: `meta-llama/Llama-2-7b-hf`, one device, ordinary unquantized BF16 teaching route. Source links use the checked local files and existing offline explorer. No checkpoint or GPU was executed.

CPU-RUN · December 23, 2026 · Python generation and headless Chromium on this Linux host.

## Change

Expanded Q projection's existing section 00 into one connected tree with eight linked phases: packages; weights and objects; graph tracing; compilation and initialization; execution; Mojo dispatch and math; RoPE/Q/KV consumers; buffer reuse. Included source-linked branches, argument/state annotations, pink graph-recording highlights, translucent amber buffer highlights, and a separate buffer-ownership diagram.

The tree distinguishes the Q slice from the joined QKV operation, separate checkpoint weights from stacked execution, declarations from concrete buffers, initialization copies from device-to-device operator handoffs, and output fusion from RoPE fusion. Phase F explicitly expands the execution begun in E. Generic tile dimensions are labeled illustrative; no specific H100/Blackwell selection, occupancy or timings are claimed.

Sections 01–05 are byte-for-byte unchanged in the authoring Markdown. The implementation companion, architecture page and RMSNorm pages were not regenerated. Added `--call-stack-only` to the Q builder to support this focused build.

## Commands

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection.py --call-stack-only

TMPDIR=/local/mnt/workspace/.codex-tmp-rmsnorm-algo NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_q_projection.cjs

TMPDIR=/local/mnt/workspace/.codex-tmp-rmsnorm-algo NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-rmsnorm-algo/q_stack_browser.cjs
```

The last command is a session-local focused browser check; the repository validation remains reproducible with Playwright installed. It checks phase order and fragment navigation, the execution handoff, the worked dot product, tile arithmetic, payload sizes and responsive screenshots.

## Results

CPU-RUN · PASS:

- 727 local links/assets/fragments, nine unchanged exact source excerpts, and 41 offline source files validated against manifest hashes and local files.
- All branches of the full tree have source anchors; no unresolved authoring markers or duplicate HTML IDs.
- Existing architecture navigation, source popups, native disclosures, keyboard controls, hash navigation and no-JavaScript reading remain functional.
- A–H phase navigation reaches the correct part of the connected tree.
- Worked Q value = 7.5; BF16 byte offset = `(5*12288+130)*2 = 123140`; illustrative output tiles = `4*96 = 384`; K tiles = `4096/32 = 128`.
- Logical weights: Q = 32 MiB, joined QKV = 96 MiB. Joined output: 512-row prefill = 12 MiB; one-row decode = 24 KiB.
- No whole-page horizontal overflow at 390px or 1440px; long tree lines scroll within their block. Desktop, numerical-body and mobile screenshots inspected.
- Generated Q page remains below 100 KiB. No browser page errors.

SOURCE evidence describes implementation behavior and conditional routes; CPU-RUN evidence above covers documentation generation, arithmetic and browser behavior only.

## December 24, 2026 — expand construction, mapped weights and graph insertion

SOURCE · Documentation baseline `5a95f9fd61eab76541211f5e9cc14c80fbaa2120`; source-catalog revision remains `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`. Same model context: `meta-llama/Llama-2-7b-hf`, one device, unquantized BF16, no attention bias or Q/K norm. Direct mapping arrows assume the checkpoint dtype matches the requested dtype; conversion may create separate host storage.

Expanded phases B/C in place:

- Follow `Llama3Config.finalize` and normalized checkpoint keys into `stacked_qkv`, the partial constructor, `AttentionWithRope`, `StackedLinear`, its child `Linear` objects and `TransformerBlock` attributes.
- Name the native mapped `parentBuffer`, tensor `subBuffer`, Python `tensor` Buffer, `WeightData.data`, pipeline `self.state_dict`, root module `_weight_values`, and GraphSpec weight registry.
- Follow the block's RMSNorm argument evaluation, the attention object's projection call, lazy weight registration, external-constant identity checks, and both device-placement sites.
- Explain axis-0 QKV concatenation with shapes and a synthetic two-feature calculation, then expand transpose, graph insertion, operand conversion, verification, shape/result typing, and the return through StackedLinear to the attention consumer and residual.
- Add seven direct jump targets and two complete offline source files for `ops.concat` and `ops.transpose`.

CPU-RUN · Host Python and headless Chromium only. Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection.py --call-stack-only

PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import sys
sys.path.insert(0, 'murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b')
from catalog import load_sources
from build import build_sources
build_sources(load_sources())
PY

TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-depth NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-q-projection-depth/check.cjs

git diff --check
```

The focused browser script and screenshots are session-local artifacts outside the repository. PASS: 277 local links/assets/fragments; 47 referenced offline sources match their manifest hashes and original repository contents. New source popups, all seven jump targets, direct-fragment reload, keyboard and bulk disclosures, responsive layouts at 1600/900/390 px, and no-JavaScript reading passed without browser errors. Long tree lines scroll within their panel. Inspected the constructor, mapped-buffer, concat, matmul-insertion and mobile screenshots.

Python syntax checks passed. The small joined-projection example independently evaluates to `[2,3 | 5,-1 | 4,6]`. Generated HTML is 95,786 bytes, below 100 KiB. DOM comparisons confirm sections 01–05 are unchanged; authoring comparisons confirm phase A and phases D–H are unchanged. Original implementation source files under `max/`, `Mojo/` and `GraphCompiler/` have no changes. No model execution, kernel compilation, GPU work or performance measurement was performed.

## December 24, 2026 — expand phase D compiler transformations

SOURCE · Documentation baseline `dcd147c75fb19a3bbd8d0b2f6a0f7430d5c6bab8`; source-catalog revision remains `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`. Model context remains `meta-llama/Llama-2-7b-hf`, one device, ordinary BF16 with no attention bias or Q/K norm.

Expanded phase D in the existing connected tree with six directly linked parts:

- RMO → MO: pass-manager execution, rank-2 matmul legalization, shape propagation, result-use replacement, layout and conditional graph rewrites.
- MO → MAP: registry/contract matching, opaque matmul call, output-store region, and conditional accessor fusion. Explicitly distinguish this adapter's plain A/B inputs from contracts that permit fused input readers.
- MAP → MOGG: pointer/dimension/context arguments, reconstructed tensor views, parameter/argument distinction, operand conformance and outlined callable bodies.
- MOGG → MGP: output storage requirements, guarding chains, queue ordering, source lifetimes, INIT hoisting and later buffer reuse/planning.
- Code generation: emitted implementation calls, specialization, host/device code, MEF serialization and named intermediate dump stages.
- INIT: execution of the compiled setup program using the external weight registry, followed by repeated request execution.

All IR and dependency diagrams are labeled schematic and source-derived. The matmul-then-scale fusion example is illustrative, not a claim about a fused Llama site. No compiled Llama IR, device launch trace or GPU timing was captured.

Four new complete offline sources cover RMO legalization, its repository test, MAP operation lowering and routine outlining. `build_source_explorer` now allows refreshing the file selector without rebuilding unrelated lessons. Generated Q HTML is 115,555 bytes; this one complete lifecycle page has a 144 KiB limit in its builder and validators so it remains readable without JavaScript. Other artifact limits are unchanged.

CPU-RUN · Python and headless Chromium on this host. Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection.py --call-stack-only

PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import importlib, sys
sys.path.insert(0, 'murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b')
from catalog import HERE, load_sources
from build import build_sources, build_source_explorer
for filename in sorted(HERE.glob('chapters_*.py')):
    importlib.import_module(filename.stem)
build_source_explorer(build_sources(load_sources()))
PY

TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-q-compile/check.cjs

node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_q_projection.cjs
git diff --check
```

The focused browser checker and screenshots are session-local. PASS: 312 local links/assets/fragments; 55 referenced offline sources match manifest hashes and original repository contents. All six compiler jump targets, direct fragment reload, four new source explorer pages, source popups, native/keyboard/bulk disclosures, desktop/mobile containment and no-JavaScript reading passed. No browser errors. Inspected the compile overview, MAP accessor and MGP dependency diagrams and the mobile view.

Additional Python checks passed for authoring syntax, changed-artifact sizes, output-size arithmetic (`512*12288*2 = 12,582,912` bytes), and unchanged phases A–C/E–H. Browser DOM comparison confirms sections 01–05 are unchanged. Every changed/added file is under this documentation artifact directory; original implementation files remain unchanged.

A broader whole-directory size sweep encountered the pre-existing `rmsnorm_algo_py_mojo.html` size of 223,666 bytes, above the shared full-site 100 KiB check. Its bytes match the baseline exactly. This unrelated page was left unchanged; validation for this update uses the focused build and changed-artifact size checks above. No full-site rebuild, compiler/kernel test, model execution or GPU measurement was performed.

## External weight, transfer and concat

SOURCE · Baseline `88afc8419d`. The walkthrough follows one Llama 2 7B layer with separate BF16 Q/K/V weights on a single GPU. It shows how the graph records the external constant and CPU-to-GPU transfer, then how the compiler can redirect the three transfers into slices of the joined buffer. The allocation diagrams describe possible plans derived from the implementation.

CPU-RUN · Reused the focused page generation and source explorer commands above. Checked the rendered page with `TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-q-compile/check-weight-flow.cjs` and ran `git diff --check`. Chromium verified the sky-blue text, source popups and new source explorer entries. All 332 links/assets/fragments and 60 referenced offline sources passed. The example computes 32 MiB per BF16 matrix and 96 MiB for the joined buffer. No compiled Llama graph or GPU allocation was inspected.
