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
