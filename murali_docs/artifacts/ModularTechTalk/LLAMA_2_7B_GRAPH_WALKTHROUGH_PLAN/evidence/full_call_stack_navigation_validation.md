# Llama connected-tree navigation and reading aids

Date: December 31, 2026. Baseline: `47488166d3`.

SOURCE: one-device BF16 Llama 2 7B. The existing connected tree keeps its
caller/dependency structure. Lifecycle numbers 00–08 now identify build,
startup, trace, compile, INIT, request, execution, host result and next step.
The exact former headings remain in attached Original guide heading comments.

Six path-watch comments identify the norm, A100 QKV, RoPE/KV, prefill
attention, FFN and conditional head examples. Visible labels distinguish
worked paths from CPU, vendor, Blackwell, H100 and conditional norm-fusion
branches. The compact header menu links to all 23 existing model-stage
anchors. The bottom enhancement compares one request's prefill and first
two decode invocations, including current inputs, RoPE positions, valid KV
lengths and retained model resources.

CPU-RUN: PASS. A browser DOM comparison against the saved pre-edit HTML
preserves all 1,232 original call nodes in order with their parent IDs,
all 81 original Comment bodies, every annotation, source link and HTML
anchor. Each relabelled call's former text remains verbatim in its Original
guide heading comment. No deduplication or explanation removal was needed.

CPU-RUN: PASS. The result has one connected tree, 1,233 call nodes and all
23 stage anchors. The added call is the bottom enhancement. The HTML is
1,883,600 bytes. Validation checks 1,369 links/assets/fragments, 145 source
snapshots and three exact excerpts. Existing colour-coded connector levels,
source highlights and object/compiler/kernel explanations are retained.

CPU-RUN: PASS. All lifecycle/stage links resolve. Stage selection closes the
menu, reveals the target and keeps it below the sticky header. Escape and
direct fragment navigation also close the menu. Tests cover Comment controls,
theme persistence and contrast, 1600/1000/390-pixel viewport containment and
reading without JavaScript. The decode table is checked for prefix lengths
0/512/513 and resulting valid KV lengths 512/513/514.

CPU-RUN: PASS. A second focused regeneration produces identical HTML, CSS,
JavaScript and inventory bytes. `git diff --check` passes. All 25 pre-existing
pending Llama files match their pre-edit hashes. The change set is limited to
the combined reader, its authoring/generator files, validator and this note.
No original MAX, Mojo, GraphCompiler, MLRT or AsyncRT implementation changed.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/full_call_stack.py
FULL_STACK_BASELINE=/local/mnt/workspace/llama-navigation-0a0f78hx/full_call_stack.html NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules TMPDIR=/local/mnt/workspace/llama-navigation-0a0f78hx node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_full_call_stack.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler MLRT AsyncRT
```

The baseline snapshot and screenshots are session-local, under
`/local/mnt/workspace/llama-navigation-0a0f78hx`. The validator also runs without
`FULL_STACK_BASELINE`; that variable enables the additional preservation audit.
