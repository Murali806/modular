# RoPE callback and callees: line-by-line walkthrough

Date: December 30, 2026. Base revision: `8b945ade44`.
Model example: Llama 2 7B, T=512, BF16, 32 heads × 128 channels, layer 7.
Example inputs: offsets `[0,300,512]`, lengths `[7,11]`, packed row 301,
page size 16, `lookup_table[1,0]=200`. W=8 and the 256×3072 launch are
illustrative source-level calculations, not a measured launch.

SOURCE: Added section 06 to `heads_rope_algo_py_mojo.html`, linked directly
beside the callback in phase F of `heads_rope.html`. It separates specialization,
host setup, GPU traversal and callback execution, then expands Q/K interleaved
and split-half paths, V, metadata reads, rotary helpers, casts and physical
loads/stores. The tree uses source links that open in another tab rather than
embedding a complete file as comments. Watch notes reuse the same request,
head, pair indices and cache views throughout.

CPU-RUN: PASS on the local CPU host with headless Chromium. Thirteen consecutive
linked ranges cover every callback source line from 127 through 314 (188 lines),
with no gaps or overlaps. Offline verification checked 667 links/assets/fragments,
91 source files and 16 exact excerpts. Verified section and watch-note hashes,
reload, all themes, native/no-JavaScript reading, and layouts at 1600/900/390 px.
No browser errors or page overflow. Visually inspected the connected tree,
split-half watch diagram and mobile address table. Both guide pages remain
under 100 KiB.

An independent CPU arithmetic check compared both layouts against complex
rotation over a full 128-channel head. Every channel was covered exactly once;
ideal floating-point results and norm preservation agreed. Additional checks
verified the three example block/thread mappings and QKV/Q-output offsets.
These checks do not simulate target BF16 rounding or constitute GPU execution.

Added only the five required offline source aliases: `heads_cast`,
`heads_complex`, `heads_simd`, `heads_pointer`, and `heads_pdl`. Existing manifest
entries are unchanged. Source links now render `<` operators correctly, and
deep-link scroll margins leave room for the floating theme picker.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/heads_rope.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_heads_rope.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler
```

The local validator also covers pre-existing pending architecture changes and
remains with that pending work. Only the completed callback documentation and
its required offline source copies are committed. Original implementation
files are unchanged.
