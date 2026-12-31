# Combined full-model call-stack reader

Date: December 31, 2026. Base checkout: `63fbe5a942`.

SOURCE: one-device BF16 Llama 2 7B teaching configuration, T=512, hidden
dimension 4096, 32 query/KV heads × 128 channels, FFN dimension 11008 and
vocabulary 32000. The A100 generic GEMM configuration and the FA2 attention
tile sizes are labelled examples, not measured launches.

The reader preserves all 23 stage imports, including repeated norm sites,
and adds model/self/Graph diagrams, common setup/compile/runtime trees,
deeper later-stage explanations and the tracked host-readback path. It links
the technical PDFs beside the concepts derived from them.

Three pre-existing pending section-00 trees are frozen as small authoring
fragments under `src/llama_2_7b/full_call_stack_preserved/`. Their originals
are unchanged. The combined page can rebuild without committing those
unrelated guide edits.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/full_call_stack.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_full_call_stack.cjs
git diff --check
git status --porcelain -- max Mojo GraphCompiler MLRT AsyncRT
```

CPU-RUN: PASS. All 23 imported sections match the independently loaded original
pages in browser text; original highlights are retained. The page is 877,106
bytes. Its 1,979 local links/assets/fragments resolve. All 145 referenced
source files match their offline SHA-256 hashes and available repository
files; three source excerpts match their exact line spans.

CPU-RUN: PASS. The architecture header destination, nested deep links,
expand/collapse, theme persistence, highlight contrast in all three themes,
viewport widths 1600/1000/390 and no-JavaScript reading pass. No browser
errors or document overflow. Arithmetic checks cover full-size buffer byte
counts, FFN grid/warp mapping, RoPE/KV coordinates and dense-versus-online
causal attention.

Visually inspected the objects page on desktop/mobile, compiler light theme
and the preserved QKV tree; also inspected the FFN and host-readback pages. Session-local screenshots:
`/local/mnt/workspace/.codex-tmp-q-compile/full-call-stack-1EfrUK` and
`/local/mnt/workspace/.codex-tmp-q-compile/full-call-stack-rtNLrZ`.

SOURCE: GEX PDF pp. 9–24 and 38–55; MAX Framework pp. 6–21 and 48–49;
Token execution across the MAX stack pp. 31–47; Kernel Tech Talk pp. 12–17.
The diagrams explain these concepts against the repository implementation.
No model inference, GPU benchmark or captured-IR claim is made.

Git review: all pre-existing pending files other than the three deliberately
patched header/build files retain their original SHA-256 hashes. Within those
three files, only the new header link/build integration is staged. Original
implementation directories have no changes.

CPU-RUN: an isolated regeneration using the committed original stage guides
(plus the three preserved fragments) matches all four staged generated
artifacts byte for byte. This checks independence from the pending guide edits.
