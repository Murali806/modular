# Heads + RoPE inline Q&A

Date: December 30, 2026. Base revision: `1dabd15b27`.
Model example: Llama 2 7B, 512 packed tokens, 32 Q/KV heads,
128 channels per head, one device, unquantized BF16 buffers.
Device used for validation: local CPU host with headless Chromium.

SOURCE: Section 00 of `heads_rope.html` includes the complete preceding
RoPE/head-splitting/cache-operands answer immediately after the flatten call,
and the complete dependency-chain answer immediately after the chain update.
The original prose, numeric examples, code and ASCII diagrams are preserved;
formulas use native MathML and source citations use the offline source explorer.
Python code uses the existing theme-aware syntax highlighter.

CPU-RUN: PASS. The notes are native collapsed disclosures in the connected
tree. Direct hashes open both a note and its parent section. Source links open
in another tab. All three themes, 1600/900/390 px layouts, keyboard disclosures
and reading without JavaScript were checked. The existing local guide validator
reported 587 links/assets/fragments, 85 source files and 13 exact source excerpts.
A separate browser check compared every code/diagram block in both notes with
its authoring Markdown, byte for byte. No browser errors or document overflow.
Desktop, light/dark/Codex, and mobile screenshots were inspected locally.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/heads_rope.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_heads_rope.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler
```

The validator is part of the pre-existing pending guide work in this workspace;
its checks also cover the pending architecture page. Those unrelated files are
not included in this Q&A commit. The committed builder's default command only
rebuilds the two Heads + RoPE guides and their source explorer.

Original implementation files have no changes. No model or GPU execution was
performed. Only documentation and its required offline source copies are
included in this commit.
