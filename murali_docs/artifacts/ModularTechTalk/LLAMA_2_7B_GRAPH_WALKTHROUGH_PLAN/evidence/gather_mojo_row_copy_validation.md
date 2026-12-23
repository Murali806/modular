# Whole-row copy comment validation

December 19, 2026. Source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Context: Llama 2 7B embedding; documentation only, no model/GPU execution.

SOURCE: added the whole-row/SIMD/DMA explanation immediately above the existing
elementwise cell. Preserved its examples, ASCII diagrams and source citations.
GPU-LAB: the alternative row mapping and TMA design are illustrative proposals;
performance is not measured. External NVIDIA references are optional navigation,
with an exact URL allowlist; all rendering resources remain local.

CPU-RUN commands (all passed):

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/llama-gather-row-copy-6fo47d76/check.cjs
git diff --check
```

Browser checks: exact placement and button order, preserved source listing and
55 existing comments, keyboard expansion, matching colors/font/20.8px spacing
in three themes, four viewport widths, four local source links and a no-JS
companion. No page errors, overflow or external resource requests. Inspected
the dark-theme screenshot. Full verifier: 324 sources, 8,764 local links.
Main HTML: 101,505 bytes; new companion HTML: 6,579 bytes. All generated files
remain below 100 KiB. No commit or push.
