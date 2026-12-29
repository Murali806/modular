# MiniMax M2.7 (230B) · MAX Serve walkthrough

Open [architecture.html](link_htmls/minimax_m2_7/architecture.html).

Reading order:

1. [MoE concept + interactive token walkthrough](link_htmls/minimax_m2_7/kernels/moe_concept.html).
2. [00 · connected Python ↔ Mojo call tree](link_htmls/minimax_m2_7/kernels/moe.html#moe-call-stack).
3. [Algorithm: §07 chunks/warps, §08 each submitted kernel](link_htmls/minimax_m2_7/kernels/moe_algo_py_mojo.html#moe-enqueued-kernels).

The implementation example follows the repository's **FP8, 8×B200, DP attention + EP MoE** recipe. It does not reuse the Llama A100 launch configuration. The model config is pinned to `MiniMaxAI/MiniMax-M2.7` revision `0a6536713b0b03f3be97494e5cf8d22f668a3164`; MAX source revision and hashes are recorded with the snapshots.

The pages work offline, including source links opening in another tab. Themes: dark, light and Codex. External research links require internet access.

Build from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/build.py
```

Only documentation under this folder is authored. No original MAX/Mojo sources or Llama pages are modified by the builder. The generated source snapshots are verbatim copies for reading and preserve their license headers.

**Evidence:** `SOURCE` means inspected source, `CPU-RUN` means browser/math validation, and `GPU-LAB` marks execution still requiring a GPU. No checkpoint weights were downloaded, no MiniMax model was compiled, and no GPU inference or timing was measured. Interactive routing scores and expert outputs are explicitly synthetic.
