# H100 cap calculation expansion

Date: 2026-12-20. Base revision: `8e792ce882`.
Model context: Llama 2 7B embedding, H[512,4096], W=8, default H100
grid-stride policy. Device: CPU documentation host; no GPU execution.

SOURCE: GPU elementwise launch sizing, CUDA H100/Hopper target records and
the existing pinned source links. Added explicit P=262144, B=256, SMs=132,
threads/SM=2048, num_waves=32, cap=33792 and G=1024 at the top of the cap card.
A three-factor diagram explains the 1056-block baseline estimate and the
32x multiplier. Expanded clamp semantics and compared prefill with a capped
packed batch requiring 65536 blocks before applying the 33792-block cap.

CPU-RUN checks:

```bash
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/gather_gpu_model_test.cjs
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-cap-explanation/check.cjs
```

Regenerated the page with `gather_gpu_walkthrough.build_page(load_sources(), OUT)`.
Arithmetic/model tests and source/link verification passed: 324 complete
sources, 870 generated files, 8904 local links; all assets remain below 100 KiB.
Offline browser checks passed in three themes at 1440/768/390/320 widths,
including no-JavaScript content and prefill/capped replay checks. No overflow
or browser errors. All eight other lesson sections are byte-for-byte unchanged
after DOM parsing. Only the source and generated visual-guide HTML changed
before adding this evidence. Visually checked the expanded cap card.
Temporary snapshots and browser report: `/tmp/gather-cap-explanation/`.
