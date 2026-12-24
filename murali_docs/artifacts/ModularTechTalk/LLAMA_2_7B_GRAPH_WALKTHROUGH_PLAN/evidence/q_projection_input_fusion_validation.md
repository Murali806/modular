# Q projection input/output fusion explanation

Date: December 24, 2026. Baseline: `bf73f16e0ebfac78543b96fd4813b342ec8bc81e`.
Model context: Llama 2 7B; symbolic X[T,4096], joined QKV weights [12288,4096].
Device: documentation checks on the local CPU host; no model or GPU execution.

SOURCE: `MatmulGPU.execute` takes plain A/B inputs, converts them to tile tensor
views, and optionally forwards an output compute/store callback. MOToMAP checks
`arg.isFusedTensorType()` before constructing an input prologue. The connected
D2 tree now links these contracts and the generic backend's shared tile/K loop.
The RMSNorm reduction/reuse discussion is explicitly engineering inference;
neither historical author intent nor a measured performance advantage is claimed.

Commands, run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection.py --call-stack-only
TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-q-compile/check-weight-flow.cjs
git diff --check
```

CPU-RUN: PASS, 337 links/assets/fragments; 60 offline source files match their
hashes and original repository files. Compiler anchors, source popups, direct
source explorer navigation, reload, keyboard/disclosures, mobile and no-JS checks
passed without browser errors. Sections 01–05 are unchanged; the page remains
below its 144 KiB limit. Inspected the D2 browser screenshot for connected tree
indentation and legibility. The checker and screenshots are session-local.
No original implementation source files changed.
