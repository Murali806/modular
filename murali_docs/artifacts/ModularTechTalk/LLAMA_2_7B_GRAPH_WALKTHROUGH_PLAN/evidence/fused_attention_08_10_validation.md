# Combined attention stages 08–10

Date: December 30, 2026. Base revision: `254165dc30`.

SOURCE: Expanded `qk.html` and `qk_algo_py_mojo.html`, already linked from
architecture stage 08, into a single explanation of QK scores, causal masking,
online softmax, weighted V, final normalization/store and head merging.
The connected section-00 call tree follows the existing Python custom op and
NVIDIA FA2 prefill body. The algorithm page includes exact source excerpts,
both PV operand paths and source links opening the unchanged implementation.
The examples retain Llama 2 7B's 512 tokens, 32 heads and 128 head channels.
Illustrative BM64/BN128/BK32 tiles are explicitly not measured configurations.

The worked row uses synthetic Q/K/V values at query301/head2. Its three
contributing key tiles retain `(rowsum,u[0]) = (128,1280), (192,3200),
(142,3440)`; the final channel is `3440/142 = 24.225352112676…`. The complete
softmax expression gives `13760/568`, the same result. Future keys are masked;
the wholly future key tile is skipped. These are ideal arithmetic checks,
not BF16 GPU parity or a captured model execution.

CPU-RUN: PASS. Independent 512-key, 128-channel dense attention was compared
with online tiled attention for six query positions and four key-tile sizes.
Browser validation checked 131 links/assets/fragments, 13 unchanged source
files and 21 exact excerpts. All section links, dark/light/Codex themes,
1600/900/390px layouts and native/no-JavaScript reading passed. The architecture
row points to this guide pair; the commit includes its stage-08 implementation
link and a focused guide rebuild hook. Screenshots were inspected at
`/local/mnt/workspace/.codex-tmp-q-compile/fused-attention-Jpi0LO`.

The shared guide renderer now accepts `--pages qk` to regenerate only this
pair and its required CSS. The standard kernel-page builder also rebuilds
this pair. The previous guide text and its small arithmetic
example were retained. Pending architecture, other stage guides and source
walkthrough edits were preserved by SHA-256 comparison. No implementation
files under `max`, `Mojo` or `GraphCompiler` changed.

Commands from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/attention_ffn_guides.py --pages qk
TMPDIR=/local/mnt/workspace/.codex-tmp-q-compile NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_fused_attention.cjs
git diff --check
git diff --name-only -- max Mojo GraphCompiler
```
