# Gather buffer paths inside the two existing call trees

SOURCE / CPU-RUN. Baseline: 7c22020639. Model example: Llama 2 7B,
single GPU, BF16 E[32000,4096], IDs int64[N], H BF16[N,4096].
Validation host: CPU browser execution; no model or GPU execution.

- Expanded the first tree with retained mmap shards, the named E sub-buffer,
  WeightData/state-dict binding, graph placement, compiler allocation/copy
  instructions, runtime initialization, readiness, lifetime and device reuse.
- Expanded the second tree with tokenization, active-window packing, staging
  arena allocation/views/copies, model input binding, and runtime H allocation.
  Includes N=3 and N=512 size examples and memory planning/fusion qualifications.
- Added eight amber highlighted ranges within the existing expandable comments.
  Source links remain bold blue. The first cell loads from a small local asset
  and has an HTML fallback; no navigation or additional code blocks were added.
- The three code listings, second code block HTML, folder section, existing
  caller-tree text/order, and all other explanation cells compare unchanged.
- 36 exact source anchors resolved; 41 highlighted source links validated.
- Browser checks passed offline and with JavaScript disabled, at widths
  1500/768/390, for dark/light/Codex themes. Repeated toggles and expand/collapse
  all preserve collapsed heights. No document overflow or JavaScript errors.
- Measured text/background contrast >=10.0:1; link/background contrast >=6.3:1.
- Clean regeneration matches published HTML/CSS/JS; curation remains idempotent.
- New offline source entries cover GraphInputStager, Buffer copy and LoweringState.
  To keep the manifest below 100 KiB, repository provenance uses the reader's
  default; other provenance remains explicit. Tested new, old and snapshot sources.
- Repository verification: 327 complete sources, 8925 local links, 876 generated
  files; largest generated asset 96061 bytes, all below 102400 bytes.

Commands:

```bash
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-buffer-paths/check.cjs
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-buffer-paths/check-sources.cjs
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
git diff --check
```

Temporary visual evidence: `/tmp/gather-buffer-paths/startup-{dark,light,codex}.png`
and `runtime-{dark,light,codex}.png`; measured report in the same directory.
