# QKV A100 lookup comments

- Date: 2026-12-28.
- Baseline revision: `815ee6bc787bcc0c96eca48334bb1be47d593bc3`.
- Pinned source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model example: Llama 2 7B QKV, BF16, `M=512`, `N=12288`, `K=4096`.
- Device: CPU-hosted Chromium, local `file://` page; no model or GPU execution.
- Change: a collapsed Comments cell immediately after Section 6's A100
  tuning-table lookup line, containing the requested explanation, comparison
  table, configuration sketch, both call trees, and five source links.

## Commands

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only
PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-a100-lookup node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs
git diff --check
git diff --name-only -- max Mojo
```

## Results

- CPU-RUN: existing validator passed: 44 complete source files / 65,042 lines,
  66 linked calls, 43 watch cells, 512 watch states, source popups, arithmetic,
  deep links, offline behavior, and 30 theme/viewport combinations.
- CPU-RUN: focused Chromium inspection confirmed immediate placement after the
  lookup line, default collapsed state, keyboard expansion, preserved copied
  text, one comparison table, three text diagrams, and five working source tabs.
  Dark, light, and Codex themes passed at widths 1440, 768, 390, and 320 pixels;
  no page overflow, external network requests, or browser errors.
- CPU-RUN: all three desktop screenshots were visually inspected; the cell uses
  the existing theme colors, source-link styling, and connected tree rails.
- SOURCE: the explanation describes the empty table and first lookup miss;
  the existing checked source anchors remain intact.
- `git diff --check` passed. Original `max/` and `Mojo/` files have no changes.
- Screenshots are local review artifacts in
  `/local/mnt/workspace/.codex-tmp-qkv-a100-lookup/`; they are not committed.
