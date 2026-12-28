# QKV algorithm source tree · section 06

Date: 2026-12-28.
Checkout before this change: `46f4a0ebdc`.
Source catalog revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model: Llama 2 7B geometry; no model loaded. Device: CPU host and headless Chromium.
Example: X[512,4096], stored Wstack[12288,4096], C[512,12288], BF16.
The A100 tile configuration remains illustrative; no GPU execution was measured.

## SOURCE

- Section 06 is one full-width, connected monospace call tree, following the format of Q projection section 00. Source code appears directly below each call. It has no separate navigator or code pane.
- Its scope is the QKV projection algorithm: Python weight stacking, transpose and matmul; Mojo dispatch and launch; GPU tile loads, accumulation and output stores. Model construction, compiler-pass implementations and the downstream RoPE operation are excluded from this tree.
- The tree contains 39 complete definitions from 19 Python/Mojo files, comprising 4,823 consecutive source lines. All definition lines, comments and branches are retained. Shared-memory, accumulator, prefetch and K-loop notes attach to the existing bodies without duplicating those bodies.
- There are 43 expandable watch/diagram cells. Code starts expanded; watch notes start collapsed. Code folding preserves the connected call hierarchy.
- Section 05 retains its full-file reader: 44 source files and 65,042 lines. The two views share exact offline payloads. Source snapshots and original MAX/Mojo/compiler/runtime files were not changed.

## CPU-RUN

Commands run from the repository root; all passed:

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py --page-only

PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_source_walkthrough.cjs

PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_projection.cjs

PLAYWRIGHT_MODULE=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright QKV_SCREENSHOTS=/local/mnt/workspace/.codex-tmp-qkv-animation node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/validate_qkv_steps.cjs

git diff --check
```

- Verified all 44 full-file hashes/payloads and every rendered line/link of the 39 inline definitions. Only the 19 algorithm files load when section 06 first opens.
- Checked 512 numerical watch states, independent input/output barrier notes, source folding, keyboard disclosure, clipboard fidelity, file-reader search, cross-view links and node/phase deep links. Older lifecycle links still resolve through section 05.
- Tested dark, light and Codex themes at 1440, 1280, 768, 390 and 320 px. The page has no horizontal overflow; the tree scrolls horizontally while source uses normal page scrolling. Watch tables and controls remain contained.
- Checked file-URL operation without HTTP requests, no-JavaScript source-index access, failed-load retry in both views and overlapping file-reader requests.
- Existing animations passed: 393,216 independent prefix checks, 904 pipeline states, 1,856 browser numeric/coordinate states, all 513 MMA states, 580 source/highlight states and 41 exact excerpts.
- Inspected screenshots of the inline tree and open Python/shared-memory notes. Screenshots remain outside the repository in `/local/mnt/workspace/.codex-tmp-qkv-animation/`.

Generated HTML: 195,870 bytes, below the existing 200 KiB limit.
