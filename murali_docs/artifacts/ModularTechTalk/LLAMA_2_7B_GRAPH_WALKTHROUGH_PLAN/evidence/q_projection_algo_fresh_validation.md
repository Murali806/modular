# Fresh Q projection implementation reader

Date: 2026-12-23.
Checkout revision: `5fcf4283ae51091e50ffa9faf0723e14c3d4b81b` (working tree contains other ongoing work).
Source-catalog revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`; excerpts use the checked local sources.
Model geometry: Llama 2 7B, one device, unquantized BF16, 512 prefill tokens.
Model ID: none loaded. Device: CPU host for document/browser checks; no GPU run.

## SOURCE

- Six collapsible sections explain Python ownership, joined QKV weights, graph insertion, the Mojo adapter, dispatch and the detailed kernel path.
- Section 04a has nine sequential topics. Its generic NVIDIA configuration is an explicitly illustrative choice, not a measured H100/B200 selection.
- 24 highlighted excerpts match their exact repository spans after indentation removal.
- Checked 20 internal links and 66 local links/resources, including 59 source-explorer links. All 13 referenced explorer files match the source-catalog hashes.
- The two extra pinned file links (`utils_gpu.mojo`, `tensor_core.mojo`) match their pinned revision exactly.
- Independently checked grid/thread counts, K chunks, accumulator distribution, shared-memory sizes, joined weight size, the `Q[5,130] = 7.5` example and its accumulator/store lane mapping.
- Existing Q call-stack links retain their target fragments, including `q-tiles` and `q-dot-product`.

## CPU-RUN

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-browser.cjs
```

Result: generated only this reader and its CSS/JS assets. HTML size: 77,857 bytes.
Chromium `156.0.8078.4`: passed default-collapsed state, six sections/nine kernel steps, Enter/Space disclosures, expand/collapse all, Next links, direct fragment links, theme persistence, source-explorer line navigation, file-URL opening and disclosure access with JavaScript disabled. No page errors or failed local resource requests.

At 1440×1000 and 390×844, expanded content stays inside the document width; wide diagrams and code scroll within their panels. Screenshots were inspected in dark/light themes and mobile layout. Fragment targets leave space below the fixed theme picker.

Scratch evidence (outside repository):

```text
/local/mnt/workspace/.codex-tmp-q-projection-algo/
  static-results.json
  browser-results.json
  check-browser.cjs
  collapsed-dark.png
  python-light.png
  store-dark.png / store-light.png / store-codex.png
  mobile-warp-map.png
```

No model compilation, generated-kernel inspection, GPU execution, throughput measurement or occupancy measurement was performed.
