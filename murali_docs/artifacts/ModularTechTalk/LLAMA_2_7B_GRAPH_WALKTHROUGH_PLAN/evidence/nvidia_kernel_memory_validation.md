# NVIDIA kernel memory reader validation

December 19, 2026. Source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Context: ordinary Llama 2 7B embedding gather; no model or GPU execution.

SOURCE: created `link_htmls/driver_hardware/nvidia/memory_access_for_kernels.html`
with memory hierarchy, transfer paths, coalescing, shared-memory reuse,
synchronization, TMA, stream ordering and source references. Added a relative
link in the latest whole-row/DMA comment, including its no-JS companion.
The return link reveals that comment in the original reader. GPU-LAB alternatives
are labeled illustrative; no speedup or measured traffic is claimed.

CPU-RUN commands (passed):

```bash
python3 -B murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/nvidia-kernel-memory-533gpmxu/check.cjs
git diff --check
```

Browser checks preserved the source listing and all 56 existing comments, apart
from the requested new link. Verified nine lesson sections, relative navigation
both ways, five distinct local source destinations and no-JS navigation.
The three themes have identical pink/green/white colors, monospace font and
20.8px diagram line spacing to the originating comment. No document overflow
at widths 1440/768/390/320, page errors or external resource requests. Inspected
the dark-theme screenshot. Online citations are optional navigation only.

Full verifier: 324 complete sources and 8,787 local links, including the new
hardware page. New page: 24,159 bytes; main gather reader remains 101,505 bytes.
All files remain under 100 KiB. No commit or push.
