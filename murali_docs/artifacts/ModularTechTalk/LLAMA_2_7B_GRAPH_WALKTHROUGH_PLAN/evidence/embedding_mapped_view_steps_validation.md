# Embedding 0.0 mapped shard and tensor view

- Date: 2026-12-14.
- Documentation base: `3635c352df`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`, ordinary safetensors embedding.
- Device: CPU host; offline Chromium 156.0.8078.4.
- Evidence: `SOURCE` for storage semantics; `CPU-RUN` for generation and reader
  verification. No model compilation or GPU execution was performed.

## Change

Label `SafeTensor::get → device->memmapFile(path)` as Step1* and
`self._load_tensor()` as Step2*, which reuses the retained Step1* mapping.
Immediately above `retained as self.state_dict`, recap locating the tensor,
creating its Buffer view and caching it. Explain that sub-buffer and Buffer
view describe the same mapped tensor slice here: the sub-buffer retains its
slice address, byte size and parent storage; the Python Buffer adds shape and
dtype. The explanation precedes any optional adapter dtype conversion, which
can allocate additional storage.

## Verification

Commands run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --embedding-only
git diff --check
```

- PASS: 786 generated files, all below 100 KiB; 7,839 local links verified.
- PASS: all 362 tree source links open their exact file and line and remain
  bold blue; 15 section destinations, mobile, print and no-JavaScript fallback.
- PASS: embedded and standalone trees match the updated authoring source.
- PASS: no browser errors or network requests.
- Sizes: standalone tree 101,309 bytes; shared article script 98,616 bytes.
- Preserved unrelated untracked `codex_repair.sh`.

## Marker color follow-up — 2026-12-14

- Documentation base: `5c9daa59ed`; pinned implementation and model unchanged.
- Wrap only the seven `Step1*` / `Step2*` labels, including cross-references,
  with a scoped span using the shared pink `#a52262` and bold text.
- Re-ran all four verification commands above: PASS.
- CPU-RUN: offline Chromium computed-style checks confirm all seven labels
  are `rgb(165, 34, 98)` in both pages, including the hovered parent link;
  surrounding source-link text remains blue `rgb(6, 69, 173)`.
- All 362 source links and 15 section destinations still pass browser checks.
- Sizes: standalone tree 101,603 bytes; shared article script 98,931 bytes.
  All 786 generated files remain below 100 KiB.
