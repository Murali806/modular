# Tokenizer buffer handoff deep dive

- Date: 2026-12-22.
- Documentation parent: `f4587fd91a`.
- MAX source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: Llama 2 7B, ordinary single-GPU paged attention;
  no checkpoint downloaded or model executed.
- Validation device: CPU host, static Python checks and headless Chromium.

## SOURCE

Expanded tokenizer section 00 at the `batch_inplace_copy` / `_make_inputs`
handoff, using the existing shared article and standalone HTML. Added a shortcut
above the inline article and beside the relevant call-tree lines.

The new material covers:

- Shared-storage views versus copies, and host staging versus device allocations.
- Typed `int64` token / `uint32` row-offset views versus `uint8` copy views.
- Two requests `[1,42,7]` and `[1,99]` packed with offsets `[0,3,5]`.
- An explicitly illustrative two-descriptor arena: 256-byte region alignment,
  512-byte capacity, 52 meaningful bytes in a merged 296-byte transfer span.
- KV manager preparation before token staging; retained K/V data, lookup tables,
  processed lengths, page stride and dispatch bounds.
- A page-size-128 example mapping logical page 1 to physical page 2.
- `Llama3Inputs` fields, positional buffer flattening, model execution and
  prefill-to-decode changes in active tokens versus cached lengths.

All new source anchors use existing source aliases. The full shared article now
contains 150 source links and 13 preformatted code/diagram blocks (12 text
diagrams and one Python excerpt). Examples are labelled as illustrative,
source-derived values; addresses are symbolic. No GPU timings are asserted.

## CPU-RUN

Commands from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/tokenizer-buffer-views-browser.cjs
git diff --check
```

The temporary browser harness checked the inline and standalone versions:

- All 150 source links and all guide paths/anchors resolve.
- The new shortcut navigates to `#tokenizer-buffer-views`.
- Section 00 remains before 01; collapse/reopen navigation works.
- Layouts fit widths 1440, 1024 and 390; long diagrams and tables scroll locally.
- Source-viewer navigation works; no browser page errors.
- The static companion works with JavaScript disabled.
- The existing four-step tokenizer walkthrough remains intact.

Desktop and mobile screenshots were inspected. Additional content comparison
against the parent commit confirmed the old Markdown article was preserved
verbatim around the insertion, and `tokenizer.html` changed only by adding its
deep-dive shortcut; the shared script supplies the added inline content.

The workspace-wide verifier passed: 9,527 local links, 3,518 rendered source
references and 328 source files. These totals include unrelated documentation
work present in the workspace; that work was not staged for this change.

Final tokenizer output sizes:

| File | Bytes |
|---|---:|
| `tokenizer.html` | 69,454 |
| `tokenizer_call_stack.html` | 73,764 |
| `tokenizer_call_stack_content.js` | 71,602 |

All are below the 102,400-byte limit. Only the two tokenizer authoring files,
three tokenizer output files and this evidence note belong to this change.
