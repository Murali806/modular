# Annotated Mojo gather implementation validation

Date: December 16, 2026.
Parent commit: `789f3601f8f34959cefb90faea2a1c77630037ad`.
Source-reader revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model context: `meta-llama/Llama-2-7b-hf`, ordinary embedding gather.
Device: CPU host for documentation, browser and illustrative arithmetic checks.
No MAX model, Mojo kernel or GPU execution was performed.

## SOURCE

- Added a second annotated listing to `kernels/gather_mojo_basics.html`,
  immediately below its existing Python listing. The new authoring module is
  `src/llama_2_7b/gather_mojo_kernel.py`.
- The listing extracts actual definitions from
  `max/kernels/src/nn/gather_scatter.mojo` in file order: negative-index helpers,
  `Axis`, shape guards, the coordinate worker, the no-op prefetch callback,
  the callback overload of `gather`, `_gather_impl`, and `gather_shape`.
  It explicitly identifies omitted imports, API docstrings and other operations.
- Twenty-one explanations cover the Mojo syntax, callback inputs/outputs,
  coordinate transformations, negative IDs and bounds, SIMD width, CPU/GPU
  dispatch, and shape computation. Small matrices accompany the actual Llama
  mapping `h[t,c] = E[IDs[t],c]`, with `E[32000,4096]`.
- The linked call tree identifies the registered `Gather.execute` callback
  route and distinguishes it from the direct TileTensor overload. The
  illustrative SIMD width of four is not a measured dispatch width.
- All 373 displayed Mojo source lines match the checkout exactly. The
  21 source fragments appear in increasing source order. Existing source
  catalog entries supply all new links; the catalog was not enlarged.
- Preserved the in-progress Python listing and its explanations, inline
  expansion controls, and three themes. Its HTML matches the saved pre-task
  listing after excluding the restored empty anchor spans. Its Markdown
  authoring file is unchanged from the pre-task copy.
- Restored twelve incoming section anchors and expand their associated
  explanations when opened through a fragment link.
- Moved existing styles and controls into three small local CSS/JavaScript
  assets so the expanded HTML stays below 100 KiB. The reader works offline.

## CPU-RUN

Commands from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/llama-gather-kernel-review/check.cjs
python3 /tmp/llama-gather-kernel-review/check_examples.py
git diff --check
```

All final checks passed. The full documentation validator reports 26 lessons,
310 complete sources, 8,566 local links, and 821 generated files totaling
16,910,377 bytes. The largest generated file is 102,341 bytes, below 102,400.
The updated HTML is 99,800 bytes.

Chromium `156.0.8078.4` verified:

- Two code listings, with all 21 Mojo explanation toggles and shared
  expand/collapse controls working.
- Exact source fragments and all 79 source links opening the expected file
  and highlighted line.
- All twelve incoming anchors revealing their corresponding explanations.
- Dark, light and Codex themes, persisted selection, and bold source links.
- Offline layout at widths 1440, 768, 390 and 320 without document overflow.
- Readable explanations with JavaScript disabled, no browser errors, and no
  external network requests.

Collapsed, expanded-entry and coordinate-mapping screenshots were inspected.
Temporary report/screenshots are in `/tmp/llama-gather-kernel-review/`; they
are not committed.

Python `3.10.12` independently evaluated the small row-selection examples,
negative IDs, last-axis selection, the four coordinate-to-value mappings,
scalar/rank-two shape calculations, invalid IDs, and the four-lane illustration
using synthetic values. These checks validate the explanation's arithmetic,
not the compiled Mojo implementation or accelerator performance.
