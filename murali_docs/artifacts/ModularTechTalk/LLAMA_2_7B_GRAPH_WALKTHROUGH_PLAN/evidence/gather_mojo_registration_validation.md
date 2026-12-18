# Registered Mojo gather listing validation

Date: December 16, 2026.
Parent commit: `ccee540bfc1898341b225b3587fb99fed380415a`.
Source-reader revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model context: `meta-llama/Llama-2-7b-hf`, ordinary embedding gather.
Device: CPU host for documentation generation and browser checks.
No model inference, Mojo kernel compilation or GPU execution was performed.

## SOURCE

- Inserted the `mo.gather` implementation from
  `max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo`
  between the existing Python `gather.py` and `nn/gather_scatter.mojo`
  listings in `kernels/gather_mojo_basics.html`.
- Seven expandable explanations accompany 61 exact source lines from
  `Gather` and `gather_shape_fn`. The listing identifies omitted imports,
  API docstrings and unrelated operations; links open the complete files.
- Notes cover registration versus graph insertion, compile-time parameters,
  runtime tensor views, captures, three callbacks, fused load/store contracts,
  `rebind`, callback-overload dispatch and separate shape computation.
  A small row-selection diagram accompanies `h[t,c] = E[IDs[t],c]` for
  `E[32000,4096]`. Available fusion interfaces are not reported as measured
  fusion of neighboring operations.
- Both Mojo listings use build-time highlighting for decorators, function
  names, types, parameters, keywords, strings, numbers and capture/operator
  syntax. This local lexer colors source; it does not compile or validate Mojo.
- Compacted repeated markup, line-range metadata and source-link tooltips.
  Links retain their exact target and provenance attributes. Explanations,
  source text, source links and highlighting remain available offline without
  browser-side highlighting dependencies.

## CPU-RUN

Commands from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/llama-gather-registration-review/check.cjs
git diff --check
```

All final checks passed. Full validation reports 26 lessons, 311 complete
sources, 8,599 local links and 822 generated files totaling 16,910,540 bytes.
The updated page, also the largest generated file, is 101,116 bytes, below
the 102,400-byte limit. Its CSS is 4,649 bytes and control script is 2,450 bytes.

Chromium `156.0.8078.4` verified:

- Three listings in the requested order, with no added navigation or iframe.
- All 28 Mojo explanation toggles, shared expand/collapse controls and all
  twelve incoming section anchors.
- The new 61 source lines and existing 373 lower-level Mojo lines exactly
  match their source files, in source order.
- Existing Python and lower-level Mojo code and explanation text are
  preserved; the Python authoring Markdown is unchanged.
- All 111 source links open the expected file and highlighted source line.
- Mojo token colors, dark/light/Codex themes, persisted theme selection and
  bold source links.
- Offline layout at widths 1440, 768, 390 and 320 without document overflow.
- Readable source and explanations with JavaScript disabled, zero browser
  errors and zero external network requests.

Inspected screenshots of the collapsed listing, expanded signature and
worked example. Temporary browser checks, reports and screenshots are under
`/tmp/llama-gather-registration-review/` and are not committed.

## December 18, 2026 follow-up: enqueue and axis comments

SOURCE: the opening comment now traces model execution to
`ctx.enqueue_function` and identifies the three callbacks used by the launched
gather kernel. Two independent comment controls on `Gather.execute`'s
`axis: Int,` line explain materialization and when `materialize()` is required.
The notes include the `Axis(0, 2)` flow, implicit integer materialization,
explicit list storage, `Copyable` versus `ImplicitlyCopyable`, computing only
the length at compile time, and avoiding repeated list materialization in loops.
Pink/green/white comment highlighting matches the opening cell. The manual,
materialize implementation and copying traits are available in the offline
source viewer, pinned and verified against the catalog revision.

CPU-RUN: checked on the documentation host; no inference model or accelerator
was executed. Teaching context: `meta-llama/Llama-2-7b-hf`, embedding shape
`[32000, 4096]`. Documentation base commit: `675cba3926`; source revision:
`610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/llama-axis-comment-review/check.cjs
git diff --check
```

Validation passed: 314 complete sources, 8,613 local links, 825 generated files.
The reader is 102,266 bytes, below 102,400 bytes. Repeated button metadata and
adjacent highlighting spans were compacted without changing source text.

Chromium `156.0.8078.4` checked 122 source links, all 31 Mojo comment controls,
both new controls attached exactly to `axis: Int,`, and independent keyboard
activation. All three themes, widths 1440/768/390/320, offline navigation and
JavaScript-disabled rendering passed, with no page errors, external requests
or document overflow. Existing Python and lower-level Mojo source/explanations
are preserved; all 61 registration and 373 lower-level source lines still
match the repository. Inspected the expanded comments screenshot. Temporary
browser scripts, reports and screenshots are in `/tmp/llama-axis-comment-review/`.
The final text-only clarification spells the instance field as `self.axis`;
the documentation was rebuilt and revalidated after that clarification.
