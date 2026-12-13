# Llama 2 7B source walkthrough

Open `index.html` in the generated `link_htmls/llama_2_7b/` directory. Start
with the course map, follow the source-linked call tree, and use **Step** to
inspect each object or buffer change. **Play** starts only when requested.
**Back**, **Reset**, the event slider and alternative routes are deterministic.

**Find words** (bottom right) highlights up to eight words or phrases, one per
line, in separate colors. Use **Next**, **Previous**, or a term's count button
to visit matches; matching collapsed sections open automatically. **Match
case** is optional. Closing the panel retains colors; **Clear** removes them.
The search includes model-diagram labels and currently loaded source windows,
and updates as their text changes. It searches this page, including closed
details, not other pages or source lines that have not been loaded. Code,
ASCII spacing and links stay
intact. It works offline using the browser's CSS Custom Highlight API; an
unsupported browser shows a message. Search terms are not saved between pages.

For an external extension on `file://` pages, open `chrome://extensions` or
`edge://extensions`, select the extension's **Details**, enable **Allow access
to file URLs**, and reload the document. A web page cannot enable this setting
for you. The built-in control works without that extension permission.

The 26 lessons cover construction, all 32 decoder layers, paged attention and
KV addressing, compiler transformations through machine-code artifacts,
initialization, AsyncRT, the driver, sampling and lifetime. `coverage.html`
maps every one of the 35 Example 04 companions to its Llama adaptation.

`build_startup.html` links every startup-tree branch to a detailed explanation;
the adjacent **[source]** opens its call site. Original sections `q1`–`q4`
remain intact. Sections `q5`–`q15` cover the build/runtime architecture catalogs,
Python dependencies, native bindings, package origins, metadata/encoding gates,
worker planning, complete pipeline construction, S1, weights/GraphSpec and
KV/sampler ownership. **Details** links on the six animation actors open the
matching explanation, including when arriving through a fragment URL.

`startup_packages.html` derives 26 default direct production Mojo labels from
the pinned build source. Every package links its complete BUILD and export
files. Its 23 small module guides list all 402 graph-kernel registrations,
49 runtime primitives and 97 output-shape registrations, including device
variants. Each has a one-line purpose and an exact complete-source link.
The catalog separates installed availability from this Llama route's active
operation families. Packaging follows `.mojoc` precompilation → MojoInfo →
transitive runfiles/import/toolchain/shared-library discovery; P1 is a teaching
label for the package set. Every generated artifact is below 100 KiB.

`startup_llama_kernels.html` explains P1 specifically through Llama's actual
stage chains, package BUILD inputs, complete prepared source lists and
file-by-file jobs. `startup_llama_device_kernels.html` separates CPU/GPU,
prefill/decode geometry and encoding-dependent implementation choices.
The ordinary unquantized graph joins Q/K/V weights in `StackedLinear`, then
uses RoPE/split/store; its MLP joins gate/up when the eligibility guard passes.
Decoder RMSNorm reaches the shared rowwise implementation, and sampling has
CPU/GPU paths in a separate graph. The source map and caller edges are exported
as `startup_llama_kernels.json`; per-package input globs are small separate JSON
files. These inputs describe reusable code availability, not measured launches.

`kernels/index.html` opens the implementation course: 13 stage pages, 28
operation guides, a research/design plan and a pinned-source Mojo reading
primer. Every row and operation in the startup stage table links its guide.
Its 13 implementation groups cover the math view's 23 steps; joined Q/K/V
and gate/up projections share guides. `kernels/tokenizer.html` adds clickable
call-stack trees for construction, request contexts, text/supplied-ID encoding,
chat formatting and both streaming detokenizer branches, plus the CPU executor
handoff. It marks Transformers/tokenizers implementation boundaries explicitly.
The startup tree's seven **[explain]** links open concrete examples of asset
loading, template rendering/BOS handling, usable sequence limits, custom
encoder compatibility and fallbacks, whitespace restoration, EOS policy and
embedding row bounds. `evidence/tokenizer_startup_examples.json` records
actual token IDs and helper results from the pinned public mirror with
Transformers 4.50.0, Tokenizers 0.21.4, NumPy 2.2.6 and Jinja2 3.1.6. The
tokenizer's huge metadata limit is distinguished from the model's 4096-position
capacity and MAX's memory-plan limit. These CPU examples use selected MAX
helper bodies with interface inheritance omitted and tracker/exception
stand-ins; no native model execution or tokenizer speed measurement is claimed.
The math animation's selected block also links its implementation. Stage pages
retain model context and actual dimensions; operation pages follow equations,
buffers, callers, registration/ABI, numerical body and precision/fusion rules.
The source-reading stepper has deterministic Step/Back/seek/Reset, Play/Pause
and prefill/decode geometry, with complete unchanged source windows. It is a
source-reading sequence, not a recorded launch timeline. Nested pages share
the parent source chunks and window assets; all files remain below 100 KiB.

Source links open the exact line. The source window supports **Hold**,
**Expand**, dragging and resizing. A held window preserves its current
contents when another explanation opens. Focus a window header or its resize
handle and use arrow keys for keyboard movement; Shift uses a larger step.
Escape closes an unheld window. Use **Close** to dismiss a held window.

The attention calculator preserves the previous tile's maximum, denominator
and numerator. The KV calculator separates payload from page-rounded capacity;
its second view resolves logical positions into physical page/element/byte
offsets. These are small numerical teaching examples.

## Architecture, costs and numerical animation

`architecture.html` begins with a complete **Stage / Input / Output / Weight
and operation** table and an explicit KV lifetime diagram. Its companion
navigation opens:

- `architecture_01_prefill.html`: a 512-token prefill, with a per-stage calculator.
- `architecture_02_decode.html`: one new token after 512 cached positions,
  including the 4-to-5-page capacity change at page size 128.
- `architecture_math.html`: actual Llama tensor dimensions with selectable
  layer, head and absolute coordinates; full reductions, rotary pairs, causal
  attention and 128-slot KV pages across prefill and two decode passes.

Select a stage in either calculator for substituted MAC, transfer-byte,
bandwidth, arithmetic-intensity and live-buffer formulas. Editable inputs
include active/cached token counts, equal-length batch size, payload bytes,
page size, causal versus rectangular contraction counts, attention traffic
boundary, KV read multiplier and hypothetical timing/rate assumptions. Export
the exact numerical ledger as small JSON. Packed-byte options are payload
experiments; they do not establish a supported encoding or quantization costs.

The default contraction totals are 3,350,272,671,744 MACs for causal initial
prefill and 6,741,557,248 MACs for a decode at C=512. Elementwise operations,
reductions and sampling are described separately. The calculator distinguishes
stored capacity from bytes moved, and analytical roofline terms from measured
performance. The byte accounting and working-set schedule are explicit.

The animation opens with a complete model block diagram. The top route shows
prompt tokenization, embedding, all 32 decoder layers, last-row selection,
final norm, the untied LM head and sampling. A feedback arrow returns the
sampled ID to embedding for the next decode. Below it, one expanded block
shows Q/K/V branches, RoPE, retained cache, causal attention, both residual
bypasses and the gate/up/down FFN. Labels track the current pass and layer.
Click a block to inspect its calculation; use **Full model diagram** to
return. The overview can be collapsed and remains available offline,
without JavaScript and in print. Diagram validation is recorded in
`evidence/architecture_model_diagram_validation.json` beside the parent guide.
The math page uses the full window width, and the diagram fits that width by
default. **Enlarge diagram** provides larger labels with local scrolling on
narrow screens; uncheck it to fit the complete diagram again. This control
also works without JavaScript, and printing always fits the diagram.

The **?** links on the full-model blocks open the supplied conversation's
original Q&A. The same links appear beside the architecture stage entries,
calculator rows and architecture animation actors. **Original Q&A for this
block** follows the currently selected math stage. Softmax routes to the
prefill or decode answer according to the selected pass; return links restore
that pass, stage and layer.

`qna_index.html` maps every model stage to ten focused topic pages containing
all 11 complete answers from **Download the new conversation transcript.md**.
This 83,028-byte full export replaces the earlier partial answers. It contains
10 question texts; the final decode answer has no recorded question, which is
labeled explicitly. The supplied file is preserved byte for byte in
`qna_conversation.md`, with SHA-256
`f8acbdf9ade97aa4bdb4d604da31f5432ecd020bd8ac5dc627161c6e50bf44e8`.

The full export has plain-text equations and unfenced ASCII diagrams.
`render_original()` wraps exact source slices without rewriting them:
diagram spaces/tabs remain monospaced, prose and exported equations wrap,
and answer-section links use the existing numbered headings. Visible answer
text, exact-answer Markdown and downloadable bytes are checked against the
source. Exported equation repetitions remain as supplied.

The four full RoPE answers have separate pages; previous
`qna_rope.html#qa-07`, `#qa-08` and `#qa-09` links forward to the corresponding
page while retaining stage/pass/layer. Without JavaScript those fragments
provide ordinary links. Added stage diagrams and source-specific RoPE notes
remain outside original answers.

The new transcript refers to the 23-stage table but omits it. Its original
text is retained separately in `qna_stage_context.md` and labeled as context
from the preceding export. Stages without a dedicated question link to that
table entry and the existing math/cost views.

`architecture_qna.py` parses the snapshot and generates the pages, hashes
and shared links. Manifest source spans and hashes cover every question and
answer; only blank lines and exchange separators lie outside those spans.
`qna.css` and `qna_reader.js` provide portable reading,
printing and context-preserving return links. No external rendering service
or additional download is required.
The shared `qna_conversation.js` supplies the exact original text to an
offline download handler; the ordinary Markdown link remains usable without
JavaScript. Downloads use the supplied full transcript's original filename.
This avoids browser restrictions on direct `file://` downloads.

The animation uses the actual D=4096, F=11008, 32 layers, 32 heads × 128
channels and 32000-token vocabulary. Prefill is T=512; decode is T=1 after
512 or 513 cached positions. Matrix overviews locate a bounded 3×5 viewport
inside each full tensor; coordinates are absolute. Select any output and
follow every term of its 4096-, 11008-, 128- or L-term reduction. Step size,
Back, seek, Finish operation, Next stage and all 32 layer selectors make
long reductions navigable. RoPE exposes split-half pairs c and c+64.

The numbers are deterministic generated operands, evaluated lazily in browser
FP64. Each operation is a separate numerical probe, not an end-to-end model
forward. The attention probes share their Q/K/V values across RoPE, cache,
scores, stable softmax and P·V, and preserve old positions across passes.
Independent tests cover full reductions and online softmax for all 128
channels. No real checkpoint values, output parity or GPU timing is claimed.

The cache grid shows every slot in four or five 128-token pages for the
selected layer. All 32 layer counters expose partially completed writes.
Inspect any slot, including unused capacity, and resolve exact K/V byte
offsets. A 2-byte payload assumption gives 256 MiB used at 512 completed
tokens, then 256.5 MiB used within 320 MiB assigned at 513. Physical page IDs
and paging size are teaching settings. The larger allocator pool is excluded.

Assets are shared and work offline. No large matrix, model weight or bitmap
is embedded. Source cards, a no-JavaScript transcript and print remain
available.

## Scope and evidence

- **SOURCE:** MAX revision
  `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`. Complete source files are shared
  once across the lessons. The explorer records paths, provenance and SHA-256.
  One native MLIR file comes from the existing saved source snapshot; the
  others are checked against this Git revision.
- Model identity: `meta-llama/Llama-2-7b-hf`. The original official config
  request was gated; saved config evidence uses `NousResearch/Llama-2-7b-hf`
  at `8efe6c9b93655b934e27bd9981e3ec13e55aee9d`. See the parent guide's
  `evidence/llama2_7b_public_mirror_config.json` and
  `evidence/llama2_7b_memory_planning_provenance.json`.
- The checkpoint metadata says FP16, but this source revision's architecture
  does not list FP16 as supported. The main route therefore assumes an
  explicitly compatible resolved, unquantized configuration on one device.
  The rejection branch is visible in the startup lesson. No automatic weight
  conversion or successful serving of the original checkpoint is claimed.
- Compiler diagrams show source-established mechanisms and conditional pass
  order. They are schematic, not captured Llama IR. NVIDIA illustrates the
  concrete driver boundary; exact target dispatch, launch geometry and
  hardware execution remain target-dependent.
- Browser/state/math checks validate this documentation. **No model build,
  inference run, CUDA execution, performance measurement or parity result is
  claimed.** Those would be separate GPU-lab evidence.

## Small files and offline use

Each generated file must be at most **100 KiB**. HTML lessons share the reader,
styles, window helper and source manifest. Complete sources are divided into
small local JavaScript chunks and loaded only when opened. There are no
embedded screenshots, weights, binaries, CDNs or runtime package downloads.
Git LFS is unnecessary.

Keep this whole directory together for offline reading, including `sources/`.
The lessons, animations, calculators and complete source explorer work from
`file://` URLs without a server. The Startup tree and original Example 04
links additionally need the surrounding documentation checkout.

With JavaScript disabled, the call trees, explanations and complete event
transcripts remain readable using native disclosure controls. The source
explorer also lists original source-file links, which need the surrounding
repository/snapshot directories. Print opens all explanations and transcripts.

## Rebuild and check

Authoring files live under `src/llama_2_7b/`. Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_model.cjs
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_architecture.cjs
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_browser.cjs
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_startup_browser.cjs
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_architecture_browser.cjs
git diff --check
```

Building needs Python and the `markdown` package, Node.js for the shared
architecture cost formulas, the surrounding pinned
sources/Example 04 snapshots and Git history. The accepted shared window
helper is extracted byte-for-byte from `cde7f11ef5^`; the builder changes only
this supplement. It performs no MAX build or model download.

The browser check needs Node.js, Playwright and its Chromium browser. If
Playwright lives outside this repository, point `NODE_PATH` at its
`node_modules` directory. It opens real local files with network access
disabled, checks every lesson and alternative route, exercises playback and
window controls, and inspects mobile/fullscreen/reduced-motion/no-JavaScript
behavior. Temporary screenshots and the browser report go to `/tmp` by
default; set `LLAMA_ARTIFACT_DIR` (or `LLAMA_KERNEL_ARTIFACT_DIR` for the kernel
check) to use another directory. Set `TMPDIR` there too when the system's
temporary filesystem is full. These browser artifacts are not committed.

`verify.py` checks source hashes and anchors, coverage, local paths/fragments,
object identities and startup HTML/TXT agreement. `verify_model.cjs` checks
state reconstruction, exact KV/address arithmetic and the online-softmax
recurrence against an independent stable normalization. The final recorded
documentation evidence lives in the parent `evidence/` directory.

`verify_architecture.cjs` checks independently worked cost counts, literal
full-size reductions, split-half rotary pairs, stable attention for all 128
channels, per-layer KV occupancy and exact physical addresses.
`verify_architecture_browser.cjs` checks actual dimensions, last coordinates,
every operation across three passes, all 32 cache slices, bounded DOM size,
matrix navigation, retained values, calculator links, Play/Pause, cards,
mobile, no-JavaScript and print. See
`evidence/architecture_tensor_validation.json` beside the parent guide.
The older `architecture_math_validation.json` records the previous
miniature version; its forward-parity checks do not describe this explorer.

## Source organization

| File | Responsibility |
|---|---|
| `chapters_*.py` | Focused lessons, explicit scene events and exact source needles |
| `catalog.py` | Pinned source catalog, hashes and line-anchor resolution |
| `kernel_lessons.py`, `kernel_pages.py` | Stage/operation contracts, exact implementation source steps, nested pages and coverage matrix |
| `kernel_mechanisms.py` | Focused annotations of difficult addressing, SIMD, staging, synchronization and attention-combine statements |
| `tokenizer_trees.py` | Clickable source-resolved tokenizer startup/request/encode/chat/streaming call trees |
| `tokenizer_startup.py` | Source-linked explanations and reproduced examples for every tokenizer startup branch |
| `verify_tokenizer_examples.py` | Optional offline CPU reproduction of tokenization, templates, limits, whitespace, EOS/bounds and encoder gates from local assets |
| `kernel_reference.py`, `kernel_plan.md` | Primary research, teaching design and pinned-source Mojo primer |
| `kernel_trace.js`, `kernel_trace.css` | Deterministic source-reading controls, buffer shelves and responsive layout |
| `tree_links.py` | Direct call-tree symbol links |
| `startup_details.py` | Every requested build/startup branch, source origins and ownership contracts |
| `startup_catalog.py` | Source-derived package roots, registered kernels/primitives/shape functions and small catalog pages |
| `startup_navigation.js`, `startup.css` | Scoped explanation/actor links, fragment opening and catalog styling |
| `coverage.py` | Example 04 coverage ledger; missing companions fail the build |
| `model.js` | Pure state snapshots and numerical examples |
| `reader.js`, `labs.js`, `reader.css` | Shared controller, source windows and calculators |
| `architecture_pages.py` | Shape/operation tables, prefill/decode companions and math-page shell |
| `architecture_diagram.py` | Full model SVG, decoder branches, residual/KV edges and portable equivalent |
| `architecture_model.js`, `architecture_costs.js` | Pure cost arithmetic and its offline controls |
| `architecture_tensor.js`, `architecture_math.js` | Lazy full-size operation probes, coordinate viewports and KV playback |
| `architecture.css` | Scoped, responsive companion styling |
| `build.py` | Scoped HTML/assets/source-chunk generation and size limit |
| `verify*` | Reproducible static, numerical and browser checks |

Copied source files retain their original notices and licenses. Generated
source chunks are exact reconstructions, not edited source excerpts.
