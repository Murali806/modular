# Offline multi-term highlighting

CPU-RUN · 2026-12-13 · Linux CPU host · Chromium 156.0.8078.4

- Documentation base: `3e1a041adf`.
- Pinned MAX source: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: `meta-llama/Llama-2-7b-hf`; no model execution for this UI change.
- Browser mode: offline `file://` pages, with no installed highlighting extension.

## Change and scope

All 114 generated Llama HTML readers load the same two small search assets.
The control searches up to eight literal words/phrases, assigns colors, shows
counts and visits results. Navigation opens enclosing details and scrolls
wide/long code blocks to the word. The search includes SVG labels and currently
loaded source windows, then refreshes when their text or visibility changes.

CSS Custom Highlights paint DOM ranges without wrapping or replacing lesson
text, source links or syntax spans. Only this control's own highlight names
are removed; another extension's highlight registry entries remain intact.
No observer is active until search terms are supplied, and Clear disconnects
it. Match collection stops at 10,000 with a visible notice. Terms are local to
the current page and are not persisted. Native browser Find remains available.

The actual Chrome/Edge extension and its settings were not available to test.
The file-URL permission is a diagnostic step, not a confirmed cause. A page
cannot grant an extension that permission. The UI and README explain where
to enable it, while the built-in search requires no extension.

Primary documentation consulted:

- Chrome extension API, `isAllowedFileSchemeAccess`:
  <https://developer.chrome.com/docs/extensions/reference/api/extension#method-isAllowedFileSchemeAccess>
- CSS Custom Highlight API:
  <https://developer.mozilla.org/en-US/docs/Web/API/CSS_Custom_Highlight_API>

## Commands

Run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/multi_find.js

NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules \
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_multi_find.cjs

NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules \
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs

git diff --check
```

## Results

- PASS: three colors find real embedding-tree terms; tree HTML remains identical
  before/after search and Clear. Close retains highlighting.
- PASS: nested collapsed sections, horizontal/vertical code scrolling, phrases
  spanning inline syntax/link nodes, literal regex punctuation, folded whitespace,
  Unicode offsets, case matching, deduplication, previous/next wraparound.
- PASS: live DOM insertion/replacement, hidden source removal, Clear stopping
  automatic highlighting, retained button focus during refresh, term/match caps.
- PASS: source links still open exact code, loaded code receives highlights,
  source markup remains unchanged, Escape in search does not dismiss source.
- PASS: overview, prefill, decode, numerical animation (including SVG labels),
  Q&A, startup, package, tokenizer, standalone combined tree/gather and source
  explorer readers. Unsupported-API mode explains the limitation.
- PASS: 1440px, 390px and 320px layouts; search panel hidden in print. Desktop
  and mobile screenshots inspected; images remain in `/tmp`, outside Git.
- PASS: no page errors and no HTTP(S) requests in the search browser run.
- PASS: existing kernel regression: 260 animation states, 28 complete source
  readers, 69 math-to-kernel destinations, embedding's 15 section destinations,
  tokenizer's seven examples, mobile/print/no-JavaScript and navigation checks.
- PASS: static provenance and link verification covers 295 complete sources,
  2,524 source links, 7,703 local links, and asset integration in all 114 pages.
  Original transcript answers remain unchanged.

Generated sizes: 788 files; every file below 102,400 bytes. Shared search JS:
11,191 bytes; shared CSS: 2,737 bytes; embedding HTML: 92,874 bytes; largest
artifact: source manifest at 97,433 bytes. No binary assets were added.

Browser reports/screenshots are reproducible under `/tmp/llama-multi-find-*`
and `/tmp/llama-kernel-*` (or `LLAMA_KERNEL_ARTIFACT_DIR`). The checks establish
the built-in control's behavior in Chromium; they do not establish compatibility
with an unidentified third-party extension or a managed browser profile.
