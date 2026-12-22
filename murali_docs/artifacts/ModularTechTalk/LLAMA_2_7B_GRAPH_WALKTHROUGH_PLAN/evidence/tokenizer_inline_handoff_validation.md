# Tokenizer call stack consolidated into the buffer handoff section

- Date: 2026-12-22.
- Documentation parent: `b6d4ac3312`.
- MAX source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: Llama 2 7B documentation; no model or tokenizer execution.
- Validation device: CPU host, Python and headless Chromium.

## Change

`tokenizer.html#tokenizer-buffer-handoff` is the named section
“00 · Follow one buffer through the handoff”. It contains the entire call-stack
article: startup, request encoding, scheduling, input copies, KV/model input
handling, model execution and streamed responses, plus all worked examples.

The main navigation and three section shortcuts point into the same page.
The existing `#tokenizer-full-call-stack` anchor remains valid. Nested fragment
navigation opens the containing details, including when clicking the same
fragment again after collapsing it.

The article remains loaded synchronously by the local
`tokenizer_call_stack_content.js` asset, keeping each output below 100 KiB.
The user-requested deletion of `tokenizer_call_stack.html` removes the separate
page and its former no-JavaScript fallback. A noscript message now explains
that JavaScript is needed to display the article in the main lesson.
The generator removes stale standalone output instead of recreating it.

## CPU-RUN

Commands from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/tokenizer-inline-handoff-browser.cjs
git diff --check
```

Results:

- One complete inline article: all 150 source links, 13 preformatted blocks and
  all six lifecycle branches retained; no links to the deleted page.
- Article Markdown matches the parent verbatim after accounting for the added
  tree heading and renamed worked-example heading.
- Focused sections 01–05 and the original four-step walkthrough still work.
- Local shortcuts, fresh-load deep links, repeated-fragment navigation and
  source viewer checked in Chromium.
- Page fits 1440, 1024 and 390-pixel viewports; screenshots inspected.
- Source generation in a temporary directory reproduces all three tokenizer
  output assets exactly and deletes an intentionally seeded stale standalone.
- Supplement verifier passes: 9,507 local links, 3,518 rendered source references
  and 328 source files. Largest output: 96,373 bytes.

The verifier now validates the assembled tokenizer document, including the
article's locally loaded anchors and source links. Workspace totals include
unrelated RMSNorm documentation changes; those changes are excluded from this
commit, including the unrelated hunks in the shared page generator.
