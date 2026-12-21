# Tokenizer section 00 validation

- Date: 2026-12-21.
- Documentation parent revision: `0406bd2eb1`.
- Pinned MAX source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: Llama 2 7B architecture lesson; ordinary text generation.
- Device / scope: CPU host running static-page checks and headless Chromium.
  No model weights, inference, tokenizer execution, or GPU measurements.

## SOURCE

Added `00 · Full detailed call stack tree` before the existing tokenizer
trees 01–05. The full article is shared with `tokenizer_call_stack.html`
through a local JavaScript asset; the separate page has all content without
JavaScript. The existing tokenizer section was compared against the generated
output with only the section 00 insertion and navigation link changed.

The tree resolves 110 source links against the unchanged source catalog.
It covers retained tokenizer resources, text/supplied-ID/chat alternatives,
CPU executor work, request context/stop policy, scheduler handoff, input
staging, compiled-model execution, generated IDs and streaming detokenization.
All structural call-tree nodes carry a source or guide link.

Reviewed `tokenizer.py`, `_chat_encoder.py`, `registry.py`, serving
`llm.py`, `incremental_detokenizer.py`, scheduler/pipeline code, the Llama
batch processor, and `graph_input_stager.py`. The default text tokenizer
delegates to Hugging Face; the optional imported chat-encoder implementation
is a boundary. No separate MAX tokenizer Mojo body was found. Downstream
embedding/gather and sampling links reuse their existing explanations.

## CPU-RUN · static documentation validation

Commands, from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/tokenizer-call-stack-browser.cjs
git diff --check
```

The browser script was a temporary validation harness. It checked:

- Section 00 appears before 01; collapse and navigation reopen it.
- Both rendered copies contain 110 source links and two portable diagrams.
- Source links open the correct local source viewer; guide paths/anchors exist.
- No unresolved authoring markers or browser page errors remain.
- At widths 1440, 1024 and 390, long trees scroll within the page.
- With JavaScript disabled, the main page links to the complete static article.
- The existing four-step source walkthrough still initializes.

The supplement verifier passed: 9,143 local links, 3,386 rendered source links,
327 unchanged source files. Largest generated file: 96,061 bytes, below
102,400 bytes. Kernel pages were regenerated into a temporary directory and
only the tokenizer artifacts and shared CSS were copied into the output tree.
