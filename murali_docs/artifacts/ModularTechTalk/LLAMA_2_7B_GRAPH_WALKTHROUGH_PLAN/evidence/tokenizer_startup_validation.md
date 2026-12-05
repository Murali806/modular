# Tokenizer startup examples: validation

Date: December 5, 2026. Device: CPU-only documentation host.
Evidence: **SOURCE** for pinned MAX behavior, **CPU-RUN** for tokenizer and
selected helper examples, **BOUNDARY** for external/native implementations.
Model context: `meta-llama/Llama-2-7b-hf`.
MAX revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Documentation base: `9fecdc9fe7`.

## What changed

The startup tree in `link_htmls/llama_2_7b/kernels/tokenizer.html` has seven
**[explain]** links. Each opens a focused disclosure containing an ASCII
diagram, concrete examples and exact source links:

| Fragment | Explanation |
|---|---|
| `startup-pretrained` | Asset selection, retained HF delegate, vocabulary versus learned embeddings, BOS and actual token IDs |
| `startup-template` | A one-user-turn Jinja example, rendered prompt and duplicate-BOS prevention |
| `startup-length` | Memory-plan limit versus tokenizer sentinel/model position capacity, prompt rejection and continuation budget |
| `startup-encoder` | Optional encoder byte contract, protocol/digest/JSON gates, two meanings of `None` and fallback |
| `startup-whitespace` | Conditional single-token whitespace workaround and disabled default in this Llama branch |
| `startup-eos` | EOS union, request stop policy, EOS ID 2 and visible-text handling |
| `startup-bound` | Embedding row indices 0–31999, invalid IDs and retained versus request-owned state |

The preceding call trees, source reader, original Q&A and numerical animation
remain available. Authoring stays in `src/llama_2_7b`; HTML/CSS are generated.

## CPU examples and provenance

Only four tokenizer/config JSON assets were downloaded from the public mirror
`NousResearch/Llama-2-7b-hf`, revision
`8efe6c9b93655b934e27bd9981e3ec13e55aee9d`.
Their exact URLs, bytes and SHA-256 hashes are in
[tokenizer_startup_examples.json](tokenizer_startup_examples.json).

The isolated environment uses Transformers 4.50.0, Tokenizers 0.21.4,
NumPy 2.2.6 and Jinja2 3.1.6. Selected unchanged MAX helper bodies are loaded
from the pinned revision. MAX interface inheritance is omitted and exception/
EOSTracker constructors use stand-ins. The tracker check inspects configuration;
it does not exercise the native model or a generation loop.

Verified outputs include `"Hello world"` → `[1,15043,3186]` with BOS,
one BOS after chat formatting, a 96-token continuation budget for a
4000-token prompt at limit 4096, oversized-prompt rejection, invalid-ID
rejection, conditional `"B"` → `" B"`, and default EOS set `{2}`.

The original JSON fails the optional encoder's strict model-section equality
gate with Tokenizers 0.21.4. A separate fixture using canonical backend JSON
passes. This fixture delegates encoding to HF to demonstrate the interface;
it is not a shipped custom encoder, the original checkpoint or a speed test.
Missing imports and wrong digests fall back as expected.

## Commands and results

Commands ran from the repository root. CPU reproduction (PASS):

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/local/mnt/workspace/MyTools/.codex/tmp/llama-tokenizer-startup-examples/venv/bin/python \
murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_tokenizer_examples.py \
--assets /local/mnt/workspace/MyTools/.codex/tmp/llama-tokenizer-startup-examples \
--output murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/evidence/tokenizer_startup_examples.json
```

Build and static verification (both PASS):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
```

Static verification covers 745 generated files, 7116 local links, 2310 rendered
source links, 275 complete sources, source hashes, new fragments and recorded
token examples. Largest generated file: 90,959 bytes; largest HTML: 89,006
bytes. `tokenizer.html`: 68,778 bytes. All generated files remain below 100 KiB.
The original 83,028-byte transcript retains SHA-256
`f8acbdf9ade97aa4bdb4d604da31f5432ecd020bd8ac5dc627161c6e50bf44e8`.

Focused browser verification (PASS):

```bash
TMPDIR=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-validation \
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules \
LLAMA_KERNEL_ARTIFACT_DIR=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-validation \
node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs --tokenizer-only
```

Chromium 156.0.8078.4, Playwright 1.64.1, Node v22.11.0. Real `file://` pages
are opened offline. All seven explanation links and their exact source lines,
original tokenizer call trees, direct fragments, 390-pixel layout, no-JavaScript
reading and print were checked. Zero browser errors or external requests.
Desktop length and mobile asset-loading screenshots were visually inspected;
screenshots and the browser JSON stay outside the repository.

`git diff --check`: PASS. No model weights, native MAX inference, GPU execution,
Bazel model build or performance measurements were required for this change.
