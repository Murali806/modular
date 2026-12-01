# Llama kernel implementation guides: validation

Date: December 1, 2026. Evidence: **CPU-RUN** documentation validation and
**SOURCE** implementation reading; external tokenizer bodies are **BOUNDARY**.
Model context: `meta-llama/Llama-2-7b-hf`, compatible resolved unquantized
configuration, one device. Source revision:
`610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Documentation base: `4479a4a6a75abe06f379f4915e8af97e1e8dc7dd`.

## Delivered coverage

- `link_htmls/llama_2_7b/kernels/`: 44 HTML files comprising 13 model-stage
  guides, 28 shared operation guides, an index, a research/design plan and a
  pinned-source Mojo reading primer. Every original stage-table row and
  operation links a guide.
- 135 implementation-reading steps, complete unchanged source windows,
  actual prefill/decode contracts, ASCII diagrams, numerical equations,
  dispatch/precision/fusion/lifetime qualifications and difficult-statement
  annotations. The 13 implementation groups cover the math view's 23 steps.
- Tokenizer guide: five source-linked startup/request/encode/chat/streaming
  trees plus the CPU executor sequence. TextTokenizer.encode links its own
  implementation, not the preceding identity tokenizer. Startup links the
  retrieve_factory call site. Fast streaming DecodeStream and fallback UTF-8
  buffering remain distinct; Python asyncio's executor is distinct from the
  later compiled-model AsyncRT execution.
- Nested pages reuse source chunks and window assets. Selected math blocks
  link their implementation guides in all three numerical passes.

## Commands and results

Commands ran from the repository root. Browser commands used these environment
values (Playwright and screenshots stay outside the repository):

```bash
TMPDIR=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-validation
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules
LLAMA_ARTIFACT_DIR=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-validation
LLAMA_KERNEL_ARTIFACT_DIR=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-validation
```

| Command | Result |
|---|---|
| `PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py` | PASS: 26 original lessons, 275 complete sources, 745 generated files; 14,970,569 bytes total |
| `PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py` | PASS: 7,078 local links, 2,287 rendered source links, pinned hashes/anchors, 13 stage pages, 28 operation pages and 135 source steps |
| `node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_model.cjs` | PASS: 408 snapshots, 648 address cases and 447 softmax cases |
| `node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_architecture.cjs` | PASS: 75 cost cases, 171 full-size reductions, 360 rotary pairs, 20 attention rows, 80 online vectors, 5,024 cache states and 168 addresses |
| `node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_kernel_browser.cjs` | PASS: all 44 pages, 270 source states, 28 full-source cards, 69 math-to-guide destinations; tokenizer source links, Play/Pause/Back/Reset/seek, fragments, mobile, reduced motion, no-JavaScript and print; zero browser errors or external requests |
| `node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_startup_browser.cjs` | PASS: original startup/encoding routes, 26 packages, 548 registrations, 114 model/backend source entries, navigation/mobile/no-JavaScript/print; zero browser errors or external requests |
| `node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_browser.cjs --navigation-only` | PASS: actual startup InferenceSession link, lesson navigation, coverage and offline source explorer selector/history/search |
| `node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_architecture_browser.cjs` | PASS: 245 numerical frames, all 23 stages across three passes, 320–2560px diagram widths, retained KV values, complete original Q&A, downloads and return links, playback/source cards/no-JavaScript/print; zero browser errors or external requests |
| `git diff --check` | PASS |

Browser versions: Chromium `156.0.8078.4`, Playwright `1.64.1`, Node
`v22.11.0`. Checks open real `file://` pages with network access disabled.
The tokenizer and RoPE source-reader screenshots were visually inspected.

All generated files are below 100 KiB. Largest complete-reader file:
90,959 bytes; largest HTML: 89,006 bytes. Largest new kernel HTML:
`tokenizer.html`, 42,993 bytes. The complete kernel family is 958,671 bytes
spread across small shared files; no Git LFS is needed.

All 11 supplied answers and 10 recorded question texts remain unchanged.
The 83,028-byte transcript keeps SHA-256
`f8acbdf9ade97aa4bdb4d604da31f5432ecd020bd8ac5dc627161c6e50bf44e8`.

## Limits

These checks validate teaching content, source provenance, links, analytical
math and browser behavior. No checkpoint inference, Mojo/Bazel model build,
CUDA launch, compiler IR capture, parity measurement or performance run was
performed. The saved original FP16 checkpoint still fails the pinned
architecture's encoding gate. Kernel-file availability does not prove a
backend selection or launch schedule.
