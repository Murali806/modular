# Llama build/startup and production-package reader validation

Date: November 30, 2026. Documentation base: `51b2ebcab7ed37cd9703d1ac4631f5552a75a05a`.
Technical source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model identity discussed: `meta-llama/Llama-2-7b-hf`.

## Delivered explanation

`link_htmls/llama_2_7b/build_startup.html` retains sections `q1`–`q4`
and adds `q5`–`q15` for every requested startup branch. Twelve tree links
open detailed explanations; twelve adjacent source links open exact code.
Six animation actors link their matching explanation. Fragment navigation
opens a collapsed destination. New styling and navigation are scoped to
startup/catalog pages; existing architecture/Q&A behavior remains intact.

The explanations trace architecture build labels and lazy runtime registration,
Python imports, native `_core`/Nanobind module registration, package generation,
metadata/task/encoding resolution, allowed dtype casts, memory planning,
spawned worker construction, the complete pipeline constructor, session
normalization/native context, weights/config/GraphSpec compile/init, and
cache/sampler ownership. ASCII diagrams and input/output tables accompany
source links. P1 is a package-set teaching identity; reusable `.mojoc`
precompilation, model specialization, initialized handles and request buffers
are separate resources.

`startup_packages.html` derives 26 default direct production package labels
from `bazel/mojo_aliases.bzl` and the default `MODULE.bazel` invocation.
Each package links complete unchanged BUILD/export sources. Twenty-three
small module guides contain every top-level registration in the production
source roots: 402 graph-kernel registrations, 49 runtime primitives and
97 output-shape registrations. Entries include exact operation and symbol,
device qualifiers, one-line source-based editorial purpose and declaration
line. Documentation examples are excluded; device variants remain separate.
The Llama-specific table distinguishes these available implementations from
the operations selected for a concrete model/target configuration.

## SOURCE evidence

The catalog reconstructs 177 complete source files from local JavaScript
chunks. The verifier checks byte equality, SHA-256 and exact pinned provenance:
176 files match the Git revision; the existing LLVM source snapshot matches
its saved tracked input. All added source files match the pinned Git revision.
The unchanged full Q&A transcript remains 83,028 bytes, SHA-256
`f8acbdf9ade97aa4bdb4d604da31f5432ecd020bd8ac5dc627161c6e50bf44e8`;
all 11 complete original answers remain verified.

The literal checkpoint's saved FP16 encoding remains an explicit rejection
route because this revision's Llama support set omits `float16`. Successful
downstream construction is described conditionally for a compatible resolved
configuration. The cache registry's default Jenga route, allowed legacy
opt-out, page-size/budget validation and virtual-device branch are explained
from this revision's actual code.

## CPU-RUN validation

Authoring directory:
`murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b`.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/tmp/max-os-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_startup_browser.cjs
NODE_PATH=/tmp/max-os-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_browser.cjs --navigation-only
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/startup_navigation.js
node --check murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_startup_browser.cjs
git diff --check
```

All checks passed. Static validation covers 26 lessons, 31 routes, 204 states,
1,019 author source anchors, 1,684 rendered source references and 3,929 local
links, plus inventory completeness, registration qualifiers and existing Q&A
content. No broken local targets/fragments or source drift were found.

Real Chromium `file://` checks use offline mode at 1440px and 390px widths:

- Every tree explanation and direct collapsed-section fragment opens.
- Both startup routes preserve actor states/slots; FP16 stops with no S1.
- Reset and actual Play/Pause work; no autoplay is introduced.
- Every package and all 548 catalog entries render; exact source declarations
  open from each of the 23 implementation guides.
- Package BUILD source can be expanded to its complete unchanged file.
- Mobile tables contain horizontal overflow; the document fits the viewport.
- Native disclosures and package/kernel inventories work without JavaScript.
- Print exposes detailed explanations and the event transcript.
- The parent InferenceSession link, lesson selector, coverage navigation and
  source explorer/history/search still work.
- Zero browser errors and zero external requests.

Browser environment: Chromium `156.0.8078.4`, Node `v22.11.0`, Playwright
`1.64.1`. A temporary rendered screenshot was reviewed at
`/tmp/llama-startup-packages.png`; it is not a committed binary asset.

The startup HTML is 80,217 bytes; the package guide is 24,193 bytes; the
largest new kernel guide is 35,298 bytes. Every generated file is below
102,400 bytes (100 KiB); the largest file remains the existing 88,073-byte
Q&A asset. No Git LFS is needed.

## Execution boundary

This task generates and validates learning HTML/source snapshots. It does
not build MAX with Bazel, download model weights, start a serving endpoint,
compile the actual Llama model, or measure GPU execution. Diagrams and source
registration counts are SOURCE evidence, not a captured kernel launch list.
The unrelated untracked `codex_repair.sh` is preserved outside the commit.
