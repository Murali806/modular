# RMSNorm constructor factory expansion

- Date: 2026-12-22.
- Documentation parent: `319d3d3a33`.
- MAX source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Model context: existing Llama 2 7B RMSNorm walkthrough.
- Device / scope: CPU host, static documentation checks and headless Chromium.
  No model, tokenizer or GPU kernel execution.

## SOURCE

Expanded `attention_norm=create_norm()` in a linked section inside
`kernels/rmsnorm.html`, with five focused explanations:

- The RMSNorm branch creates a `functools.partial` retaining the class, hidden
  width, resolved norm dtype, configured epsilon and `multiply_before_cast=False`.
- Calling the factory invokes the constructor with those settings, producing a
  new module and its gamma declaration; trained values are loaded separately.
- The `TransformerBlock` constructor retains the argument as `input_layernorm`.
- Two calls per block plus the final norm create 65 modules for 32-layer Llama.
- Graph tracing calls the norm on activations and records the operation;
  compiled execution performs the numerical normalization later.

Examples distinguish illustrative values from process observations. Eight
Python/text blocks show bound arguments, constructor expansion, module fields,
argument evaluation, per-layer objects and later execution. Nineteen source
links reuse existing aliases; no source manifest change is required.

The requested sentence “Records a norm graph operation with this object's
scalar settings.” has a pink background (`#f4b8d2`) and dark text (`#18252d`).
The source template retains this annotation for future generation.

## CPU-RUN

Commands from the repository root:

```bash
python3 /local/mnt/workspace/.codex-tmp-rmsnorm-factory/prepare_staging.py
TMPDIR=/local/mnt/workspace/.codex-tmp-rmsnorm-factory NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /local/mnt/workspace/.codex-tmp-rmsnorm-factory/browser.cjs
git diff --check
```

Python checks passed: generated article/script match the authoring sources,
every new source/fragment link resolves, the existing working HTML is preserved
verbatim after subtracting only this task's additions, and the commit's generated
page/source patches contain only this task.

Chromium checks passed: the expansion loads, all eight blocks appear without
unresolved markers, four working-page links navigate and reopen the section,
the exact sentence has the requested computed colors, source-viewer navigation
works, and the factory content fits 1440/1024/390-pixel viewports. A no-JavaScript
constructor explanation is present. No browser errors; screenshots inspected.
A separate preview of the exact committed HTML confirmed both tree links, the
pink annotation, all 19 article source links, and initialization of the original
five-step walkthrough without browser errors.

The article is 12,164 bytes and its local script 13,512 bytes. The committed
RMSNorm page with this change is 90,980 bytes, below 102,400. The working page
already contained a larger set of unrelated manual RMSNorm expansions before
this task; those sections remain intact and are excluded from the commit.
Partial patches likewise preserve unrelated changes in the RMSNorm authoring
files and shared page generator.
