# Gather output-parameter explanation validation

Date: December 16, 2026.
Parent commit: `d5727db1d12f269f7aac483dec7aac9fd2d6db37`.
Source revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Model context: `meta-llama/Llama-2-7b-hf`, ordinary embedding gather.
Device: CPU host for documentation and browser checks; no model or GPU run.

## SOURCE

Added the requested answer directly after the `output_param_decls` source line
in `kernels/gather_mojo_basics.html`, as one expandable explanation. It includes
the helper's declaration-building code and three examples:

- Static gather output `[2,2]`: no symbolic names to declare.
- Llama output `[T,4096]`: `T` is already registered through graph inputs.
- `nonzero` output `[K,2]`: introduce `ParamDeclAttr("K", si64)`, register the
  name, and distinguish the declaration from the illustrative runtime `K=2`.

Source links cover the helper call, its result-parameter scan and attribute
replacement, input-parameter registration, gather, and nonzero. The complete
`ops/nonzero.py` file was added to the offline source explorer.

Comment groups now use one style span each, and explanatory prose wraps at
word boundaries. Code and ASCII diagrams retain their alignment. The existing
Python code and explanatory text are preserved, and the Mojo listing is
unchanged byte for byte.

To stay below the per-file 100 KiB limit after adding another source, the source
manifest omits unused byte-count fields. All existing paths, source hashes,
revision/origin metadata, chunk lists and line counts remain unchanged.

## CPU-RUN

Commands from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/llama-gather-output-params-review/check.cjs
git diff --check
```

All final checks passed. Full validation covered 311 complete sources,
8,575 local links and 822 generated files. The HTML is 97,777 bytes; the
largest generated file is 98,403 bytes. Both remain below 102,400 bytes.

Chromium `156.0.8078.4` confirmed the three examples, all 87 source links, all
twelve incoming anchors, both code listings, all 21 existing Mojo explanation
controls, all three themes, and global expand/collapse. The new explanation
opens through `#parameter-declarations` and remains available without JavaScript.
Offline widths 1440/768/390/320 have no document overflow; code scrolls locally.
No browser errors or external network requests occurred. The final desktop
screenshot was inspected after prose wrapping.

The browser comparison preserves existing Python source lines and explanation
text, ignoring formatting whitespace. All 373 displayed Mojo lines still match
the repository source exactly. The full validator checks the new nonzero source
against the pinned revision and verifies the source hashes of every entry.

A separate Python evaluation confirmed the illustrative coordinates
`[[0,1],[1,0]]` for input `[[0,7],[9,0]]`, and that their count is two. This is
an arithmetic example, not execution of MAX's nonzero kernel. Source-index
comparison also confirmed that the only existing-record change is removal of
unused byte counts.

Temporary browser report and screenshots:
`/tmp/llama-gather-output-params-review/`. These artifacts are not committed.
