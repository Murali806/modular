# Gather comment spacing validation

Date: December 19, 2026.
Base commit: `7d122a962cc0828f9374d9cabe586c0a51620292`.
Device: CPU host, offline Chromium. No inference model executed.

SOURCE: newline-only separator nodes after comment cells were outside the
hidden cell, so those blank lines remained visible when comments collapsed.
During initialization, the control script moves each separator inside its
preceding comment cell. This preserves text order/content and makes the
separator follow the cell's visibility. Indentation and text containing code
are excluded. The authoring template and generated script match exactly.

CPU-RUN: validated the existing working tree, including documentation changes
already present before this fix. Only this spacing fix is included in the
commit; other documentation edits remain in the working tree.

```bash
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-comment-spacing/check.cjs before
NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node /tmp/gather-comment-spacing/check.cjs after
python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
git diff --cached --check
```

Results: all page text compares exactly before/after, including whitespace;
all 37 source fragments, their indentation, and 251 links are unchanged.
All 57 controls passed two individual open/close cycles and shared controls
restored the original collapsed heights. Fifteen external separator nodes now
collapse with their cells. At 1440px, the registration and kernel listings
shrank from 2214.125/10471.484375px to 1916.5625/10025.140625px respectively.
The Python listing height remained 1271.84375px.

Three themes and widths 1440/768/390/320 passed without document overflow.
Keyboard controls, fragment navigation, offline rendering and no-JavaScript
fallback passed; no browser errors occurred. Full documentation verification
passed with 324 complete sources and 8,819 local links. Inspected before/after
screenshots; temporary script, snapshots and report are in
`/tmp/gather-comment-spacing/`.
