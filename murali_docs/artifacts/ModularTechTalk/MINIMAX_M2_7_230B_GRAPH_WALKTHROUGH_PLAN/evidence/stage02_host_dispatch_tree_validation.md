# Stage 02.3 host dispatch and GPU entry call tree

Date: 2027-01-02.
Source revision: `12dc3181c9f9f2cd8f00380a84ebff8c77471a85`.
Model context: MiniMax M2.7, the existing eight-B200 teaching example;
one rank's standalone BF16 RMSNorm on `[64,3072]`.
Execution: CPU host and headless Chromium; no model or GPU kernel execution.

## Change

- Expanded SOURCE C in the existing 02.3 tree with the host adapter, captures,
  rowwise launcher, all relevant tier guards, adaptive block-size guards,
  SIMD checks, grid cap, callable fields, and enqueue argument transport.
- Expanded SOURCE D with the actual `_BlockKernel.__call__` entry, grid-stride
  row loop, block-to-row diagram, thread 12/200 channel examples, and the
  existing reduction, barriers, BF16 calculation, and device stores.
- Retained source links and input/output, launch, host, memory, and sync
  highlights. Kept the enqueue source link beside its highlighted name for
  readable contrast in the dark theme.

## Commands and results

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/render_norm_section.py
TMPDIR=/local/mnt/workspace/minimax_expansion NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_norm_walkthrough.cjs
git diff --check
```

SOURCE: The Stage 02 renderer resolved 168 source references and verified their
offline snapshots. The linked enqueue is `rowwise.mojo:2037`; the linked
GPU callable entry is `rowwise.mojo:1147` in the same GPU algorithm module.

CPU-RUN: The existing browser validation passed: collapsed cells, capture
colours, tuning-cell placement, 12 watch steps, all 256 illustrated threads
covering 3,072 channels, barriers, site switches, playback, source tabs, and
responsive layout.

CPU-RUN: A focused Chromium inspection checked the newly added tier maths,
callable state, thread examples, capture colours, and enqueue highlight.
It opened the `_launch`, warp gate, enqueue, and `_BlockKernel.__call__`
source links and verified their exact lines. It found no browser errors or
document overflow at viewport widths 1,440, 820, and 390 pixels. The complete
expanded tree was visually inspected.

CPU-RUN: Byte comparisons against HEAD confirmed that Stages 00, 01 and 03–22
and the full 02.3.0.1 allocation/reuse cell are unchanged. The reuse cell's
SHA-256 is
`8bce1d32fe5e9250d2de71a1a8eb16e647f5e7cc25507bb794f950e1b3f9b0b4`.

GPU-LAB: The launch dimensions are derived from checked-in defaults and the
example shape; they are not measured launches or occupancy results.
