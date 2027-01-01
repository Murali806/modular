# Stage 02 RMSNorm rewrite · 1 January 2027

SOURCE revision inspected: `8fa406bda4` (the source hashes remain checked by
`validate_deep_math.py`). Model configuration: the existing pinned MiniMax M2.7
checkpoint/configuration in this walkthrough. Device example: eight configured
B200 GPUs; DP attention and EP MoE; eight requests of 64 tokens each.

Checkpoint before this rewrite: local tag `minimax-stage02-before-redo`, pointing
to `8fa406bda4`. The earlier checkpoint `minimax-stage02-before-rewrite` remains
available as well. The rewrite changes only Stage 02 of the published kernel
reader, its generator, watch assets, source-link registry and validation files.

## Questions gathered from the available Stage 01 conversation

The conversation does not timestamp individual questions. This inventory covers
the supplied Stage 01 history without assigning questions to guessed dates.

| Question / requirement | Stage 02 home |
|---|---|
| Why eight GPUs; which numbers come from deployment? | 02.1 |
| What do rank numbers/ranges mean; what is local versus packed row? | 02.1 |
| Which functions construct objects, execute per-rank calls and collectives? | 02.1.1 |
| Which `self` owns the learned weight; how does a replica reach GPU memory? | 02.1.1–02.1.2 |
| Explain a full-sized example with understandable numbers | 02.2–02.2.1 |
| Follow operands all the way to the enqueue operation | 02.3 |
| Identify the actual enqueued callable and GPU entry | 02.3 / 02.5.2 |
| Explain `{var input}`, `{var output}`, load/store accessors and captures | 02.3.1 |
| Explain the `indices` callback honestly for this operation | 02.0: no indices tensor; last-token gather is upstream |
| Where does the output argument come from; what does `output_param_decls` do? | 02.3.2 |
| Separate tensor view from storage; stack, shared or device-global? | 02.3.2 / 02.7 |
| Derive grid/block/warp/thread/SIMD settings from source | 02.4 / 02.5.1 |
| Explain grid cap, NUM_WAVES, the origin of tuning constants and overrides | 02.4.1–02.4.3 |
| Explain every thread’s load, computation and store | 02.5 + selectable 12-step watch |
| Where do private sums combine; which threads wait and why? | 02.6 |
| Describe compiler fusion, memory movement and downstream ordering | 02.8 |
| Keep call trees, source links, nested collapsed cells and operand colours | Throughout Stage 02 |
| Keep a Git checkpoint and leave other stages intact | Tag above; targeted renderer assertions |

## Verification

Run from the repository root:

```bash
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/render_norm_section.py
python3 murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_deep_math.py
TMPDIR=/local/mnt/workspace/minimax_expansion NODE_PATH=/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/validate_norm_walkthrough.cjs
node --check murali_docs/artifacts/ModularTechTalk/MINIMAX_M2_7_230B_GRAPH_WALKTHROUGH_PLAN/src/norm_watch.js
git diff --check
```

- SOURCE: 109 source references in the rewritten section/watch resolve to their
  offline snapshots. Existing snapshots are checked against their SHA-256 hashes.
- CPU-RUN: direct full-row arithmetic agrees with the example’s thread/warp
  partition, total 46,592, BF16 results, output offsets and buffer sizes.
- CPU-RUN (Chromium): all 256 watched threads collectively store exactly 3,072
  unique channels; every displayed value matches an independent direct-row
  calculation. Both one-group and two-group threads are exercised.
- CPU-RUN (Chromium): 12 watch stages, the three block barriers, joined-state
  broadcast, norm-site changes, row bounds, playback/pause/restart, source tabs,
  captured operand highlights and collapsed defaults pass.
- CPU-RUN (Chromium): no page errors or horizontal page overflow at widths 1440,
  820 and 390. The watch panel was also inspected visually.
- CPU-RUN: the targeted renderer preserves Stages 00, 01 and 03–22 byte-for-byte,
  and checks that the shared cell renderer still reproduces Stage 01 exactly.
- GPU-LAB: no model compilation or GPU execution was performed. Launch geometry
  is derived for the stated standalone default path; compiled fusion and actual
  occupancy require separate measurement.
