# QKV shared memory and copy synchronization

- Date: 2026-12-29.
- Baseline: `45a827e1fadf4be567633344a30dcc901a65f5a7`.
- Example: Llama 2 7B QKV, BF16, A100, `M=512`, `N=12288`, `K=4096`, block `(0,0)`.
- Device for verification: CPU-hosted Chromium opening the generated page offline.

SOURCE: Section 06-C links to the Mojo shared pointer and private operand
allocation calls. Its notes show four paired slots, global and shared iterator
offsets, per-thread copy groups, the block barrier, and chunk 4 reusing slot 0.
These explain the kernel source and do not report a GPU run.

```bash
p=murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN
python3 -B "$p/src/llama_2_7b/q_projection_algo_py_mojo.py" --page-only
git diff --check
git diff --name-only -- max Mojo
```

CPU-RUN: Generation succeeded. In the local HTML, followed the ten links in
Section 08's working storage and copy sequence and opened their corresponding
Section 06-C notes. Each link selected its tree line and each source link
targeted a separate tab. Setting the iterator watch to chunk 4 showed
`X[0:128,128:160]` and `Wstack[0:128,128:160]` both going to slot 0.
At 390 px, the refill panel opened in dark, light and Codex themes with no
page overflow or browser errors. Whitespace check passed and the original
MAX and Mojo source directories had no changes.
