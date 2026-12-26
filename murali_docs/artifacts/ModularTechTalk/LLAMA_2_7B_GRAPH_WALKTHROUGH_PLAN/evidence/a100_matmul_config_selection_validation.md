# A100 matmul configuration selection

December 26, 2026. Baseline: `9f46b1f8cff10f77fce9cbb9f21789a718f863bb`.
Implementation revision: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
Example: Llama 2 7B combined QKV projection, BF16, M=512, N=12288, K=4096,
full A100 / SM80 / 108 SMs. No model was loaded, compiled or executed; no GPU
timing or occupancy was measured.

## Source findings

SOURCE: The eligible A100 BF16 path attempts its tuning table first. In this
revision `sm80/dispatch.mojo` returns an empty dictionary pending retuning.
For M=512 the lookup loop first attempts `16_12288_4096`; the missing key
returns `num_pipeline_stages=0`, and the caller proceeds to `select_config`.
The page states the static N/K, Tensor Core, transpose and vendor-define scope.

SOURCE: Candidate order is 128x128x32 / four stages, 64x256x32 / four stages,
and 128x256x64 / three stages. Their shared-memory requests are 64, 80 and
144 KiB. The full A100 target record inherits 164 KiB from its architecture
family. The selector's per-SM work score assumes one block per SM for its
wave estimate; this differs from the residency bound calculated later.

CPU-RUN: Independently reproduced the scalar selection rules in Python.
A/P=1, B/P=1 and C/P=2 score 268,435,456 with four estimated waves, so A
remains selected by iteration order. C/P=1 is skipped; C/P=3 and P=4 exceed
the wave limit; P=5 stops the search because floor(4096/5)=819 < 1024.
Confirmed grid=(96,4,1), block=(128,1,1), 384 blocks and 64 KiB per block.
This is arithmetic verification, not execution of a Mojo kernel.

Read and compared the local implementation files to the pinned revision:

- `max/kernels/src/linalg/matmul/gpu/__init__.mojo`
- `max/kernels/src/linalg/matmul/gpu/sm80/dispatch.mojo`
- `max/kernels/src/linalg/utils_gpu.mojo`
- `max/mojo/max/_plugin/cuda/targets.mojo`

Primary hardware reference checked December 26, 2026:
https://docs.nvidia.com/cuda/archive/12.3.2/ampere-tuning-guide/index.html

## Build and browser verification

Commands from the repository root:

```bash
git diff --stat 610f7111836d9a950d45ba52ec9b3e0ed589fe3f -- max/kernels/src/linalg/utils_gpu.mojo max/kernels/src/linalg/matmul/gpu/__init__.mojo max/kernels/src/linalg/matmul/gpu/sm80/dispatch.mojo
python3 -
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/q_projection_algo_py_mojo.py
TMPDIR=/local/mnt/workspace/.codex-tmp-q-projection-algo node /local/mnt/workspace/.codex-tmp-q-projection-algo/check-a100-config.cjs
git diff --check -- '*q_projection*' '*a100*'
git diff HEAD --name-only -- max Mojo
```

The `python3 -` command received the session-local scalar calculation on stdin.
Build passed. Browser checks passed in Chromium 156.0.8078.4: five visible
sections, unique IDs, local links/assets/fragments, navigation from Q dispatch
and the A100 guide and back, dark/light/Codex at 1440/390/320 pixels, and
reading with JavaScript disabled. No browser errors or document-width overflow.
Wide tables scroll within the page and show a mobile scroll hint. Screenshots
inspected in all themes, including a narrow layout.

The builder reuses the existing hardware page shell and theme assets. DOM
comparison confirms preservation of the original A100 content and Q reader
content, allowing only the new navigation links. Shared CSS/JS have no changes.
New HTML is 13,729 bytes, within its 24 KiB budget. Browser scripts and
screenshots remain session-local.

Changes are confined to documentation and its builder. Original MAX/Mojo
implementation files remain unchanged. Unrelated architecture and heads/RoPE
work is preserved and excluded from this commit.
