## 01 · The same body runs on CPU workers

```text
ReduceRMSNorm.execute(..., target=cpu)
└─ rowwise_normalization.rms_norm
   └─ algorithm.rowwise.launch(body, shape, context)
      └─ algorithm.cpu.rowwise.launch(body, shape)
         ├─ count output rows excluding the reduction axis
         ├─ select CPU work count and scheduling tier
         └─ ordinary inner-axis route: run_coop
            └─ sync_parallelize(row_worker, actual_workers)
               └─ worker's row loop
                  └─ body[params](row_coords, ctx_p)
                     ├─ SIMD load → squares → ReduceSum
                     ├─ local finalization → inverse RMS
                     └─ SIMD load → gamma/cast/scale → store Y
```

SOURCE: [[row-launch|shared target dispatcher]], [[row-cpu|CPU launch]], [[row-cpu-worker|row worker]]. The CPU scheduler receives the same captured body, without a GPU enqueue. Gamma and activation buffers must be accessible to this CPU execution.

## 02 · Worker count and row count are different

[[code:cpu-workers]]

`num_outputs` counts independent rows, so it is 512 for `[512,4096]`, reduced on axis 1. `_get_num_workers(total_size)` supplies a work count from the CPU policy; do not assume it equals a particular machine's core count. The ordinary route limits active workers to the number of rows.

```text
Illustration: policy supplied num_workers=8; T=512
actual_workers = min(8,512) = 8
chunk          = ceil(512/8) = 64 rows

worker 0 → rows   0..63   ┐
worker 1 → rows  64..127  │ each row's entire 4096-channel reduction
...                     │ stays with its assigned worker here
worker 7 → rows 448..511 ┘

For T=1: actual_workers=min(num_workers,1)=1 → only row 0
```

`sync_parallelize` joins the scheduled work before returning. The GPU route's asynchronous enqueue behavior is explained in the [combined GPU walkthrough](rmsnorm_algo_py_mojo.html#rmsnorm-gpu-walkthrough).

## 03 · What a worker does inside one row

```text
X[t,:] ── SIMD chunks ──► squares in accumulator precision
                              │
                              ▼
                    lane-wise partial accumulators
                              │ pjoin / local finalize
                              ▼
                       scalar row statistic
                              │
                      rsqrt(sum/D + epsilon)
                              │
X[t,:] ── load again ───────── × ── cast ── × gamma[:] ──► Y[t,:]
```

The [[row-cache|Row register-cache guard]] excludes the CPU route. [[cpu-reduce|CPU reduce]] supplies SIMD chunks and scalar remainder handling; [[cpu-join|CPU pjoin]] finalizes the reduction state. The [[row-elementwise|map phase]] loads through the input callback again and applies the same [[row-cast-first|Llama cast-then-scale policy]].

For an illustrative SIMD width 8, a 4096-channel row has 512 full tiles and no remainder. CPU width is selected from the actual target; 8 is an example, not a universal CPU width. If the last dimension does not divide the selected width, the loop handles the remainder with narrower work.

## 04 · The wide-row alternative has a separate guard

The file also contains split-axis scheduling where several workers cooperate on one very wide row. The [[cpu-split-gate|minimum axis size is 262144]] in this source. Llama's width 4096 is below it, so the ordinary worker-row explanation above applies to this case. The normalize-shaped split route runs separate joined worker phases so writers can use complete statistics.

This CPU route is also separate from the fused residual implementation's dedicated CPU functions. [Follow that path](rmsnorm_mojo_residual.html#cpu) when the compiler selected `mo.composite.rms_norm_residual_add`.

**Continue:** [shared Row implementation](rmsnorm_algo_py_mojo.html#comment-body-rms-math-navigation) · [full numerical body](rmsnorm_algo_py_mojo.html#rmsnorm-rowwise) · [section 00](rmsnorm.html#rmsnorm-call-stack).
