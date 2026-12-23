## 01 · Why there are two outputs

```text
An eligible Llama FFN boundary

x[T,4096] ──────────────┐
                       + → h[T,4096] ───────► retained residual
attn_out[T,4096] ───────┘       │                  │
                               ▼                  │
                       RMSNorm(h,gamma)            │
                               │ n                │
                               ▼                  │
                              FFN ────────────────+ → next activation

Fused operation's outputs: output=n, residual_output=h
```

SOURCE: [[block-add|TransformerBlock's add]], [[block-mlp|FFN norm call]], [[norm-fusion|compiler fusion pattern]], [[norm-fusion-registry|composite wrapper]]. The rewrite preserves h for later use. It does not require h and n to share an allocation.

The `state_space` filename is also used by this transformer fusion. Follow actual imports and calls: the registered composite reaches this file, while standalone `mo.reduce.rms_norm` reaches [rowwise_normalization.mojo](rmsnorm_algo_py_mojo.html#rmsnorm-rowwise).

## 02 · Full fused execution subtree

```text
RMSNormResidualAdd.execute(n_out, h_out, input, residual_input, gamma, ctx)
├─ GPU
│  ├─ create input_fn / residual_input_fn / output_fn / residual_output_fn
│  └─ rms_norm_fused_residual(..., dropout_p defaults to 0)
│     └─ _rms_norm_fused_residual_impl
│        └─ rms_norm_fused_residual_gpu
│           ├─ wrap N-D Coord accessors as (row,col) accessors
│           ├─ choose grid, block, dynamic shared-memory bytes
│           └─ _enqueue_rms_norm_fused_residual_gpu_block
│              └─ ctx.enqueue_function(_FusedResidualBlockKernel(...))
│                 └─ GPU: kernel.__call__
│                    ├─ load input and residual; add in dtype
│                    ├─ write residual_output and shared row
│                    ├─ block barrier
│                    └─ _rms_norm_gpu_block_subkernel
│                       ├─ shared row → FP32 square/reduce → inverse RMS
│                       └─ shared row + gamma → cast/scale → output_fn
└─ CPU
   └─ _rms_norm_fused_residual_cpu_entry
      └─ rms_norm_fused_residual_cpu → _rms_norm_fused_residual_cpu_2d
         ├─ first pass: add, store residual, accumulate squares
         └─ second pass: residual_read_fn recomputes sum; normalize/store
```

Source definitions: [[fused-entry|public entry]], [[fused-impl|GPU-only implementation helper]], [[fused-gpu|GPU preparation]], [[fused-enqueue|enqueue helper]], [[fused-kernel|callable struct]], [[fused-cpu-entry|CPU entry]]. This registered route directly chooses the CPU entry; it does not send the CPU through the GPU-only helper despite the broad public docstring.

## 03 · The four callbacks retain buffer interfaces

```text
k : _FusedResidualBlockKernel                  conceptual fields
├─ input_fn            ──► input X or fused producer
├─ residual_input_fn   ──► residual R or fused producer
├─ output_residual_fn  ──► H output storage
├─ output_fn           ──► N output storage
├─ gamma               ──► per-channel weight view
├─ num_cols            = 4096
├─ epsilon / weight_offset
└─ dropout_p=0 / seed  = defaults on this graph route
```

[[fused-kernel|The source's struct documentation]] explains the launch representation: the callbacks are retained as value fields. The enclosing callable struct preserves their capture layout across enqueue. Copying the interface does not copy the arrays. The operation's input and output buffers are supplied by compiled execution, and their lifetimes must cover the queued work.

## 04 · A different launch formula from standalone RMSNorm

For an illustrative NVIDIA BF16 target with W=8, warp size 32 and maximum block size 1024:

```text
shape = [512,4096]
rows  = (512×4096)/4096 = 512
cols  = 4096
grid  = rows = 512 blocks
block = min(round_up(ceil(4096/8),32),1024) = 512 threads
dynamic shared bytes = round_up(4096,8)×2 = 8192 bytes per block

one-row decode → grid=1, block=512, same 8192-byte row allocation
```

[[code:fused-sizing]]

Each block processes one row. For this divisible width, 512 threads × 8 values covers the row in one add pass. Larger rows can require more iterations inside the block. Shared-memory size here describes the explicit intermediate row; reduction helpers may also use their own shared scratch. These numbers do not establish simultaneous block residency.

## 05 · Follow one row through shared memory

```text
global/input buffers                         block 5 shared memory
X[5,128:136] ───┐                            H_local[4096]
               +── sum (BF16) ──┬──────────► channels 128..135
R[5,128:136] ───┘               │                         │
                               └──► H_global[5,128:136]  │
                                                         │ all threads finish stores
                                                   block barrier
                                                         │
                                                         ▼
                     _rms_norm_gpu_block_subkernel(shared_mem_input_fn,...)
                                      │ sum squares over entire shared row
                                      │ inverse RMS
gamma[128:136] ──────────────────────── ×
                                      │ Llama cast order
                                      ▼
                              N_global[5,128:136]
```

[[code:fused-write]]

The input addition is performed in the stored dtype before normalization casts to its accumulator type. `output_residual_fn` preserves those summed values for downstream residual use. `shared_mem_input_fn` reads the same sum from block-local shared memory for normalization; it does not read H back from global memory on this GPU route.

The helper invocation is an ordinary device-side call, eligible for inlining. It does not enqueue another GPU kernel. [[fused-subkernel|Read the complete block subkernel]] to follow partial sums, `block_reduce`, gamma loads and final stores.

<span id="cpu"></span>

## 06 · The CPU alternative recomputes the summed input

```text
first pass:  X + R → H output
                  └→ sum of squares → inverse RMS

second pass: residual_read_fn → load X and R again → X+R
                                                   │
                                      normalize, scale, write N
```

[[fused-recompute|residual_read_fn in the CPU entry]] recomputes the sum because that entry has output callbacks rather than a general read accessor for the residual output. [[fused-cpu|The CPU 2D body]] traverses rows and handles SIMD plus scalar remainder work. On this graph route, dropout is disabled by its default zero probability, so the recomputation is simply the same input addition.

**Return:** [registered wrapper](rmsnorm_algo_py_mojo.html#rmsnorm-mojo-adapter) · [section 00 fusion branch](rmsnorm.html#rmsnorm-stack-compiler) · [standalone GPU scheduler](rmsnorm_algo_py_mojo.html#rmsnorm-gpu-walkthrough).
