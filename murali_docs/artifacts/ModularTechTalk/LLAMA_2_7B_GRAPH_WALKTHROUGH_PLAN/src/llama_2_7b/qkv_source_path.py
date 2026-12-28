"""Source reading order, call relationships and worked QKV watch notes."""

EXTRA_FILES = {
    "q_tile_iter": "max/kernels/src/layout/tile_iterator.mojo",
    "q_tile_async": "max/kernels/src/layout/tile_async_copy.mojo",
    "q_tile_io": "max/kernels/src/layout/tile_io.mojo",
    "q_mma_intrinsic": "max/mojo/max/gpu/compute/mma.mojo",
    "q_mma_nvidia": "max/mojo/max/gpu/compute/arch/mma_nvidia.mojo",
    "q_gpu_memory": "max/mojo/max/gpu/memory/memory.mojo",
    "q_gpu_sync": "max/mojo/max/gpu/sync/sync.mojo",
    "q_host_context": "max/mojo/max/gpu/host/_legacy/device_context.mojo",
}


def n(ident, label, file, declaration, note, *children, **options):
    return dict(id=ident, label=label, file=file, declaration=declaration,
                note=note, children=list(children), edge=options.pop("edge", "call"), **options)


def group(ident, label, *children):
    return dict(id=ident, label=label, edge="phase", children=list(children))


PATH = [
    group("construct", "A · CONSTRUCT · Python objects and weight declarations",
        n("config", "Llama3Config.finalize", "config", "    def finalize(", "config", focus="self.stacked_qkv ="),
        n("llama-init", "Llama3.__init__", "llama", "    def __init__(self, config: Llama3Config)", "objects",
            n("attention-init", "AttentionWithRope.__init__", "attention", "    def __init__(", "attention-init",
                n("stack-init", "StackedLinear.__init__", "llama_stacked", "    def __init__(", "stack-init",
                    n("linear-init", "Linear.__init__ · Q, K and V children", "linear", "    def __init__(", "weight",
                        n("weight-init", "Weight.__init__", "graph_weight", "    def __init__(", "weight", scope="class Weight(")),
                    focus="for name, out_dim in zip"),
                focus="self.qkv_proj = StackedLinear("),
            n("block-init", "TransformerBlock.__init__ stores its modules", "transformer", "    def __init__(", "objects", scope="class TransformerBlock("),
            focus="attention=attention_cls(")),
    group("trace", "B · TRACE · symbolic Python calls record the graph",
        n("block-call", "TransformerBlock.__call__", "transformer", "    def __call__(", "block-call",
            n("norm-call", "input_layernorm(x) → RMSNorm.__call__", "norm", "    def __call__(", "normalized"),
            n("attention-call", "AttentionWithRope.__call__", "attention", "    def __call__(", "attention-call",
                n("stack-call", "StackedLinear.__call__", "llama_stacked", "    def __call__(", "stack-call",
                    n("stack-property", "stacked_weight property", "llama_stacked", "    def stacked_weight(", "stack-property",
                        n("concat-children", "_concat_child_weights", "llama_stacked", "    def _concat_child_weights(", "concat",
                            n("child", "_child(name) → child Weight", "llama_stacked", "    def _child(", "weight"),
                            n("concat", "ops.concat(weights, axis=0)", "q_graph_concat", "def concat(", "concat",
                                n("tensor-wrap", "TensorValue(weight)", "graph_value", "    def __init__(self, value: TensorValueLike)", "external",
                                    n("weight-value", "Weight._mlir_value", "graph_weight", "    def _mlir_value(", "external",
                                        n("weight-to-graph", "_add_weight_to_graph", "graph_weight", "def _add_weight_to_graph(", "external",
                                            n("add-weight", "Graph.add_weight", "graph", "    def add_weight(", "external",
                                                n("add-op", "Graph._add_op(mo.constant_external)", "graph", "    def _add_op(self,", "external",
                                                    n("insert-op", "_add_op_get_op_with_results", "graph", "    def _add_op_get_op_with_results(", "insert")),
                                                n("weight-to", "weight_tensor.to(weight.device)", "graph_value", "    def to(self, device:", "transfer",
                                                    n("transfer", "ops.transfer_to", "graph_transfer", "def transfer_to(", "transfer")),
                                                focus="mo.constant_external,"))))))),
                    n("linear", "linear(x, w)", "linear", "def linear(", "matmul-expression",
                        n("transpose-property", "weight.T", "graph_value", "    def T(self)", "transpose",
                            n("transpose-method", "TensorValue.transpose(-1,-2)", "graph_value", "    def transpose(self,", "transpose",
                                n("transpose-op", "ops.transpose", "q_graph_transpose", "def transpose(", "transpose"))),
                        n("matmul-op", "ops.matmul(X, Wstack.T)", "stage_graph_matmul", "def matmul(", "matmul-expression",
                            n("generated-op", "Graph._add_op_generated(rmo.MatmulOp)", "graph", "    def _add_op_generated(", "insert")),
                        focus="return ops.matmul(x, weight.T")),
                scope="class AttentionWithRope(", focus="qkv = self.qkv_proj(x)"),
            scope="class TransformerBlock(", focus="self.input_layernorm(x)")),
    group("compile", "C · COMPILE · transformation sequence, before execution",
        n("compiler-run", "runGCPipeline · build passes, then pm.run", "compiler", "LogicalResult M::MO::runGCPipeline(", "compile",
            n("pipeline", "gcPipelineImpl · register the ordered stages", "compiler", "static void gcPipelineImpl(", "compile", occurrence=2, edge="build passes"),
            n("legalize", "LowerMatmul · RMO → MO", "q_rmo_legalize", "struct LowerMatmul :", "legalize", edge="rewrite"),
            n("mo-map", "MOToMAPPass · tensor math → accessor regions", "mo_map", "struct MOToMAPPass :", "map",
                n("opaque", "lowerToOpaque · kernel operand contracts", "mo_map", "lowerToOpaque(Operation *op,", "map"), edge="lower"),
            n("fusion", "FuseKernels · merge eligible regions", "fusion", "struct FuseKernels", "fusion", edge="transform"),
            n("map-routine", "IterOpaqueOp::lowerToMOGG", "q_map_lower_ops", "LogicalResult IterOpaqueOp::lowerToMOGG(", "mogg", edge="lower"),
            n("map-call", "CallOpaqueOp::lowerToMOGG", "q_map_lower_ops", "LogicalResult CallOpaqueOp::lowerToMOGG(", "mogg", edge="lower"),
            n("conform", "packCall · match the Mojo signature", "conform", "LogicalResult packCall(", "mogg", edge="conform"),
            n("outline", "outlineKernel · make a callable routine", "q_outline_routines", "void outlineKernel(", "mogg", edge="outline"),
            n("async-routine", "RoutineOp::lowerToAsync · buffers and dependencies", "gather_mogg_ops", "RoutineOp::lowerToAsync(", "buffers",
                n("output-storage", "createOutputStorage", "gather_lowering_state", "MOOpLoweringState::createOutputStorage(", "buffers",
                    n("output-buffers", "createOutputStorage · tensor specs to buffers", "gather_lowering_state", "MOOpLoweringState::createOutputStorage(", "buffers", occurrence=2)), edge="lower"),
            n("memory-plan", "DynamicMemoryPlanningPass", "memory", "class DynamicMemoryPlanningPass", "buffers", edge="plan"),
            n("emit", "EmitMojo · generated implementation text", "emit", "struct EmitMojo :", "codegen", edge="emit"),
            n("jit", "JitCompileKernels · compile generated routines", "jit", "struct JitCompileKernels", "codegen", edge="compile"))),
    group("host", "D · EXECUTE ON HOST · compiled runtime reaches the adapter",
        n("adapter", "MatmulGPU.execute · registered mo.matmul", "reg_linalg", "struct MatmulGPU:", "adapter",
            n("tensor-views", "to_tile_tensor · access the supplied buffers", "gather_tensor_access", "    def to_tile_tensor[", "views"),
            n("mojo-matmul", "linalg.matmul · direct-output overload", "llama_matmul", "def matmul[", "adapter",
                n("matmul-impl", "_matmul_impl", "llama_matmul", "def _matmul_impl[", "dispatch",
                    n("gpu-entry", "_matmul_gpu · direct-output overload", "llama_matmul_gpu", "def _matmul_gpu[", "dispatch",
                        n("gpu-dispatch", "_matmul_gpu_impl · complete dispatcher", "llama_matmul_gpu", "def _matmul_gpu_impl[", "dispatch",
                            n("a100-config", "A100 tuning-table lookup", "q_ampere_dispatch", "def create_matmul_configs_ampere[", "config-choice",
                                n("a100-table", "get_dispatch_table · current table is empty", "q_ampere_dispatch", "def get_dispatch_table[", "config-choice"), edge="try lookup"),
                            n("fallback-config", "select_config · generic candidate scoring", "q_config", "def select_config[", "config-choice", edge="fallback"),
                            n("config-type", "MatmulConfig · grid, block and shared memory", "q_config", "struct MatmulConfig[", "launch-math", edge="configuration"),
                            n("dispatch-runtime", "_multistage_gemm_runtime · forward selected config", "llama_matmul_gpu", "            def _multistage_gemm_runtime[", "launch",
                                n("multistage", "multistage_gemm · selected configuration", "llama_matmul_gpu", "def multistage_gemm[", "launch",
                                    n("runtime-launch", "_multistage_gemm_runtime_impl", "llama_matmul_gpu", "def _multistage_gemm_runtime_impl[", "launch",
                                        n("enqueue", "DeviceContextBase.enqueue_function · submit", "q_host_context", "    def enqueue_function[", "enqueue", scope="struct DeviceContextBase[", occurrence=2),
                                        focus="comptime gemm_kernel_type = multistage_gemm_kernel["),
                                    occurrence=4))),
                        occurrence=1))), focus="        else:")),
    group("gpu", "E · GPU · one launched block, logical output tile (0,1)",
        n("device-kernel", "multistage_gemm_kernel", "llama_gemm_multistage", "def multistage_gemm_kernel[", "kernel",
            n("kernel-impl", "_multistage_gemm_kernel_impl · complete body", "llama_gemm_multistage", "def _multistage_gemm_kernel_impl[", "kernel",
                n("swizzle", "block_swizzle · physical ID → logical tile", "q_config", "def block_swizzle(", "swizzle"),
                n("shared", "Shared buffers and global tile iterators", "llama_gemm_multistage", "def _multistage_gemm_kernel_impl[", "shared",
                    n("iterator", "TileTensorIter · complete iterator type", "q_tile_iter", "struct TileTensorIter[", "iterator"),
                    focus="var a_smem = external_memory[", edge="inside body"),
                n("accumulators", "Create zeroed accumulator fragments", "llama_gemm_multistage", "def _multistage_gemm_kernel_impl[", "accumulators", focus="var c_reg_tile = stack_allocation[", edge="inside body"),
                n("multistage-mma", "multistage_mma · complete K pipeline", "llama_gemm_multistage", "def multistage_mma[", "pipeline-mma",
                    n("prefetch", "Prefetch the first three chunks", "llama_gemm_multistage", "def multistage_mma[", "prefetch", focus="comptime for stage in range(num_pipeline_stages - 1)", edge="inside body"),
                    n("copy-helper", "_copy_tile_to_sram", "llama_gemm_multistage", "    def _copy_tile_to_sram[", "copy",
                        n("tile-copy", "copy_dram_to_sram_async_ldmatrix", "q_tile_async", "def copy_dram_to_sram_async_ldmatrix[", "copy")),
                    n("copy-commit", "async_copy_commit_group", "q_gpu_memory", "def async_copy_commit_group(", "wait"),
                    n("copy-wait", "async_copy_wait_group", "q_gpu_memory", "def async_copy_wait_group(", "wait"),
                    n("input-barrier", "barrier · shared input ready for the block", "q_gpu_sync", "def barrier(", "wait"),
                    n("load-a", "TensorCore.load_a · shared → registers", "q_tensor_core", "    def load_a[", "fragments", occurrence=2),
                    n("load-b", "TensorCore.load_b · shared → registers", "q_tensor_core", "    def load_b[", "fragments", occurrence=2),
                    n("mma-wrapper", "_mma · select the register fragments", "llama_gemm_multistage", "    def _mma(", "mma",
                        n("tensor-mma", "TensorCore.mma · 4 × 8 fragment updates", "q_tensor_core", "    def mma(", "mma",
                            n("intrinsic", "max.gpu.compute.mma", "q_mma_intrinsic", "def mma(mut d:", "mma-intrinsic",
                                n("nvidia-mma", "_mma_nvidia · NVIDIA matrix instruction", "q_mma_nvidia", "def _mma_nvidia(", "mma-intrinsic")))),
                    n("k-loop", "Continue all 128 K chunks", "llama_gemm_multistage", "def multistage_mma[", "keep", focus="for k_tile_id in range(num_iters)", edge="inside body")),
                n("output-stage", "copy_local_to_shared · FP32 → BF16", "q_tile_io", "def copy_local_to_shared[", "round"),
                n("output-barrier", "barrier · staged output ready", "q_gpu_sync", "def barrier(", "output-barrier"),
                n("output-copy", "copy_sram_to_dram · store C", "q_tile_io", "def copy_sram_to_dram[", "store")), edge="GPU entry")),
    group("handoff", "F · NEXT OPERATION · consumes C after its dependency",
        n("consumer", "AttentionWithRope.__call__ · downstream expression", "attention", "    def __call__(", "handoff",
            n("rope-call", "rope_split_store_ragged · record the consumer", "kernels", "def rope_split_store_ragged(", "handoff",
                n("rope-device", "rope_split_store_paged_ragged · consumer wrapper", "rope_kernel", "def rope_split_store_paged_ragged[", "handoff", edge="compiled consumer")),
            scope="class AttentionWithRope(", focus="# Fused rope + split + KV store.", edge="graph continuation")),
]


def algorithm(ident, *children, **options):
    """Reuse an exact source stop in the algorithm-only call tree."""
    return dict(id=ident, children=list(children), **options)


def step(ident, label, ref, focus, *children, **options):
    """Link a check or calculation to its line inside an existing definition."""
    return dict(id=ident, label=label, ref=ref, focus=focus,
                children=list(children), compact=True,
                edge=options.pop("edge", "check"), notes=options.pop("notes", []), **options)


A100_SELECTION = algorithm("fallback-config",
    n("selection-bk", "_bk_base[BF16]() → BK base = 32", "q_config", "def _bk_base[", "config-candidates",
      notes=[], lines=["BF16 uses 32 on this NVIDIA route; candidate C uses 2 × 32 = 64."]),
    step("selection-candidates", "Build opt_list in source order: A, then B, then C", "fallback-config", "comptime opt_list =",
         edge="candidates", lines=[
             "     BM × BN × BK     stages     output tile per block",
             "A    128 × 128 × 32      4       128 rows × 128 columns",
             "B     64 × 256 × 32      4        64 rows × 256 columns",
             "C    128 × 256 × 64      3       128 rows × 256 columns",
             "C is enabled when gpu_info == A100. BM/BN cover C; BK steps through K.",
         ], notes=["config-candidates"]),
    step("selection-coverage", "For each candidate: count output blocks and base waves", "fallback-config", "var num_blocks =",
         edge="math", lines=[
             "blocks = ceil(M/BM) × ceil(N/BN); base_waves = ceil(blocks/108).",
             "A: 4 × 96 = 384 blocks → 4 waves.  B: 8 × 48 = 384 → 4 waves.",
             "C: 4 × 48 = 192 blocks → 2 waves.",
             "This scoring estimate assumes one block per SM at a time.",
         ]),
    n("selection-shared", "_shared_memory_usage(tile, stages) → capacity check", "q_config", "def _shared_memory_usage[", "config-shared",
      edge="call per candidate", lines=[
          "Shared bytes = max(A/B staging, output staging, within-block reduction).",
          "With BF16 and slice_k=1: A/B staging = stages × (BM×BK + BN×BK) × 2.",
          "A: 64 KiB; B: 80 KiB; C: 144 KiB. All fit the A100 record's 164 KiB.",
          "These are reusable chunks per block; full X, Wstack and C stay in global memory.",
      ]),
    step("selection-partitions", "Set allowed split-K counts, then test p = 1, 2, ...", "fallback-config", "var allowed_num_k_partitions =",
         edge="loop", lines=[
             "base_waves > 3 → only p=1. Otherwise NVIDIA permits up to p=8.",
             "A/B therefore try p=1. C can try p=1…8, subject to the following checks:",
             "Kpart = K // p; stop if Kpart < 1024 or K < p×BK.",
             "Skip p=1 when stages != 4. Therefore C/p=1 is skipped.",
             "p splits K across grid.z blocks; slice_k splits K across warps within a block.",
         ]),
    step("selection-score", "Score eligible choices; keep the smaller work estimate", "fallback-config", "var work_per_SM =",
         edge="math", lines=[
             "waves = ceil(p × blocks / 108); score = BM × BN × Kpart × waves.",
             "Reject waves > 2×base_waves. On equal scores, prefer fewer waves.",
             "A/p=1: 128×128×4096×4 = 268,435,456 → first best choice.",
             "B/p=1:  64×256×4096×4 = 268,435,456 → equal score/waves; keep A.",
             "C/p=2: 128×256×2048×4 = 268,435,456 → equal score/waves; keep A.",
             "C/p=3: 6 waves > 4 allowed → reject. C/p=4: 8 waves > 4 → reject.",
             "C/p=5: 4096//5 = 819 < 1024 → stop this candidate's partition loop.",
             "No kernels are benchmarked in this selector; it compares arithmetic estimates.",
         ], notes=["config-score"]),
    n("selection-result", "MatmulConfig(...) → return best_config", "q_config", "    def __init__(", "config-handoff",
      scope="struct MatmulConfig[", edge="construct / return", notes=[], lines=[
          "block_tile_shape=(128,128,32); warp_tile_shape=(64,64,32).",
          "num_pipeline_stages=4; num_k_partitions=1; num_warp_k_partitions=1.",
          "This is the selector result for the stated inputs in the checked source.",
      ]),
    label="select_config(M=512, N=12288, K=4096, ctx)",
    notes=[], lines=["IN: A100 target record, BF16 A/B/C, transpose_b=True. OUT: best_config."])


A100_LAUNCH = algorithm("dispatch-runtime",
    algorithm("multistage",
        algorithm("runtime-launch",
            step("launch-split-k", "runtime_config.num_k_partitions > 1? → False", "runtime-launch", "if runtime_config.num_k_partitions > 1:",
                 lines=[
                     "p=1: continue to standard GEMM; each output block covers all K=4096.",
                     "The p>1 branch would allocate partial-output workspace, launch split-K,",
                     "then call _split_k_reduce_impl to combine those partial sums into C.",
                 ]),
            step("launch-kernel-type", "Choose multistage_gemm_kernel specialization", "runtime-launch", "comptime gemm_kernel_type = multistage_gemm_kernel[",
                 edge="specialize", lines=[
                     "has_epilogue_fn=False; has_compute_fn=False → direct-output kernel.",
                     "Specialize with c/a/b layouts, index types, engines and compile-time config.",
                     "The following argument calculations happen on the host before submission.",
                 ]),
            algorithm("config-type",
                n("launch-grid", "runtime_config.grid_dim(M,N)", "q_config", "    def grid_dim(", "launch-math",
                  notes=[], lines=[
                      "x = ceil(12288/128) = 96 column tiles; y = ceil(512/128) = 4 row tiles.",
                      "z = num_k_partitions = 1. OUT: grid_dim=(96,4,1) → 384 blocks.",
                  ]),
                n("launch-block", "runtime_config.block_dim()", "q_config", "    def block_dim(", "launch-math",
                  n("launch-threads", "num_threads() = num_warps_m() × num_warps_n() × warp_K × 32", "q_config", "    def num_threads(", "launch-math",
                    n("launch-warp-m", "num_warps_m() → BM / WM = 128 / 64 = 2", "q_config", "    def num_warps_m(", "launch-math", notes=[], compact=True),
                    n("launch-warp-n", "num_warps_n() → BN / WN = 128 / 64 = 2", "q_config", "    def num_warps_n(", "launch-math", notes=[], compact=True),
                    notes=[], lines=["warp_K=1. OUT: 2 × 2 × 1 × 32 = 128 threads per block."], compact=True),
                  notes=[], lines=["Return (num_threads(),1,1) → block_dim=(128,1,1)."]),
                n("launch-shared", "runtime_config.shared_mem_usage()", "q_config", "    def shared_mem_usage(", "config-shared",
                  n("launch-shared-helper", "_shared_memory_usage((128,128,32), stages=4, slice_k=1)", "q_config", "def _shared_memory_usage[", "config-shared",
                    notes=[], compact=True, lines=[
                        "A stages = 4×128×32×2 = 32,768 bytes; B stages = 32,768 bytes.",
                        "Output staging = 128×128×2 = 32,768 bytes; within-block reduction = 0.",
                        "max(65,536, 32,768, 0) = 65,536 bytes = 64 KiB per block.",
                    ]), notes=[]),
                label="MatmulConfig · evaluate the launch arguments", notes=[], edge="object methods"),
            algorithm("enqueue", label="ctx.enqueue_function[gemm_kernel_type](c,a,b,...)", lines=[
                "IN: views of the existing output C, input X and stored Wstack buffers.",
                "grid_dim=(96,4,1); block_dim=(128,1,1); shared_mem_bytes=65,536.",
                "FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES is also set to 65,536.",
                "SUBMIT one grid. GPU entry: multistage_gemm_kernel → expanded in C below.",
                "The host call may return before the GPU finishes writing C.",
            ]),
            lines=["Read M=c.dim[0]=512 and N=c.dim[1]=12288; inspect runtime_config."]),
        label="multistage_gemm[config=...](c,a,b,runtime_config,ctx)", notes=[], lines=[
            "The direct-output overload forwards no_epilogue_fn and no_compute_fn.",
            "It sets has_epilogue_fn=False and has_compute_fn=False on the next call.",
        ]),
    label="_multistage_gemm_runtime[kernels.ampere_128x128_4](best_config)",
    notes=["config-handoff"], lines=[
        "config in [...] selects compiled tile code. runtime_config in (...) is best_config.",
        "Here both use tile=(128,128,32), warp=(64,64,32), stages=4; runtime p=1.",
        "The helper captures c, a, b and ctx; it forwards the same buffer views.",
        "With both callback flags False, take the direct-output overload below.",
    ])


A100_LOOKUP_COMMENT = """<p>It means: <strong>first look for a saved A100-specific kernel configuration. If none is available, use mathematical estimates to select a configuration.</strong></p>
<p>A configuration describes settings such as:</p>
<pre class="qfs-diagram">Block tile       → how much output one block computes
Warp tile        → how much output one warp computes
Pipeline stages  → how many input chunks are staged
K partitions     → whether the K dimension is split</pre>
<p>These settings are held in <code>MatmulConfig</code>. The <a href="q_projection_algo_py_mojo.html#q-source-5-file-q_config-L416" target="_blank" rel="noopener">generic selector</a> also returns this same configuration type.</p>
<p>The two selection methods work differently:</p>
<table aria-label="A100 tuning-table lookup and generic scoring"><thead><tr><th scope="col">Method</th><th scope="col">How it chooses</th></tr></thead><tbody>
<tr><td><strong>A100 tuning-table lookup</strong></td><td>Look up a previously selected configuration using a matrix-shape key.</td></tr>
<tr><td><strong>Generic scoring</strong></td><td>Compare candidate configurations using shared-memory requirements, block counts, estimated waves and work per SM.</td></tr>
</tbody></table>
<p>The ordering is visible in <a href="q_projection_algo_py_mojo.html#q-source-5-file-llama_matmul_gpu-L1708" target="_blank" rel="noopener">the dispatcher</a>:</p>
<pre class="qfs-diagram">A100 matmul reaches this point
│
├─ Try the A100 configuration table
│  ├─ Configuration found
│  │  └─ Launch Mojo GEMM with that configuration → return
│  │
│  └─ Configuration missing
│     └─ Continue below
│
└─ select_config(m, n, k, ctx)
   ├─ Score the available candidate configurations
   └─ Launch Mojo GEMM with the selected configuration</pre>
<p><strong>In your checked-out source, the A100 table is currently empty.</strong> The <a href="q_projection_algo_py_mojo.html#q-source-5-file-q_ampere_dispatch-L63" target="_blank" rel="noopener">source comment</a> says the old entries were disabled after performance regressions and need retuning.</p>
<p>Consequently, our QKV example follows this actual path:</p>
<pre class="qfs-diagram">m=512, n=12288, k=4096
└─ First attempted lookup key: "16_12288_4096"
   │  The lookup list starts at M=16, and 16 ≤ 512.
   └─ Empty table → key missing
      └─ Return configuration with num_pipeline_stages=0
         │  Zero marks a lookup failure.
         └─ Dispatcher catches the failure
            └─ select_config(512, 12288, 4096, ctx)</pre>
<p>The missing-key marker is created in <a href="q_projection_algo_py_mojo.html#q-source-5-file-q_ampere_dispatch-L33" target="_blank" rel="noopener">create_matmul_configs_ampere</a>. The <a href="q_projection_algo_py_mojo.html#q-source-5-file-llama_matmul_gpu-L1726" target="_blank" rel="noopener">dispatcher’s exception handling</a> exits the lookup loop after that first miss.</p>
<p>“Try” therefore means <strong>attempt a dictionary lookup</strong>. It does not mean launch several kernels and benchmark them during this matmul.</p>"""


A100_DISPATCH = algorithm("gpu-dispatch",
    step("dispatch-earlier", "Earlier vendor / hardware branches → continue for this example", "gpu-dispatch", 'comptime if get_defined_bool["MODULE_USE_VENDOR_BLAS", False]():',
         edge="guards", lines=[
             "Assume MODULE_USE_VENDOR_BLAS=False. A100 does not match Apple, SM100 or H100.",
             "A forced vendor path would return before reaching the generic selector below.",
         ]),
    step("dispatch-gate", "Generic Tensor Core gate → accepted", "gpu-dispatch", "and use_tensor_core",
         edge="guards", lines=[
             "Compile-time: supported BF16 operands/output, accelerator available, non-Apple,",
             "use_tensor_core=True, and static N/K dimensions → select this branch.",
             "Runtime multi_gemm_cond: 512 > 1, 12288 % 128 = 0, 4096 % 32 = 0, 4096 ≥ 128.",
             "use_tensor_core permits this generic route; the other guards must also pass.",
         ], notes=["tensor-core-gate"]),
    step("dispatch-a100-lookup", "Try A100's tuning-table path before generic scoring", "gpu-dispatch", "and ctx.default_device_info == A100",
         algorithm("a100-config",
             algorithm("a100-table", label="get_dispatch_table() → empty dictionary in this snapshot", notes=[], lines=[
                 "The source disables the old entries pending retuning.",
             ]),
             step("lookup-miss", "dict[key] is absent → return a sentinel config", "a100-config", "return dict[key]",
                  edge="return", lines=["Sentinel: num_pipeline_stages=0. It signals a miss; it is not a launch config."]),
             label="create_matmul_configs_ampere[key, BF16, BF16, BF16, True]()", notes=[]),
         step("lookup-fallthrough", "curr_config.num_pipeline_stages == 0 → raise → except → continue", "gpu-dispatch", "if curr_config.num_pipeline_stages == 0:",
              edge="fallback", lines=[
                  "The except surrounds the entire Ms loop. This first miss exits the lookup.",
                  "No later M entry is tried on this empty-table route; proceed to select_config.",
              ]),
         edge="lookup", comment=dict(
             title="A100 tuning-table lookup before generic scoring",
             html=A100_LOOKUP_COMMENT,
         ), lines=[
             "Guard: A/B are equal half-float types, target record is A100, transpose_b=True.",
             "Ms starts [16,32,64,128,256,512,...]. First M ≤ m=512 is M=16.",
             'Build key="16_12288_4096" from M, static_N and static_K; call below.',
         ], notes=["config-choice"]),
    n("dispatch-kernels", "MatmulKernels[BF16,BF16,BF16,True]() → available specializations", "q_config", "struct MatmulKernels[", "config-candidates",
      notes=[], edge="compile-time configs", lines=[
          "ampere_128x128_4 → BM=128, BN=128, BK=32, stages=4.",
          "ampere_256x64_4  → BM=64,  BN=256, BK=32, stages=4.",
          "ampere_256x128_3 → BM=128, BN=256, BK=64, stages=3.",
          "Names use BN×BM; block_tile_shape stores (BM,BN,BK).",
      ]),
    A100_SELECTION,
    step("dispatch-specialization", "Match best_config to one compiled kernel specialization", "gpu-dispatch", "if best_config == kernels.ampere_256x64_4:",
         n("config-equals", "MatmulConfig.__eq__ checks types, transpose, block tile and stage count", "q_config", "    def __eq__(self, rhs: MatmulConfig)", "config-handoff",
           notes=[], compact=True, lines=[
               "Compare B → False; compare C → False; take default A: ampere_128x128_4.",
               "The equality test omits p. best_config still carries p to the runtime helper.",
           ]),
         edge="select"),
    A100_LAUNCH,
    label="_matmul_gpu_impl(c,a,b,ctx,...) · A100 QKV route", notes=[], lines=[
        "IN: c=C[512,12288], a=X[512,4096], b=Wstack[12288,4096]; BF16.",
        "transpose_b=True means logical B=Wstack.T[4096,12288]. M=512, N=12288, K=4096.",
        "Assume static N/K, use_tensor_core=True, and no output-fusion callbacks.",
    ])


ALGORITHM_PATH = [
    group("algorithm-python", "A · PYTHON · express QKV = X @ Wstack.T",
        algorithm("stack-call",
            algorithm("stack-property",
                algorithm("concat-children",
                    algorithm("child"),
                    algorithm("concat"))),
            algorithm("linear",
                algorithm("transpose-property",
                    algorithm("transpose-method", algorithm("transpose-op"))),
                algorithm("matmul-op")))),
    group("algorithm-launch", "B · MOJO HOST · dispatch and launch the QKV matmul",
        algorithm("adapter",
            algorithm("mojo-matmul",
                algorithm("matmul-impl",
                    algorithm("gpu-entry",
                        A100_DISPATCH, notes=[], lines=["Forward c, a, b, ctx and the compile-time flags to the dispatcher."]),
                    notes=[], lines=[
                        "Verify ranks/layouts; return early for an empty output; select the GPU branch.",
                        "The GPU call explicitly passes use_tensor_core=True and transpose_b=True here.",
                    ])))),
    group("algorithm-gpu", "C · MOJO GPU · compute and store each output tile",
        algorithm("device-kernel",
            algorithm("kernel-impl",
                algorithm("swizzle"),
                algorithm("iterator", edge="A / B tile iterators"),
                algorithm("multistage-mma",
                    algorithm("copy-helper", algorithm("tile-copy")),
                    algorithm("copy-commit"),
                    algorithm("copy-wait"),
                    algorithm("input-barrier"),
                    algorithm("load-a"),
                    algorithm("load-b"),
                    algorithm("mma-wrapper",
                        algorithm("tensor-mma",
                            algorithm("intrinsic", algorithm("nvidia-mma")))),
                    notes=["pipeline-mma", "prefetch", "keep"]),
                algorithm("output-stage"),
                algorithm("output-barrier"),
                algorithm("output-copy"),
                notes=["kernel", "shared", "accumulators"]))),
]


def note(title, watches, diagram, explanation):
    return dict(title=title, watches=watches, diagram=diagram, explanation=explanation)


NOTES = {
    "config": note("Read the configuration before constructing the layers", [
        ["hidden_size", "4096"], ["query / KV heads", "32 / 32"], ["head_dim", "4096 / 32 = 128"],
        ["stacked_qkv", "False for the separate Q/K/V declarations used here"],
    ], "checkpoint keys\n  q_proj.weight  k_proj.weight  v_proj.weight\n          │ config.finalize\n          ▼\n    stacked_qkv=False",
    "finalize inspects configuration and available weight names. The worked route uses separate Q/K/V weights. Inspect the complete method for the conditions that choose the joined-weight route."),
    "objects": note("Modules own other modules", [
        ["layers[7]", "TransformerBlock"], ["self.self_attn", "AttentionWithRope object"],
        ["self.input_layernorm", "RMSNorm object"], ["weights", "declarations at construction"],
    ], "TransformerBlock\n├─ input_layernorm → gamma[4096]\n└─ self_attn\n   └─ qkv_proj\n      ├─ q_proj → WQ[4096,4096]\n      ├─ k_proj → WK[4096,4096]\n      └─ v_proj → WV[4096,4096]",
    "Python evaluates the attention constructor while preparing TransformerBlock's arguments. The block then stores that object. These objects describe the model and its graph expressions."),
    "attention-init": note("Derive the three projection widths", [
        ["q_weight_dim", "128 × 32 = 4096"], ["kv_weight_dim", "128 × 32 = 4096"],
        ["out_dims", "[4096,4096,4096]"], ["in_dim", "4096"],
    ], "X[T,4096]\n     │ StackedLinear(4096,[4096,4096,4096])\n     ▼\nC[T,12288] = [Q | K | V]",
    "The head counts determine each output width. The Q, K and V projection widths happen to match in this Llama 2 7B example."),
    "stack-init": note("Create the three Linear children", [
        ["self._stacked", "False"], ["self._names", "[q_proj,k_proj,v_proj]"],
        ["has_bias", "False"], ["one child weight", "[out_dim,in_dim] = [4096,4096]"],
    ], "StackedLinear\n  for name,out_dim in zip(names,out_dims)\n    q_proj → Linear(4096,4096)\n    k_proj → Linear(4096,4096)\n    v_proj → Linear(4096,4096)",
    "Each child has a different learned matrix. _omit_module_attr_name keeps the qkv_proj container out of the separate checkpoint names. The stacked=True branch remains visible in the complete source."),
    "weight": note("A Weight declares a named tensor", [
        ["checkpoint key", "layers.7.self_attn.q_proj.weight"], ["shape", "[4096,4096]"],
        ["dtype", "BF16"], ["payload size", "4096 × 4096 × 2 = 32 MiB"],
    ], "Linear.weight: Weight\n       │ name, shape, dtype, device\n       ▼\nexternal weight registry\n       │ name matches its loaded Buffer\n       ▼\ntrained WQ values",
    "The declaration connects graph construction to the named weight registry. Calling a constructor here does not calculate Q or read every weight value."),
    "block-call": note("Keep x for the residual; pass normalized X to attention", [
        ["x", "symbolic [512,4096]"], ["X = input_layernorm(x)", "symbolic [512,4096]"],
        ["attn_out", "symbolic [512,4096] after attention and o_proj"],
    ], "x ────────────────┐\n│                  │ residual\n└→ RMSNorm → X     │\n            └→ attention → attn_out\n                         + x → h",
    "Python evaluates input_layernorm(x) before self.self_attn receives that argument. The full block method also includes the later residual and MLP expressions."),
    "normalized": note("The QKV input is the symbolic RMSNorm result", [
        ["X shape", "[512,4096]"], ["gamma", "[4096]"], ["phase", "graph tracing"],
    ], "x + gamma + eps\n       │ record rms_norm\n       ▼\nX[512,4096]\n       │ QKV input\n       ▼\nStackedLinear(X)",
    "Symbolic tensors are prepared for compilation. Runtime execution later fills the activation buffer read by the matmul."),
    "attention-call": note("Follow the joined projection expression", [
        ["x", "normalized TensorValue[512,4096]"], ["self.qkv_proj", "the constructed StackedLinear object"],
        ["qkv", "TensorValue[512,12288]"],
    ], "AttentionWithRope.__call__\n  qkv = self.qkv_proj(x)\n         │\n         └→ StackedLinear.__call__\n              C = X @ Wstack.T",
    "Only the QKV expression is expanded in this branch. The same complete method also shows how its result feeds RoPE, the cache and attention."),
    "stack-call": note("Read the weight property, then record linear", [
        ["x", "[512,4096]"], ["w", "Wstack[12288,4096] on x.device"],
        ["quant_config", "None in this example"], ["bias", "None"],
    ], "self.stacked_weight\n        │ .to(x.device)\n        ▼\n        w\n        │ linear(x,w)\n        ▼\nC[512,12288]",
    "The no-bias route returns the linear result directly. The child Linear.__call__ methods are not invoked when this property joins their weights."),
    "stack-property": note("Choose the existing weight or join the children", [
        ["_stacked", "False"], ["next call", "_concat_child_weights()"],
        ["joined shape", "[12288,4096]"],
    ], "stacked_weight\n├─ True  → self.weight\n└─ False → _concat_child_weights()\n             WQ\n             WK  → Wstack\n             WV",
    "The chosen example follows False. Both branches are preserved in the source reader."),
    "concat": note("Concatenate output-feature rows in Q → K → V order", [
        ["vals", "[TensorValue(WQ),TensorValue(WK),TensorValue(WV)]"],
        ["axis", "0"], ["Wstack", "[12288,4096]"], ["Wstack.T", "[4096,12288]"],
    ], "stored Wstack            math operand Wstack.T\n┌─ WQ: 4096 rows ─┐        ┌─────┬─────┬─────┐\n├─ WK: 4096 rows ─┤  .T → │ WQᵀ │ WKᵀ │ WVᵀ │\n└─ WV: 4096 rows ─┘        └─────┴─────┴─────┘\n each row: 4096 values     4096 rows × 12288 cols",
    "Every projection uses the same X. X @ Wstack.T equals [X@WQ.T | X@WK.T | X@WV.T]. Tracing records concat; compiled preparation determines its storage."),
    "external": note("Create the symbolic reference to a loaded weight", [
        ["weight.name", "layers.7.self_attn.q_proj.weight"], ["tensor_type", "BF16[4096,4096] initially on CPU"],
        ["graph._weights[name]", "declaration + symbolic tensor"], ["registry[name]", "loaded WQ Buffer"],
    ], "Weight declaration\n       │ TensorValue(weight)\n       ▼\nmo.constant_external(name)\n       │ named input at INIT\n       ▼\nregistry[name] → WQ_host",
    "The op stores a name and tensor type in the graph. The loaded buffer supplies the 32 MiB payload. WK and WV have separate names and buffers. The graph cache reuses an existing reference for the same declared weight."),
    "insert": note("Insert an operation and return IR handles", [
        ["inputs", "symbolic operands + attributes"], ["builder", "current graph insertion point"],
        ["result", "TensorValue wrapping an IR result"], ["C values calculated", "none during tracing"],
    ], "Python TensorValue inputs\n         │ unwrap / convert\n         ▼\nMLIR operation inserted in block\n         │ verify / wrap results\n         ▼\nsymbolic TensorValue C",
    "The operation builder connects operands to result handles. Later consumers use those handles to describe dependencies."),
    "transfer": note("Record placement of one declared weight", [
        ["source device", "CPU for the initial external reference"], ["destination", "GPU(0) in this example"],
        ["one matrix", "32 MiB"], ["three matrices", "96 MiB of weight values"],
    ], "WQ_host[4096,4096]\n       │ transfer node\n       ▼\nWQ_gpu[4096,4096]\n\nWK and WV follow their own references\n       └→ concat / compiled storage planning",
    "TensorValue.to records a transfer when the devices differ; same-device input is returned directly. This graph call does not itself allocate the joined [12288,4096] buffer. Compiler allocation and concat lowering determine physical storage."),
    "transpose": note("Swap the logical matrix axes for multiplication", [
        ["stored Wstack", "[12288,4096]"], ["logical B = Wstack.T", "[4096,12288]"],
        ["identity", "B[k,n] = Wstack[n,k]"], ["selected kernel", "transpose_b=True"],
    ], "X[512,4096] × B[4096,12288]\n                 B = Wstack.T\n                     │\n                     ▼\n                C[512,12288]",
    ".T records the transposed tensor expression. The illustrated lowering passes stored weights with a transpose flag; drawing the transposed operand does not imply a full transposed copy."),
    "matmul-expression": note("Record one QKV matrix product", [
        ["lhs", "X[512,4096]"], ["rhs", "Wstack.T[4096,12288]"],
        ["output", "C[512,12288], BF16"], ["one output", "C[5,130] = Σₖ X[5,k] × Wstack[130,k]"],
    ], "              4096 input features\nX[512,4096] ────────────┐\n                       × → C[512,12288]\nWstack.T[4096,12288] ───┘\n                         Q | K | V",
    "The graph operation expresses the complete product. Numeric multiplication begins when the compiled kernel executes."),
    "compile": note("Build and run the compiler transformation pipeline", [
        ["input", "symbolic graph"], ["RMO → MO", "legalize general tensor operations"],
        ["MO → MAP → MOGG", "accessors and typed kernel calls"], ["MGP", "buffer and dependency program"],
    ], "graph IR\n  ↓ legalize\nMO → MAP → MOGG → MGP\n                    │ emit + compile\n                    ▼\n              executable routines",
    "These tree edges show compiler phases. Building the pass manager records transformations; pm.run applies them. The compiler is not executing MatmulGPU.execute to calculate token values while rewriting the graph."),
    "legalize": note("Replace a general RMO matmul with its MO form", [
        ["lhs/rhs ranks", "2 / 2"], ["c_old shape", "[512,12288]"],
        ["c_new shape", "[512,12288]"], ["change", "new defining operation and result identity"],
    ], "before: (X,WT) → rmo.matmul → %c_old → consumer\nafter:  (X,WT) →  mo.matmul → %c_new → consumer\n                              ↑\n                    replaceAllUsesWith",
    "The shape remains the same. c_old and c_new are different IR results with different defining operations. Reconnecting uses edits the graph; it does not copy the output matrix."),
    "map": note("Use the registered adapter's operand contracts", [
        ["operation", "mo.matmul"], ["adapter", "MatmulGPU"], ["a / b", "plain InputTensor"],
        ["c", "_FusedComputeOutputTensor"],
    ], "mo.matmul(X,W)\n       │ registered signature\n       ▼\nmap.iter.opaque\n  inputs  → tensor access\n  output  → optional epilogue accessor\n  call    → MatmulGPU.execute",
    "Input and output fusion permissions come from the adapter's argument types. This adapter supports output accessors while its A/B inputs are plain tensors."),
    "fusion": note("Fuse only where the operand contracts permit", [
        ["illustrated route", "standalone QKV output"], ["has_epilogue_fusion", "False for this worked launch"],
        ["other branches", "retained in the complete source"],
    ], "producer → matmul → optional output consumer\n                    │ eligible fusion\n                    ▼\n               output accessor body",
    "Fusion changes the generated accessor/epilogue body when eligible. The source reader preserves the pass and the adapter branches, while the numeric example follows the direct output route."),
    "mogg": note("Turn accessor regions into typed implementation calls", [
        ["callee", "MatmulGPU.execute specialization"], ["operands", "output/input views, dimensions, context"],
        ["Python object passed", "none"],
    ], "MAP region + kernel signature\n           │ lower / conform\n           ▼\nMOGG routine\n  tensor views + shape values + context\n           │\n           └→ typed Mojo call",
    "The compiler forms the lower-level call representation and matches its operands to the registered Mojo signature. The Python AttentionWithRope and StackedLinear objects remain graph builders."),
    "buffers": note("Plan output storage and execution dependencies", [
        ["C extent", "[512,12288]"], ["C payload", "512 × 12288 × 2 = 12 MiB"],
        ["A payload", "4 MiB"], ["Wstack payload", "96 MiB"],
    ], "A ready ───┐\nW ready ───┼→ matmul routine → C ready → consumer\nC storage ─┘\n\nC: 12 MiB global buffer\nshared: 64 KiB / launched block",
    "The compiler creates buffer/dependency operations; the runtime performs the resulting allocations or reuses planned storage. The matmul adapter receives an output view into the supplied C buffer."),
    "codegen": note("Generate and compile executable routines", [
        ["input", "lowered routine and buffer program"], ["output", "compiled host/device code"],
        ["kernel specialization", "dtype, layouts, target, tile configuration"],
    ], "lowered IR\n   │ EmitMojo\n   ▼\ngenerated Mojo implementation\n   │ JIT compilation\n   ▼\ncompiled entry points\n   │ later model.execute\n   ▼\nlaunch + GPU work",
    "The complete compiler sources are available here. These notes identify the compile/runtime boundary; they do not claim a measured launch from a model run."),
    "adapter": note("The runtime supplies C, A, B and context", [
        ["c", "writable C[512,12288]"], ["a", "read-only X[512,4096]"], ["b", "stored Wstack[12288,4096]"],
        ["transpose_b / packed_b", "True / False"], ["has_epilogue_fusion", "False in this worked route"],
    ], "compiled caller\n    │ c, a, b, ctx\n    ▼\nMatmulGPU.execute\n    │ plain-output branch\n    ▼\nmatmul(c.to_tile_tensor(),\n       a.to_tile_tensor(), b.to_tile_tensor(), ctx)",
    "The complete adapter includes direct output, store-epilogue and compute-epilogue branches. The worked values follow the direct-output branch."),
    "views": note("Re-express the existing buffer as a TileTensor", [
        ["data pointer", "same buffer"], ["metadata", "rank, dimensions, strides, dtype"],
        ["new payload copy", "none from constructing the view"],
    ], "InputTensor / OutputTensor\n  pointer + shape + strides\n             │ to_tile_tensor\n             ▼\nTileTensor\n  same values, layout-aware access",
    "This conversion gives the linalg implementation a tensor view. It does not allocate another full activation or weight matrix."),
    "dispatch": note("Choose the implementation before launching it", [
        ["M / N / K", "512 / 12288 / 4096"], ["dtype", "BF16 operands and output"],
        ["target", "A100 / SM80 example"], ["selected lesson tile", "128 × 128 × 32; four stages"],
    ], "_matmul_impl\n  └→ _matmul_gpu\n     └→ _matmul_gpu_impl\n        ├─ A100 tuning lookup\n        └─ generic config selection if needed\n                   ↓\n             selected GEMM launch",
    "All guards and other hardware/vendor branches are retained in the full dispatcher. The lesson assumes its stated generic configuration; actual MAX dispatch may choose another one."),
    "config-choice": note("Try the lookup, then score the generic candidates", [
        ["M,N,K", "512,12288,4096"], ["A100 SM record", "108"],
        ["table in this source snapshot", "empty; lookup returns num_pipeline_stages=0"],
        ["first lookup key", "16_12288_4096"],
        ["generic result for these inputs", "BM=128, BN=128, BK=32, stages=4, p=1"],
    ], "A100 table match?\n├─ yes → table configuration\n└─ no  → candidate scoring\n          output tiles → waves → work estimate\n                    ↓\n              chosen configuration",
    "get_dispatch_table returns an empty dictionary in the checked snapshot. The first missing key produces a zero-stage sentinel; the dispatcher's exception exits the Ms loop. The expanded tree then evaluates the generic selector with the stated A100/BF16 inputs."),
    "tensor-core-gate": note("use_tensor_core enables this guarded generic route", [
        ["caller", "_matmul_impl passes use_tensor_core=True"],
        ["compile-time guards", "BF16 supported; accelerator; non-Apple; static N/K"],
        ["runtime guards", "M>1, N%128=0, K%32=0, K≥128"],
        ["QKV example", "All these checks pass"],
    ], "_matmul_impl\n  └→ _matmul_gpu[use_tensor_core=True]\n     └→ _matmul_gpu_impl\n        ├─ earlier vendor / target routes\n        └─ generic gate: flag + types + shapes\n           └→ lookup → score → launch → warp MMA",
    "The flag is a compile-time permission for this generic multistage branch. It is not a GPU thread count. Setting it False skips this gate; earlier specialized dispatch and later vendor fallback have their own checks."),
    "config-candidates": note("Read BM, BN and BK as three different extents", [
        ["A: block tile / stages", "128×128×32 / 4"],
        ["B: block tile / stages", "64×256×32 / 4"],
        ["C: block tile / stages", "128×256×64 / 3"],
        ["BF16 BK base", "32; C uses 2×32"],
        ["candidate names", "BN×BM; the stored tuple is BM,BN,BK"],
    ], "A chunk: BM×BK       B logical chunk: BK×BN\n┌──────────┐          ┌───────────────────┐\n│          │    ×     │                   │\n└──────────┘          └───────────────────┘\n                    ↓ add contributions\n             output tile: BM×BN\n\nadvance by BK through all K input features",
    "The source lists three candidate block shapes. Each candidate covers an output rectangle and processes the input-feature dimension in chunks. The selector compares these choices using capacity and workload estimates."),
    "config-shared": note("Shared memory is reusable input staging for one block", [
        ["candidate A: A + B stages", "32768 + 32768 = 65536 bytes = 64 KiB"],
        ["candidate B: input stages", "4×(64×32 + 256×32)×2 = 80 KiB"],
        ["candidate C: input stages", "3×(128×64 + 256×64)×2 = 144 KiB"],
        ["A100 record capacity", "164 KiB per SM"],
        ["slice_k", "1 warp K partition inside each block"],
    ], "global X and Wstack buffers\n       │ selected chunks\n       ▼\none block's shared memory, candidate A\n  A0 A1 A2 A3 : 32 KiB\n  B0 B1 B2 B3 : 32 KiB\n       │ consume, then reuse slots\n       ▼\nwarp register accumulators → output staging → C",
    "The helper returns the maximum of input staging, output staging and within-block reduction storage because these uses can reuse storage. Input staging dominates these three candidates. This fit check does not measure how many blocks are actually resident."),
    "config-score": note("A wins because later equal scores do not replace it", [
        ["A, p=1", "4 waves; score 268435456 → select"],
        ["B, p=1", "4 waves; score 268435456 → tie, keep A"],
        ["C, p=1", "skip: three stages without split-K"],
        ["C, p=2", "4 waves; score 268435456 → tie, keep A"],
        ["C, p=3 / p=4", "6 / 8 waves exceed C's limit of 4"],
        ["C, p=5", "K//5 = 819 < 1024 → break"],
    ], "candidate → shared capacity → permitted p\n                               │\n                 score = BM×BN×(K//p)×waves\n                               │\n                 waves ≤ 2×base_waves?\n                               │\n             lower score, or same score/fewer waves?\n                               │\n                      update best_config\n\nresult: candidate A, p=1",
    "This is a source-derived evaluation for M=512, N=12288, K=4096 and the A100 target record. It estimates work while assuming one block per SM; it neither runs candidate kernels nor reports measured occupancy or timing."),
    "config-handoff": note("Compile-time config selects code; runtime config supplies launch values", [
        ["config in [...]", "kernels.ampere_128x128_4"],
        ["runtime_config in (...)", "best_config from select_config"],
        ["tile / warp / stages", "(128,128,32) / (64,64,32) / 4"],
        ["num_k_partitions", "1 for this example; passed at runtime"],
        ["tensor arguments", "the same c, a and b buffer views"],
    ], "best_config\n  │ compare tile + stages against compiled choices\n  ▼\n_multistage_gemm_runtime[chosen_config](best_config)\n  │ forwards c,a,b, runtime_config, ctx\n  ▼\nmultistage_gemm[config](...)\n  ▼\n_multistage_gemm_runtime_impl\n  │ p=1 → direct output\n  ▼\nenqueue selected kernel with derived launch dimensions",
    "MatmulConfig.__eq__ compares dtype/transpose types, the block tile and stage count. It does not compare the split-K count. The dispatcher selects a matching compiled tile kernel and forwards the chosen partition count through runtime_config."),
    "launch-math": note("Calculate the grid and block from the chosen tiles", [
        ["row tiles", "ceil(512/128) = 4"], ["column tiles", "ceil(12288/128) = 96"],
        ["grid_dim", "(96,4,1) = 384 blocks"], ["block_dim", "((128/64)×(128/64)×32,1,1) = (128,1,1)"],
        ["shared_mem_bytes", "4 × (128×32 + 128×32) × 2 = 65536"],
    ], "C[512,12288]\n  ↓ split into 128×128 rectangles\n4 rows × 96 columns = 384 blocks\n\none block: 2×2 warp tiles\n           4 warps × 32 = 128 threads",
    "The grid covers the output matrix. The block thread count comes from the warp tiles. The shared-memory request is per block and reuses four input-stage pairs."),
    "launch": note("Select the plain kernel and enqueue one grid", [
        ["num_k_partitions", "1"], ["has_epilogue_fn / has_compute_fn", "False / False"],
        ["kernel", "multistage_gemm_kernel"], ["grid / block", "(96,4,1) / (128,1,1)"],
        ["shared per block", "65536 bytes"],
    ], "host: c, a, b, runtime_config\n             │ specialize kernel\n             ▼\nctx.enqueue_function[kernel](...)\n             │ launch grid\n             ▼\nGPU: 384 independent output tiles",
    "The runtime function preserves its split-K and fusion branches. With the example's flags it submits the direct kernel. Buffer contents remain in their device allocations."),
    "enqueue": note("Submission and GPU completion are separate events", [
        ["arguments", "tensor views c, a, b"], ["launch grid", "384 blocks"],
        ["threads per block", "128"], ["shared request", "64 KiB per block"],
    ], "HOST                    GPU\nenqueue(kernel,args) ──→ queued kernel\nreturn may occur         │ dependencies ready\n                         ▼\n                    load → MMA → store C\n                         │\n                    consumer dependency",
    "This is the function-specialization enqueue overload used by the lesson's launch. Its source includes argument preparation and submission. Later consumers must respect the execution dependency."),
    "kernel": note("A block computes its own 128 × 128 output rectangle", [
        ["logical block_m / block_n", "0 / 1"], ["C tile", "C[0:128,128:256]"],
        ["warp_y / warp_x", "0 / 0 for the tracked value"], ["tracked output", "Q[5,130] = C[5,130]"],
    ], "C tile: rows 0…127, cols 128…255\n┌──────────────┬──────────────┐\n│ warp 0       │ warp 1       │\n│ C[5,130] ●   │              │\n├──────────────┼──────────────┤\n│ warp 2       │ warp 3       │\n└──────────────┴──────────────┘",
    "The block coordinates in this example are logical coordinates after any block remapping. Each block processes all 4096 input features when split-K is one."),
    "swizzle": note("Map the launched block ID to a logical output tile", [
        ["input", "block_idx and grid_dim"], ["output", "block_idx_swizzle"],
        ["block_m / block_n", "logical row / column tile"], ["tracked logical tile", "(0,1)"],
    ], "physical block_idx (x,y)\n           │ block_swizzle\n           ▼\nlogical (block_n,block_m)\n           │ × (BN,BM)\n           ▼\noutput rectangle",
    "Block swizzling can change which physical block ID handles a rectangle. It preserves output coverage. The watch diagram uses the logical (0,1) tile rather than claiming an unremapped physical ID."),
    "shared": note("One shared allocation per resident block", [
        ["A stages", "4 × 128 × 32 × 2 = 32768 bytes"], ["B stages", "4 × 128 × 32 × 2 = 32768 bytes"],
        ["b_smem", "A shared base + 32768 bytes"], ["per-stage pair", "8192 + 8192 = 16384 bytes"],
    ], "block shared allocation: 64 KiB\n┌───────────────────────────┐\n│ A0 │ A1 │ A2 │ A3 │ 32 KiB\n├───────────────────────────┤\n│ B0 │ B1 │ B2 │ B3 │ 32 KiB\n└───────────────────────────┘\nall 128 threads cooperate on these stages",
    "B's pointer is offset after A's region. Threads share this block allocation. For transpose_b=True the stored B tile has 128 output-feature rows and 32 input-feature columns."),
    "iterator": note("Move through K while reusing four shared slots", [
        ["chunk j", "{{j}}"], ["feature range", "{{k0}}…{{kLast}}"], ["shared slot", "{{j}} mod 4 = {{slot}}"],
        ["A / stored B tile", "128 × 32 values each"],
    ], "global A[:, {{k0}}:{{kEnd}}] ─→ A slot {{slot}}\nglobal W[128:256, {{k0}}:{{kEnd}}] ─→ B slot {{slot}}\n             │ consume operands\n             ▼\nadvance K; wrap shared iterator at its bound",
    "The complete iterator type shows how its pointer, stride and bound advance. A circular shared iterator reuses storage after the previous data is safe to overwrite."),
    "accumulators": note("Zero each thread's accumulator fragments once", [
        ["MMA shape", "16 × 8 × 16"], ["fragments per warp tile", "(64/16) × (64/8) = 32"],
        ["values / fragment / lane", "4 FP32"], ["values / thread", "32 × 4 = 128 FP32"],
        ["initial C[5,130] accumulator", "0"],
    ], "one warp: 64×64 = 4096 output values\n  32 lanes × 128 values/lane = 4096\n\nlane 21 owns a fragment value for C[5,130]\n  accumulator = 0\n  + chunk 0 + chunk 1 + … + chunk 127",
    "The local tile holds logical accumulator values; its size is not a measured final register-allocation report. The same sums persist across K chunks."),
    "pipeline-mma": note("Follow a chunk through the complete pipeline", [
        ["num_iters", "4096/32 = 128"], ["j / shared slot", "{{j}} / {{slot}}"],
        ["MMA halves / chunk", "32/16 = 2"], ["sum before chunk", "{{carried}}"],
    ], "prefetch → wait → load fragments\n                        │\n                        ▼\n              first 16-feature MMA\n              next  16-feature MMA\n                        │\n                    keep sums\n                        └→ next chunk",
    "The source overlaps future copies with current computation. The watch expands the dependencies for one output while showing the entire software-pipelined function."),
    "prefetch": note("Fill three stages before the first computation", [
        ["num_pipeline_stages", "4"], ["initial stage values", "0,1,2"],
        ["initial wait argument", "4 − 2 = 2"], ["shared state", "chunks 0,1,2 issued; slot 3 initially unused"],
    ], "chunk 0 → slot 0 ┐\nchunk 1 → slot 1 ├─ async-copy groups\nchunk 2 → slot 2 ┘\n\nwait for the needed group → barrier\n                 ↓\n             read chunk 0",
    "The prefetch loop runs num_pipeline_stages−1 times. A wait plus the block barrier makes the needed operands usable before fragment loads."),
    "copy": note("Copy the matching A and stored-W chunks", [
        ["j", "{{j}}"], ["A slice", "X[0:128,{{k0}}:{{kEnd}}]"],
        ["stored B slice", "Wstack[128:256,{{k0}}:{{kEnd}}]"], ["copy size", "8 KiB per operand"],
    ], "X[128 rows × 32 features] ─→ A_shared\nW[128 rows × 32 features] ─→ B_shared\n                               │\n                         wait + barrier\n                               │\n                         warp fragments",
    "The copied weight storage is [output feature,k]. The math interprets it as B[k,output feature]. Swizzling changes the shared address mapping to support fragment loads, while preserving the matrix values."),
    "wait": note("Issued copies must become ready before reads", [
        ["commit", "group the current thread's issued async copies"], ["wait", "wait for the required pending-copy groups"],
        ["barrier", "synchronize participating block threads"], ["accumulator", "retained while waiting"],
    ], "issue copies → commit group\n                       │\n                 wait for readiness\n                       │\n                    barrier\n                       ▼\n                read shared operands",
    "The group wait handles asynchronous copy completion. The block barrier makes the cooperative loading phase safe for the block's subsequent readers."),
    "fragments": note("Load the operands for this 16-feature update", [
        ["chunk / half", "{{j}} / {{half}}"], ["k range", "{{halfK}}…{{halfLast}}"],
        ["warp tile", "64 × 64 output values"], ["one MMA", "A[16,16] × B[16,8] + C[16,8]"],
    ], "shared A + shared B\n        │ fragment loads across 32 lanes\n        ▼\nregister operands for k={{halfK}}…{{halfLast}}\n        │ collective matrix operation\n        ▼\nupdated accumulator fragments",
    "Each lane holds part of the operands. One thread does not independently multiply a whole 16×16 tile; the warp collectively supplies the instruction's fragments."),
    "mma": note("Update the same output accumulator", [
        ["tracked output", "Q[5,130]"], ["k range", "{{halfK}}…{{halfLast}}"],
        ["acc before", "{{previous}}"], ["16-product contribution", "{{delta}}"], ["acc after", "{{acc}}"],
    ], "X[5,k] × Wstack[130,k]\n       k={{halfK}}…{{halfLast}}\n                │ sum products\n                ▼\nacc = {{previous}} + {{delta}} = {{acc}}\n\n4×8 MMA fragments cover the warp tile",
    "The scalar sum explains one output. TensorCore.mma loops over the fragment grid and invokes collective matrix instructions to update many outputs together."),
    "mma-intrinsic": note("Reach the NVIDIA matrix instruction", [
        ["input types", "BF16 / BF16"], ["accumulator", "FP32"], ["shape for this route", "m16n8k16"],
        ["participation", "all 32 lanes in the warp"], ["watched contribution", "{{previous}} + {{delta}} = {{acc}}"],
    ], "TensorCore.mma\n   └→ max.gpu.compute.mma\n      └→ _mma_nvidia\n         matrix multiply + accumulate\n           D = A × B + C",
    "The full intrinsic source retains all dtype and architecture branches. The BF16 example follows the NVIDIA path and uses the accumulator as the C operand of the next update."),
    "keep": note("Keep the sum; add the next K chunk", [
        ["j", "{{j}}"], ["earlier chunks", "{{carried}}"], ["this full chunk", "{{chunkSum}}"],
        ["after full chunk", "{{chunkAcc}}"], ["after all 128 chunks", "{{final}}"],
    ], "acc starts at 0\n   + chunk 0\n   + chunk 1\n   …\n   + chunk {{j}} → {{chunkAcc}}\n   …\n   + chunk 127 → {{final}}\n\nsame output coordinate throughout",
    "Blocks own separate output rectangles. K contributions are added to the same per-output accumulator inside its owning block; different output tiles are not summed together."),
    "round": note("Convert completed FP32 sums to BF16 output staging", [
        ["completed K", "4096"], ["FP32 Q[5,130]", "{{final}}"], ["BF16 Q[5,130]", "{{rounded}}"],
        ["output staging", "128 × 128 × 2 = 32 KiB"], ["storage", "reuses the block's input shared allocation"],
    ], "lane 21 accumulator\n   FP32 {{final}}\n         │ cast / rearrange\n         ▼\nBF16 shared staging: {{rounded}}\n         │ block barrier\n         ▼\nthreads perform wider global stores",
    "For the dense fixture 15300 rounds to 15296 in BF16. For the sparse fixture 7.5 is exactly representable. Output staging allows a different thread to perform the final store."),
    "output-barrier": note("Make the staged output ready for its storing threads", [
        ["accumulator owner", "warp 0, lane 21"], ["example store owner", "warp 0, lane 8"],
        ["shared value", "BF16 {{rounded}}"], ["global C", "not written by this barrier"],
    ], "accumulator lanes → shared output\n                          │\n                       barrier\n                          │\n                     store lanes\n                          ▼\n                       global C",
    "The barrier synchronizes the block before the output-copy phase reads the shared staging. It does not itself store C."),
    "store": note("Write the block's completed output tile", [
        ["destination", "C[0:128,128:256]"], ["values per block", "16384 BF16"],
        ["bytes per block", "32768"], ["watched store", "C[5,130] = {{rounded}}"],
    ], "shared BF16 tile\n       │ wide global stores\n       ▼\nC[0:128,128:256]\n       ● C[5,130] = {{rounded}}\n\nother blocks fill other rectangles",
    "The complete copy function includes layout and bounds handling. The example uses a full tile and the eight-value store mapping shown in section 04a."),
    "handoff": note("The next operation consumes the completed QKV output", [
        ["qkv", "[512,12288]"], ["Q / K / V columns", "0:4096 / 4096:8192 / 8192:12288"],
        ["tracked Q before RoPE", "Q[5,130] = {{rounded}}"], ["head view", "[512,32,128]; feature 130 → head 1, channel 2"],
    ], "C = [ Q | K | V ]\n      │   │   └────────→ KV cache\n      │   └→ RoPE ─────→ KV cache\n      └────→ RoPE ─────→ attention\n\nread after the producer dependency",
    "AttentionWithRope records this consumer while tracing; compiled execution later reads C after the required dependency. RoPE can change the tracked Q value, so the number shown is the pre-RoPE value."),
}
