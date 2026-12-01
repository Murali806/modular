"""Llama-specific source routes within the reusable production package set.

Each row names one complete source file, its package owner and a literal anchor.
Device alternatives remain separate from the ordinary unquantized graph route.
"""
import html
import json
import re


def F(alias, path, needle, package, purpose, branch='shared'):
    return dict(alias=alias, path=path, needle=needle, package=package,
                purpose=purpose, branch=branch)


K = 'max/kernels/src/'
P = 'max/python/max/'
M = 'max/mojo/max/'

GROUPS = [
    ('graph-files', 'Python graph construction', [
        F('llama', P+'pipelines/architectures/llama3/llama3.py', 'class Llama3(', None, 'Builds the 32-layer Llama module, chooses attention/MLP classes and constructs embedding, norm and output head.'),
        F('config', P+'pipelines/architectures/llama3/model_config.py', 'self.stacked_qkv =', None, 'Derives dimensions, dtype, norm, weight tying and stacked-weight flags from resolved config and checkpoint names.'),
        F('llama_embedding', P+'nn/embedding.py', 'result = ops.gather(weight, indices, axis=0)', None, 'Turns token IDs into embedding rows; emits dequantization only when the embedding weight has an encoding.'),
        F('llama_stacked', P+'nn/stacked_linear.py', 'class StackedLinear(', None, 'Concatenates separate Q/K/V weights or uses one checkpoint-stacked tensor, then emits one linear projection.'),
        F('linear', P+'nn/linear.py', 'def linear(', None, 'Emits ordinary or encoded linear projections and the gate/up/down MLP graph.'),
        F('norm', P+'nn/norm/rms_norm.py', 'class RMSNorm(', None, 'Emits the RMSNorm graph operation with learned gamma, epsilon and casting policy.'),
        F('attention', P+'nn/attention/attention_with_rope.py', 'qkv = self.qkv_proj(x)', None, 'Connects QKV projection, fused RoPE/split/store, paged attention and output projection.'),
        F('kernels', P+'nn/kernels.py', 'def rope_split_store_ragged(', None, 'Validates custom-operation shapes/dtypes and emits names, parameters, mutable cache operands and decode metadata.'),
        F('transformer', P+'nn/transformer/transformer.py', 'def logits_postprocess(', None, 'Runs the decoder blocks and selects last rows before final norm/head, with optional additional logits.'),
        F('sampler', P+'pipelines/sampling/sampling.py', 'class TopKSampler(', None, 'Builds a separately compiled sampling graph with policy tensors, optional penalties and token outputs.'),
    ]),
    ('wrapper-files', 'Graph-operation registration and ABI', [
        F('reg_gather_scatter', K+'graph_compiler/builtin_kernels/gather_scatter.mojo', '@extensibility.register("mo.gather")', 'builtin_kernels', 'Registers gather plus concat/split/slice/reshape/index wrappers used around embeddings, weights and logits.'),
        F('reg_linalg', K+'graph_compiler/builtin_kernels/linalg.mojo', 'struct MatmulGPU', 'builtin_kernels', 'Registers CPU/GPU matrix multiplication and passes layout, transpose, target and fused output functions to linalg.'),
        F('reg_reductions', K+'graph_compiler/builtin_kernels/reductions.mojo', 'struct ReduceRMSNorm', 'builtin_kernels', 'Binds mo.reduce.rms_norm to rowwise_normalization.rms_norm and supplies static or dynamic row width.'),
        F('reg_rowwise_normalization', K+'graph_compiler/builtin_kernels/rowwise_normalization.mojo', 'def rms_norm[', 'builtin_kernels', 'Computes sum of squares, inverse RMS and gamma scaling through the shared rowwise reduction/map API.'),
        F('llama_monoids', K+'graph_compiler/builtin_kernels/monoids.mojo', 'struct ReduceSum[', 'builtin_kernels', 'Defines reduction state and combine operations, including the sum used for RMSNorm statistics.'),
        F('reg_elementwise', K+'graph_compiler/builtin_kernels/elementwise.mojo', '@extensibility.register("mo.silu")', 'builtin_kernels', 'Registers scalar/SIMD SiLU, multiply, add and casts, which the compiler can compose into fused tensor functions.'),
        F('reg_attention', K+'graph_compiler/builtin_kernels/attention.mojo', 'struct Struct_mha_ragged_paged_scalar_args', 'builtin_kernels', 'Registers the paged ragged MHA ABI and alternative cache-aware QKV wrappers.'),
        F('reg_kernels', K+'graph_compiler/builtin_kernels/kernels.mojo', 'def _execute_mha_ragged_paged_scalar_args[', 'builtin_kernels', 'Adapts flat cache/dispatch operands to typed views; also registers RoPE/split/store and fused token sampling.'),
        F('registration_api', K+'graph_compiler/extensibility/decorators.mojo', 'def register(', 'extensibility', 'Defines graph-kernel registration, operation names and device type/api/arch/model matching.'),
        F('llama_tensor_abi', K+'graph_compiler/extensibility/tensor_arg_traits.mojo', 'trait MutableInput:', 'extensibility', 'Defines input/output/mutable/fused and tensor load/store contracts used by cache writes and projection wrappers.'),
        F('llama_elementwise_abi', K+'graph_compiler/extensibility/operation_traits.mojo', 'trait ElementwiseBinaryOp:', 'extensibility', 'Defines scalar/SIMD elementwise operation interfaces that graph fusion composes with tensor access.'),
        F('llama_tile_adapter', K+'graph_compiler/extensibility/tile_tensor_adapters.mojo', 'def to_tile_tensor[', 'extensibility', 'Adapts the graph tensor ABI to TileTensor views passed into numerical package functions.'),
    ]),
    ('row-files', 'Embedding, tensor movement and row math', [
        F('llama_gather', K+'nn/gather_scatter.mojo', 'def gather[', 'nn', 'Loads the row or element selected by each index and maps that work to CPU SIMD or GPU elementwise execution.'),
        F('llama_concat', K+'nn/concat.mojo', 'def concat[', 'nn', 'Copies or fuses concatenated regions; QKV and gate/up weight concatenation may be folded or initialized earlier.'),
        F('llama_split', K+'nn/split.mojo', 'def split[', 'nn', 'Implements split-region access for graph tensor partitions, including stacked gate/up outputs.'),
        F('llama_reshape', K+'nn/reshape.mojo', 'def reshape[', 'nn', 'Returns a new contiguous-shape view sharing the input buffer; its caller must satisfy the contiguous-input contract.'),
        F('llama_slice', K+'nn/slice.mojo', 'def slice_as_view[', 'nn', 'Provides slice views/copies for offsets, row selection and tensor subregions.'),
        F('llama_activations', K+'nn/activations.mojo', 'def silu[', 'nn', 'Implements SiLU as x/(1+exp(-x)) on SIMD values for the FFN gate.'),
        F('llama_rowwise', K+'algorithm/rowwise.mojo', 'struct Row[', 'algorithm', 'Defines row caching, reduce/map phases and target dispatch for normalization and other row operations.'),
        F('llama_row_types', K+'algorithm/rowwise_types.mojo', 'struct RowCoord[', 'algorithm', 'Defines row coordinates, context parameters and body contracts shared by CPU/GPU row launches.'),
        F('llama_reduce_op', K+'algorithm/reduce_op.mojo', 'trait ReduceOp', 'algorithm', 'Defines associative reduction state/reducer interfaces so row phases share a consistent combine contract.'),
        F('llama_row_cpu', K+'algorithm/cpu/rowwise.mojo', 'def launch[', 'algorithm', 'Runs row bodies using CPU SIMD walks and parallel work scheduling.', 'CPU'),
        F('llama_row_gpu', K+'algorithm/gpu/rowwise.mojo', 'def launch[', 'algorithm', 'Chooses warp, block, tiled or split-K row launch geometry and combines GPU reduction state.', 'GPU'),
    ]),
    ('projection-files', 'Projection implementation and packing', [
        F('llama_matmul', K+'linalg/matmul/__init__.mojo', 'def _matmul_impl[', 'linalg', 'Routes TileTensor matmul to GPU dispatch or CPU matmul while preserving optional epilogue/compute functions.'),
        F('llama_matmul_gpu', K+'linalg/matmul/gpu/__init__.mojo', 'def _matmul_gpu_impl[', 'linalg', 'Selects matmul, GEMV or vendor fallback using architecture, dtype, M/N/K and fusion capabilities.', 'GPU'),
        F('llama_matmul_cpu', K+'linalg/matmul/cpu/__init__.mojo', 'from .impl import matmul', 'linalg', 'Exports the CPU TileTensor matmul entry points and output-fusion overloads from impl.mojo.', 'CPU'),
        F('llama_matmul_cpu_impl', K+'linalg/matmul/cpu/impl.mojo', 'def _matmul_cpu_dispatch[', 'linalg', 'Chooses CPU SIMD/tiled kernels, accumulation scratch, packing and applicable small-M/GEMV paths.', 'CPU'),
        F('llama_gemv', K+'linalg/gemv.mojo', 'def gemv_gpu[', 'linalg', 'Computes matrix-vector or supported small-batch projections, important for one-row decode when selected.'),
        F('llama_packing', K+'linalg/packing.mojo', 'def _pack_b_ndbuffer_impl[', 'linalg', 'Packs CPU projection weights into the layout expected by matmul; allocation/placement happens outside package precompile.', 'CPU packing'),
        F('llama_linalg_utils', K+'linalg/utils.mojo', 'comptime ElementwiseEpilogueFn =', 'linalg', 'Defines matmul shapes, tiling utilities and the epilogue/compute function contracts used for fusion.'),
    ]),
    ('cache-files', 'RoPE, paged KV and cached attention', [
        F('rope_kernel', K+'nn/rope_split_store.mojo', 'def rope_split_store_paged_ragged[', 'nn', 'Splits projected Q/K/V, rotates Q/K and stores new K/V into the selected layer and physical cache pages.'),
        F('llama_fused_rope', K+'nn/fused_qk_rope.mojo', 'def rope_value[', 'nn', 'Supplies paired rotary arithmetic and cache-aware Q/K rotation helpers.'),
        F('llama_rope_math', K+'nn/rope.mojo', 'def get_safetensors_idx', 'nn', 'Defines rotary pair/index conventions and numerical RoPE helpers, including safetensors ordering.'),
        F('llama_ragged_utils', K+'nn/_ragged_utils.mojo', 'def get_batch_from_row_offsets(', 'nn', 'Maps a flat token-row index to its request using input_row_offsets.'),
        F('kv_types', K+'kv_cache/types.mojo', 'struct PagedKVCacheCollection[', 'kv_cache', 'Defines cache collection/per-layer K/V views, page lookup, token/head/depth indexing and tile access.'),
        F('ragged_kernel', K+'nn/kv_cache_ragged.mojo', 'def generic_flash_attention_kv_cache_ragged[', 'nn', 'Constructs layer K/V views, dispatches the causal mask and routes cached ragged attention to CPU or GPU.'),
        F('mha', K+'nn/attention/gpu/mha.mojo', 'def flash_attention_dispatch[', 'nn', 'Dispatches fused GPU QK-softmax-PV prefill/decode and contains generic flash/split-K/fallback implementations.', 'GPU'),
        F('llama_mha_cpu', K+'nn/attention/cpu/mha.mojo', 'def flash_attention_kv_cache[', 'nn', 'Executes CPU attention against the paged K/V view using row offsets, masking and tiled contractions.', 'CPU'),
        F('llama_mask', K+'nn/attention/mha_mask.mojo', 'trait MHAMask', 'nn', 'Defines causal/other mask contracts and tile boundaries so unavailable or future keys contribute no probability.'),
        F('llama_operand', K+'nn/attention/mha_operand.mojo', 'trait MHAOperand', 'nn', 'Defines attention tile operand access for dense/paged K/V and physical-memory tile loading.'),
        F('llama_mha_utils', K+'nn/attention/mha_utils.mojo', 'def dispatch_mask[', 'nn', 'Selects mask objects and supplies shared attention configuration/tile utilities.'),
        F('llama_decode_partitions', K+'nn/attention/gpu/mha_decode_partition_heuristic.mojo', 'def mha_decoding_num_partitions(', 'nn', 'Computes applicable decode partition counts from query/cache lengths and device parallelism.', 'GPU decode'),
        F('llama_softmax', K+'nn/softmax.mojo', 'def ', 'nn', 'Supplies stable softmax helpers used inside attention; the fused path does not require a separate full score tensor.'),
    ]),
    ('sampling-files', 'Sampling after the decoder', [
        F('llama_topk', K+'nn/topk.mojo', 'def fused_token_sampling_gpu[', 'nn', 'Dispatches CPU top-k sampling or the GPU fused top-k/top-p/min-p/temperature sampler.'),
        F('llama_topk_fi', K+'nn/sampling/topk_fi.mojo', 'def topk_topp_sampling_from_prob[', 'nn', 'Implements packed value/index top-k/top-p rejection sampling, fusing temperature/softmax/min-p when reading logits.', 'GPU sampling'),
        F('llama_sampling_coop', K+'nn/sampling/coop_row.mojo', 'def coop_row_words(', 'nn', 'Defines cooperative row workspace and cross-block reductions so sampling blocks agree on cutoff statistics.', 'cooperative sampling gate'),
        F('llama_sampling', K+'nn/sampling/sampling.mojo', 'def apply_penalties_to_logits[', 'nn', 'Applies configured repetition/frequency/presence penalties and updates mutable per-token frequency state.', 'penalties enabled'),
        F('llama_sampling_exports', K+'nn/sampling/__init__.mojo', 'def topk_topp_sampling_from_prob[', 'nn', 'Dispatches the ordinary logits sampler to topk_fi; distribution-emitting paths can select SM90+ cluster helpers.'),
        F('llama_normalization', K+'nn/normalization.mojo', 'def ', 'nn', 'Provides legacy normalization/softmax helpers imported by the CPU top-k implementation; decoder RMSNorm uses rowwise_normalization.'),
    ]),
    ('support-files', 'Tensor, allocation, AsyncRT and device support', [
        F('reg_primitives', K+'graph_compiler/builtin_primitives/primitives.mojo', 'def mgp_buffer_alloc(', 'builtin_primitives', 'Registers buffer allocation/view/copy/readiness primitives surrounding the numerical kernels.'),
        F('llama_buffer_plan', K+'graph_compiler/builtin_primitives/buffer_plan.mojo', 'struct BufferPlanState[', 'builtin_primitives', 'Implements buffer-plan state, alignment and reusable/shareable memory block bookkeeping.'),
        F('llama_tile_tensor', K+'layout/tile_tensor.mojo', 'struct TileTensor[', 'layout', 'Represents typed tensor views with layout, mutability, address space and engine; does not own checkpoint weights.'),
        F('llama_tile_layout', K+'layout/tile_layout.mojo', 'struct Layout[', 'layout', 'Describes logical shape/strides and coordinate-to-element mappings used by matrix and KV tiles.'),
        F('llama_layout_coord', K+'layout/coord.mojo', 'from std.utils.coord import (', 'layout', 'Re-exports standard-library static/dynamic coordinates for indexing, rowwise and kernel ABI code.'),
        F('llama_functional', M+'algorithm/functional.mojo', 'def elementwise[', 'max_mojo', 'Dispatches general elementwise bodies to CPU/GPU backends for gather, movement and unfused tensor math.'),
        F('llama_elementwise_cpu', M+'algorithm/backend/cpu/elementwise.mojo', 'def ', 'max_mojo', 'Implements CPU SIMD elementwise traversal and target-specific parallel mapping.', 'CPU'),
        F('llama_elementwise_gpu', M+'algorithm/backend/gpu/elementwise.mojo', 'def ', 'max_mojo', 'Maps elementwise coordinates to GPU threads and enqueues the resulting device kernel.', 'GPU'),
        F('llama_device_context', M+'gpu/host/_legacy/device_context.mojo', 'struct DeviceContext', 'max_mojo', 'Provides target-aware buffer creation, kernel loading/enqueue and device synchronization through driver bindings.'),
        F('llama_async_value', M+'runtime/async_value.mojo', 'struct AnyAsyncValueRef(', 'max_mojo', 'Wraps native AsyncValue references for ready/error state, ownership and continuation-compatible runtime values.'),
        F('llama_asyncrt', M+'runtime/asyncrt.mojo', 'def parallelism_level(', 'max_mojo', 'Queries native CPU runtime parallelism and maps device IDs to tracing/task identities; it is not the entire AsyncRT scheduler.'),
        F('llama_weights_registry', K+'weights_registry/weights_registry.mojo', 'struct WeightsRegistry(', 'weights_registry', 'Exposes named runtime tensor lookup for graph/module initialization with actual weights.'),
    ]),
]

DEVICE_GROUPS = [
    ('gpu-projections', 'Selectable GPU projection files', [
        F('llama_gemm_multistage', K+'linalg/matmul/gpu/_multistage_gemm_gpu.mojo', 'def multistage_mma[', 'linalg', 'Implements tiled matrix loading and pipelined tensor-core/MMA work for generic multistage GEMM.', 'compatible GPU shapes'),
        F('llama_gemm_sm80', K+'linalg/matmul/gpu/sm80/dispatch.mojo', 'def create_matmul_configs_ampere[', 'linalg', 'Supplies Ampere tuning/config choices consumed by the generic multistage matmul dispatch.', 'A100 matching shapes'),
        F('llama_gemm_sm90_dispatch', K+'linalg/matmul/gpu/sm90/dispatch.mojo', 'def matmul_dispatch_sm90[', 'linalg', 'Chooses Hopper matmul configuration and reports whether that optimized route accepted the operands.', 'H100 supported shapes'),
        F('llama_gemm_sm90', K+'linalg/matmul/gpu/sm90/matmul_kernels.mojo', 'struct HopperMatmulSM90Kernel[', 'linalg', 'Runs Hopper producer/consumer GEMM with TMA loads and WGMMA matrix operations.', 'Hopper dispatch accepted'),
        F('llama_gemm_sm100_dispatch', K+'linalg/matmul/gpu/sm100_structured/default/dispatch.mojo', 'def matmul_dispatch_sm100[', 'linalg', 'Selects Blackwell BF16/FP8 default matmul tiles, schedules and compatible output-fusion routes.', 'Blackwell target'),
        F('llama_gemm_sm100', K+'linalg/matmul/gpu/sm100_structured/default/matmul.mojo', 'def matmul_sm100_fallback[', 'linalg', 'Launches SM100 matmul bodies and the default fallback configuration.', 'Blackwell target'),
        F('llama_gemm_sm100_body', K+'linalg/matmul/gpu/sm100_structured/default/matmul_kernels.mojo', 'struct BlackwellMatmulSM100Kernel[', 'linalg', 'Defines Blackwell shared-memory state and warp-specialized matmul/split-K kernel bodies.', 'Blackwell dispatch accepted'),
        F('llama_gemm_amd_exports', K+'linalg/matmul/gpu/amd/__init__.mojo', 'from ', 'linalg', 'Exports AMD structured, four-wave and split-K matmul launchers to the common GPU dispatcher.', 'AMD target'),
        F('llama_gemm_amd', K+'linalg/matmul/gpu/amd/amd_matmul.mojo', 'struct AMDMatmul[', 'linalg', 'Runs structured AMD tiled matmul with register tile loading, shared-memory staging and MFMA.', 'supported AMD shapes'),
        F('llama_gemm_amd_four', K+'linalg/matmul/gpu/amd/amd_4wave_matmul.mojo', 'def structured_4wave_matmul[', 'linalg', 'Runs the MI355X four-wave matmul pipeline and optional split-K routes selected for compatible shapes.', 'gfx950 shape gate'),
        F('llama_gemm_apple_exports', K+'linalg/matmul/gpu/apple/__init__.mojo', 'from ', 'linalg', 'Exports Apple simdgroup matmul kernels used by the GPU dispatcher.', 'Apple GPU'),
        F('llama_gemm_apple', K+'linalg/matmul/gpu/apple/matmul_kernel.mojo', 'def enqueue_apple_matmul[', 'linalg', 'Launches Apple GPU tiled matrix multiplication with its target-specific layout and precision gates.', 'Apple supported shape/dtype'),
        F('llama_gemv_apple', K+'linalg/matmul/gpu/apple/gemv.mojo', 'def enqueue_apple_gemv[', 'linalg', 'Launches Apple matrix-vector/small-batch kernels when the projection dispatch accepts those dimensions.', 'Apple small M'),
        F('llama_vendor_matmul', K+'linalg/matmul/vendor/matmul.mojo', 'from .blas import matmul as vendor_matmul', 'linalg', 'Adapts TileTensor operands to vendor BLAS and performs a separate output pass when the epilogue requires it.', 'vendor route enabled'),
        F('llama_vendor_blas', K+'linalg/matmul/vendor/blas.mojo', 'def matmul[', 'linalg', 'Calls the target vendor BLAS bindings with dtype, transpose, scale and output-layout parameters.', 'vendor route enabled'),
    ]),
    ('gpu-attention', 'Selectable GPU attention files', [
        F('llama_attn_sm90', K+'nn/attention/gpu/nvidia/sm90/mha.mojo', 'def mha_sm90_dispatch[', 'nn', 'Selects and launches Hopper FlashAttention with paged operands, causal mask and TMA/WGMMA staging.', 'H100 prefill/algorithm gate'),
        F('llama_attn_sm90_config', K+'nn/attention/gpu/nvidia/sm90/attention.mojo', 'def produce[', 'nn', 'Provides Hopper Q/K/V producer staging, mask application and output tile movement for the SM90 kernel.', 'Hopper attention'),
        F('llama_attn_sm100_dispatch', K+'nn/attention/gpu/nvidia/sm100/dispatch.mojo', 'def mha_sm100_dispatch[', 'nn', 'Selects Blackwell FA4 tiles/partitions, allocates needed workspace and enqueues the two-query attention route.', 'SM100 mask/dtype gate'),
        F('llama_attn_sm100', K+'nn/attention/gpu/nvidia/sm100/kernel.mojo', 'struct SM100MHA2Q[', 'nn', 'Coordinates warp roles and barriers for Blackwell two-query fused QK-softmax-PV attention.', 'SM100 FA4'),
        F('llama_attn_sm100_config', K+'nn/attention/gpu/nvidia/sm100/attention.mojo', 'struct FA4Config[', 'nn', 'Defines the FA4 tile, warp-role and shared-memory configuration contracts.', 'SM100 FA4'),
        F('llama_attn_sm100_load', K+'nn/attention/gpu/nvidia/sm100/load_warp.mojo', 'def fa4_load[', 'nn', 'Loads query and paged K/V tiles with TMA and signals the ready stages to consumer warps.', 'SM100 FA4'),
        F('llama_attn_sm100_mma', K+'nn/attention/gpu/nvidia/sm100/mma_warp.mojo', 'def fa4_mma[', 'nn', 'Performs the QK and probability-times-V matrix operations for each FA4 attention tile.', 'SM100 FA4'),
        F('llama_attn_sm100_softmax', K+'nn/attention/gpu/nvidia/sm100/softmax_warp.mojo', 'def ', 'nn', 'Computes masked online softmax statistics/probability tiles and hands normalization state to correction.', 'SM100 FA4'),
        F('llama_attn_sm100_correct', K+'nn/attention/gpu/nvidia/sm100/correction_warp.mojo', 'def fa4_correction[', 'nn', 'Rescales accumulated output after changes to the running softmax maximum and writes normalized attention rows.', 'SM100 FA4'),
        F('llama_attn_sm100_smem', K+'nn/attention/gpu/nvidia/sm100/smem.mojo', 'struct ', 'nn', 'Defines FA4 shared-memory regions, tensor storage and barrier state used by cooperating warp roles.', 'SM100 FA4'),
        F('llama_attn_sm100_combine', K+'nn/attention/gpu/nvidia/sm100/fa4_splitk_combine.mojo', 'def fa4_splitk_combine[', 'nn', 'Combines locally normalized partition outputs using their fused log2-LSE weights for workspace split-K.', 'FA4 split-K only'),
        F('llama_attn_scheduler', K+'nn/attention/gpu/nvidia/mha_tile_scheduler.mojo', 'struct ', 'nn', 'Assigns attention query/head/cache tiles to NVIDIA work groups and supported schedules.', 'NVIDIA tiled attention'),
        F('llama_attn_amd', K+'nn/attention/gpu/amd_structured/attention.mojo', 'struct Attention[', 'nn', 'Defines gfx950 attention operands, mask application and shared prefill/decode methods.', 'gfx950 target'),
        F('llama_attn_amd_prefill', K+'nn/attention/gpu/amd_structured/mha_prefill_v2.mojo', 'def mha_prefill_v2_ragged[', 'nn', 'Launches ragged AMD prefill with configured query/KV tiles and fused online normalization.', 'AMD prefill gate'),
        F('llama_attn_amd_decode', K+'nn/attention/gpu/amd_structured/mha_decode.mojo', 'def ', 'nn', 'Implements the AMD cached decode attention work and partitioned accumulation.', 'AMD decode gate'),
        F('llama_attn_amd_streaming', K+'nn/attention/gpu/amd_structured/mha_decode_streaming.mojo', 'def ', 'nn', 'Implements the separate AMD streaming decode alternative chosen under its dispatch conditions.', 'AMD streaming gate'),
        F('llama_attn_apple_prefill', K+'nn/attention/gpu/apple/fa_prefill.mojo', 'def fa_prefill_apple[', 'nn', 'Launches Apple flash prefill for supported head widths, dtypes and device/feature gates.', 'Apple prefill gate'),
        F('llama_attn_apple_decode', K+'nn/attention/gpu/apple/naive_fa_decode.mojo', 'def naive_fa_decode_apple[', 'nn', 'Runs the separate Apple cached decode implementation when its enable/depth checks pass.', 'Apple decode gate'),
    ]),
    ('cpu-projections', 'Selectable CPU projection files', [
        F('llama_cpu_default', K+'linalg/matmul/cpu/default.mojo', 'def ', 'linalg', 'Implements the baseline SIMD CPU tile kernel beneath CPU matmul dispatch.', 'CPU baseline'),
        F('llama_cpu_neon', K+'linalg/matmul/cpu/neon.mojo', 'def ', 'linalg', 'Implements ARM NEON-oriented CPU matrix tiles when the CPU feature/dtype path selects them.', 'ARM CPU feature gate'),
        F('llama_cpu_vnni', K+'linalg/matmul/cpu/vnni.mojo', 'def ', 'linalg', 'Implements x86 VNNI dot-product tile kernels for the compatible operand formats.', 'x86 VNNI dtype gate'),
        F('llama_cpu_apple', K+'linalg/matmul/cpu/apple_accelerate.mojo', 'def apple_matmul[', 'linalg', 'Calls Apple Accelerate GEMM/GEMV when enabled for the applicable CPU projection.', 'Apple CPU vendor gate'),
    ]),
    ('encoded-files', 'Additional encoded-weight files', [
        F('reg_quantization', K+'graph_compiler/builtin_kernels/quantization.mojo', 'GPTQ_gpu_repack_b4_g128', 'builtin_kernels', 'Registers encoded matmul, dequantization and target-specific repacking interfaces.', 'resolved encoded weights'),
        F('llama_qmatmul', K+'quantization/qmatmul.mojo', 'def matmul_qint4[', 'quantization', 'Implements CPU INT4 packed matrix multiplication and the associated scale/layout handling.', 'INT4 compatible CPU path'),
        F('llama_qmatmul_gpu', K+'quantization/qmatmul_gpu.mojo', 'def matmul_gpu_qint4_impl[', 'quantization', 'Implements GPU INT4/GPTQ matrix multiplication with group scales and packed weight handling.', 'GPTQ GPU path'),
        F('llama_qmatmul_k', K+'quantization/qmatmul_k.mojo', 'def matmul_Q4_K[', 'quantization', 'Implements GGUF K-block matrix multiplication, including Q4_K and Q6_K routines.', 'GGUF K-block path'),
        F('llama_fp8_matmul', K+'linalg/fp8_quantization.mojo', 'def matmul_dynamic_scaled_fp8[', 'linalg', 'Quantizes/scales operands and dispatches applicable FP8 projections with fusion support.', 'resolved FP8 path'),
        F('llama_block_scaled', K+'linalg/block_scaled_quantization.mojo', 'def block_scaled_matmul[', 'linalg', 'Dispatches compatible block-scaled low-precision projection formats and scale layouts.', 'resolved block-scaled path'),
    ]),
]

FILES = [row for _, _, group in GROUPS+DEVICE_GROUPS for row in group]
EXTRA_PATHS = {row['alias']: row['path'] for row in FILES}


def source(sources, alias, needle=None, label=None):
    from catalog import resolve
    from startup_catalog import source_anchor
    row = next((r for r in FILES if r['alias'] == alias), None)
    needle = needle if needle is not None else row['needle']
    line = resolve(sources, alias, needle)['line']
    return source_anchor(alias, line, label or needle.strip())


def package_inputs(repo, sources, name):
    """The package library's own glob, excluding unrelated filegroup targets."""
    from startup_catalog import packages
    _, label, root = next(row for row in packages(repo) if row[0] == name)
    build = sources['pkg_'+name+'_build']['text']
    library_name = 'max' if name == 'max_mojo' else name
    match = re.search(r'mojo_library\(\s*name = "'+re.escape(library_name)+r'",(.*?)\n\)', build, re.S)
    assert match, name
    body = match[1]
    source_spec = 'glob(["**/*.mojo"])'
    if name == 'max_mojo':
        assert 'srcs = [":max_srcs"]' in body
        assert re.search(r'filegroup\(\s*name = "max_srcs",\s*srcs = glob\(\["\*\*/\*.mojo"\]\)', build)
        source_spec = '[":max_srcs"] → glob(["**/*.mojo"])'
    else:
        assert 'srcs = '+source_spec in body, name
    deps = re.search(r'deps = \[(.*?)\]', body, re.S)
    assert deps, name
    return dict(name=name, label=label, root=root, library_name=library_name,
                source_spec=source_spec,
                files=sorted(p.relative_to(repo).as_posix()
                             for p in (repo/root).rglob('*.mojo')),
                deps=re.findall(r'"([^"]+)"', deps[1]))


def file_table(sources, rows):
    text = '<div class="llama-file-table"><table><thead><tr><th>Complete file · exact entry</th><th>Prepared package / use</th><th>One-line job</th></tr></thead><tbody>'
    for row in rows:
        path = row['path'].removeprefix(K).removeprefix(P).removeprefix(M)
        owner = '//max:'+row['package'] if row['package'] else 'Python dependency'
        text += (f'<tr id="file-{row["alias"]}" data-kernel-file="{row["alias"]}"><td>'
                 +source(sources,row['alias'],label=path)
                 +f'<small><code>{html.escape(row["needle"].strip())}</code></small></td>'
                 +f'<td><code>{owner}</code><br>{html.escape(row["branch"])}</td>'
                 +f'<td>{html.escape(row["purpose"])}</td></tr>')
    return text+'</tbody></table></div>'


def validate_files(repo, sources):
    """Validate every literal entry and its membership in the real package glob."""
    from catalog import resolve
    assert len({r['alias'] for r in FILES}) == len(FILES)
    assert len({r['path'] for r in FILES}) == len(FILES)
    owners = {r['package'] for r in FILES if r['package']}
    prepared = {name: package_inputs(repo,sources,name) for name in owners}
    result = []
    for page, groups in [('startup_llama_kernels.html',GROUPS),
                         ('startup_llama_device_kernels.html',DEVICE_GROUPS)]:
        for group, _, rows in groups:
            for row in rows:
                assert sources[row['alias']]['path'] == row['path'], row
                anchor = resolve(sources,row['alias'],row['needle'])
                if row['package']:
                    assert row['path'] in prepared[row['package']]['files'], row
                result.append(row | dict(line=anchor['line'],page=page,group=group,
                                         sha256=sources[row['alias']]['sha256']))
    # These actual caller/import edges distinguish this revision's graph route
    # from the alternatives available in the global registration catalog.
    edges = [
        ('attention','qkv = self.qkv_proj(x)'),
        ('attention','xq = rope_split_store_ragged('),
        ('attention','attn_out = flash_attention_ragged('),
        ('llama_stacked','wstacked = ops.concat(weights)'),
        ('llama_stacked','result = linear('),
        ('linear','return ops.matmul(x, weight.T, out_dtype=out_dtype)'),
        ('reg_reductions','from .rowwise_normalization import ('),
        ('reg_rowwise_normalization','from algorithm import rowwise'),
        ('reg_rowwise_normalization','rowwise.launch['),
        ('reg_linalg','from linalg.matmul import matmul'),
        ('llama_matmul','from .gpu import _matmul_gpu'),
        ('llama_matmul','cpu.matmul['),
        ('rope_kernel','from nn.fused_qk_rope import rope_value'),
        ('ragged_kernel','from nn.attention.cpu.mha import ('),
        ('ragged_kernel','flash_attention as gpu_flash_attention'),
        ('reg_kernels','from nn.topk import fused_token_sampling_gpu'),
        ('llama_topk','_topk_topp_sampling_fi[dtype, out_idx_type]('),
        ('llama_topk','topk_topp_sampling_from_prob[dtype, out_idx_type, from_logits=True]('),
        ('llama_sampling_exports','_topk_topp_sampling_from_prob_single['),
        ('reg_primitives','from max.runtime.async_value import AnyAsyncValueRef'),
    ]
    for alias, needle in edges:
        resolve(sources,alias,needle)
    return dict(revision=next(iter(sources.values()))['revision'],
                files=result, packages=list(prepared.values()),
                caller_edges=[dict(alias=a,needle=n) for a,n in edges])


def build_pages(nav, sources, repo, out, header, footer, md):
    from startup_llama_lessons import core_lesson, device_lesson
    inventory = validate_files(repo,sources)
    for filename, title, subtitle, lesson, groups in [
        ('startup_llama_kernels.html','P1 · the kernel files behind Llama 2 7B',
         'Package preparation → exact model stages → complete implementation files.',core_lesson,GROUPS),
        ('startup_llama_device_kernels.html','P1 · Llama kernel dispatch by device and encoding',
         'Prefill/decode shapes select among the implementations already prepared in P1.',device_lesson,DEVICE_GROUPS),
    ]:
        text = header(title,subtitle,'',nav).replace('</head>', '<link rel="stylesheet" href="startup.css"></head>')
        text += lesson(sources,repo,md)
        text += '<section id="file-map"><h2>File-by-file source map</h2><p>SOURCE · Each entry opens the complete unchanged file at the shown symbol. Paths below <code>max/kernels/src/</code> identify Mojo packages; Python paths below <code>max/python/max/</code> emit the graph; MAX runtime paths below <code>max/mojo/max/</code> provide device/runtime APIs. Every Mojo row is checked against its owning library’s actual source glob.</p>'
        for group,title,rows in groups:
            text += f'<section id="{group}"><h3>{html.escape(title)} · {len(rows)} files</h3>'+file_table(sources,rows)+'</section>'
        text += '</section><p><a href="startup_llama_kernels.json">Download the source, package-input and caller-edge manifest</a>. This is a source-connected file map; exact compiled specializations and launch counts require compiler output or a runtime trace.</p>'
        (out/filename).write_text(text+footer())
    # File lists are separate small manifests: package globs may contain many
    # unrelated implementations and must not silently become active-model lists.
    package_lists = inventory.pop('packages')
    inventory['packages'] = []
    for item in sorted(package_lists,key=lambda p:p['name']):
        filename = 'startup_prepared_'+item['name']+'.json'
        (out/filename).write_text(json.dumps(item,indent=2)+'\n')
        inventory['packages'].append({k:v for k,v in item.items() if k!='files'} | dict(file_list=filename,count=len(item['files'])))
    (out/'startup_llama_kernels.json').write_text(json.dumps(inventory,indent=2)+'\n')
