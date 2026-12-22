"""Important source files for each semantic stage, in high-to-low order."""
import html

EXTRA_PATHS = {
    'stage_gather_interpreter': 'max/python/max/_interpreter_ops/gather_gc.py',
    'stage_graph_matmul': 'max/python/max/graph/ops/matmul.py',
    'stage_graph_elementwise': 'max/python/max/graph/ops/elementwise.py',
    'stage_graph_cast': 'max/python/max/graph/ops/cast.py',
    'stage_graph_split': 'max/python/max/graph/ops/split.py',
    'stage_matmul_sm90': 'max/kernels/src/linalg/matmul/gpu/sm90/matmul.mojo',
    'stage_matmul_sm90_persistent': 'max/kernels/src/linalg/matmul/gpu/sm90/matmul_kernel_persistent.mojo',
}

# Each entry identifies the source file, a literal symbol, and its role.
GPU_ELEMENTWISE = ('llama_elementwise_gpu', 'def _elementwise_impl_gpu[', 'GPU traversal')
MATMUL = (
    ('linear', 'def linear(', 'Linear graph builder'),
    ('stage_graph_matmul', 'def matmul(', 'Matmul graph op'),
    ('reg_linalg', '@extensibility.register("mo.matmul", type="gpu")', 'GPU kernel adapter'),
    ('llama_matmul', 'def matmul[', 'Matmul implementation / dispatch'),
    ('llama_matmul_gpu', 'def _matmul_gpu_impl[', 'GPU backend selection'),
    ('llama_gemm_sm90_dispatch', 'def matmul_dispatch_sm90[', 'Hopper route: dispatch'),
    ('stage_matmul_sm90', 'def warp_specialize_gemm_with_multicasting[', 'Hopper route: launch'),
    ('llama_gemm_sm90', 'struct HopperMatmulSM90Kernel[', 'Hopper route: kernel'),
    ('stage_matmul_sm90_persistent', '    def run_persistent[', 'Hopper route: persistent tile traversal'),
    ('llama_gemm_sm100_dispatch', 'def matmul_dispatch_sm100[', 'Blackwell route: dispatch'),
    ('llama_gemm_sm100', 'def blackwell_matmul_tma_umma_warp_specialized[', 'Blackwell route: launch'),
    ('llama_gemm_sm100_body', 'struct BlackwellMatmulSM100Kernel[', 'Blackwell route: kernel'),
    ('llama_gemm_multistage', 'def multistage_gemm_kernel[', 'Generic route: tiled GEMM'),
    ('llama_gemv', 'def gemv_gpu[', 'Alternate: small-row / decode GEMV'),
)
NORM = (
    ('norm', 'class RMSNorm(', 'Layer graph builder'),
    ('rms_graph', 'def rms_norm(', 'RMSNorm graph op'),
    ('reg_reductions', 'struct ReduceRMSNorm:', 'Kernel adapter'),
    ('reg_rowwise_normalization', 'def rms_norm[', 'RMSNorm calculation'),
    ('llama_rowwise', 'def launch[', 'Row traversal / dispatch'),
    ('llama_row_gpu', 'def reduce[', 'GPU row reductions'),
    ('llama_normalization', 'def _rms_norm_gpu_block_subkernel[', 'Alternate: specialized / fused-residual RMSNorm helpers'),
)
GATHER = (
    ('graph_gather', 'def gather(', 'Gather graph op'),
    ('stage_gather_interpreter', 'def gather_model(', 'Alternate: interpreter graph cache'),
    ('reg_gather_scatter', 'struct Gather:', 'Registered kernel adapter'),
    ('llama_gather', 'def gather_elementwise_fn_wrapper[', 'Gather coordinates / loads / stores'),
    GPU_ELEMENTWISE,
)
ATTENTION = (
    ('attention', '        attn_out = flash_attention_ragged(', 'Attention graph builder'),
    ('kernels', 'def flash_attention_ragged(', 'Paged-attention graph op'),
    ('builtin_attention', '@extensibility.register("mo.mha.ragged.paged")', 'Registered kernel adapter'),
    ('kv_kernel', 'def generic_get_paged_cache[', 'Build typed paged-cache views'),
    ('ragged_kernel', 'def generic_flash_attention_kv_cache_ragged[', 'Cache adapter / dispatch'),
    ('mha', 'def flash_attention_dispatch[', 'GPU backend selection'),
    ('llama_attn_sm90', 'def mha_sm90_dispatch[', 'Hopper route: kernel launch'),
    ('llama_attn_sm90_config', 'def produce[', 'Hopper route: tile / mask helpers'),
    ('llama_attn_sm100_dispatch', 'def mha_sm100_dispatch[', 'SM100 example: launch / partitions'),
    ('llama_attn_sm100', 'struct SM100MHA2Q[', 'SM100 example: kernel / warp roles'),
    ('llama_attn_sm100_load', 'def fa4_load[', 'SM100 example: load Q/K/V tiles'),
)
ROPE_STORE = (
    ('attention', '        xq = rope_split_store_ragged(', 'Attention graph builder'),
    ('kernels', 'def rope_split_store_ragged(', 'Fused RoPE / split / store graph op'),
    ('reg_kernels', '@extensibility.register("mo.rope_split_store.ragged.paged")', 'Registered kernel adapter'),
    ('kv_kernel', 'def generic_get_paged_cache[', 'Build typed paged-cache views'),
    ('rope_kernel', 'def rope_split_store_paged_ragged[', 'RoPE and KV writes'),
    ('llama_ragged_utils', 'def get_batch_from_row_offsets(', 'Packed row → request / position'),
)
RESIDUAL = (
    ('transformer', 'h = x + attn_out', 'Residual graph expression'),
    ('stage_graph_elementwise', 'add = _elementwise_binary(', 'Add graph op'),
    ('fusion', 'struct FuseKernelsPass', 'Compile: eligible producer fusion'),
    ('reg_elementwise', '@extensibility.register("mo.add")', 'Registered SIMD add'),
    ('llama_elementwise_abi', 'trait ElementwiseBinaryOp:', 'SIMD arithmetic / fusion contract'),
    ('llama_functional', 'def _elementwise_impl[', 'Traversal / target dispatch'),
    GPU_ELEMENTWISE,
)

STAGE_FILES = {
    'tokenizer': (
        ('kernel_tokenizer', 'class TextTokenizer(', 'Host text → token IDs'),
        ('batch', '    def _stage_ragged_token_inputs(', 'Pack tokens / row offsets'),
        ('gather_input_stager', '    def get(', 'Host and device views'),
        ('gather_driver_buffer', 'def batch_inplace_copy(', 'Submit input-buffer copies'),
    ),
    'embedding': (('llama_embedding', 'class Embedding(', 'Embedding layer graph builder'),) + GATHER,
    'norm1': NORM,
    'q': (('attention', '        qkv = self.qkv_proj(x)', 'Joined Q/K/V projection'),
          ('llama_stacked', 'class StackedLinear(', 'Join weight / projection regions')) + MATMUL,
    'rope': (('rope', 'class RotaryEmbedding(', 'Build positional frequency values'),) + ROPE_STORE + (
        ('llama_fused_rope', 'def rope_value[', 'Rotary pair calculation'),
        ('llama_rope_math', 'def get_safetensors_idx(', 'Q/K rotary channel pairing'),
        ('llama_functional', 'def _elementwise_impl[', 'Traversal / target dispatch'),
        GPU_ELEMENTWISE,
    ),
    'kv': ROPE_STORE + (
        ('kv_types', 'struct PagedKVCache[', 'Paged KV address / storage access'),
        ('llama_functional', 'def _elementwise_impl[', 'Traversal / target dispatch'),
        GPU_ELEMENTWISE,
    ),
    'qk': ATTENTION + (
        ('llama_attn_sm100_mma', 'def fa4_mma[', 'SM100 example: QK / PV matrix stages'),
    ),
    'softmax': ATTENTION + (
        ('llama_mask', 'trait MHAMask', 'Visibility mask semantics'),
        ('llama_attn_sm100_softmax', 'def fa4_softmax[', 'SM100 example: online softmax'),
        ('llama_attn_sm100_correct', 'def fa4_correction[', 'SM100 example: rescale output state'),
        ('llama_attn_sm100_combine', 'def fa4_splitk_combine[', 'SM100 example: split-K result merge'),
        ('llama_softmax', 'def _online_softmax_iter_for_mma_output[', 'Alternate: generic online-softmax helpers'),
    ),
    'pv': ATTENTION + (
        ('llama_attn_sm100_mma', 'def fa4_mma[', 'SM100 example: PV matrix stage'),
        ('llama_attn_sm100_correct', 'def fa4_correction[', 'SM100 example: output correction'),
        ('llama_attn_sm100_combine', 'def fa4_splitk_combine[', 'SM100 example: split-K result merge'),
    ),
    'o': (('attention', '        return self.o_proj(attn_out)', 'Attention output projection'),) + MATMUL,
    'add1': RESIDUAL,
    'norm2': NORM,
    'gate': (
        ('llama', 'mlp_cls = (', 'Select StackedMLP / MLP graph builder'),
        ('linear', '    def _concat_or_max_gate_up_weights(', 'MLP route: join gate/up weights and project'),
    ) + MATMUL[1:],
    'swiglu': (
        ('llama', 'class StackedMLP(', 'StackedMLP route: slice / SiLU / product'),
        ('linear', 'gate_out = self.activation_function(gate_out)', 'MLP route: split / SiLU / product'),
        ('stage_graph_split', 'def split(', 'Split the joined gate/up graph output'),
        ('stage_graph_elementwise', 'def silu(', 'SiLU and multiply graph ops'),
        ('fusion', 'struct FuseKernelsPass', 'Compile: eligible producer fusion'),
        ('reg_gather_scatter', '@extensibility.register("mo.split")', 'Alternate: standalone split adapter'),
        ('llama_split', 'def split[', 'Alternate: standalone split copy'),
        ('reg_elementwise', '@extensibility.register("mo.silu")', 'Registered SiLU / multiply bodies'),
        ('llama_elementwise_abi', 'trait ElementwiseBinaryOp:', 'SIMD arithmetic / fusion contract'),
        ('llama_activations', 'def silu[', 'SiLU arithmetic'),
        ('llama_functional', 'def _elementwise_impl[', 'Traversal / target dispatch'),
        GPU_ELEMENTWISE,
    ),
    'down': (
        ('llama', 'return self.down_proj(ops.silu(gate) * up_states)', 'StackedMLP route: down projection'),
        ('linear', 'return self.down_proj(gate_out * up_out)', 'MLP route: down projection'),
    ) + MATMUL[1:],
    'add2': (('transformer', 'return h + mlp', 'FFN residual graph expression'),) + RESIDUAL[1:],
    'gather': (('transformer', 'last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)', 'Last-row selection graph'),) + GATHER[:-1] + (
        ('llama_functional', 'def _elementwise_impl[', 'Traversal / target dispatch'),
        GPU_ELEMENTWISE,
    ),
    'finalnorm': NORM,
    'head': (
        ('llama', 'if config.tie_word_embeddings:', 'Construct tied / untied head weights'),
        ('transformer', 'last_logits = ops.cast(lm_head(norm(last_h)), DType.float32)', 'LM-head / cast graph builder'),
    ) + MATMUL + (
        ('stage_graph_cast', 'def cast(', 'FP32 logits graph conversion'),
        ('reg_elementwise', '@extensibility.register("mo.cast")', 'Registered conversion body'),
        ('llama_functional', 'def _elementwise_impl[', 'Standalone cast: target dispatch'),
        ('llama_elementwise_gpu', 'def _elementwise_impl_gpu[', 'Standalone cast: GPU traversal'),
    ),
    'sample': (
        ('sampler', 'class TopKSampler(', 'Sampling graph / request policy'),
        ('kernels', 'def topk_fused_sampling(', 'Sampling graph op'),
        ('reg_kernels', '@extensibility.register("sampler.fused_token_sampling")', 'Registered sampler adapter'),
        ('llama_sampling', 'def apply_penalties_to_logits[', 'Optional: request penalty kernel'),
        ('llama_topk', 'def fused_token_sampling_gpu[', 'GPU sampling implementation'),
        ('llama_topk_fi', 'def topk_topp_sampling_from_prob[', 'Top-k / top-p / min-p selection'),
        ('llama_sampling_coop', 'struct CoopRow[', 'Cooperative row selection'),
        ('sampling_processor', 'class FusedSamplingProcessor', 'Execute sampler graph / update IDs'),
        ('pipeline', 'generated_tokens_host.inplace_copy_from(generated_tokens_device)', 'Copy sampled IDs to host'),
        ('response_utils', 'def update_context_and_prepare_responses(', 'Update request for the next input'),
    ),
}
STAGE_FILES['k'] = STAGE_FILES['v'] = STAGE_FILES['q']
STAGE_FILES['up'] = STAGE_FILES['gate']


def file_list(stage, sources):
    """Render full paths in source order with offline file/symbol links."""
    from catalog import resolve

    entries = []
    for alias, needle, role in STAGE_FILES[stage]:
        line = resolve(sources, alias, needle)['line']
        path = sources[alias]['path']
        entries.append(
            f'<li><a href="sources.html?file={alias}&amp;line={line}"><code>{html.escape(path)}</code></a>'
            f'<small>{html.escape(role)}</small></li>'
        )
    return '<ol class="ledger-file-list">' + ''.join(entries) + '</ol>'
