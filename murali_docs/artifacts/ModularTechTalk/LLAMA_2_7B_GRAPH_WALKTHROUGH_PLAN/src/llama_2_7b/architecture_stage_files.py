"""Important source files for each semantic stage, in high-to-low order."""
import html

EXTRA_PATHS = {
    'stage_gather_interpreter': 'max/python/max/_interpreter_ops/gather_gc.py',
    'stage_graph_matmul': 'max/python/max/graph/ops/matmul.py',
    'stage_graph_elementwise': 'max/python/max/graph/ops/elementwise.py',
    'stage_graph_cast': 'max/python/max/graph/ops/cast.py',
}

# Each entry identifies the source file, a literal symbol, and its role.
GPU_ELEMENTWISE = ('llama_elementwise_gpu', 'def _elementwise_impl_gpu[', 'GPU traversal')
MATMUL = (
    ('linear', 'def linear(', 'Linear graph builder'),
    ('stage_graph_matmul', 'def matmul(', 'Matmul graph op'),
    ('reg_linalg', '@extensibility.register("mo.matmul", type="gpu")', 'GPU kernel adapter'),
    ('llama_matmul', 'def matmul[', 'Matmul implementation / dispatch'),
    ('llama_matmul_gpu', 'from ._multistage_gemm_gpu import', 'GPU backend choices'),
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
    ('ragged_kernel', 'def generic_flash_attention_kv_cache_ragged[', 'Cache adapter / dispatch'),
    ('mha', 'def flash_attention_dispatch[', 'GPU backend selection'),
)
ROPE_STORE = (
    ('attention', '        xq = rope_split_store_ragged(', 'Attention graph builder'),
    ('kernels', 'def rope_split_store_ragged(', 'Fused RoPE / split / store graph op'),
    ('reg_kernels', '@extensibility.register("mo.rope_split_store.ragged.paged")', 'Registered kernel adapter'),
    ('rope_kernel', 'def rope_split_store_paged_ragged[', 'RoPE and KV writes'),
)
RESIDUAL = (
    ('transformer', 'h = x + attn_out', 'Residual graph expression'),
    ('stage_graph_elementwise', 'add = _elementwise_binary(', 'Add graph op'),
    ('reg_elementwise', '@extensibility.register("mo.add")', 'Registered SIMD add'),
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
    'rope': ROPE_STORE + (
        ('llama_fused_rope', 'def rope_value[', 'Rotary pair calculation'),
        GPU_ELEMENTWISE,
    ),
    'kv': ROPE_STORE + (('kv_types', 'struct PagedKVCache[', 'Paged KV address / storage access'),),
    'qk': ATTENTION + (
        ('llama_attn_sm100_mma', 'def fa4_mma[', 'SM100 example: QK / PV matrix stages'),
    ),
    'softmax': ATTENTION + (
        ('llama_mask', 'trait MHAMask', 'Visibility mask semantics'),
        ('llama_attn_sm100_softmax', 'def fa4_softmax[', 'SM100 example: online softmax'),
    ),
    'pv': ATTENTION + (
        ('llama_attn_sm100_mma', 'def fa4_mma[', 'SM100 example: PV matrix stage'),
        ('llama_attn_sm100_correct', 'def fa4_correction[', 'SM100 example: output correction'),
    ),
    'o': (('attention', '        return self.o_proj(attn_out)', 'Attention output projection'),) + MATMUL,
    'add1': RESIDUAL,
    'norm2': NORM,
    'gate': (('linear', 'gate_out = self.activation_function(gate_out)', 'FFN graph builder'),
             ('llama_stacked', 'class StackedLinear(', 'Joined gate/up projection')) + MATMUL[1:],
    'swiglu': (
        ('linear', 'gate_out = self.activation_function(gate_out)', 'Gate activation / product graph'),
        ('stage_graph_elementwise', 'def silu(', 'SiLU and multiply graph ops'),
        ('reg_elementwise', '@extensibility.register("mo.silu")', 'Registered SiLU / multiply bodies'),
        ('llama_activations', 'def silu[', 'SiLU arithmetic'),
        GPU_ELEMENTWISE,
    ),
    'down': (('linear', 'return self.down_proj(gate_out * up_out)', 'FFN down projection'),) + MATMUL[1:],
    'add2': (('transformer', 'return h + mlp', 'FFN residual graph expression'),) + RESIDUAL[1:],
    'gather': (('transformer', 'last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)', 'Last-row selection graph'),) + GATHER,
    'finalnorm': NORM,
    'head': (('transformer', 'last_logits = ops.cast(lm_head(norm(last_h)), DType.float32)', 'LM-head / cast graph builder'),) + MATMUL[:-1] + (
        ('stage_graph_cast', 'def cast(', 'FP32 logits graph conversion'),
        ('reg_elementwise', '@extensibility.register("mo.cast")', 'Registered conversion body'),
    ),
    'sample': (
        ('sampling_processor', 'class FusedSamplingProcessor', 'Sampler graph execution'),
        ('sampler', 'class TopKSampler(', 'Sampling graph / request policy'),
        ('kernels', 'def topk_fused_sampling(', 'Sampling graph op'),
        ('reg_kernels', '@extensibility.register("sampler.fused_token_sampling")', 'Registered sampler adapter'),
        ('llama_topk', 'def fused_token_sampling_gpu[', 'GPU sampling implementation'),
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
            f'<li><a class="source-link" href="sources.html?file={alias}&amp;line={line}" '
            f'data-source="{alias}" data-line="{line}"><code>{html.escape(path)}</code></a>'
            f'<small>{html.escape(role)}</small></li>'
        )
    return '<ol class="ledger-file-list">' + ''.join(entries) + '</ol>'
