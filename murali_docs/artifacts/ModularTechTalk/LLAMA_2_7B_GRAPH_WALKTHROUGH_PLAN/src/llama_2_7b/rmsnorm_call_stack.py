"""Render the static, source-linked RMSNorm lifecycle before step 01."""
import html
import re
from pathlib import Path

from catalog import resolve
from embedding_call_stack_sources import REFERENCES as SHARED_REFERENCES


# Reuse the reviewed startup/compiler/runtime anchors from the embedding tree.
# A string third field scopes an otherwise repeated needle to its definition.
REFERENCES = SHARED_REFERENCES | {
    'norm-config': ('config', '    def finalize('),
    'norm-epsilon': ('config', '            rms_norm_eps = huggingface_config.rms_norm_eps'),
    'norm-dtype': ('config', '        if "layers.0.input_layernorm.weight" in normalized_state_dict:'),
    'norm-factory': ('llama', '            create_norm = functools.partial('),
    'norm-attention': ('llama', '                attention_norm=create_norm(),'),
    'norm-mlp': ('llama', '                mlp_norm=create_norm(),'),
    'norm-final': ('llama', '            norm=create_norm(),'),
    'norm-init': ('norm', '    def __init__('),
    'norm-weight': ('norm', '        self.weight = Weight('),
    'block-names': ('transformer', '        self.input_layernorm = attention_norm'),
    'norm-call': ('norm', '    def __call__('),
    'norm-check': ('norm', '        if input_last_dim != weight_dim:'),
    'norm-cast': ('norm', '        weight: TensorValue = self.weight.cast(x.dtype)'),
    'norm-transfer': ('norm', '            weight = weight.to(x.device)'),
    'norm-op-call': ('norm', '        return ops.rms_norm('),
    'norm-op': ('rms_graph', 'def rms_norm('),
    'norm-op-check': ('rms_graph', '    if input.shape[-1:] != weight.shape:'),
    'norm-op-emit': ('rms_graph', '    return Graph.current._add_op_generated('),
    'norm-attrs': ('rms_graph', 'def _float32_attr('),
    'layers-loop': ('transformer', '        for idx, layer in enumerate(self.layers):'),
    'block-call': ('transformer', '    def __call__(', 'class TransformerBlock('),
    'block-attention': ('transformer', '            self.input_layernorm(x),'),
    'block-add': ('transformer', '        h = x + attn_out'),
    'block-mlp': ('transformer', '        mlp = self.mlp(self.post_attention_layernorm(h))'),
    'block-result': ('transformer', '        return h + mlp'),
    'postprocess': ('transformer', 'def logits_postprocess('),
    'final-gather': ('transformer', '    last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)'),
    'final-call': ('transformer', '    last_logits = ops.cast(lm_head(norm(last_h)), DType.float32)'),
    'final-all': ('transformer', '    elif return_logits == ReturnLogits.ALL:'),
    'pattern-pass': ('compiler', '  if (opts.usePatterns) {'),
    'norm-fusion': ('rms_fusion', 'struct RMSNormResidualAddPattern'),
    'norm-fusion-replace': ('rms_fusion', '    rewriter.replaceAllUsesWith(addOp.getResult(), fusedOp.getIntermediate());'),
    'norm-fusion-registry': ('reg_reductions', 'struct RMSNormResidualAdd:'),
    'norm-fusion-gpu': ('reg_reductions', '            rms_norm_fused_residual[', 'struct RMSNormResidualAdd:'),
    'norm-fusion-cpu': ('reg_reductions', '            _rms_norm_fused_residual_cpu_entry[', 'struct RMSNormResidualAdd:'),
    'emit-opaque': ('gather_mogg_ops', 'LogicalResult CallOpaqueOp::emitMojo('),
    'pipeline-execute': ('pipeline', '                model_outputs = self._pipeline_model.execute('),
    'norm-register': ('reg_reductions', '@extensibility.register("mo.reduce.rms_norm")'),
    'norm-execute': ('reg_reductions', '    def execute[', 'struct ReduceRMSNorm:'),
    'norm-shape': ('reg_reductions', 'def reduce_rms_norm_shape('),
    'norm-execute-check': ('reg_reductions', '        if output.shape() != input.shape():', 'struct ReduceRMSNorm:'),
    'norm-load': ('reg_reductions', '        def input_fn[', 'struct ReduceRMSNorm:'),
    'norm-store': ('reg_reductions', '        def output_fn[', 'struct ReduceRMSNorm:'),
    'norm-static': ('reg_reductions', '        comptime rms_cols = Int(input.static_spec.shape_tuple[rank - 1])'),
    'norm-width': ('reg_reductions', '                ComptimeInt[rms_cols](),'),
    'norm-dynamic-width': ('reg_reductions', '                Int(input.shape()[rank - 1]),', 'struct ReduceRMSNorm:'),
    'norm-gamma-view': ('reg_reductions', '                gamma.to_tile_tensor[.int64](),', 'struct ReduceRMSNorm:'),
    'norm-body': ('reg_rowwise_normalization', 'def rms_norm['),
    'norm-accum': ('reg_rowwise_normalization', '    comptime accum = get_accum_type[dtype]()'),
    'get-accum': ('rms_numerics', 'def get_accum_type['),
    'norm-pick-width': ('reg_rowwise_normalization', '    comptime simd_width = rowwise.pick_simd_width['),
    'row-width': ('llama_rowwise', 'def pick_simd_width['),
    'norm-launch': ('reg_rowwise_normalization', '    rowwise.launch['),
    'row-launch': ('llama_rowwise', 'def launch['),
    'row-cpu': ('llama_row_cpu', 'def launch['),
    'row-cpu-worker': ('llama_row_cpu', '                def row_worker(w: Int)'),
    'row-gpu': ('llama_row_gpu', 'def launch['),
    'row-gpu-enqueue': ('llama_row_gpu', '            ctx.enqueue_function(', '    def dispatch_bs_default()'),
    'row-callback': ('reg_rowwise_normalization', '    def body['),
    'row-load': ('reg_rowwise_normalization', '        def load['),
    'row-create': ('reg_rowwise_normalization', '        var row = rowwise.Row['),
    'row-type': ('llama_rowwise', 'struct Row['),
    'row-cache': ('llama_rowwise', '    comptime _fuse = ('),
    'row-participant': ('llama_rowwise', '    comptime _PSTRIDE = ('),
    'row-square': ('reg_rowwise_normalization', '        def square['),
    'row-sum-call': ('reg_rowwise_normalization', '        var ssq = row.reduce['),
    'row-reduce': ('llama_rowwise', '    def reduce[', 'struct Row['),
    'sum-state': ('reg_monoids', 'struct ReduceSum['),
    'row-join': ('llama_rowwise', 'def pjoin['),
    'row-inverse': ('reg_rowwise_normalization', '        var inv_rms = rsqrt('),
    'row-map': ('reg_rowwise_normalization', '        row.elementwise(write, load)'),
    'row-elementwise': ('llama_rowwise', '    def elementwise[', 'struct Row['),
    'row-write': ('reg_rowwise_normalization', '        def write['),
    'row-gamma': ('reg_rowwise_normalization', '        comptime g_stride = 1 if reduce_dim == rank - 1 else 0'),
    'row-normed': ('reg_rowwise_normalization', '            var normed = tile.cast[accum]() * inv_rms.slice[width]()'),
    'row-cast-first': ('reg_rowwise_normalization', '                var result = normed.cast[dtype]() * gamma_with_offset'),
    'row-cast-last': ('reg_rowwise_normalization', '                var result = (normed * gamma_with_offset).cast[dtype]()'),
    'row-sync': ('llama_rowwise', '    def _row_sync():'),
    'gpu-block-entry': ('llama_row_gpu', '    def __call__(self):', 'struct _BlockKernel['),
    'gpu-warp-entry': ('llama_row_gpu', '    def __call__(self):', 'struct _WarpKernel['),
    'gpu-warp-guard': ('llama_row_gpu', '    var warp_max = ('),
    'gpu-block-guard': ('llama_row_gpu', '    if rows_saturate_gpu and row_size <= 64 * effective_simd:'),
    'gpu-warp-cap': ('llama_row_gpu', 'comptime _WARP_TIER_CHUNK_CAP ='),
    'gpu-split-gate': ('llama_row_gpu', 'comptime _SPLITK_MIN_ROW_BYTES ='),
    'gpu-join': ('llama_row_gpu', 'def pjoin['),
    'cpu-join': ('llama_row_cpu', 'def pjoin['),
    'cpu-reduce': ('llama_row_cpu', 'def reduce['),
    'cpu-split-gate': ('llama_row_cpu', 'comptime _CPU_SPLITK_MIN_AXIS ='),
    'fused-entry': ('rms_fused_residual', 'def rms_norm_fused_residual['),
    'fused-impl': ('rms_fused_residual', 'def _rms_norm_fused_residual_impl['),
    'fused-gpu': ('rms_fused_residual', 'def rms_norm_fused_residual_gpu['),
    'fused-sizing': ('rms_fused_residual', '    var grid_dim = rows'),
    'fused-kernel': ('rms_fused_residual', 'struct _FusedResidualBlockKernel['),
    'fused-enqueue': ('rms_fused_residual', 'def _enqueue_rms_norm_fused_residual_gpu_block['),
    'fused-cpu-entry': ('rms_fused_residual', 'def _rms_norm_fused_residual_cpu_entry['),
    'fused-cpu': ('rms_fused_residual', 'def _rms_norm_fused_residual_cpu_2d['),
    'fused-recompute': ('rms_fused_residual', '    def residual_read_fn[', 'def _rms_norm_fused_residual_cpu_entry['),
    'fused-subkernel': ('llama_normalization', 'def _rms_norm_gpu_block_subkernel['),
    'fused-block-reduce': ('llama_normalization', 'def block_reduce['),
}

PHASES = {
    'build': 'A · Packages', 'startup': 'B · Weights / objects',
    'trace': 'C · Graph', 'compiler': 'D · Compiler / INIT',
    'runtime': 'E · Execution', 'math': 'F · Mojo / math',
    'reuse': 'G · Buffers / reuse',
}
SECTIONS = {
    '01': ('#step-1', '01 · Emit the norm graph operation'),
    '02': ('#step-2', '02 · Validate and preserve static width'),
    '03': ('#step-3', '03 · Reduce all squares'),
    '04': ('#step-4', '04 · Compute inverse RMS'),
    '05': ('#step-5', '05 · Load gamma and emit output'),
    'microscope': ('#mechanism', 'Precision, gamma indexing and rounding detail'),
    'rowwise': ('rowwise.html#implementation', 'Rowwise scheduling and reduction'),
    'fusion': ('../map_to_mogg.html', 'Compiler fusion and implementation calls'),
    'asyncrt': ('../asyncrt_execution.html', 'AsyncRT and execution readiness'),
    'embedding': ('embedding.html#embedding-call-stack', 'Embedding combined call tree'),
    'factory': ('#rmsnorm-norm-factory', 'Expand attention_norm=create_norm(): arguments, object and use'),
    'wrapperfile': ('rmsnorm_algo_py_mojo.html#rmsnorm-mojo-adapter', 'reductions.mojo · registered wrappers'),
    'mathfile': ('rmsnorm_algo_py_mojo.html#rmsnorm-rowwise', 'rowwise_normalization.mojo · complete RMSNorm body'),
    'rowfile': ('rmsnorm_algo_py_mojo.html#comment-body-rms-math-navigation', 'algorithm/rowwise.mojo · Row and target dispatch'),
    'gpufile': ('rmsnorm_algo_py_mojo.html#rmsnorm-gpu-walkthrough', 'algorithm/gpu/rowwise.mojo · sizing, enqueue and execution'),
    'cpufile': ('rmsnorm_mojo_cpu.html', 'algorithm/cpu/rowwise.mojo · worker and SIMD loops'),
    'residualfile': ('rmsnorm_mojo_residual.html', 'state_space/rms_norm_fused_residual.mojo · two-output fusion'),
}
FILE_LABELS = {
    'wrapperfile': 'reductions.mojo',
    'mathfile': 'rowwise_normalization.mojo',
    'rowfile': 'rowwise.mojo',
    'gpufile': 'gpu/rowwise.mojo',
    'cpufile': 'cpu/rowwise.mojo',
    'residualfile': 'rms_norm_fused_residual.mojo',
}

STYLES = """
#rmsnorm-call-stack{background:#e9edef;border-color:#bfcbd0}
#rmsnorm-call-stack>summary{background:#e9edef}
#rmsnorm-call-stack-body{padding:0 1.2rem 1.2rem;min-width:0;line-height:1.65}
#rmsnorm-call-stack-body>p{max-width:1100px}
#rmsnorm-call-stack-body pre{background:#f2f5f6;color:#18252d;font:13px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre;overflow:auto;max-width:100%}
#rmsnorm-call-stack-body pre code{font:inherit;white-space:inherit;overflow-wrap:normal}
#rmsnorm-call-stack-body a,#rmsnorm-call-stack-body a:visited{color:#0645ad;font-weight:700}
#rmsnorm-call-stack-body a.source-link{display:inline;padding:0;border:0;border-radius:0;background:none;font:inherit;font-weight:700}
#rmsnorm-call-stack-body .rmsnorm-phase{scroll-margin-top:5rem}
#rmsnorm-call-stack-body .rmsnorm-state-summary{background:#f4b8d2;color:#18252d;padding:.1em .25em;border-radius:3px;print-color-adjust:exact}
.rmsnorm-stack-nav{display:flex;flex-wrap:wrap;gap:.5rem;margin:1rem 0}
.rmsnorm-stack-nav a{padding:.25rem .6rem;border:1px solid #bfcbd0;border-radius:5px;background:#f2f5f6}
@media(max-width:650px){#rmsnorm-call-stack-body{padding:0 .8rem .8rem}#rmsnorm-call-stack-body pre{font-size:12px}}
@media print{#rmsnorm-call-stack-body pre{white-space:pre-wrap;print-color-adjust:exact}}
"""


def source_spec(sources, key):
    alias, needle, *selector = REFERENCES[key]
    occurrence = selector[0] if selector else 1
    if isinstance(occurrence, str):
        lines = sources[alias]['text'].splitlines()
        scope = next(i for i, line in enumerate(lines) if occurrence in line)
        hits = [i for i, line in enumerate(lines) if needle in line]
        occurrence = next(j + 1 for j, i in enumerate(hits) if i >= scope)
    return resolve(sources, alias, needle, occurrence)


def cell(sources, md):
    """Keep all content inline, including source links, without JavaScript."""
    text = Path(__file__).with_suffix('.md').read_text()
    for node in re.findall(r'[├└]─[^\n]+', text):
        assert re.search(r'\[\[[a-z0-9-]+\|', node), ('unlinked RMSNorm tree node', node)
    assert set(re.findall(r'\[\[at:([a-z]+)\]\]', text)) == set(PHASES)
    assert set(re.findall(r'\[\[([a-z0-9]+)\]\]', text)) == set(SECTIONS)
    links = {}

    def hold(value):
        token = f'RMSNORMREF{len(links)}TOKEN'
        links[token] = value
        return token

    def source_link(match):
        ref = source_spec(sources, match[1])
        title = html.escape(f'{sources[ref["file"]]["path"]}:{ref["line"]}', quote=True)
        return hold(f'<a href="../sources.html?file={ref["file"]}&amp;line={ref["line"]}" '
                    f'data-source="{ref["file"]}" data-line="{ref["line"]}" title="{title}">'
                    + html.escape(match[2]) + '</a>')

    text = re.sub(r'\[\[([a-z0-9-]+)\|([^\n]*?)\]\](?!\])', source_link, text)
    text = re.sub(r'\[\[at:([a-z]+)\]\]',
                  lambda m: hold(f'<span class="rmsnorm-phase" id="rmsnorm-stack-{m[1]}"></span>'), text)
    text = text.replace('[[scalar-settings]]', hold(
        '<mark style="background:#f4b8d2;color:#18252d;padding:.1em .25em;border-radius:3px">'
        'Records a norm graph operation with this object&#x27;s scalar settings.</mark>'))
    text = text.replace('[[symbolic-ready]]', hold(
        '<mark style="background:#f4b8d2;color:#18252d;padding:.1em .25em;border-radius:3px">'
        'symbolic tensors are prepared for compilation</mark>'))
    text = text.replace('[[execution-handoff]]', hold(
        "│  '<strong><em>Phase F is part of the execution started in Phase E</em></strong>'\n"
        '│\n'
        '│  <strong><em>E</em></strong> · model.execute(...) starts running the whole decoder\n'
        '│  └─ ReduceRMSNorm.execute(...) is the entry point for one norm\n'
        '│     ├─ Sets up how to read X and gamma and where to write Y\n'
        "│     └─ Calls rms_norm(...)                          '<strong><em>← F starts here</em></strong>'\n"
        '│        └─ Schedules the row work\n'
        '│           └─ For each row: sum squares → compute inverse RMS\n'
        '│                            → scale by gamma → write Y\n'
        '│\n'
        '│  On the GPU, F includes both the host submitting the kernel and the GPU doing the math.\n'
        '│  The submission can return before the GPU finishes writing Y; the GPU work still\n'
        '│  belongs to the same model execution.\n'
        '│\n'
        '│  So <a href="#rmsnorm-stack-runtime">Phase E</a> shows how execution reaches RMSNorm,\n'
        '│  and <a href="#rmsnorm-stack-math">Phase F</a> zooms in on what RMSNorm does once called.'))
    text = text.replace('[[state-summary]]', hold(
        '<mark class="rmsnorm-state-summary">SUMMARY · pipeline_model.self.state_dict retains model-weight buffers, including gamma and possible memory-mapped checkpoint views; epsilon comes from model configuration.</mark>'))

    def section_link(match):
        href, title = SECTIONS[match[1]]
        label = FILE_LABELS.get(match[1], match[1])
        return hold(f'<a href="{href}" title="{html.escape(title)}">[{label}]</a>')

    text = re.sub(r'\[\[([a-z0-9]+)\]\]', section_link, text)
    assert '[[' not in text, 'unresolved RMSNorm marker'
    body = md(text)
    for token, value in links.items():
        body = body.replace(token, value)
    nav = '<nav class="rmsnorm-stack-nav" aria-label="RMSNorm call stack phases">'
    nav += ''.join(f'<a href="#rmsnorm-stack-{key}">{label}</a>' for key, label in PHASES.items())
    nav += '</nav>'
    return ('<details class="kernel-step" id="rmsnorm-call-stack" open>'
            '<summary>00 · Full detailed call stack tree · RMSNorm</summary>'
            '<article id="rmsnorm-call-stack-body">' + nav + body
            + '</article></details>')
