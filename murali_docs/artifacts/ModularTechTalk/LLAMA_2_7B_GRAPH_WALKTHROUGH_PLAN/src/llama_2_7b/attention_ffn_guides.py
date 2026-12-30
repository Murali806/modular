"""Build stage 07/08/09/16 call trees and Python/Mojo algorithm guides."""
import copy
import html
import importlib
import re
import shutil

from catalog import HERE, OUT, load_sources, resolve
from gather_mojo_kernel import highlighted_mojo
from gather_mojo_lessons import highlighted_gather_python
from q_projection import REFERENCES as SHARED_REFERENCES

PAGES = {
    'kv_address': '07 · Append this layer’s KV',
    'qk': '08–10 · Fused attention: scores, softmax and weighted values',
    'causal_softmax': '09 · Causal mask + softmax',
    'gate_product': '16 · SiLU(gate) × up',
}

REFERENCES = SHARED_REFERENCES | {
    'cache-operands': ('heads_cache_inputs', '    def flatten_without_attention_dispatch_metadata('),
    'custom-op': ('heads_custom', 'def inplace_custom('),
    'custom-chain': ('heads_custom', '    graph.device_chains[device] = out_chain'),
    'cache-adapter': ('kv_kernel', 'def generic_get_paged_cache['),
    'cache-collection': ('kv_types', 'struct PagedKVCacheCollection['),
    'cache-layer': ('kv_types', '    def _get_cache[kv_idx: Int]', 'struct PagedKVCacheCollection['),
    'cache-store': ('kv_types', '    def store(', 'struct PagedKVCache['),
    'cache-address': ('kv_types', '        var lut_block_idx, tok_in_block_idx = divmod(tok_idx, self.page_size)', 3),
    'cache-view': ('kv_types', '        var blocks_offset = Int(self.blocks.layout(kv_layer_coord))'),
    'cache-load': ('kv_types', '    def load[', 'struct PagedKVCache['),
    'store-register': ('reg_kernels', '@extensibility.register("mo.rope_split_store.ragged.paged")'),
    'store-worker': ('rope_kernel', '    def rope_split_store_fn['),
    'store-position': ('rope_kernel', '            var bi: Int = get_batch_from_row_offsets('),
    'store-k': ('rope_kernel', '                    k_cache.store('),
    'store-v': ('rope_kernel', '            # V region: store directly'),
    'store-launch': ('rope_kernel', '    var launch_shape = (total_seq_len, combined_dim)'),
    'store-inner': ('rope_kernel', 'def _rope_split_store_ragged['),
    'store-impl': ('rope_kernel', 'def _rope_split_store_ragged_impl['),
    'attn-scale': ('attention', '        self.scale = ('),
    'attn-python': ('kernels', 'def flash_attention_ragged('),
    'attn-values': ('kernels', '    values: MutableSequence[Value[Any]] = [', 'def flash_attention_ragged('),
    'attn-record': ('kernels', '    return ops.inplace_custom(', 'def flash_attention_ragged('),
    'attn-register': ('builtin_attention', '@extensibility.register("mo.mha.ragged.paged")'),
    'attn-wrapper': ('reg_kernels', 'def _execute_mha_ragged_paged_scalar_args['),
    'attn-ragged': ('ragged_kernel', 'def generic_flash_attention_kv_cache_ragged['),
    'attn-mask-dispatch': ('ragged_kernel', 'def _flash_attention_dispatch['),
    'attn-launch-mask': ('ragged_kernel', 'def _launch_flash_attention_with_mask['),
    'attn-cache-gpu': ('mha', 'def _flash_attention_kv_cache['),
    'attn-dispatch': ('mha', 'def flash_attention_dispatch['),
    'attn-fa2-launch': ('mha', '                comptime BM = config.block_m()'),
    'attn-fa2-entry': ('mha', 'def mha['),
    'attn-fa2-body': ('mha', 'def mha_single_batch['),
    'attn-qk-mma': ('mha', '        multistage_mma[', 'def mha_single_batch['),
    'attn-qk-scale': ('mha', '        def _apply_mask[masked: Bool]() {imm}:', 'def mha_single_batch['),
    'attn-online': ('mha', '        _online_softmax_iter_for_mma_output[', 'def mha_single_batch['),
    'attn-pv': ('mha', '        comptime if num_warps_n > 1:', '        # load V tile into smem'),
    'attn-normalize': ('mha', '    # Apply softmax denumerator.', 'def mha_single_batch['),
    'attn-state-init': ('mha', '    var output_reg_tile = stack_allocation[', 'def mha_single_batch['),
    'attn-skip-tile': ('mha', '            == TileMaskStatus.FULL_MASK', 'def mha_single_batch['),
    'attn-score-reset': ('mha', '        _ = p_reg_tile.fill(0)', 'def mha_single_batch['),
    'attn-v-load': ('mha', '        # load V tile into smem', 'def mha_single_batch['),
    'attn-pv-shared': ('mha', '        comptime if num_warps_n > 1:', '        # load V tile into smem'),
    'attn-pv-mma-shared': ('mha', '            multistage_mma[', '            # Pack the per-thread fragments in shared memory for 2nd mma.'),
    'attn-pv-local': ('mha', '            var p_reg_iter = TileTensorIter[', '            # Reuse 1st mma output'),
    'attn-pv-mma-local': ('mha', '            multistage_mma[', '            # Reuse 1st mma output'),
    'attn-store': ('mha', '    # Write to global memory.', 'def mha_single_batch['),
    'attn-merge': ('attention', '        attn_out = ops.reshape(', 'class AttentionWithRope('),
    'online-max': ('llama_softmax', '            score_frag_rowmax[col_tile, row] = warp.lane_group_max[', 'def _online_softmax_iter_for_mma_output['),
    'online-sum': ('llama_softmax', '            score_frag_rowsum[col_tile, row] = warp.lane_group_sum[', 'def _online_softmax_iter_for_mma_output['),
    'online-output': ('llama_softmax', '    comptime for k in range(num_output_replications):', 'def _online_softmax_iter_for_mma_output['),
    'attn-sm90': ('llama_attn_sm90', 'def mha_sm90_dispatch['),
    'attn-sm100': ('llama_attn_sm100_dispatch', 'def mha_sm100_dispatch['),
    'causal-mask': ('llama_mask', 'struct CausalMask('),
    'mask-value': ('llama_mask', 'comptime MASK_VALUE ='),
    'causal-select': ('llama_mask', '        var q_idx = coord[2]', 'struct CausalMask('),
    'online-softmax': ('llama_softmax', 'def _online_softmax_iter_for_mma_output['),
    'online-correct': ('llama_softmax', '        # Correct the accumulated output when the running maximum changes.'),
    'online-state': ('llama_softmax', '    # Save current rowmax and rowsum'),
    'mlp-config': ('config', '        self.stacked_mlp = ('),
    'mlp-call': ('linear', '    def __call__(self, x: TensorValueLike)', 'class MLP('),
    'mlp-joined': ('linear', '        if not self._can_used_fused_mlp():'),
    'mlp-split': ('linear', '            feed_forward_length = self.gate_proj.weight.shape[0]'),
    'mlp-product': ('linear', '        return self.down_proj(gate_out * up_out)'),
    'mlp-block': ('transformer', '        mlp = self.mlp(self.post_attention_layernorm(h))'),
    'silu-graph': ('stage_graph_elementwise', 'def silu('),
    'silu-emit': ('stage_graph_elementwise', 'def _activation('),
    'silu-register': ('reg_elementwise', '@extensibility.register("mo.silu")'),
    'mul-register': ('reg_elementwise', '@extensibility.register("mo.mul")'),
    'silu-body': ('llama_activations', 'def silu['),
    'silu-calc': ('llama_activations', '    var x_cast = x.cast[accum]()', 'def silu['),
    'unary-contract': ('llama_elementwise_abi', 'trait ElementwiseUnaryOp:'),
    'binary-contract': ('llama_elementwise_abi', 'trait ElementwiseBinaryOp:'),
    'foreach-driver': ('reg_primitives', '@register_internal("mogg.call.foreach")'),
    'foreach-forward': ('reg_primitives', '    elementwise[', 'def _foreach['),
    'elementwise-grid': ('llama_elementwise_gpu', 'struct _GridStrideKernel['),
    'elementwise-dispatch': ('llama_functional', 'def _elementwise_impl['),
    'elementwise-gpu': ('llama_elementwise_gpu', 'def _elementwise_impl_gpu['),
}
# Exact contiguous excerpts. The count follows the resolved first line.
EXCERPTS = {
    'cache-operands': ('cache-operands', 37),
    'cache-layer': ('cache-layer', 15),
    'cache-view': ('cache-view', 19),
    'cache-address': ('cache-address', 23),
    'store-position': ('store-position', 11),
    'store-v': ('store-v', 17),
    'attn-values': ('attn-values', 13),
    'attn-record': ('attn-record', 13),
    'attn-register': ('attn-register', 52),
    'attn-fa2-launch': ('attn-fa2-launch', 48),
    'attn-qk-mma': ('attn-qk-mma', 21),
    'attn-online': ('attn-online', 20),
    'attn-normalize': ('attn-normalize', 11),
    'attn-mask-scale': ('attn-qk-scale', 9),
    'attn-v-load': ('attn-v-load', 21),
    'attn-pv-shared': ('attn-pv-shared', 15),
    'attn-pv-mma-shared': ('attn-pv-mma-shared', 22),
    'attn-pv-local': ('attn-pv-local', 14),
    'attn-pv-mma-local': ('attn-pv-mma-local', 22),
    'attn-store': ('attn-store', 40),
    'attn-merge': ('attn-merge', 4),
    'online-max': ('online-max', 3),
    'online-sum': ('online-sum', 3),
    'online-output': ('online-output', 18),
    'causal-select': ('causal-select', 13),
    'online-correct': ('online-correct', 25),
    'online-state': ('online-state', 8),
    'mlp-split': ('mlp-split', 14),
    'silu-emit': ('silu-emit', 15),
    'silu-register': ('silu-register', 10),
    'mul-register': ('mul-register', 10),
    'silu-calc': ('silu-calc', 2),
    'foreach-forward': ('foreach-forward', 5),
}


def spec(sources, key):
    alias, needle, *selectors = REFERENCES[key]
    selector = selectors[0] if selectors else 1
    if isinstance(selector, str):
        lines = sources[alias]['text'].splitlines()
        scope = next(i for i, line in enumerate(lines) if selector in line)
        hits = [i for i, line in enumerate(lines) if needle in line]
        selector = next(i + 1 for i, line in enumerate(hits) if line >= scope)
    return resolve(sources, alias, needle, selector)


def source_link(sources, key, label):
    ref = spec(sources, key)
    alias, line = ref['file'], ref['line']
    return (f'<a class="study-source" target="_blank" rel="noopener" '
            f'href="../sources.html?file={alias}&amp;line={line}" '
            f'title="{html.escape(sources[alias]["path"])}:{line}">{html.escape(html.unescape(label))} ↗</a>')


def render(raw, sources, md):
    held = {}

    def hold(value):
        token = f'ATTENTIONFFNTOKEN{len(held)}END'
        held[token] = value
        return token

    def excerpt(match):
        key, count = EXCERPTS[match[1]]
        ref = spec(sources, key)
        alias, first = ref['file'], ref['line']
        code = '\n'.join(sources[alias]['text'].splitlines()[first - 1:first - 1 + count])
        highlighter = highlighted_gather_python if sources[alias]['path'].endswith('.py') else highlighted_mojo
        return hold(f'<figure class="q-source"><figcaption>SOURCE · excerpt · '
                    + source_link(sources, key, f'{sources[alias]["path"]}:{first}–{first + count - 1}')
                    + f'</figcaption><pre tabindex="0" data-file="{alias}" data-first="{first}" '
                    f'data-last="{first + count - 1}"><code>{highlighter(code)}</code></pre></figure>')

    raw = re.sub(r'\[\[code:([a-z0-9-]+)\]\]', excerpt, raw)
    raw = re.sub(r'\[\[([a-z0-9-]+)\|([^\n]+?)\]\]', lambda m: hold(source_link(sources, m[1], m[2])), raw)
    assert '[[' not in raw
    body = md(raw)
    for token, value in held.items():
        body = body.replace(f'<p>{token}</p>', value).replace(token, value)
    return re.sub(r'(<table>.*?</table>)', r'<div class="table-scroll">\1</div>', body, flags=re.S)


def build_pages(folder, sources, md, *, bases=None):
    selected = PAGES if bases is None else {base: PAGES[base] for base in bases}
    for base, title in selected.items():
        for suffix, label in [('', 'Call stack tree'), ('_algo_py_mojo', 'Math + Python ↔ Mojo')]:
            slug = base + suffix
            raw = (HERE / f'{slug}.md').read_text()
            sections = re.findall(r'<!-- section:([a-z0-9-]+)\|([^\n]+) -->\n(.*?)(?=<!-- section:|\Z)', raw, re.S)
            assert sections, slug
            nav = '<nav class="q-nav" aria-label="Sections">' + ''.join(
                f'<a href="#{ident}">{html.escape(name)}</a>' for ident, name, _ in sections) + '</nav>'
            body = render(raw.split('<!-- section:', 1)[0], sources, md) + nav
            for ident, name, content in sections:
                body += (f'<details class="q-section" id="{ident}"><summary>{html.escape(name)}</summary>'
                         '<div class="q-content">' + render(content, sources, md) + '</div></details>')
            siblings = ' · '.join(f'<a href="{key}.html">{value}</a>' for key, value in PAGES.items() if key != base)
            if base == 'qk':
                siblings += ' · <a href="pv.html">10 · Weighted values + merge</a>'
            page = ('<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<meta name="color-scheme" content="light dark">'
                    f'<title>{title} · {label}</title><script src="gather_mojo_theme.js"></script>'
                    '<link rel="stylesheet" href="gather_mojo_basics.css">'
                    '<link rel="stylesheet" href="q_projection_algo_py_mojo.css">'
                    '<link rel="stylesheet" href="attention_ffn_guides.css"></head><body>'
                    '<label id="theme-picker" class="theme-picker" hidden>Theme '
                    '<select id="theme-select" aria-label="Choose page theme"><option value="dark">VS Code dark</option>'
                    '<option value="light">Light</option><option value="codex">Codex CLI prompt shell</option></select></label>'
                    f'<main id="main"><h1>{title} · {label}</h1><nav aria-label="Stage guides">'
                    f'<a href="../architecture.html">Architecture table</a> · <a href="{base}.html#call-stack">00 call stack</a> · '
                    f'<a href="{base}_algo_py_mojo.html">Kernel implementation</a></nav>'
                    '<div class="q-controls" hidden><button type="button" data-open="true">Expand all sections</button>'
                    '<button type="button" data-open="false">Collapse all sections</button></div>'
                    + body + f'<nav aria-label="Related stages">{siblings}</nav></main>'
                    '<script src="q_projection_algo_py_mojo.js"></script></body></html>')
            assert len(page.encode()) < 100 * 1024, slug
            (folder / f'{slug}.html').write_text(page)
    shutil.copyfile(HERE / 'attention_ffn_guides.css', folder / 'attention_ffn_guides.css')


def build_selected():
    from build import CHAPTERS, build_sources, build_source_explorer, chapter_html, md, source_ref
    for filename in sorted(HERE.glob('chapters_*.py')):
        importlib.import_module(filename.stem)
    sources = load_sources()
    build_pages(OUT / 'kernels', sources, md)
    index = next(i for i, c in enumerate(CHAPTERS) if c['slug'] == 'architecture')
    chapter = copy.deepcopy(CHAPTERS[index])
    chapter['number'] = index
    chapter['refs'] = [source_ref(sources, item) for item in chapter['refs']]
    for section in chapter['sections']:
        section['refs'] = [source_ref(sources, item) for item in section['refs']]
    for route in [chapter] + chapter['scenarios']:
        for step in route['steps']:
            step['refs'] = [source_ref(sources, item) for item in step['refs']]
    (OUT / 'architecture.html').write_text(chapter_html(chapter, CHAPTERS, index, sources))
    build_source_explorer(build_sources(sources))
    print('Built eight stage guides, architecture links and offline source references.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages', nargs='+', choices=PAGES,
                        help='Build only these guide pairs; leave architecture and other guides unchanged.')
    args = parser.parse_args()
    if args.pages:
        from build import md
        build_pages(OUT / 'kernels', load_sources(), md, bases=args.pages)
        print('Built selected guide pairs: ' + ', '.join(args.pages))
    else:
        build_selected()
