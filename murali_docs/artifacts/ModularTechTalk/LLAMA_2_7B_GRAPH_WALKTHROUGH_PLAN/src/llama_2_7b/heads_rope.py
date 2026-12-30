"""Build the Heads + RoPE guides and their architecture entry, without model execution."""
import copy
import html
import importlib
import re
import shutil

from catalog import HERE, OUT, load_sources, resolve
from gather_mojo_kernel import highlighted_mojo
from gather_mojo_lessons import highlighted_gather_python
from q_projection import REFERENCES as SHARED_REFERENCES

REFERENCES = SHARED_REFERENCES | {
    'rope-create': ('llama', '        rope = create_rope_embedding('),
    'rope-factory': ('config', 'def create_rope_embedding('),
    'rope-frequencies': ('rope', '    def freqs_cis_base(self)'),
    'rope-inverse': ('rope', '    def _compute_inv_freqs(self)'),
    'rope-flatten': ('rope', '    def freqs_cis(self)'),
    'rope-shared': ('transformer', '        freqs_cis = self.rope.freqs_cis'),
    'rope-call': ('attention', '        # Fused rope + split + KV store.'),
    'rope-helper': ('kernels', 'def rope_split_store_ragged('),
    'rope-custom': ('heads_custom', 'def inplace_custom('),
    'rope-chain': ('heads_custom', '    graph.device_chains[device] = out_chain'),
    'rope-device-chains': ('graph', '    device_chains: _DeviceChainMap'),
    'rope-flash-custom': ('kernels', '    return ops.inplace_custom(', 'def flash_attention_ragged('),
    'rope-page-stride': ('kv_types', '    ## Padded pages and `page_stride`'),
    'rope-cache-leaves': ('heads_cache_inputs', '    def flatten_without_attention_dispatch_metadata('),
    'rope-register': ('reg_kernels', '@extensibility.register("mo.rope_split_store.ragged.paged")'),
    'rope-cache-adapter': ('kv_kernel', 'def generic_get_paged_cache['),
    'rope-cache-fields': ('kv_kernel', '    # Thread the input tensors\' origins into the collection'),
    'rope-cache-shape': ('kv_types', 'def _compute_kv_cache_dynamic_shape_strides['),
    'rope-key-view': ('kv_types', '    def get_key_cache(self, layer_idx: Int)', 'struct PagedKVCacheCollection['),
    'rope-value-view': ('kv_types', '    def get_value_cache(self, layer_idx: Int)', 'struct PagedKVCacheCollection['),
    'rope-paged': ('rope_kernel', 'def rope_split_store_paged_ragged['),
    'rope-position': ('rope_kernel', '    def get_freq_pos('),
    'rope-body': ('rope_kernel', 'def _rope_split_store_ragged_impl['),
    'rope-worker': ('rope_kernel', '    def rope_split_store_fn['),
    'rope-ragged': ('llama_ragged_utils', 'def get_batch_from_row_offsets('),
    'rope-q': ('rope_kernel', '            if col < q_dim:'),
    'rope-k': ('rope_kernel', '            if col < qk_offset:'),
    'rope-v': ('rope_kernel', '            # V region: store directly'),
    'rope-launch': ('rope_kernel', '    var launch_shape = (total_seq_len, combined_dim)'),
    'rope-value': ('llama_fused_rope', 'def rope_value['),
    'rope-pair': ('llama_rope_math', 'def get_safetensors_idx('),
    'rope-cache-view': ('kv_types', '    def _get_cache[kv_idx: Int]', 'struct PagedKVCacheCollection['),
    'rope-cache-store': ('kv_types', '        var lut_block_idx, tok_in_block_idx = divmod(tok_idx, self.page_size)', 3),
    'rope-elementwise': ('llama_functional', 'def _elementwise_impl['),
    'rope-gpu': ('llama_elementwise_gpu', 'def _elementwise_impl_gpu['),
    'rope-grid': ('llama_elementwise_gpu', 'struct _GridStrideKernel['),
    'rope-grid-host': ('llama_elementwise_gpu', 'def _elementwise_impl_gpu_grid_stride['),
    'rope-grid-call': ('llama_elementwise_gpu', '    def __call__(self):', 'struct _GridStrideKernel['),
    'rope-grid-enqueue': ('llama_elementwise_gpu', '        ctx.enqueue_function(', 'def _elementwise_impl_gpu_grid_stride['),
    'rope-grid-count': ('llama_elementwise_gpu', '    var num_blocks: Int = clamp(', 'def _elementwise_impl_gpu_grid_stride['),
    'rope-a100-family': ('heads_cuda_targets', 'comptime NvidiaAmpereDatacenterFamily ='),
    'rope-a100-target': ('heads_cuda_targets', 'comptime A100 ='),
    'rope-block-sizing': ('llama_elementwise_gpu', '    comptime registers_per_thread = 255', 'def _elementwise_impl_gpu['),
    'rope-block-override': ('llama_elementwise_gpu', '    comptime block_size = get_defined_int[', 'def _elementwise_impl_gpu['),
    'rope-unflatten': ('llama_elementwise_gpu', 'def _start_indices_of_nth_element['),
    'rope-length': ('kv_types', '    def cache_length(self, batch_idx: Int)', 'struct PagedKVCache['),
    'rope-tile-load': ('llama_tile_tensor', '    def load['),
    'rope-tile-store': ('llama_tile_tensor', '    def store['),
    'rope-raw-load': ('llama_tile_tensor', '    def _load_storage['),
    'rope-raw-store': ('llama_tile_tensor', '    def _store_storage['),
    'rope-cast': ('heads_cast', 'def cast_saturating['),
    'rope-complex': ('heads_complex', '    def __mul__(self, rhs: Self)'),
    'rope-interleave': ('heads_simd', '    def interleave(self, other: Self)'),
    'rope-deinterleave': ('heads_simd', '    def deinterleave('),
    'rope-pointer-load': ('heads_pointer', '    def unsafe_load['),
    'rope-pointer-store': ('heads_pointer', '    def unsafe_store['),
    'rope-pointer-pop-load': ('heads_pointer', '        var result = __mlir_op.`pop.load`['),
    'rope-pointer-pop-store': ('heads_pointer', '    def _store['),
    'rope-pdl': ('heads_pdl', 'struct PDL['),
    'rope-unfused': ('kernels', 'def _rope_split_store_ragged_unfused('),
}

# Consecutive source ranges: every callback line belongs to exactly one part.
CALLBACK_PARTS = [
    ('capture', '    def rope_split_store_fn['),
    ('entry', '        comptime simd_width = width'),
    ('alignment', '        # Guard: simd_width >= 2'),
    ('request', '            # Hoist batch index lookup'),
    ('q-index', '            if col < q_dim:'),
    ('q-interleaved', '                comptime if interleaved:'),
    ('q-halves', '                else:'),
    ('q-return', '                return'),
    ('k-index', '            if col < qk_offset:'),
    ('k-interleaved', '                comptime if interleaved:'),
    ('k-halves', '                else:'),
    ('k-return', '                return'),
    ('v-store', '            # V region: store directly'),
]


def callback_ranges(sources):
    lines = sources['rope_kernel']['text'].splitlines()
    cursor = 0
    starts = []
    for key, needle in CALLBACK_PARTS:
        cursor = next(i for i in range(cursor, len(lines)) if lines[i].startswith(needle))
        starts.append((key, cursor))
        cursor += 1
    end = next(i for i in range(cursor, len(lines)) if lines[i].startswith('    var launch_shape'))
    return {key: (start + 1, starts[i + 1][1] if i + 1 < len(starts) else end)
            for i, (key, start) in enumerate(starts)}


def callback_link(sources, key, label):
    first, last = callback_ranges(sources)[key]
    return (f'<a href="../sources.html?file=rope_kernel&amp;line={first}" '
            f'target="_blank" rel="noopener" data-walk="{key}" '
            f'data-first="{first}" data-last="{last}" '
            f'title="{html.escape(sources["rope_kernel"]["path"])}:{first}–{last}">'
            f'{html.escape(html.unescape(label))} · L{first}–{last}</a>')

# Literal anchors: the renderer takes exact, contiguous code from the source catalog.
SNIPPETS = {
    'frequency': ('rope', '        if self._freqs_cis is None:', '        return TensorValue(self._freqs_cis)', '    def freqs_cis_base(self)'),
    'python-call': ('attention', '        # Fused rope + split + KV store.', '        xq = xq.reshape((-1, self.n_heads, self.kv_params.head_dim))'),
    'op-result': ('kernels', '    return ops.inplace_custom(', '    )[0].tensor', 'def rope_split_store_ragged('),
    'chain': ('heads_custom', '    graph = Graph.current', '    graph.device_chains[device] = out_chain', 'def inplace_custom('),
    'adapter': ('reg_kernels', '@extensibility.register("mo.rope_split_store.ragged.paged")', '        )', 'struct Struct_rope_split_store_ragged_paged'),
    'cache-views': ('rope_kernel', '    var cuda_ctx: Optional[DeviceContext] = None', '    ](qkv, input_row_offsets, freqs_cis, k_cache, v_cache, q_output, cuda_ctx)', 'def rope_split_store_paged_ragged['),
    'position': ('rope_kernel', '            var bi: Int = get_batch_from_row_offsets(', '            var cache_pos = k_cache.cache_length(bi) + ti'),
    'q-interleaved': ('rope_kernel', '                comptime if interleaved:', '                    )', '            if col < q_dim:'),
    'q-halves': ('rope_kernel', '                    var head_start = col - hdi', '                    var res = rope_value(val, freq)'),
    'value': ('llama_fused_rope', '    var x_re, x_im = val.cast[freq_dtype]().deinterleave()', '    return rebind[SIMD[dtype, width]](r.re.interleave(r.im).cast[dtype]())'),
    'pair': ('llama_rope_math', 'def get_safetensors_idx(', '    return (head_dim_idx // 2, head_dim_idx // 2 + head_size // 2)'),
    'v-store': ('rope_kernel', '            # V region: store directly', '            )', '            # V region: store directly'),
    'launch': ('rope_kernel', '    var launch_shape = (total_seq_len, combined_dim)', '    )', '    var launch_shape = (total_seq_len, combined_dim)'),
    'cache-selectors': ('kv_types', '    def get_key_cache(self, layer_idx: Int)', '        return self._get_cache[1](layer_idx)', 'struct PagedKVCacheCollection['),
    'grid-enqueue': ('llama_elementwise_gpu', '        var k = _GridStrideKernel[', '        )', 'def _elementwise_impl_gpu_grid_stride['),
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


def link(sources, key, label):
    ref = spec(sources, key)
    alias, line = ref['file'], ref['line']
    return (f'<a href="../sources.html?file={alias}&amp;line={line}" '
            f'target="_blank" rel="noopener" '
            f'title="{html.escape(sources[alias]["path"])}:{line}">{html.escape(html.unescape(label))}</a>')


def source_span(sources, key):
    alias, first, last, *scopes = SNIPPETS[key]
    lines = sources[alias]['text'].splitlines()
    scope = next(i for i, line in enumerate(lines) if scopes[0] in line) if scopes else 0
    # Adapter starts at its decorator immediately before the struct scope.
    if key == 'adapter':
        scope -= 1
    start = next(i for i in range(scope, len(lines)) if first in lines[i])
    end = next(i for i in range(start, len(lines)) if lines[i] == last or (not last.startswith(' ') and last in lines[i]))
    # Include the complete small block when its first closing parenthesis is internal.
    if key == 'adapter':
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('@extensibility.register')) - 1
    elif key == 'q-interleaved':
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == '                else:') - 1
    elif key == 'v-store':
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('    var launch_shape')) - 1
    elif key == 'launch':
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == '        rope_split_store_fn, launch_shape, device_ctx') + 1
    elif key == 'grid-enqueue':
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == '            attributes=pdl_launch_attributes(_PDL_LEVEL),') + 1
    while not lines[end].strip():
        end -= 1
    return alias, start + 1, end + 1, '\n'.join(lines[start:end + 1])


def render_text(raw, sources, md):
    held = {}
    def hold(value):
        token = f'HEADSROPETOKEN{len(held)}END'
        held[token] = value
        return token

    def answer(match):
        ident, title, content = match.groups()
        body = render_text(content, sources, md)
        return hold('</pre>'
                    f'<details class="heads-answer" id="{ident}">'
                    f'<summary>{html.escape(title)}</summary>'
                    f'<div class="heads-answer-body">{body}</div></details>'
                    '<pre tabindex="0" class="heads-full-stack">')

    raw = re.sub(r'<!-- answer:([a-z0-9-]+)\|([^\n]+) -->\n(.*?)\n<!-- /answer -->',
                 answer, raw, flags=re.S)

    def fenced_code(match):
        language, code = match.groups()
        highlighter = {'python': highlighted_gather_python, 'mojo': highlighted_mojo}.get(language, html.escape)
        return hold(f'<pre tabindex="0"><code class="language-{language}">{highlighter(code)}</code></pre>')

    raw = re.sub(r'```(python|mojo|text)\n(.*?)\n```', fenced_code, raw, flags=re.S)

    def snippet(match):
        alias, first, last, code = source_span(sources, match[1])
        path = sources[alias]['path']
        highlighter = highlighted_gather_python if path.endswith('.py') else highlighted_mojo
        return hold(f'<figure class="q-source"><figcaption>SOURCE · <a href="../sources.html?file={alias}&amp;line={first}" target="_blank" rel="noopener">{html.escape(path)}:{first}–{last}</a></figcaption>'
                    f'<pre tabindex="0" data-file="{alias}" data-first="{first}" data-last="{last}"><code>{highlighter(code)}</code></pre></figure>')

    raw = re.sub(r'\[\[snippet:([a-z-]+)\]\]', snippet, raw)
    raw = re.sub(r'\[\[walk:([a-z-]+)\|([^\n]+?)\]\]',
                 lambda m: hold(callback_link(sources, m[1], m[2])), raw)
    raw = re.sub(r'\[\[([a-z0-9-]+)\|([^\n]+?)\]\]', lambda m: hold(link(sources, m[1], m[2])), raw)
    assert '[[' not in raw
    body = md(raw)
    for token, value in held.items():
        body = body.replace(f'<p>{token}</p>', value).replace(token, value)
    return re.sub(r'(<table>.*?</table>)', r'<div class="table-scroll">\1</div>', body, flags=re.S)


def build_pages(folder, sources, md):
    for slug, title in [('heads_rope', 'Heads + RoPE · call stack tree'),
                        ('heads_rope_algo_py_mojo', 'Heads + RoPE · Python ↔ Mojo')]:
        raw = (HERE / f'{slug}.md').read_text()
        sections = re.findall(r'<!-- section:([a-z0-9-]+)\|([^\n]+) -->\n(.*?)(?=<!-- section:|\Z)', raw, re.S)
        body = render_text(raw.split('<!-- section:', 1)[0], sources, md)
        for ident, label, content in sections:
            body += (f'<details class="q-section" id="{ident}"><summary>{html.escape(label)}</summary>'
                     '<div class="q-content">' + render_text(content, sources, md) + '</div></details>')
        page = ('<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark">'
                f'<title>{title}</title><script src="gather_mojo_theme.js"></script>'
                '<link rel="stylesheet" href="gather_mojo_basics.css"><link rel="stylesheet" href="q_projection_algo_py_mojo.css">'
                '<style>.heads-tree{border:1px solid var(--border);border-radius:6px;overflow:hidden}'
                '.heads-tree>.heads-full-stack{border:0;border-radius:0;margin:0;padding-block:0}'
                '.heads-tree>.heads-full-stack:first-child{padding-top:15px}'
                '.heads-tree>.heads-full-stack:last-child{padding-bottom:15px}'
                '.heads-answer{margin:0 12px;border-left:3px solid var(--link);background:var(--note)}'
                '.heads-answer,.q-section{scroll-margin-top:54px}'
                '.heads-answer>summary{padding:9px 12px;cursor:pointer;font-weight:700;color:var(--link)}'
                '.heads-answer-body{padding:1px 14px 14px;min-width:0}'
                '.heads-answer-body pre{font-size:13px;line-height:1.6}'
                '.heads-answer-body math{font-size:1.15em}'
                '.heads-equation{overflow:auto;padding:12px 6px}'
                '.heads-enqueue{background:#ff79b040;color:#ffe0ef;border-radius:3px;padding:2px 4px;font-weight:700}'
                '.heads-enqueue a,.heads-enqueue a:visited{color:inherit}'
                ':root[data-theme="light"] .heads-enqueue{background:#bd286c24;color:#71123c}'
                '.heads-view-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:14px 0}'
                '.heads-view-pair>div{border:1px solid var(--link);border-top:4px solid var(--link);border-radius:6px;padding:12px;overflow-wrap:anywhere}'
                '.heads-view-pair>div:last-child{border-color:var(--enqueue-pink)}'
                '.heads-view-pair p{margin:6px 0}'
                '@media(max-width:600px){.heads-answer{margin:0 4px}.heads-answer-body{padding-inline:8px}}'
                '@media(max-width:600px){.heads-view-pair{grid-template-columns:1fr}}'
                '</style>'
                '</head><body><label id="theme-picker" class="theme-picker" hidden>Theme '
                '<select id="theme-select" aria-label="Choose page theme"><option value="dark">VS Code dark</option>'
                '<option value="light">Light</option><option value="codex">Codex CLI prompt shell</option></select></label>'
                f'<main id="main"><h1>{title}</h1><nav aria-label="Heads and RoPE guides">'
                '<a href="../architecture.html">Architecture table</a> · <a href="heads_rope.html">Call stack tree</a> · '
                '<a href="heads_rope_algo_py_mojo.html">Kernel implementation</a> · <a href="q_projection.html">Previous: QKV projection</a></nav>'
                '<div class="q-controls" hidden><button type="button" data-open="true">Expand all sections</button>'
                '<button type="button" data-open="false">Collapse all sections</button></div>'
                + body + '</main><script src="q_projection_algo_py_mojo.js"></script></body></html>')
        assert len(page.encode()) <= 100 * 1024
        (folder / f'{slug}.html').write_text(page)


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
    for asset in ('architecture.css', 'architecture_files.js'):
        shutil.copyfile(HERE / asset, OUT / asset)
    build_source_explorer(build_sources(sources))
    print('Built Heads + RoPE guides, architecture table, and offline source explorer.')


if __name__ == '__main__':
    from build import build_sources, build_source_explorer, md
    for filename in sorted(HERE.glob('chapters_*.py')):
        importlib.import_module(filename.stem)
    sources = load_sources()
    build_pages(OUT / 'kernels', sources, md)
    build_source_explorer(build_sources(sources))
    print('Built Heads + RoPE guides and their offline source references.')
