#!/usr/bin/env python3
"""Build the two MiniMax deep readers without rebuilding other pending lessons.

Only documentation is written. Source links resolve against the local checkout;
the linked files are copied as text into an offline, line-addressable viewer.
"""
from pathlib import Path
import ast
import hashlib
import html
import json
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = next(p for p in HERE.parents if (p / 'max/python/max').is_dir())
OUT = BASE / 'link_htmls/minimax_m2_7'
LLAMA = BASE.parent / 'LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b'
REV = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def literal_mapping(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError((path, name))


FILES = {'l_' + k: v for k, v in literal_mapping(LLAMA / 'catalog.py', 'PATHS').items()}
FILES.update(literal_mapping(HERE / 'build.py', 'FILES'))
FILES.update({
    'batch_mm': 'max/python/max/pipelines/architectures/minimax_m2/batch_processor.py',
    'embedding': 'max/python/max/nn/embedding.py',
    'broadcast_graph': 'max/python/max/graph/ops/broadcast.py',
    'allreduce_layer': 'max/python/max/nn/comm/allreduce.py',
    'dp': 'max/python/max/nn/data_parallelism/split_batch.py',
    'quant_ops': 'max/python/max/nn/quant_ops.py',
    'quant_config': 'max/python/max/nn/quant_config.py',
    'quant_graph_custom': 'max/python/max/graph/ops/custom.py',
    'tma_state': 'max/kernels/src/layout/tma_async.mojo',
    'ep_config': 'max/python/max/nn/comm/ep/ep_config.py',
    'ep_init': 'max/python/max/nn/comm/ep/ep_init.py',
    'qk_rope': 'max/kernels/src/nn/fused_qk_rope.mojo',
    'norm_cache': 'max/kernels/src/nn/kv_cache.mojo',
    'qkv_kernel': 'max/kernels/src/nn/kv_cache_ragged.mojo',
    'sm100_attention': 'max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo',
    'sm100_attention_body': 'max/kernels/src/nn/attention/gpu/nvidia/sm100/kernel.mojo',
    'attn_load': 'max/kernels/src/nn/attention/gpu/nvidia/sm100/load_warp.mojo',
    'attn_mma': 'max/kernels/src/nn/attention/gpu/nvidia/sm100/mma_warp.mojo',
    'attn_softmax': 'max/kernels/src/nn/attention/gpu/nvidia/sm100/softmax_warp.mojo',
    'attn_correct': 'max/kernels/src/nn/attention/gpu/nvidia/sm100/correction_warp.mojo',
    'sm100_config': 'max/kernels/src/linalg/matmul/gpu/sm100_structured/structured_kernels/config.mojo',
    'gpu_memory': 'max/mojo/max/gpu/memory/memory.mojo',
    'gpu_sync': 'max/mojo/max/gpu/sync/sync.mojo',
    'rms_adapter': 'max/kernels/src/graph_compiler/builtin_kernels/reductions.mojo',
    'rms_body': 'max/kernels/src/graph_compiler/builtin_kernels/rowwise_normalization.mojo',
    'rms_monoids': 'max/kernels/src/graph_compiler/builtin_kernels/monoids.mojo',
    'rms_block_sum': 'max/mojo/max/gpu/primitives/block.mojo',
    'rms_warp_sum': 'max/mojo/max/gpu/primitives/warp.mojo',
    'rowwise': 'max/kernels/src/algorithm/rowwise.mojo',
    'rowwise_gpu': 'max/kernels/src/algorithm/gpu/rowwise.mojo',
    'rowwise_types': 'max/kernels/src/algorithm/rowwise_types.mojo',
    'elementwise_gpu': 'max/mojo/max/algorithm/backend/gpu/elementwise.mojo',
    'elementwise_host': 'max/mojo/max/algorithm/functional.mojo',
    'cuda_targets': 'max/mojo/max/_plugin/cuda/targets.mojo',
    'simd_info': 'Mojo/stdlib/std/sys/info.mojo',
    'grid_controls': 'max/mojo/max/gpu/primitives/grid_controls.mojo',
    'gather_gpu': 'max/kernels/src/nn/gather_scatter.mojo',
    'gather_adapter': 'max/kernels/src/graph_compiler/builtin_kernels/gather_scatter.mojo',
    'gather_rmo_types': 'GraphCompiler/lib/RMODialect/RMOMOAnalogueOps.cpp',
    'mgp_primitives': 'max/kernels/src/graph_compiler/builtin_primitives/primitives.mojo',
    'mgp_buffer_reuse': 'GraphCompiler/lib/MGPDialect/Transforms/SimpleBufferReusePass.cpp',
    'mgp_buffer_lifetime': 'GraphCompiler/lib/MGPDialect/Dialect/MGPBufferLifetimeAnalysis.cpp',
    'compiler_passes': 'GraphCompiler/docs/Passes.md',
    'mojo_closures': 'Mojo/docs/site/manual/functions/closures.mdx',
    'allreduce_gpu': 'max/kernels/src/comm/allreduce.mojo',
    'allgather_gpu': 'max/kernels/src/comm/allgather.mojo',
    'ep_quant': 'max/kernels/src/shmem/ep_quantization.mojo',
    'device_mojo': 'max/mojo/max/gpu/host/_legacy/device_context.mojo',
})
LINKS = []
USED = {}


def source(alias, needle='', label=None):
    path = FILES[alias]
    text = (ROOT / path).read_text()
    lines = text.splitlines()
    exact = re.fullmatch(r'@(\d+)', needle)
    hits = [int(exact[1])] if exact else ([i + 1 for i, s in enumerate(lines) if needle in s] if needle else [1])
    if not hits:
        raise ValueError(f'Missing source anchor {alias}: {needle!r}')
    line = hits[0]
    if not 1 <= line <= len(lines):
        raise ValueError(f'Source line out of range: {alias}:{line}')
    if exact:
        needle = lines[line-1].strip()
    USED[alias] = (path, text)
    LINKS.append(dict(alias=alias, path=path, needle=needle, line=line))
    return (f'<a class="source" href="deep_sources.html?file={alias}&amp;line={line}#L{line}" '
            f'target="_blank" rel="noopener" title="{html.escape(path)} · L{line}">'
            f'{html.escape(label or needle or alias)} ↗</a>')


def inline(raw):
    # Resolve links before escaping, then restore only generated trusted markup.
    values = []
    def take(m):
        values.append(source(*m.group(1).split('|')))
        return f'@@LINK{len(values)-1}@@'
    raw = re.sub(r'\[\[([^\n]*?)\]\](?!\])', take, raw)
    raw = html.escape(raw)
    raw = re.sub(r'\{(MEM|GPU|SYNC|IR|SHAPE|HOST|OUTPUT|FAIL):((?:[^{}]|\{[^{}]*\})+)\}',
                 lambda m: f'<mark class="hl-{m[1].lower()}">{m[2]}</mark>', raw)

    def format_span(match):
        code, strong, emphasis = match.groups()
        if code is not None:
            return f'<code>{code}</code>'
        tag = 'strong' if strong is not None else 'em'
        content = re.sub(r'`([^`]+)`', r'<code>\1</code>', strong or emphasis)
        return f'<{tag}>{content}</{tag}>'

    raw = re.sub(
        r'`([^`]+)`|\*\*([^*\n]+)\*\*|(?<![\w*])\*([^\s*](?:[^*\n]*[^\s*])?)\*(?![\w*])',
        format_span,
        raw,
    )
    for i, value in enumerate(values):
        raw = raw.replace(f'@@LINK{i}@@', value)
    return raw


def prose(raw):
    """Small deliberate markup: fenced diagrams, paragraphs, source links."""
    blocks = re.split(r'(```[^\n]*\n.*?\n```)', raw.strip(), flags=re.S)
    rendered = []
    for block in blocks:
        if block.startswith('```'):
            language, body = block[3:-3].split('\n', 1)
            rendered.append(f'<pre class="diagram {html.escape(language)}"><code>{inline(body.rstrip())}</code></pre>')
        else:
            for p in re.split(r'\n\s*\n', block.strip()):
                if p:
                    lines = p.strip().splitlines()
                    if (len(lines) >= 2 and lines[0].startswith('|')
                            and re.fullmatch(r'[| :\-]+', lines[1])):
                        rows = [[inline(cell.strip()) for cell in line.strip().strip('|').split('|')]
                                for line in [lines[0], *lines[2:]]]
                        rendered.append('<div class="table-scroll"><table><thead><tr>'
                                        + ''.join('<th>' + cell + '</th>' for cell in rows[0])
                                        + '</tr></thead><tbody>'
                                        + ''.join('<tr>' + ''.join('<td>' + cell + '</td>' for cell in row)
                                                  + '</tr>' for row in rows[1:])
                                        + '</tbody></table></div>')
                    else:
                        rendered.append('<p>' + inline(p.strip()).replace('\n', ' ') + '</p>')
    return ''.join(rendered)


def comments_from(path):
    result = {}
    for part in re.split(r'^@@ ', path.read_text(), flags=re.M)[1:]:
        head, body = part.split('\n', 1)
        ident, title = head.split(' | ', 1)
        result.setdefault(ident, []).append((title, prose(body)))
    return result


def parse_outline(raw):
    root = dict(label='MiniMax M2.7 · one lifecycle, call and dependency tree', ident='root', children=[])
    stack = [(-1, root)]
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        depth = (len(line) - len(line.lstrip())) // 2
        label = line.strip()
        ident = ''
        if label.startswith('@'):
            ident, label = label[1:].split(' ', 1)
        node = dict(label=label, ident=ident, children=[])
        while stack[-1][0] >= depth:
            stack.pop()
        stack[-1][1]['children'].append(node)
        stack.append((depth, node))
    return root


def render_tree(root, comments):
    inventory = []
    def visit(node, depth, parent):
        ident = node['ident'] or f'call-{len(inventory)}'
        inventory.append(dict(id=ident, parent=parent, depth=depth, label=node['label']))
        label = inline(node['label'])
        if node.get('source_alias'):
            label += ' ' + source(node['source_alias'], '@'+str(node['source_line']), 'SOURCE · L'+str(node['source_line']))
        note_html = ''.join(f'<details class="comment"><summary>Comments · {title}</summary><div>{body}</div></details>'
                            for title, body in comments.get(ident, []))
        children = ''.join(visit(c, depth+1, ident) for c in node['children'])
        return (f'<li id="{ident}" style="--depth:{depth};--rail:var(--depth-{depth})">'
                f'<div class="call">{label}</div>{note_html}' +
                (f'<ul>{children}</ul>' if children else '') + '</li>')
    rendered = '<ul class="call-tree">' + visit(root, 0, '') + '</ul>'
    missing = set(comments) - {x['id'] for x in inventory}
    assert not missing, f'Comments without call node: {missing}'
    return rendered, inventory


def header(title, links):
    return f'''<!doctype html><html lang="en" data-theme="dark"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · MiniMax M2.7</title><link rel="stylesheet" href="deep_reader.css">
<script src="deep_reader.js" defer></script></head><body><header>
<div class="top"><a href="architecture.html">MiniMax M2.7 · 230B</a>
<label>Theme <select id="theme"><option>dark</option><option>light</option><option>codex</option></select></label></div>
<h1>{html.escape(title)}</h1><nav><a href="full_call_stack.html">Full lifecycle tree</a>
<a href="kernel_math_py_mojo.html">Math + GPU kernels</a><a href="kernels/moe_algo_py_mojo.html">Existing MoE walkthrough</a>
<a href="../../../LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/link_htmls/llama_2_7b/full_call_stack.html">Llama reference</a></nav>
<div class="controls"><label>Jump <select id="jump"><option value="">Choose a point</option>{''.join(f'<option value="{i}">{t}</option>' for i,t in links)}</select></label>
<button id="close-notes" type="button">Close comments</button><label>Find <input id="find" type="search" placeholder="Q norm, transfer, expert…"></label><button id="find-next" type="button">Next</button><output id="find-count"></output></div>
<p class="legend"><mark class="hl-ir">COMPILER</mark> <mark class="hl-mem">MEMORY</mark> <mark class="hl-gpu">KERNEL / GPU</mark> <mark class="hl-sync">ORDER / SYNC</mark> <mark class="hl-shape">SHAPE / WATCH</mark></p>
<p class="evidence">SOURCE · inspected MAX {REV[:12]} · pinned checkpoint 0a6536713b0b · 1 January 2027. Examples are mathematical illustrations. GPU-LAB · no model execution or measured launches.</p></header><main>'''


def footer():
    return '''</main><footer>Read a source link in a new tab. Comments keep object diagrams, buffers and numerical examples beside their call.
<a href="deep_sources.html">Offline source explorer</a> · <a href="../../../ModularTeamTechTalkPdf/GEX%20Overview.pdf">GEX Overview</a>
</footer></body></html>'''


def write_sources():
    # Reuse existing, byte-identical source snapshots where possible. Own source
    # snapshots cover the additional files; no original code is changed.
    snap = OUT / 'deep_sources'
    snap.mkdir(exist_ok=True)
    manifest = {}
    for alias, (path, text) in USED.items():
        manifest[alias] = dict(path=path, lines=len(text.splitlines()),
                             sha256=hashlib.sha256(text.encode()).hexdigest(), revision=REV)
        (snap / f'{alias}.js').write_text('window.DEEP_SOURCE_TEXT = ' + json.dumps(text) + ';\n')
    (snap / 'manifest.js').write_text('window.DEEP_SOURCE_MANIFEST = ' + json.dumps(manifest, indent=2) + ';\n')
    (BASE / 'evidence/deep_source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (BASE / 'evidence/deep_source_links.json').write_text(json.dumps(LINKS, indent=2)+'\n')


def integrate_architecture():
    """Add entry links while preserving the existing architecture page content."""
    path = OUT / 'architecture.html'
    if not path.exists():
        return
    content = path.read_text()
    if 'aria-label="Deep MiniMax walkthroughs"' in content:
        return
    links = ('<nav aria-label="Deep MiniMax walkthroughs" '
             'style="display:flex;gap:18px;flex-wrap:wrap;margin:8px 0 18px">'
             '<a href="full_call_stack.html">Full call stack · entire lifecycle ↗</a>'
             '<a href="kernel_math_py_mojo.html">All blocks · math + GPU kernels ↗</a></nav>')
    heading = re.search(r'<div class="heading">.*?</div>', content, flags=re.S)
    if heading is None:
        heading = re.search(r'</h1>', content)
    if not heading:
        raise ValueError('Architecture page has no main heading for walkthrough links')
    content = content[:heading.end()] + links + content[heading.end():]
    path.write_text(content)


def main():
    LINKS.clear()
    USED.clear()
    outline = parse_outline((HERE / 'full_call_stack.tree').read_text())
    comments = comments_from(HERE / 'full_call_stack_comments.md')
    from full_call_stack_expanded import expand
    expand(outline, comments)
    body, inventory = render_tree(outline, comments)
    jumps = [(n['id'], n['label'].split(' · ', 1)[-1]) for n in inventory if n['depth'] == 1]
    (OUT / 'full_call_stack.html').write_text(header('Full call stack · setup to generated token', jumps)+body+footer())
    (OUT / 'full_call_stack_inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    algo = HERE / 'kernel_math_sections.py'
    if algo.exists():
        from kernel_math_sections import build
        sections = build()
        page = header('All blocks · mathematics and GPU implementation', [(i,t) for i,t,_ in sections])
        for ident, title, body in sections:
            page += (f'<details class="math-section" id="{ident}">'
                     f'<summary><h2>{html.escape(title)}</h2></summary>'
                     f'{body}</details>')
        (OUT / 'kernel_math_py_mojo.html').write_text(page+footer())
    for name in ['deep_reader.css', 'deep_reader.js', 'deep_sources.html', 'deep_sources.js']:
        shutil.copy2(HERE/name, OUT/name)
    write_sources()
    integrate_architecture()
    print(f'Full tree: {len(inventory)} nodes; {sum(map(len,comments.values()))} comments; {len(USED)} source files; {len(LINKS)} resolved links')


if __name__ == '__main__':
    import sys
    sys.modules['deep_build'] = sys.modules[__name__]
    main()
