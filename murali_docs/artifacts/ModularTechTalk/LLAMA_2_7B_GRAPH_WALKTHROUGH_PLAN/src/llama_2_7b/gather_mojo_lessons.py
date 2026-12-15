"""Small, static beginner readers beside the complete gather file call tree."""
import html
import re
import shutil
from pathlib import Path

from gather_file_walkthrough import (
    ALIAS, GROUPS, REFERENCES, inventory, reference, source_link,
)

HERE = Path(__file__).resolve().parent
READERS = (
    ('gather_mojo_basics', '1 · Read gather’s Mojo syntax',
     'Compile time → tensor contracts → callbacks → SIMD; explain each choice'),
    ('gather_mojo_execution', '2 · Follow one embedding value',
     'Overload → guards → coordinates → load/store → fusion; actual Llama dimensions'),
    ('gather_mojo_helpers', '3 · Understand the rest of the file',
     'Shape buffers, views and all 37 registered operations; reasons and worked examples'),
)
EXTRA_REFERENCES = {
    'register-api': ('registration_api', 'def register('),
    'shape-api': ('registration_api', 'def register_shape_function('),
    'tensor-view': ('gather_tensor_access', 'struct ManagedTensorSlice['),
    'tensor-project': ('gather_tensor_access', '    def to_tile_tensor['),
    'fused-types': ('gather_tensor_access', 'comptime _FusedInputTensor ='),
    'lambda-load': ('gather_tensor_access', '    def _lambda_load['),
    'fused-load': ('gather_tensor_access', '    def _fused_load['),
    'lambda-store': ('gather_tensor_access', '    def _lambda_store['),
    'tile-trait': ('llama_tensor_abi', 'trait TileTensorable('),
    'coordinate-loop': ('llama_gather', '    # Get the indices of the index.'),
    'rank-check': ('llama_gather', '    comptime assert coords.rank == output_shape.size'),
    'target-width': ('llama_gather', '    comptime target_simd_width ='),
    'error-slot': ('llama_gather', '        # Create an error reporting location'),
    'error-report': ('llama_gather', '        # Check for bounds errors after elementwise'),
    'shape-loop': ('llama_gather', '    # NOTE it\'s written this way instead of 3 separate for-loops'),
    'concat-capture': (ALIAS, '        # Copy-capture `inputs` into the device-kernel closure.'),
    'concat-shape': (ALIAS, 'def concat_shape_fn['),
    'split-tuple': (ALIAS, '        var output_bufs = StaticTuple['),
    'mutable': (ALIAS, 'struct MutableStore(ElementwiseUnaryOp):'),
    'scatter-update': (ALIAS, 'struct ScatterNDAdd:'),
    'runtime-scatter': (ALIAS, 'struct ScatterAdd:'),
    'broadcast': (ALIAS, 'struct BroadcastTo:'),
    'transpose': (ALIAS, 'struct Transpose:'),
    'reshape': (ALIAS, 'struct StaticReshape:'),
    'slice': (ALIAS, 'struct Slice:'),
    'advanced-set': (ALIAS, 'struct AdvancedIndexingSetItem:'),
}

# These are exact source excerpts, not new standalone Mojo programs. End markers
# are exclusive; the source link always opens the complete original definition.
EXCERPTS = {
    'signature': (ALIAS, '@extensibility.register("mo.gather")', '        @inline(.always)'),
    'input': (ALIAS, '        @inline(.always)\n        def input_fn[',
              '        @inline(.always)\n        def indices_fn[', 'struct Gather:'),
    'indices': (ALIAS, '        @inline(.always)\n        def indices_fn[',
                '        @inline(.always)\n        def output_fn[', 'struct Gather:'),
    'output': (ALIAS, '        @inline(.always)\n        def output_fn[',
               '        gather[', 'struct Gather:'),
    'call': (ALIAS, '        gather[', '\n\n\n# TODO(GEX-4377)', 'struct Gather:'),
    'shape': (ALIAS, '@extensibility.register_shape_function("mo.gather")',
              '@extensibility.register("mo.gather_sum")'),
    'coord-loop': ('llama_gather', '    # Get the indices of the index.',
                   '    # The index we are gathering.'),
    'shape-loop': ('llama_gather', '    # NOTE it\'s written this way instead of 3 separate for-loops',
                   '\n    return output_shape', 'def gather_shape['),
}


def operation_id(op):
    return 'op-' + re.sub(r'[^a-z0-9]+', '-', op.lower()).strip('-')


def excerpt(sources, name):
    alias, start, end, *scope = EXCERPTS[name]
    text = sources[alias]['text']
    begin = text.index(start, text.index(scope[0]) if scope else 0)
    finish = text.index(end, begin + len(start))
    line = 1 + text.count('\n', 0, begin)
    code = text[begin:finish].rstrip()
    # The source text is not reindented, modernized or replaced with pseudocode.
    return ('<div class="mojo-excerpt"><p>Exact pinned source excerpt · '
            + source_link(sources, alias, line, f'open full file at L{line}')
            + '</p><pre><code>' + html.escape(code) + '</code></pre></div>')


def render(text, sources, md):
    refs = REFERENCES | EXTRA_REFERENCES
    used = set(re.findall(r'\[\[([a-z-]+)\|', text))
    assert used <= refs.keys(), ('unknown beginner source reference', used - refs.keys())
    links = {}

    def hold_link(match):
        token = f'GATHERREF{len(links)}TOKEN'
        label = ' '.join(match[2].split())
        links[token] = reference(sources, match[1], label, refs)
        return token

    # Resolve markers before Markdown so wrapped labels work equally well in
    # prose, tables and code trees, then restore links inside rendered code.
    text = re.sub(r'\[\[([a-z-]+)\|(.*?)\]\]', hold_link, text, flags=re.S)
    body = md(text)
    for token, link in links.items():
        body = body.replace(token, link)
    body = re.sub(r'<p>EXCERPT:([a-z-]+)</p>',
                  lambda m: excerpt(sources, m[1]), body)
    return body


def operations(sources):
    from gather_mojo_operations import CALLEES, EXAMPLES

    rows, shapes = inventory(sources)
    assert set(EXAMPLES) == set(rows), ('beginner operation coverage', set(EXAMPLES) ^ set(rows))
    result = []
    for title, entries in GROUPS:
        result.append('<h3>' + html.escape(title) + '</h3>')
        for op, target, description in entries:
            row = rows[op]
            why, example = EXAMPLES[op]
            implementation = (reference(sources, op, target, CALLEES)
                              if op in CALLEES else html.escape(target))
            tree = (source_link(sources, ALIAS, row['line'], op) + '\n└─ '
                    + source_link(sources, ALIAS, row['execute'], row['symbol'] + '.execute')
                    + '\n   ├─ BODY: ' + implementation
                    + '\n   └─ ' + html.escape(description))
            shape = ('<p>Separate shape entry: '
                     + source_link(sources, ALIAS, shapes[op]['line'], shapes[op]['symbol'])
                     + '.</p>') if op in shapes else ''
            result.append('<section class="mojo-operation" id="' + operation_id(op) + '"><h4>'
                          + html.escape(op) + '</h4><pre><code>' + tree + '</code></pre>'
                          + '<p><b>Why this form?</b> ' + html.escape(why) + '</p>'
                          + '<pre><code>' + html.escape(example) + '</code></pre>' + shape
                          + '<p class="mojo-return"><a href="gather.html#gather-file-e">'
                          'Back to the complete source map</a></p></section>')
    return '\n'.join(result)


def build_pages(folder, sources, md, shell):
    nav = '<nav class="mojo-navigation" aria-label="Gather beginner readers">'
    nav += '<a href="gather.html#gather-file-walkthrough">← Gather call tree</a>'
    nav += ''.join(f'<a href="{slug}.html">{html.escape(title)}</a>' for slug, title, _ in READERS)
    nav += '</nav>'
    for slug, title, subtitle in READERS:
        body = render((HERE / (slug + '.md')).read_text(), sources, md)
        if slug == 'gather_mojo_helpers':
            assert body.count('<p>OPERATION_EXAMPLES</p>') == 1
            body = body.replace('<p>OPERATION_EXAMPLES</p>', operations(sources))
        assert 'EXCERPT:' not in body and not re.search(r'\[\[[a-z-]+\|', body)
        page = shell(title, subtitle, '<article class="gather-mojo">' + nav + body + nav + '</article>')
        page = page.replace('</head>', '<link rel="stylesheet" href="gather_mojo.css"></head>')
        assert len(page.encode()) < 100 * 1024, (slug, len(page.encode()))
        (folder / (slug + '.html')).write_text(page)
    shutil.copyfile(HERE / 'gather_mojo.css', folder / 'gather_mojo.css')
