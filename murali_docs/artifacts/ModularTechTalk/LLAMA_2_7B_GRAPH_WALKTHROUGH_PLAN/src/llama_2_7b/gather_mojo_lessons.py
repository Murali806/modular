"""A standalone gather Q&A and the retained Mojo helper reference."""
import html
from html.parser import HTMLParser
import json
import re
import shutil
import textwrap
from pathlib import Path

from gather_mojo_comment_assets import externalize_comment
from gather_buffer_paths import LINKS as BUFFER_LINKS, highlight_buffer_paths

from gather_file_walkthrough import (
    ALIAS, GROUPS, REFERENCES, inventory, reference, source_link,
)

HERE = Path(__file__).resolve().parent
READERS = (
    ('gather_mojo_basics', 'Gather: your questions answered', ''),
    ('gather_mojo_helpers', '3 · Understand the rest of the file',
     'Shape buffers, views and all 37 registered operations; reasons and worked examples'),
)
EXTRA_REFERENCES = {
    **BUFFER_LINKS,
    'embedding-import': ('llama_embedding', 'from max.graph import ('),
    'embedding-entry': ('llama_embedding', '    def __call__(self, indices: TensorValueLike) -> TensorValue:'),
    'llama-architecture': ('arch', '    pipeline_model=Llama3Model,'),
    'llama-pipeline-init': ('pipeline', '    def __init__(', 'class TextGenerationPipeline('),
    'llama-pipeline-model': ('pipeline', '            self._pipeline_model = pipeline_model('),
    'llama-model-init': ('model', '        self.model = self.load_model(session)'),
    'llama-load': ('model', '    def load_model(self, session: InferenceSession) -> Model:'),
    'llama-load-graphs': ('model', '    def load_graphs(self, session: InferenceSession) -> dict[str, Model]:'),
    'llama-graph-specs': ('model', '    def graph_specs(self, model_config: Any) -> dict[str, GraphSpec]:'),
    'llama-single-spec': ('model', '    def _single_device_spec(self, model_config: Llama3Config) -> GraphSpec:'),
    'llama-compile-graphs': ('spec', 'def compile_and_init_graphs('),
    'llama-spec-trace': ('spec', '    def trace(self, module: GraphModule | None = None) -> Graph:'),
    'llama-trace': ('llama', '    def trace('),
    'llama-graph-create': ('llama', '        return Graph('),
    'llama-forward': ('llama', '            return self(', '    def trace('),
    'llama-transformer-call': ('transformer', '    def __call__(', 'class Transformer('),
    'llama-lookup': ('transformer', '        h = self.embed_tokens(tokens)'),
    'llama-hidden-states': ('transformer', '        return self._process_hidden_states(', 'class Transformer('),
    'llama-input-tokens': ('batch_types', '        "tokens": TensorType('),
    'llama-stage-tokens': ('batch', '    def _stage_ragged_token_inputs('),
    'llama-execute': ('model', '    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:'),
    'gather-definition': ('graph_gather', 'def gather('),
    'gather-example': ('graph_gather', '        with Graph("gather") as graph:'),
    'gather-convert': ('graph_gather', '    input, indices = TensorValue(input), TensorValue(indices)'),
    'gather-axis': ('graph_gather', '    if not -input.rank <= axis < input.rank:'),
    'gather-shape': ('graph_gather', '    output_shape = [*shape[:axis], *indices.shape, *shape[axis + 1 :]]'),
    'gather-result': ('graph_gather', '        result=TensorType(input.dtype, output_shape, input.device),'),
    'gather-axis-attr': ('graph_gather', '        axis=builtin.IntegerAttr(builtin.IndexType(), axis),'),
    'gather-params': ('graph_gather', '        output_param_decls=kgen.ParamDeclArrayAttr([]),'),
    'graph-enter': ('graph', '            token = CURRENT_GRAPH.set(self)'),
    'graph-current': ('graph', '    def current(cls) -> Graph:'),
    'graph-insert': ('graph', '    def _add_op_generated('),
    'graph-forward': ('graph', '                result = forward(*self.inputs, *args, **kwargs)'),
    'graph-construct-op': ('graph', '                op = op_type(', '    def _add_op_generated('),
    'graph-output': ('graph', '    def output(self, *outputs: GraphOutputs) -> None:'),
    'tensor-value': ('graph_value', 'class TensorValue(Value[mo.TensorType]):'),
    'tensor-convert': ('graph_value', '    def __init__(self, value: TensorValueLike) -> None:', 'class TensorValue('),
    'tensor-rewrap': ('graph_value', '        elif isinstance(value, TensorValue):', 'class TensorValue('),
    'constant-create': ('graph_constant', 'def constant('),
    'constant-literal': ('graph_constant', '        tensor = Buffer(dtype, shape(value), device=CPU())'),
    'constant-insert': ('graph_constant', '    attr = _graph.array_attr(value, type.to_mlir())'),
    'weight-lazy-value': ('graph_weight', '    def _mlir_value(self)'),
    'weight-graph-add': ('graph_weight', 'def _add_weight_to_graph('),
    'tensor-like': ('graph_value', 'TensorValueLike = StrongTensorValueLike | Numeric'),
    'tensor-accessor': ('graph_value', '    def tensor(self) -> TensorValue:'),
    'tensor-type': ('types', 'class TensorType(_TensorTypeBase[mo.TensorType]):'),
    'output-params': ('graph', 'def _set_output_param_decls('),
    'output-params-call': ('graph', '        _set_output_param_decls(op, self._params)'),
    'output-new-params': ('graph', '    if new_params := dict.fromkeys(n for n in names if n not in params):'),
    'graph-input-params': ('graph', '        self._params = dict.fromkeys('),
    'nonzero-definition': ('graph_nonzero', 'def nonzero('),
    'nonzero-result': ('graph_nonzero', '    result = Graph.current._add_op_generated('),
    'rmo-example': ('gather_rmo_test', '  %0 = rmo.mo.gather('),
    'rmo-legalize': ('compiler', '  pm.addPass(RMO::createLegalizeRMOOps());'),
    'kernel-resolution': ('mo_map', '      MOGG::getMojoKernelAdaptor(registry, op);'),
    'constant-subgraphs': ('mo_constant_fold', 'ErrorOr<ModelsWithBuffer> ConstantFoldPass::lowerSubgraphs('),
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
        if slug == 'gather_mojo_basics':
            # The user requested only their questions, answers and source links.
            # Keep this page standalone and independent of course navigation.
            page = standalone_qna(body, title, sources)
            page = standalone_assets(folder, page)
            from gather_mojo_retained_comments import curate_reader
            page = curate_reader(page, sources)
        else:
            page = shell(title, subtitle, '<article class="gather-mojo">' + nav + body + nav + '</article>')
            page = page.replace('</head>', '<link rel="stylesheet" href="gather_mojo.css"></head>')
        assert len(page.encode()) < 100 * 1024, (slug, len(page.encode()))
        (folder / (slug + '.html')).write_text(page)
    shutil.copyfile(HERE / 'gather_mojo.css', folder / 'gather_mojo.css')


def standalone_assets(folder, page):
    """Keep the reader below 100 KiB with small, offline theme/control assets."""
    page = highlight_buffer_paths(page)
    assert not re.search(r'\[\[[a-z-]+\|', page), 'Unresolved comment color/source markup'
    styles = list(re.finditer(r'<style>(.*?)</style>', page, flags=re.S))
    scripts = list(re.finditer(r'<script>(.*?)</script>', page, flags=re.S))
    assert len(styles) == 1 and len(scripts) == 2
    assets = [(styles[0], 'gather_mojo_basics.css', 'style'),
              (scripts[0], 'gather_mojo_theme.js', 'script'),
              (scripts[1], 'gather_mojo_comments.js', 'script')]
    # Compact HTML phrasing tags carry token colors without repeating a class
    # on every token. Keep all source text and link provenance intact.
    token_elements = {
        **dict.fromkeys(('mk', 'mo', 'py-keyword'), 'b'),
        **dict.fromkeys(('mt', 'py-type'), 'i'),
        **dict.fromkeys(('mf', 'md', 'py-call'), 'em'),
        **dict.fromkeys(('mn', 'mp', 'py-number', 'py-constant'), 'var'),
        **dict.fromkeys(('ms', 'py-string'), 'samp'),
        **dict.fromkeys(('mc', 'py-comment'), 'small'),
        'enqueue-pink': 'strong',
        'enqueue-green': 'em',
    }
    token_styles = (
        '.unified-source :is(b,i,em,var,samp,small,strong){font:inherit}'
        '.unified-source b:not([class]){color:var(--keyword)}'
        '.unified-source i{color:var(--type)}'
        '.unified-source em{color:var(--call)}'
        '.unified-source var{color:var(--number)}'
        '.unified-source samp{color:var(--string)}'
        '.unified-source small{color:var(--comment)}'
        '.enqueue-answer strong{color:var(--enqueue-pink)}'
        '.enqueue-answer em{color:var(--enqueue-green)}'
    )
    for match, filename, kind in assets:
        content = match[1].strip()
        if kind == 'style':
            content += '\n' + token_styles
        (folder / filename).write_text(content + '\n')
        replacement = (f'<link rel="stylesheet" href="{filename}">' if kind == 'style'
                       else f'<script src="{filename}"></script>')
        page = page.replace(match[0], replacement, 1)
    # These links already expose the complete file in the source viewer; keep
    # compact filename:line tooltips and the provenance attributes in this reader.
    def compact_tag(match):
        tag = match[0]
        # This standalone reader has no forms; the button type is redundant.
        if tag.startswith('<button '):
            tag = tag.replace(' type="button"', '')
            # Controls are hidden without JS; initialization supplies this
            # default before exposing them, saving repeated attribute bytes.
            tag = tag.replace(' aria-expanded="false"', '')
            tag = re.sub(r'aria-label="Expand (?:Mojo )?explanation (\d+)"',
                         r'aria-label="Explain \1"', tag)
        if tag.startswith('<a ') and 'data-source=' in tag:
            tag = tag.replace(' class="source-link"', '')
            # The URL already carries the file and highlighted line. Drop the
            # duplicate tooltip text to preserve the reader's Git size budget.
            tag = re.sub(r' title="[^"]+"', '', tag)
        # Unquoted identifier-valued HTML attributes are valid and save space;
        # URLs and values with whitespace or other punctuation remain quoted.
        return re.sub(r'([\s\w-]+)="([A-Za-z0-9_-]+)"', r'\1=\2', tag)
    page = re.sub(r'<[A-Za-z][^>]*>', compact_tag, page)
    # Merge adjacent tokens of the same color, preserving all visible text.
    while True:
        page, count = re.subn(
            r'<b class=(\w+)>([^<]*)</b>(\s*)<b class=\1>([^<]*)</b>',
            r'<b class=\1>\2\3\4</b>', page,
        )
        if not count:
            break

    def compact_token(match):
        tag = token_elements.get(match[1])
        return f'<{tag}>{match[2]}</{tag}>' if tag else match[0]

    page = re.sub(r'<b class=([\w-]+)>([^<]*)</b>', compact_token, page)
    page = externalize_comment(
        folder, page, marker=None, cell_id='comment-body-1',
        filename='gather_mojo_startup', title='Gather graph and embedding buffer initialization',
        summary='Model graph and embedding buffers: mmap, binding, allocation and host-to-device copy.',
    )
    page = externalize_comment(
        folder, page, marker='GATHERFUSION',
        cell_id='comment-body-registration-fusion-load',
        filename='gather_mojo_fusion',
        title='Gather input loads and fusion: combined explanation',
        summary='Input loads and fusion selection: combined Q&A with worked examples.',
    )
    page = externalize_comment(
        folder, page, marker='GATHERAPI', cell_id='comment-body-mojo-12',
        filename='gather_mojo_api', title='Gather API and ABI: worked examples',
        summary='Gather API/ABI: callback types, copying, arguments and worked examples.',
    )
    page = externalize_comment(
        folder, page, marker='GATHERCLOSURES', cell_id='comment-body-mojo-closures',
        filename='gather_mojo_closures', title='RegisterPassable and closures',
        summary='RegisterPassable and closures: examples, captures and tensor views.',
    )
    from gather_mojo_call_chain import externalize_call_chain
    page = externalize_call_chain(folder, page)
    from gather_mojo_traversal import CELLS, marker
    for _, slug, title, _ in CELLS:
        # These worker notes are replaced by its single opening walkthrough.
        if slug in {'errors', 'coords', 'index-loop', 'caller', 'dispatch'}:
            continue
        page = externalize_comment(
            folder, page, marker=marker(slug), cell_id=f'comment-body-mojo-{slug}',
            filename='gather_mojo_' + slug.replace('-', '_'), title=title,
            summary=title + '.',
        )
    # Preserve these existing notes verbatim while making room for new buttons
    # within the reader's 100-KiB limit. All notes still open inline, offline.
    for number, slug, title in (
        (1, 'overview', 'Gather overview and index normalization'),
    ):
        page = externalize_comment(
            folder, page, marker=None, cell_id=f'comment-body-mojo-{number}',
            filename='gather_mojo_' + slug, title=title, summary=title + '.',
        )
    return page


def highlighted_gather_python(code):
    """Color complete snippets and fragments without changing their text."""
    import io
    import keyword
    import tokenize

    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    tokens = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            tokens.append(token)
    except (tokenize.TokenError, IndentationError):
        # Source notes can interrupt a signature or an argument list. Tokens
        # already read remain useful; the remaining text is escaped unchanged.
        pass
    parts, cursor = [], 0
    tensor_types = {
        'TensorValue', 'TensorValueLike', 'TensorType', 'Graph', 'DeviceRef',
        'DType', 'IntegerAttr', 'IndexType', 'ParamDeclArrayAttr', 'MoGatherOp',
    }
    for i, token in enumerate(tokens):
        if token.type in (tokenize.ENDMARKER, tokenize.ENCODING):
            continue
        start = min(len(code), offsets[min(token.start[0] - 1, len(offsets) - 1)] + token.start[1])
        end = min(len(code), offsets[min(token.end[0] - 1, len(offsets) - 1)] + token.end[1])
        if end <= start or start < cursor:
            continue
        parts.append(html.escape(code[cursor:start], quote=False))
        color = None
        if token.type == tokenize.NAME:
            if token.string in {'True', 'False', 'None'}:
                color = 'constant'
            elif keyword.iskeyword(token.string):
                color = 'keyword'
            elif token.string in tensor_types:
                color = 'type'
            elif i + 1 < len(tokens) and tokens[i + 1].string == '(':
                color = 'call'
        elif token.type == tokenize.OP and token.string not in '()[]{},.:;':
            color = 'keyword'
        elif token.type == tokenize.STRING:
            color = 'string'
        elif token.type == tokenize.NUMBER:
            color = 'number'
        elif token.type == tokenize.COMMENT:
            color = 'comment'
        value = html.escape(code[start:end], quote=False)
        parts.append(f'<b class="py-{color}">{value}</b>' if color else value)
        cursor = end
    parts.append(html.escape(code[cursor:], quote=False))
    return ''.join(parts)


class _QnaFragmentParser(HTMLParser):
    """Keep the rendered Q&A blocks in document order for one code listing."""

    _VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
             'link', 'meta', 'param', 'source', 'track', 'wbr'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = {'tag': 'root', 'attrs': {}, 'children': []}
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = {'tag': tag, 'attrs': dict(attrs), 'children': []}
        self.stack[-1]['children'].append(node)
        if tag not in self._VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self._VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index]['tag'] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1]['children'].append(data)


def standalone_qna(body, title, sources):
    parser = _QnaFragmentParser()
    parser.feed(body)
    links = {}
    anchors = {}
    pending_anchors = []
    blocks = []
    comment_lines = []
    comment_group_count = 0
    last_code_index = None
    last_code_source = ''
    introductory_comment = None

    def inline(node):
        if isinstance(node, str):
            return node
        text = ''.join(inline(child) for child in node['children'])
        if node['tag'] == 'a':
            token = f'GATHERQNASOURCELINK{len(links)}TOKEN'
            attrs = ''.join(
                f' {key}="{html.escape(value or "", quote=True)}"'
                for key, value in node['attrs'].items()
            )
            links[token] = f'<a{attrs}>{text}</a>'
            return token
        if node['tag'] == 'code':
            return '`' + text + '`'
        if node['tag'] == 'br':
            return '\n'
        return text

    def add_comment(text, collapse=False):
        if collapse:
            text = re.sub(r'\s+', ' ', text.strip())
            text = '\n'.join(textwrap.wrap(
                text, width=90, break_long_words=False, break_on_hyphens=False
            ))
        lines = text.strip('\n').splitlines() or ['']
        if pending_anchors:
            lines[0] = ''.join(pending_anchors) + lines[0]
            pending_anchors.clear()
        comment_lines.extend(lines)
        comment_lines.append('')

    def attach_toggle(rendered, original, toggle, first=False):
        source_lines = original.rstrip().splitlines()
        html_lines = rendered.rstrip('\n').split('\n')
        assert len(source_lines) == len(html_lines)
        code_lines = [i for i, line in enumerate(source_lines)
                      if line.strip() and not line.lstrip().startswith('#')]
        assert code_lines, 'An inline explanation needs a source code line.'
        position = code_lines[0] if first else code_lines[-1]
        html_lines[position] += toggle
        return '\n'.join(html_lines)

    def flush_comments():
        nonlocal comment_group_count, introductory_comment
        while comment_lines and not comment_lines[-1]:
            comment_lines.pop()
        if not comment_lines:
            return
        comment_group_count += 1
        group_id = f'comment-body-{comment_group_count}'
        toggle = (
            '<button class="comment-toggle" '
            f'type="button" aria-expanded="false" aria-controls="{group_id}" '
            f'aria-label="Expand explanation {comment_group_count}" '
            'hidden>▶</button>'
        )
        # One style span per comment group keeps long explanations compact.
        # Source links retain their own color and weight within this span.
        comment_text = "# ''''\n" + '\n'.join(
            ('# ' + line).rstrip() for line in comment_lines
        ) + "\n# ''''"
        group = (f'<span class="comment-body py-comment" '
                 f'id="{group_id}" data-expanded="false">'
                 + html.escape(comment_text, quote=False) + '\n\n</span>')
        if last_code_index is None:
            # Attach the startup notes to the first source line, then show
            # their body below the complete function signature.
            introductory_comment = (toggle, group)
        else:
            blocks[last_code_index] = attach_toggle(
                blocks[last_code_index], last_code_source, toggle
            ) + '\n\n'
            blocks.append(group)
        comment_lines.clear()

    def children(node):
        return ''.join(inline(child) for child in node['children'])

    def rows(node):
        if node['tag'] == 'tr':
            return [node]
        return [row for child in node['children'] if isinstance(child, dict)
                for row in rows(child)]

    def cells(row):
        return [re.sub(r'\s+', ' ', children(cell).strip())
                for cell in row['children'] if isinstance(cell, dict)
                and cell['tag'] in ('th', 'td')]

    def emit(node):
        nonlocal last_code_index, last_code_source, introductory_comment
        tag = node['tag']
        if tag == 'div' and 'id' in node['attrs']:
            token = f'GATHERQNAANCHOR{len(anchors)}TOKEN'
            anchor_id = html.escape(node['attrs']['id'], quote=True)
            anchors[token] = f'<span class="source-anchor" id="{anchor_id}"></span>'
            pending_anchors.append(token)
            return
        if tag in ('h2', 'h3', 'h4', 'p', 'blockquote'):
            add_comment(children(node), collapse=True)
            return
        if tag == 'pre':
            code_node = next((child for child in node['children']
                              if isinstance(child, dict) and child['tag'] == 'code'), None)
            if code_node is None:
                add_comment(children(node))
                return
            code = children(code_node)
            language = code_node['attrs'].get('class', '')
            if 'language-python' in language:
                flush_comments()
                if pending_anchors:
                    blocks.append(''.join(pending_anchors))
                    pending_anchors.clear()
                source = highlighted_gather_python(code).rstrip()
                if introductory_comment is not None:
                    source = attach_toggle(source, code, introductory_comment[0], first=True)
                last_code_index = len(blocks)
                last_code_source = code.rstrip()
                blocks.append(source + '\n\n')
                if introductory_comment is not None:
                    blocks.append(introductory_comment[1])
                    introductory_comment = None
            else:
                add_comment(code)
            return
        if tag == 'table':
            table_rows = rows(node)
            if table_rows:
                add_comment('\n'.join(' | '.join(cells(row)) for row in table_rows))
            return
        for child in node['children']:
            if isinstance(child, dict):
                emit(child)

    for node in parser.root['children']:
        if isinstance(node, dict):
            emit(node)

    flush_comments()
    blocks.extend(pending_anchors)
    assert introductory_comment is None, 'The standalone reader needs a Python source block.'
    listing = ''.join(blocks)
    for token, link in (links | anchors).items():
        listing = listing.replace(token, link)
    body = '<pre class="python-source unified-source"><code class="language-python">' + listing + '</code></pre>'
    from gather_mojo_kernel import kernel_listing
    from gather_mojo_registration import registration_listing

    body += '\n' + registration_listing(sources)
    body += '\n' + kernel_listing(sources)
    return '''<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>''' + html.escape(title) + '''</title>
<script>
(function () {
  document.documentElement.classList.add('js');
  let theme = 'dark';
  try {
    const saved = localStorage.getItem('llama-gather-theme-vscode-2026');
    if (saved === 'light' || saved === 'dark' || saved === 'codex') theme = saved;
  } catch (_) {}
  document.documentElement.dataset.theme = theme;
})();
</script>
<style>
/* Palette: microsoft/vscode, extensions/theme-defaults/themes/2026-dark.json. */
:root{color-scheme:dark;--bg:#121314;--fg:#BBBEBF;--code:#121314;--border:#2A2B2C;--note:#191A1B;--link:#48A0C7;--keyword:#ff7b72;--type:#ffa657;--call:#d2a8ff;--string:#a5d6ff;--number:#79c0ff;--variable:#c9d1d9;--comment:#8b949e;--focus:#3994BCB3;--enqueue-text:#f0f3f6;--enqueue-pink:#ff79b0;--enqueue-green:#a6e3a1}
:root[data-theme="light"]{color-scheme:light;--bg:#fff;--fg:#222b38;--code:#f0f2f6;--border:#d2d9e3;--note:#f5f7fa;--link:#0645ad;--keyword:#7628ad;--type:#005c81;--call:#795019;--string:#21663c;--number:#9c3606;--variable:#222b38;--comment:#586777;--focus:#bd3680;--enqueue-text:#222b38;--enqueue-pink:#b42367;--enqueue-green:#267a45}
:root[data-theme="codex"]{color-scheme:dark;--bg:#101216;--fg:#e6edf3;--code:#0d1117;--border:#30363d;--note:#151b23;--link:#58a6ff;--keyword:#ff7b72;--type:#d2a8ff;--call:#7ee787;--string:#a5d6ff;--number:#ffa657;--variable:#e6edf3;--comment:#8b949e;--focus:#f0883e;--enqueue-text:#e6edf3;--enqueue-pink:#ff7b72;--enqueue-green:#7ee787}
*{box-sizing:border-box}
html{background:var(--bg);color:var(--fg)}
body{margin:0;font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1320px;margin:auto;padding:44px 28px 48px;min-width:0}
h2{font-size:1.06rem;line-height:1.5;margin:30px 0 14px;padding-top:22px;border-top:1px solid var(--border);overflow-wrap:anywhere}
p{margin:12px 0;overflow-wrap:anywhere}
blockquote{margin:16px 0 12px;padding:9px 14px;border-left:3px solid var(--link);background:var(--note)}
blockquote p{margin:0}
code{font-family:Consolas,"Cascadia Code",SFMono-Regular,Menlo,Monaco,"Liberation Mono",monospace;font-size:.9em;line-height:1.6;background:var(--code);border-radius:3px;padding:.12em .25em;overflow-wrap:anywhere;font-variant-ligatures:none}
pre{max-width:100%;overflow:auto;margin:14px 0;padding:15px 18px;background:var(--code);border:1px solid var(--border);border-radius:6px;tab-size:4}
pre code{font-size:13px;line-height:1.6;background:none;padding:0;white-space:pre;overflow-wrap:normal}
.unified-source b{font-weight:inherit}
.python-source>code{color:var(--variable)}
a,a:visited{color:var(--link);font-weight:700;text-decoration:underline;text-underline-offset:3px}
a:focus-visible,button:focus-visible{outline:3px solid var(--focus);outline-offset:3px}
pre a{font:inherit;font-weight:700}
.source-anchor{scroll-margin-top:60px}
.table-scroll{max-width:100%;overflow:auto;margin:14px 0}
table{border-collapse:collapse;width:100%;min-width:580px;font-size:.94rem}
th,td{padding:9px 12px;border:1px solid var(--border);text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:var(--code)}
.py-keyword,.mk,.mo{color:var(--keyword)}.py-type,.mt{color:var(--type)}.py-call,.mf,.md{color:var(--call)}.py-string,.ms{color:var(--string)}.py-number,.py-constant,.mn,.mp{color:var(--number)}.py-variable{color:var(--variable)}.py-comment,.mc{color:var(--comment)}
.enqueue-answer{color:var(--enqueue-text)}.enqueue-pink{color:var(--enqueue-pink);font-weight:inherit}.enqueue-green{color:var(--enqueue-green);font-weight:inherit}
/* Buffer paths: amber panels distinguish ownership/copies from ordinary notes. */
:root{--buffer-bg:#493914bf;--buffer-fg:#fff2cc;--buffer-edge:#f0c45b;--buffer-link:#87ceff}
:root[data-theme="light"]{--buffer-bg:#f5dc92bf;--buffer-fg:#392a08;--buffer-edge:#9b6900;--buffer-link:#0645ad}
:root[data-theme="codex"]{--buffer-bg:#4a321bbf;--buffer-fg:#ffebca;--buffer-edge:#f0ad62;--buffer-link:#91cfff}
.unified-source .buffer-handling{display:inline-block;min-width:100%;vertical-align:top;background:var(--buffer-bg);color:var(--buffer-fg);box-shadow:inset 3px 0 var(--buffer-edge);font:inherit}
.unified-source .buffer-handling a,.unified-source .buffer-handling a:visited{color:var(--buffer-link);font-weight:700}
html.js .comment-body[data-expanded="false"]{display:none}
.theme-picker{position:fixed;top:10px;right:12px;display:flex;align-items:center;gap:7px;padding:5px 8px;border:1px solid var(--border);border-radius:6px;background:var(--code);color:var(--fg);font:12px/1.3 system-ui,sans-serif;z-index:2;box-shadow:0 2px 7px #0002}
.theme-picker select{max-width:150px;border:0;background:transparent;color:var(--fg);font:inherit;cursor:pointer}
.theme-picker option{background:var(--bg);color:var(--fg)}
.theme-picker[hidden]{display:none}
.comments-toolbar{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}
.comments-toolbar button{padding:7px 11px;border:1px solid var(--border);border-radius:5px;background:var(--code);color:var(--fg);font:inherit;cursor:pointer}
.comment-toggle{padding:2px 0;border:0;background:transparent;color:var(--comment);font:inherit;cursor:pointer;user-select:none}
.comment-toggle{margin-left:8px;padding:0;min-width:24px;vertical-align:baseline}
.comment-toggle:hover{text-decoration:underline;text-underline-offset:3px}
.comment-toggle[hidden],.comment-body[hidden],.comments-toolbar[hidden]{display:none}
@media print{.comments-toolbar,.comment-toggle{display:none!important}.comment-body[hidden]{display:inline!important}}
@media(max-width:600px){main{padding:48px 14px 32px}body{font-size:14px}pre{padding:11px}pre code{font-size:12px}th,td{padding:7px}}
@media print{.theme-picker{display:none}:root,:root[data-theme="dark"],:root[data-theme="light"],:root[data-theme="codex"]{color-scheme:light;--bg:#fff;--fg:#222b38;--code:#f0f2f6;--border:#d2d9e3;--note:#f5f7fa;--link:#0645ad;--keyword:#7628ad;--type:#005c81;--call:#795019;--string:#21663c;--number:#9c3606;--variable:#222b38;--comment:#586777}main{max-width:none;padding:0}pre{white-space:pre-wrap}pre code{white-space:inherit}h2{break-after:avoid}.table-scroll{overflow:visible}table{min-width:0}}
</style></head><body>
<label id="theme-picker" class="theme-picker" hidden>Theme <select id="theme-select" aria-label="Choose page theme"><option value="dark">VS Code dark</option><option value="light">Light</option><option value="codex">Codex CLI prompt shell</option></select></label>
<main>
<div class="comments-toolbar" role="group" aria-label="Explanation comments" hidden>
<button id="collapse-comments" type="button">Collapse all comments</button>
<button id="expand-comments" type="button">Expand all comments</button>
</div>
''' + body + '''
</main>
<script>
(function () {
  const root = document.documentElement;
  const picker = document.getElementById('theme-picker');
  const select = document.getElementById('theme-select');
  select.value = root.dataset.theme;
  select.addEventListener('change', function () {
    root.dataset.theme = select.value;
    try { localStorage.setItem('llama-gather-theme-vscode-2026', select.value); } catch (_) {}
  });
  picker.hidden = false;
})();
(function () {
  const toggles = Array.from(document.querySelectorAll('.comment-toggle'));
  // Keep inter-cell line breaks inside the cell so collapsing hides them too.
  document.querySelectorAll('.comment-body').forEach(function (body) {
    const gap = body.nextSibling;
    if (gap && gap.nodeType === Node.TEXT_NODE && /^[\\r\\n]+$/.test(gap.data)) {
      body.appendChild(gap);
    }
  });
  function setExpanded(toggle, expanded) {
    const body = document.getElementById(toggle.getAttribute('aria-controls'));
    body.hidden = !expanded;
    body.dataset.expanded = String(expanded);
    toggle.setAttribute('aria-expanded', String(expanded));
    toggle.textContent = expanded ? '▼' : '▶';
    const number = body.id.replace('comment-body-', '');
    const label = (expanded ? 'Collapse' : 'Expand') + ' explanation ' + number;
    toggle.setAttribute('aria-label', label);
    toggle.title = label;
  }
  toggles.forEach(function (toggle) {
    if (!toggle.hasAttribute('aria-expanded')) toggle.setAttribute('aria-expanded', 'false');
    toggle.hidden = false;
    toggle.addEventListener('click', function () {
      setExpanded(toggle, toggle.getAttribute('aria-expanded') !== 'true');
    });
  });
  document.getElementById('collapse-comments').addEventListener('click', function () {
    toggles.forEach(function (toggle) { setExpanded(toggle, false); });
  });
  document.getElementById('expand-comments').addEventListener('click', function () {
    toggles.forEach(function (toggle) { setExpanded(toggle, true); });
  });
  document.querySelector('.comments-toolbar').hidden = false;
  function revealFragment() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
    const target = document.getElementById(id);
    if (!target) return;
    const listing = target.closest('pre');
    const body = target.closest('.comment-body') || (listing &&
      Array.from(listing.querySelectorAll('.comment-body')).find(function (item) {
        return target.compareDocumentPosition(item) & Node.DOCUMENT_POSITION_FOLLOWING;
      }));
    if (body) {
      const toggle = toggles.find(function (item) {
        return item.getAttribute('aria-controls') === body.id;
      });
      if (toggle) setExpanded(toggle, true);
    }
    target.scrollIntoView({block: 'start'});
  }
  window.addEventListener('hashchange', revealFragment);
  revealFragment();
})();
</script>
</body></html>
'''
