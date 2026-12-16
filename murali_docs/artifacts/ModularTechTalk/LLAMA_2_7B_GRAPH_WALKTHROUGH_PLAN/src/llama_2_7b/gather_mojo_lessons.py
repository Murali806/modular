"""A standalone gather Q&A and the retained Mojo helper reference."""
import html
import re
import shutil
from pathlib import Path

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
            # Keep this page static and independent of the course navigation.
            page = standalone_qna(body, title)
        else:
            page = shell(title, subtitle, '<article class="gather-mojo">' + nav + body + nav + '</article>')
            page = page.replace('</head>', '<link rel="stylesheet" href="gather_mojo.css"></head>')
        assert len(page.encode()) < 100 * 1024, (slug, len(page.encode()))
        (folder / (slug + '.html')).write_text(page)
    shutil.copyfile(HERE / 'gather_mojo.css', folder / 'gather_mojo.css')


def standalone_qna(body, title):
    return '''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>''' + html.escape(title) + '''</title>
<style>
*{box-sizing:border-box}
html{color-scheme:light;background:#fff;color:#20242b}
body{margin:0;font:16px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1040px;margin:auto;padding:22px 28px 48px;min-width:0}
h2{font-size:1.08rem;line-height:1.55;margin:32px 0 12px;padding-top:24px;border-top:1px solid #d6dbe2;overflow-wrap:anywhere}
h2:first-child{margin-top:0;padding-top:0;border:0}
p{margin:12px 0;overflow-wrap:anywhere}
blockquote{margin:14px 0;padding:8px 14px;border-left:3px solid #9aa7b7;background:#f8f9fb}
blockquote p{margin:0}
code{font:0.9em/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;background:#eef0f3;border-radius:3px;padding:.12em .25em;overflow-wrap:anywhere}
pre{max-width:100%;overflow:auto;margin:14px 0;padding:15px 18px;background:#f0f1f3;border:1px solid #d9dde3;border-radius:6px;tab-size:4}
pre code{font-size:13px;line-height:1.65;background:none;padding:0;white-space:pre;overflow-wrap:normal}
a,a:visited{color:#0645ad;font-weight:700;text-decoration:underline;text-underline-offset:3px}
a:focus-visible{outline:3px solid #d9468b;outline-offset:3px}
pre a{font:inherit;font-weight:700}
table{border-collapse:collapse;width:100%;font-size:.93rem;table-layout:fixed}
th,td{padding:9px 10px;border:1px solid #d9dde3;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:#f0f1f3}
@media(max-width:600px){main{padding:16px 14px 32px}body{font-size:15px}pre{padding:11px}pre code{font-size:12px}th,td{padding:7px}}
@media print{main{max-width:none;padding:0}pre{white-space:pre-wrap}pre code{white-space:inherit}h2{break-after:avoid}}
</style></head><body><main>
''' + body + '\n</main></body></html>\n'
