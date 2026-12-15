"""Explain the complete gather/scatter registration file in a static call tree."""
import html
import re
from pathlib import Path

from catalog import resolve

ALIAS = 'reg_gather_scatter'
# An optional third entry scopes a repeated method name to its owning struct.
REFERENCES = {
    'file': (ALIAS, '"""Registers gather, scatter,'),
    'imports': (ALIAS, 'from nn.gather_scatter import ('),
    'contracts': (ALIAS, 'from extensibility import ('),
    'build': ('pkg_builtin_kernels_build', '    name = "builtin_kernels",'),
    'embedding': ('llama_embedding', '        result = ops.gather(weight, indices, axis=0)'),
    'graph': ('graph_gather', '    return Graph.current._add_op_generated('),
    'registration': (ALIAS, '@extensibility.register("mo.gather")'),
    'execute': (ALIAS, '    def execute[', 'struct Gather:'),
    'input': (ALIAS, '        def input_fn[', 'struct Gather:'),
    'indices': (ALIAS, '        def indices_fn[', 'struct Gather:'),
    'output': (ALIAS, '        def output_fn[', 'struct Gather:'),
    'gather-call': (ALIAS, '        gather[', 'struct Gather:'),
    'shape-registration': (ALIAS, '@extensibility.register_shape_function("mo.gather")'),
    'shape': (ALIAS, 'def gather_shape_fn['),
    'shape-body': ('llama_gather', 'def gather_shape['),
    'axis': ('llama_gather', '    def __init__(out self, axis: Int, rank: Int) raises:'),
    'callbacks': ('llama_gather', 'def gather[', 'def _no_prefetch('),
    'no-prefetch': ('llama_gather', '        has_prefetch=False,'),
    'tensor-overload': ('llama_gather', 'def gather['),
    'impl': ('llama_gather', 'def _gather_impl['),
    'guards': ('llama_gather', 'def gather_guards('),
    'elementwise': ('llama_gather', '        # If we are gathering on the last dimension then we have to be scalar.'),
    'coordinate': ('llama_gather', 'def gather_elementwise_fn_wrapper['),
    'load-index': ('llama_gather', '    var data_index = indices_fn[1](indices_index)'),
    'normalize': ('llama_gather', 'def _unsafe_normalize_neg_index['),
    'cpu-error': ('llama_gather', '                    error_index_ptr.value()[] = Int(data_index)'),
    'load-value': ('llama_gather', '    var data = input_fn[simd_width, element_alignment](data_indices)'),
    'store-value': ('llama_gather', '    output_fn[simd_width, element_alignment](coords, data)'),
    'axis-static': (ALIAS, 'def check_axis_in_range[idx: Int, dim_size: Int]() raises:'),
    'axis-runtime': (ALIAS, 'def check_axis_in_range[dim_size: Int](idx: Int) raises:'),
    'check-shapes': (ALIAS, 'def _check_shape_indices['),
    'check-one': (ALIAS, 'def _check_shape_index['),
    'listed': (ALIAS, 'def _is_shape_index_listed['),
    'count': (ALIAS, 'def _count_listed_at_or_below['),
    'squeeze': (ALIAS, 'def _squeeze_shape['),
    'unsqueeze': (ALIAS, 'def _unsqueeze_shape['),
    'squeeze-gpu': (ALIAS, 'def squeeze_shape_gpu['),
    'unsqueeze-gpu': (ALIAS, 'def unsqueeze_shape_gpu['),
    'squeeze-kernel': (ALIAS, 'def _squeeze_shape_kernel['),
    'unsqueeze-kernel': (ALIAS, 'def _unsqueeze_shape_kernel['),
    'view': (ALIAS, '    def input_view[', 'struct StaticBroadcastTo:'),
}

# Every registration is covered. Order is grouped for reading; definitions and
# source lines are taken from the pinned file rather than duplicated here.
GROUPS = [
    ('Shape vectors: values here describe tensor dimensions', [
        ('mo.squeeze_shape', '_squeeze_shape OR squeeze_shape_gpu', 'Remove listed entries from a shape vector; CPU loops or a small GPU kernel.'),
        ('mo.unsqueeze_shape', '_unsqueeze_shape OR unsqueeze_shape_gpu', 'Insert dimension values of 1 at the specified output positions.'),
        ('mo.broadcast_shape', 'BroadcastShape.broadcast_shape_impl', 'Right-align two shape vectors and combine compatible dimensions.'),
    ]),
    ('Indexed reads', [
        ('mo.gather', 'gather(callbacks) -> _gather_impl', 'Select along one axis; the detailed Llama route is above.'),
        ('mo.gather_nd', 'gather_nd', 'Use index tuples to select multidimensional slices; batchDims preserves batch axes.'),
        ('mo.gather_sum', 'gather_sum', 'Fuse axis-0 gather with axis-1 sum; indices are int32 in this wrapper.'),
        ('index_tensor', 'index_tensor', 'Adapt data/indices/output ranks and batch_dims to the indexing kernel.'),
        ('advanced_indexing_getitem', 'advanced_indexing_getitem', 'Build fused input/index readers for multiple index tensors; boolean masks are rejected here.'),
    ]),
    ('ScatterND: index tuples choose update destinations', [
        ('mo.scatter_nd', 'scatter_nd', 'Copy/update the output using index tuples; updates must have the input dtype.'),
        ('mo.scatter_nd.skip_oob_indices', 'scatter_nd_generator[SKIP]', 'Skip invalid tuples; valid negative indices still wrap, so -1 does not mean skip.'),
        ('mo.scatter_nd.add', 'scatter_nd_generator[_atomic_add]', 'Accumulate updates at indexed destinations using atomic addition.'),
        ('mo.scatter_nd.mul', 'scatter_nd_generator[_atomic_reduce]', 'A local reduce_fn multiplies the old value and update.'),
        ('mo.scatter_nd.min', 'scatter_nd_generator[_atomic_reduce]', 'A local reduce_fn selects the minimum at a destination.'),
        ('mo.scatter_nd.max', 'scatter_nd_generator[_atomic_reduce]', 'A local reduce_fn selects the maximum at a destination.'),
    ]),
    ('Scatter elements: one axis selects each update destination', [
        ('mo.scatter', 'check_axis_in_range -> scatter_elements', 'Validate/normalize axis, then assign indexed updates.'),
        ('mo.scatter.add', 'scatter_elements[_atomic_add]', 'Read runtime axis; accumulate updates with atomic addition.'),
        ('mo.scatter.mul', 'scatter_elements[_atomic_reduce]', 'Read runtime axis; combine updates by multiplication.'),
        ('mo.scatter.min', 'scatter_elements[_atomic_reduce]', 'Read runtime axis; combine updates by minimum.'),
        ('mo.scatter.max', 'scatter_elements[_atomic_reduce]', 'Read runtime axis; combine updates by maximum.'),
    ]),
    ('Layouts and views: distinguish a view from materialized output', [
        ('mo.broadcast_to', 'broadcast_to_shape_fn -> BroadcastTo.shape_impl', 'Dynamic execute raises; the compiler is expected to simplify to mo.static.broadcast_to.'),
        ('mo.static.broadcast_to', 'input_view -> view_copy_impl', 'Construct zero strides on broadcast axes; the execute path copies through that view.'),
        ('mo.reshape', 'reshape_shape_fn -> reshape_shape', 'Dynamic execute raises; the compiler is expected to simplify to mo.static.reshape.'),
        ('mo.static.reshape', 'input_view -> reshape -> view_copy_impl', 'Build the reshaped view and copy through it if this execute path survives.'),
        ('mo.transpose', 'input_view -> view_copy_impl', 'Reorder shape and stride metadata by the permutation before copying the view.'),
        ('mo.slice', 'input_view -> slice_as_view -> view_copy_impl', 'Adjust pointer/shape/strides for starts, stops and steps; preserve valid alignment.'),
        ('mo.tile', 'tile', 'Repeat tensor contents by the repeats vector; tile_shape checks output geometry.'),
    ]),
    ('Joining, partitioning and placement', [
        ('mo.concat', 'fused_concat', 'Build variadic input readers plus an output epilogue; concatenate along normalized axis.'),
        ('mo.split', 'split', 'Build output TileTensor views and split along axis; output shapes carry partition sizes.'),
        ('split_ith_output_shape', 'split_ith_output_shape_fn', 'Check output index, axis and sum(split_sizes); return one output shape. execute raises.'),
        ('mo.shard_and_stack', 'shard_and_stack', 'Pass variadic inputs/outputs and DeviceContextArray for sharding/stacking.'),
    ]),
    ('Mutation, masks and sliced updates', [
        ('mo.mutable.store', 'MutableStore.elementwise', 'Identity elementwise value for a mutable store; its direct execute method raises.'),
        ('mo.mutable.store.slice', 'copy_to_slice', 'Write the supplied slice into a mutable buffer at starts/stops/steps.'),
        ('mo.scatter_set_constant', 'scatter_set_constant', 'Write fill_value at indexed positions of a mutable rank-2 tensor.'),
        ('mo.apply_packed_bitmask', 'apply_packed_bitmask', 'Apply an int32 packed mask to rank-2 logits, using fill_value for disallowed entries.'),
        ('advanced_indexing_setitem_inplace', 'advanced_indexing_setitem_inplace', 'Build update/index callbacks and mutate the input tensor at selected positions.'),
        ('advanced_indexing_setitem', 'foreach(copy) -> AdvancedIndexingSetItemInplace.execute', 'First copy input to output; then perform indexed updates on that output.'),
        ('mo.sliced.add.ragged', 'sliced_add', 'Add rank-2 a/b slices into c using the int64 lora_end_idx boundaries.'),
    ]),
]


def inventory(sources):
    """Require complete, nonduplicated operation and shape-function coverage."""
    text = sources[ALIAS]['text']
    pattern = r'@extensibility\.register\("([^"\n]+)"\)\nstruct (\w+)'
    matches = list(re.finditer(pattern, text))
    rows = {}
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        execute = re.search(r'^    def execute[\[(]', text[start:end], re.M)
        assert execute, ('missing execute', match[1])
        rows[match[1]] = dict(symbol=match[2], line=1 + text.count('\n', 0, start),
                             execute=1 + text.count('\n', 0, start + execute.start()))
    shape_pattern = r'@extensibility\.register_shape_function\("([^"\n]+)"\)\ndef (\w+)'
    shapes = {m[1]: dict(symbol=m[2], line=1 + text.count('\n', 0, m.start()))
              for m in re.finditer(shape_pattern, text)}
    described = [op for _, group in GROUPS for op, _, _ in group]
    assert len(described) == len(set(described)) == len(rows) == 37
    assert set(described) == set(rows), ('registration coverage', set(described) ^ set(rows))
    assert len(shapes) == 23 and set(shapes) <= set(rows)
    return rows, shapes


def source_link(sources, alias, line, label):
    title = html.escape(f'{sources[alias]["path"]}:{line}', quote=True)
    return (f'<a class="source-link" href="../sources.html?file={alias}&amp;line={line}" '
            f'data-source="{alias}" data-line="{line}" title="{title}">'
            + html.escape(label) + '</a>')


def reference(sources, name, label, references=None):
    alias, needle, *scope = (references or REFERENCES)[name]
    if scope:
        text = sources[alias]['text']
        start = text.index(scope[0])
        offset = text.index(needle, start)
        line = 1 + text.count('\n', 0, offset)
    else:
        line = resolve(sources, alias, needle)['line']
    return source_link(sources, alias, line, label)


def registry_tree(sources):
    from gather_mojo_lessons import operation_id

    rows, shapes = inventory(sources)
    lines = ['FILE INVENTORY · 37 registered operations / 23 registered shape functions',
             'Branches below are available entry points; graph selection determines which execute.']
    for group_index, (title, entries) in enumerate(GROUPS):
        last_group = group_index == len(GROUPS) - 1
        lines.append(('└─ ' if last_group else '├─ ') + html.escape(title))
        group_prefix = '   ' if last_group else '│  '
        for i, (op, target, description) in enumerate(entries):
            row = rows[op]
            last_entry = i == len(entries) - 1
            branch = '└─ ' if last_entry else '├─ '
            prefix = group_prefix + ('   ' if last_entry else '│  ')
            lines.append(group_prefix + branch
                         + source_link(sources, ALIAS, row['line'], op)
                         + ' → ' + source_link(sources, ALIAS, row['execute'], row['symbol'] + '.execute'))
            lines.append(prefix + 'CALL/BODY: ' + html.escape(target))
            lines.append(prefix + 'DO: ' + html.escape(description))
            lines.append(prefix + '<a href="gather_mojo_helpers.html#'
                         + operation_id(op) + '">WHY + worked example</a>')
            if op in shapes:
                shape = shapes[op]
                lines.append(prefix + 'SHAPE: ' + source_link(sources, ALIAS, shape['line'], shape['symbol']))
    return '<pre class="gather-file-inventory"><code>' + '\n'.join(lines) + '</code></pre>'


def cell(sources, md):
    text = Path(__file__).with_suffix('.md').read_text()
    names = set(re.findall(r'\[\[([a-z-]+)\|', text))
    assert names == set(REFERENCES), ('gather file reference coverage', names ^ set(REFERENCES))
    body = md(text)
    body = re.sub(r'\[\[([a-z-]+)\|([^\n]*?)\]\]',
                  lambda m: reference(sources, m[1], html.unescape(m[2])), body)
    assert body.count('<p>REGISTRY_TREE</p>') == 1
    body = body.replace('<p>REGISTRY_TREE</p>', registry_tree(sources))
    return ('<details class="gather-file" id="gather-file-walkthrough">'
            '<summary>00 · Read gather_scatter.mojo · complete file map and gather call tree</summary>'
            '<div class="gather-file-body">' + body + '</div></details>')


STYLES = '''
#gather-file-walkthrough .gather-file-body{padding:0 1.2rem 1.2rem;min-width:0}
#gather-file-walkthrough pre{font:13px/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre;max-width:100%;overflow:auto}
#gather-file-walkthrough pre code{font:inherit;white-space:inherit;overflow-wrap:normal}
#gather-file-walkthrough a,#gather-file-walkthrough a:visited,#gather-file-walkthrough a:hover,#gather-file-walkthrough a:focus{color:#0645ad;font-weight:700}
#gather-file-walkthrough pre a{display:inline;padding:0;border:0;border-radius:0;background:none;font:inherit;font-weight:700;line-height:inherit;white-space:inherit}
@media(max-width:650px){#gather-file-walkthrough .gather-file-body{padding:0 .7rem .7rem}#gather-file-walkthrough pre{font-size:12px}}
@media print{#gather-file-walkthrough>.gather-file-body{display:block}#gather-file-walkthrough::details-content{display:block;content-visibility:visible}#gather-file-walkthrough pre{white-space:pre-wrap;print-color-adjust:exact}}
'''
