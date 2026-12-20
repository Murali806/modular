"""One source-linked caller/dispatch comment at the gather worker call site."""
from pathlib import Path

from gather_mojo_comment_assets import externalize_comment

TITLE = 'Gather caller, backend dispatch, enqueue and callback'
MARKER = 'GATHERWALKCALLER'
ANCHOR_LINE = '            gather_elementwise_fn_wrapper['
CELL = ('caller', TITLE, MARKER + 'START\n'
        + Path(__file__).with_suffix('.md').read_text() + '\n' + MARKER + 'END')
LINKS = {
    'chain-width': ('llama_gather', '    comptime target_simd_width =', 'def _gather_impl['),
    'chain-closure': ('llama_gather', '        def gather_elementwise_fn[', 'def _gather_impl['),
    'chain-elementwise': ('llama_functional', 'def elementwise['),
    'chain-import': ('llama_gather', 'from max.algorithm import elementwise,'),
    'chain-context': ('llama_device_context', '    def cast_if_cpu['),
    'chain-branches': ('llama_functional', '        comptime if is_cpu[target]():'),
    'chain-cpu-nd': ('llama_elementwise_cpu', 'def _elementwise_impl_cpu_nd['),
    'chain-cpu-coord': ('llama_elementwise_cpu', '            func[simd_width](Coord(indices.canonicalize()))'),
    'chain-cpu-join': ('llama_elementwise_cpu', '    sync_parallelize(task_func, num_workers, ctx)', 'def _elementwise_impl_cpu_nd['),
    'chain-adapter': ('llama_functional', 'struct _CoordToIndexListAdapter['),
    'chain-grid': ('llama_elementwise_gpu', 'def _elementwise_impl_gpu_grid_stride['),
    'chain-enqueue': ('llama_elementwise_gpu', '        ctx.enqueue_function(', 'def _elementwise_impl_gpu_grid_stride['),
    'chain-gpu-call': ('llama_elementwise_gpu', '    def __call__(self):', 'struct _GridStrideKernel['),
    'chain-gpu-coord': ('llama_elementwise_gpu', '                                self.func[Self.simd_width, alignment](', 'struct _GridStrideKernel['),
}
READING_LINKS = {
    'chain-builtin-build': '../../../../../../../max/kernels/src/graph_compiler/builtin_kernels/BUILD.bazel',
    'chain-api-export': '../../../../../../../max/mojo/max/algorithm/__init__.mojo',
    'chain-cpu-export': '../../../../../../../max/mojo/max/algorithm/backend/cpu/__init__.mojo',
    'chain-gpu-export': '../../../../../../../max/mojo/max/algorithm/backend/gpu/__init__.mojo',
    'chain-plugin': '../../../../../../../max/mojo/max/_plugin/_impl.mojo',
    'chain-plugin-hook': '../../../../../../../max/mojo/max/_plugin/_trait.mojo',
    'chain-target-tests': '../../../../../../../Mojo/stdlib/std/_gpu/host/info.mojo',
}


def externalize_call_chain(folder, page):
    return externalize_comment(
        folder, page, marker=MARKER, cell_id='comment-body-mojo-caller',
        filename='gather_mojo_caller', title=TITLE,
        summary='One call tree: preparation, CPU/plugin/GPU dispatch, enqueue and callback.',
    )
