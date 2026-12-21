"""One source-linked caller/dispatch comment at the gather worker call site."""
from pathlib import Path

from gather_mojo_comment_assets import externalize_comment
from gather_buffer_paths import LINKS as BUFFER_LINKS

TITLE = 'Gather caller, backend dispatch, enqueue and callback'
MARKER = 'GATHERWALKCALLER'
ANCHOR_LINE = '            gather_elementwise_fn_wrapper['
CELL = ('caller', TITLE, MARKER + 'START\n'
        + Path(__file__).with_suffix('.md').read_text() + '\n' + MARKER + 'END')
LINKS = {
    **BUFFER_LINKS,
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
    'chain-hw-info': ('llama_device_context', '    comptime default_device_info ='),
    'chain-launch-policy': ('llama_elementwise_gpu', '    comptime registers_per_thread = 255', 'def _elementwise_impl_gpu['),
    'chain-grid-count': ('llama_elementwise_gpu', '    var num_blocks: Int = clamp(', 'def _elementwise_impl_gpu_grid_stride['),
    'chain-clc-flag': ('llama_elementwise_gpu', 'comptime _USE_CLC_WORK_STEALING ='),
    'chain-clc-choice': ('llama_elementwise_gpu', '    comptime if _USE_CLC_WORK_STEALING and ctx.target._is_sm_100x_or_newer():', 'def _elementwise_impl_gpu['),
    'chain-kernel-fields': ('llama_elementwise_gpu', 'struct _GridStrideKernel['),
    'chain-kernel-build': ('llama_elementwise_gpu', '        var k = _GridStrideKernel[', 'def _elementwise_impl_gpu_grid_stride['),
    'chain-launch-branch': ('llama_elementwise_gpu', '    unswitch(shape[rank - 1] % simd_width != 0, launch)', 'def _elementwise_impl_gpu_grid_stride['),
    'chain-accessors': ('reg_gather_scatter', '        def input_fn[', 'struct Gather:'),
    'chain-callable-enqueue': ('llama_device_context', '        """Compiles and enqueues a register-passable callable kernel.'),
    'chain-unflatten': ('llama_elementwise_gpu', 'def _start_indices_of_nth_element['),
    'chain-enqueue': ('llama_elementwise_gpu', '        ctx.enqueue_function(', 'def _elementwise_impl_gpu_grid_stride['),
    'chain-gpu-call': ('llama_elementwise_gpu', '    def __call__(self):', 'struct _GridStrideKernel['),
    'chain-gpu-coord': ('llama_elementwise_gpu', '                                self.func[Self.simd_width, alignment](', 'struct _GridStrideKernel['),
}
READING_LINKS = {
    'chain-visual-sizing': 'gather_gpu_walkthrough.html#why-four',
    'chain-visual-object': 'gather_gpu_walkthrough.html#annotated-code',
    'chain-visual-dispatch': 'gather_gpu_walkthrough.html#pdl',
    'chain-cuda-targets': '../../../../../../../max/mojo/max/_plugin/cuda/targets.mojo',
    'chain-simd-width': '../../../../../../../Mojo/stdlib/std/sys/info.mojo',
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
