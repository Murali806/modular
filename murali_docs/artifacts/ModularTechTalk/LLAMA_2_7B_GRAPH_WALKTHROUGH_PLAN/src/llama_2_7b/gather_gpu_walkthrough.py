"""Build the small, offline visual companion to the gather caller comment."""
import html
import re
import shutil
from pathlib import Path

from catalog import REVISION
from gather_file_walkthrough import reference
from gather_mojo_call_chain import LINKS

HERE = Path(__file__).resolve().parent
NAME = 'gather_gpu_walkthrough'
REFERENCES = {
    **LINKS,
    'gpu': ('llama_elementwise_gpu', 'def _elementwise_impl_gpu['),
    'gather': ('llama_gather', 'def gather_elementwise_fn_wrapper['),
    'enqueue-body': ('llama_device_context', '            host_args=(func,),',
                     '        """Compiles and enqueues a register-passable callable kernel.'),
}
EXCERPTS = {
    'fields': ('llama_elementwise_gpu', '@fieldwise_init\nstruct _GridStrideKernel[',
               '\n    @__llvm_metadata('),
    'construct': ('llama_elementwise_gpu', '        var k = _GridStrideKernel[',
                  '\n    unswitch('),
    'loop': ('llama_elementwise_gpu', '        var tid = thread_idx.x + Self.block_size * block_idx.x',
             '\n                        comptime if Self.handle_uneven_simd:', 'struct _GridStrideKernel['),
}


def build_page(sources, out):
    from gather_mojo_kernel import highlighted_mojo

    page = (HERE / (NAME + '.html')).read_text()
    page = re.sub(r'@@ref:([a-z-]+)\|([^@]+)@@',
                  lambda m: reference(sources, m[1], m[2], REFERENCES), page)
    for key, (alias, begin, end, *scope) in EXCERPTS.items():
        text = sources[alias]['text']
        start = text.index(begin, text.index(scope[0]) if scope else 0)
        finish = text.index(end, start + len(begin))
        page = page.replace('@@excerpt:' + key + '@@', highlighted_mojo(text[start:finish]))
    page = page.replace('@@revision@@', html.escape(REVISION))
    assert '@@' not in page, 'Unresolved visual-guide marker'
    folder = out / 'kernels'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (NAME + '.html')).write_text(page)
    for suffix in ('css', 'js'):
        shutil.copyfile(HERE / (NAME + '.' + suffix), folder / (NAME + '.' + suffix))
    shutil.copyfile(HERE / 'gather_gpu_model.js', folder / 'gather_gpu_model.js')
    for name in (NAME + '.html', NAME + '.css', NAME + '.js', 'gather_gpu_model.js'):
        assert (folder / name).stat().st_size < 100 * 1024, name
