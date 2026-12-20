"""Build the offline annotated grid-stride method and its two explanations."""
import html
import os
import re
import shutil
import textwrap
from pathlib import Path

from catalog import REPO, REVISION
from gather_file_walkthrough import reference
from gather_mojo_call_chain import LINKS

HERE = Path(__file__).resolve().parent
NAME = 'gather_gpu_walkthrough'
REFERENCES = {
    **LINKS,
    'advance': ('llama_elementwise_gpu', 'def _advance_indices['),
    'unroll-policy': ('llama_elementwise_gpu', '    comptime elems_per_thread = get_defined_int['),
    'pdl-level': ('llama_elementwise_gpu', 'comptime _PDL_LEVEL = PDLLevel.ON'),
}
PDL_PATH = 'max/mojo/max/gpu/primitives/grid_controls.mojo'
CONTEXT_PATH = 'max/mojo/max/gpu/host/_legacy/device_context.mojo'
LOCAL_REFERENCES = {
    'comptime': ('Mojo/docs/site/manual/metaprogramming/comptime-evaluation.mdx', 'title: Compile-time evaluation'),
    'canonicalize': ('Mojo/stdlib/std/utils/index.mojo', '    def canonicalize('),
    'pdl': (PDL_PATH, 'struct PDL['),
    'pdl-attributes': (PDL_PATH, 'def pdl_launch_attributes('),
    'pdl-wait': (PDL_PATH, 'def wait_on_dependent_grids():'),
    'pdl-signal': (PDL_PATH, 'def launch_dependent_grids():'),
    'context-stream': (CONTEXT_PATH, '    def enqueue[', 'struct DeviceContextBase['),
    'context-wait': (CONTEXT_PATH, '    def enqueue_wait_for(self, other: DeviceContext)'),
    'launch-attribute': ('max/mojo/max/gpu/host/_legacy/launch_attribute.mojo',
                         '    comptime PROGRAMMATIC_STREAM_SERIALIZATION ='),
    'cross-stream-test': ('max/mojo/test/asyncrt/test_select_stream.mojo',
                          '    side.enqueue_wait_for(ctx)'),
}
EXCERPTS = {
    'policy': ('llama_elementwise_gpu', '    comptime elems_per_thread = get_defined_int[',
               '\n    comptime clc_min_packed_per_row'),
    'enqueue': ('llama_elementwise_gpu', '        ctx.enqueue_function(',
                '\n\n    unswitch(', 'def _elementwise_impl_gpu_grid_stride['),
}


def build_page(sources, out):
    from gather_mojo_kernel import highlighted_mojo

    folder = out / 'kernels'
    folder.mkdir(parents=True, exist_ok=True)
    page = (HERE / (NAME + '.html')).read_text()
    page = re.sub(r'@@ref:([a-z-]+)\|([^@]+)@@',
                  lambda m: reference(sources, m[1], m[2], REFERENCES), page)

    def local_reference(match):
        path, needle, *scope = LOCAL_REFERENCES[match[1]]
        source = (REPO / path).read_text()
        start = source.index(needle, source.index(scope[0]) if scope else 0)
        line = source.count('\n', 0, start) + 1
        href = os.path.relpath(REPO / path, folder)
        return (f'<a href="{html.escape(href)}" title="{html.escape(path)}:{line}">'
                f'{html.escape(match[2])} <small>L{line}</small></a>')

    page = re.sub(r'@@local:([a-z-]+)\|([^@]+)@@', local_reference, page)

    annotated = (HERE / 'gather_gpu_annotated.txt').read_text()
    # Explanatory comments may change; executable tokens must remain identical.
    gpu = sources['llama_elementwise_gpu']['text']
    start = gpu.index('    def __call__(self):', gpu.index('struct _GridStrideKernel['))
    end = gpu.index('\n\n@inline(.always)\ndef _elementwise_impl_gpu_grid_stride[', start)

    def code_tokens(text):
        code = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
        return re.findall(r'\w+|[^\s]', code)

    assert code_tokens(annotated) == code_tokens(gpu[start:end]), 'Annotated method drift'
    page = page.replace('@@annotated@@', highlighted_mojo(annotated))
    for key, (alias, begin, end, *scope) in EXCERPTS.items():
        text = sources[alias]['text']
        start = text.index(begin, text.index(scope[0]) if scope else 0)
        finish = text.index(end, start + len(begin))
        page = page.replace('@@excerpt:' + key + '@@',
                            highlighted_mojo(textwrap.dedent(text[start:finish])))
    pdl = (REPO / PDL_PATH).read_text()
    start = pdl.index('    @inline(.always)\n    def __enter__(self):', pdl.index('struct PDL['))
    page = page.replace('@@excerpt:pdl-methods@@',
                        highlighted_mojo(textwrap.dedent(pdl[start:]).rstrip()))
    page = page.replace('@@revision@@', html.escape(REVISION))
    assert '@@' not in page, 'Unresolved walkthrough marker'
    (folder / (NAME + '.html')).write_text(page)
    for suffix in ('css', 'js'):
        shutil.copyfile(HERE / (NAME + '.' + suffix), folder / (NAME + '.' + suffix))
    for name in (NAME + '.html', NAME + '.css', NAME + '.js'):
        assert (folder / name).stat().st_size < 100 * 1024, name
