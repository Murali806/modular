"""Source-exact, file-specific companions to the RMSNorm section 00 tree."""
import html
import re
from pathlib import Path

from gather_mojo_kernel import highlighted_mojo
from rmsnorm_call_stack import source_spec


HERE = Path(__file__).resolve().parent
PAGES = {
    'cpu': ('algorithm/cpu/rowwise.mojo', 'CPU workers → SIMD row traversal → joined completion', 'llama_row_cpu'),
    'residual': ('state_space/rms_norm_fused_residual.mojo', 'Add two inputs → retain the residual → normalize in the same GPU launch', 'rms_fused_residual'),
}

# Start/end needles are resolved within the optional definition scope. Each
# excerpt is contiguous and unchanged; its end marker is excluded.
EXCERPTS = {
    'cpu-workers': ('llama_row_cpu', '            var actual_workers = min(num_workers, num_outputs)', '            # Wide-accumulator path', 'def launch['),
    'fused-sizing': ('rms_fused_residual', '    comptime simd_width = simd_width_of[dtype, target=ctx.target]()', 'def _rms_norm_fused_residual_impl[', 'def rms_norm_fused_residual_gpu['),
    'fused-write': ('rms_fused_residual', '                    var residual_val = self.residual_input_fn', 'def _enqueue_rms_norm_fused_residual_gpu_block[', 'struct _FusedResidualBlockKernel['),
}


def excerpt(sources, key):
    alias, start, end, scope = EXCERPTS[key]
    lines = sources[alias]['text'].splitlines()
    lower = next(i for i, line in enumerate(lines) if scope in line) if scope else 0
    first = next(i for i in range(lower, len(lines)) if start in lines[i])
    last = next(i for i in range(first + 1, len(lines)) if lines[i].startswith(end))
    while last > first and not lines[last - 1].strip():
        last -= 1
    return alias, first + 1, last, '\n'.join(lines[first:last])


def source_link(sources, alias, line, label):
    title = html.escape(f'{sources[alias]["path"]}:{line}', quote=True)
    return (f'<a class="rms-source" href="../sources.html?file={alias}&amp;line={line}" '
            f'data-source="{alias}" data-line="{line}" title="{title}">{html.escape(label)}</a>')


def render(sources, slug, md):
    text = (HERE / f'rmsnorm_mojo_{slug}.md').read_text()
    held = {}

    def hold(value):
        key = f'RMSFILETOKEN{len(held)}END'
        held[key] = value
        return key

    def code(match):
        alias, first, last, raw = excerpt(sources, match[1])
        path = sources[alias]['path']
        return hold('<figure class="rms-excerpt"><figcaption>SOURCE · '
                    + source_link(sources, alias, first, f'{path} · L{first}–{last}')
                    + '</figcaption>'
                    + f'<pre data-excerpt="{match[1]}" data-file="{alias}" data-first="{first}" data-last="{last}">'
                    + '<code class="language-mojo">' + highlighted_mojo(raw)
                    + '</code></pre><small>Exact contiguous excerpt. The file link opens the complete source.</small></figure>')

    text = re.sub(r'\[\[code:([a-z-]+)\]\]', code, text)

    def link(match):
        ref = source_spec(sources, match[1])
        return hold(source_link(sources, ref['file'], ref['line'], match[2]))

    text = re.sub(r'\[\[([a-z0-9-]+)\|([^\n]*?)\]\]', link, text)
    assert '[[' not in text, (slug, 'unresolved source marker')
    body = md(text)
    for token, value in held.items():
        # Block placeholders must not leave figures inside Markdown paragraphs.
        body = body.replace(f'<p>{token}</p>', value).replace(token, value)
    return body


def navigation():
    return ('<nav class="rms-file-nav" aria-label="RMSNorm Mojo files">'
            '<a href="rmsnorm_algo_py_mojo.html">Combined RMSNorm walkthrough</a>'
            + ''.join(f'<a href="rmsnorm_mojo_{slug}.html">{html.escape(title)}</a>'
                      for slug, (title, _, _) in PAGES.items()) + '</nav>')


def build_pages(folder, sources, md, shell):
    for slug, (title, subtitle, alias) in PAGES.items():
        body = ('<article class="rms-file"><p><a href="rmsnorm.html#rmsnorm-call-stack">'
                '← 00 · Full RMSNorm call stack</a></p>' + navigation()
                + '<p class="rms-scope"><b>SOURCE</b> · Pinned repository implementation. '
                'Examples are source-derived; no GPU timing or occupancy is claimed. '
                'Scope: ordinary single-device Llama, with the optional residual fusion shown separately.</p>'
                + '<p class="rms-filepath">File: ' + source_link(sources, alias, 1, sources[alias]['path'])
                + '</p>' + render(sources, slug, md) + '</article>')
        page = shell('RMSNorm · ' + title, subtitle, body)
        page = page.replace('</head>', '<link rel="stylesheet" href="rmsnorm_mojo.css"></head>')
        assert len(page.encode()) <= 100 * 1024, (slug, 'page exceeds reader size limit')
        (folder / f'rmsnorm_mojo_{slug}.html').write_text(page)
    (folder / 'rmsnorm_mojo.css').write_text((HERE / 'rmsnorm_mojo.css').read_text())
