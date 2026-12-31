#!/usr/bin/env python3
"""Build the offline MiniMax lesson and source viewer using only the stdlib."""
from pathlib import Path
import hashlib
import html
import json
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'max/python/max').is_dir())
BASE = HERE.parent
OUT = BASE / 'link_htmls/minimax_m2_7'
REV = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()

FILES = {
    'arch': 'max/python/max/pipelines/architectures/minimax_m2/arch.py',
    'config': 'max/python/max/pipelines/architectures/minimax_m2/model_config.py',
    'model': 'max/python/max/pipelines/architectures/minimax_m2/model.py',
    'block': 'max/python/max/pipelines/architectures/minimax_m2/minimax_m2.py',
    'weights': 'max/python/max/pipelines/architectures/minimax_m2/weight_adapters.py',
    'attention': 'max/python/max/pipelines/architectures/minimax_m2/layers/attention.py',
    'rope': 'max/python/max/pipelines/architectures/minimax_m2/layers/rotary_embedding.py',
    'recipe': 'max/python/max/pipelines/architectures/minimax_m2/recipes/minimax_m2_8x_b200.yaml',
    'llama_model': 'max/python/max/pipelines/architectures/llama3/model.py',
    'graphs': 'max/python/max/pipelines/lib/graph_specs.py',
    'router': 'max/python/max/nn/moe/sigmoid_router.py',
    'moe': 'max/python/max/nn/moe/moe.py',
    'moe_fp8': 'max/python/max/nn/moe/moe_fp8.py',
    'strategy': 'max/python/max/nn/moe/quant_strategy.py',
    'ep_forward': 'max/python/max/nn/moe/expert_parallel.py',
    'ep_manager': 'max/python/max/nn/comm/ep/ep_manager.py',
    'ep_ops': 'max/python/max/nn/comm/ep/ep_kernels.py',
    'kernels_py': 'max/python/max/nn/kernels.py',
    'router_adapter': 'max/kernels/src/graph_compiler/builtin_kernels/kernels.mojo',
    'router_gpu': 'max/kernels/src/nn/moe.mojo',
    'ep_adapter': 'max/kernels/src/graph_compiler/builtin_kernels/ep.mojo',
    'ep_host': 'max/kernels/src/shmem/ep.mojo',
    'ep_gpu': 'max/kernels/src/shmem/ep_comm.mojo',
    'gemm_adapter': 'max/kernels/src/graph_compiler/builtin_kernels/linalg.mojo',
    'gemm': 'max/kernels/src/linalg/grouped_matmul_sm100_blockwise_fp8.mojo',
    'scheduler': 'max/kernels/src/linalg/grouped_matmul_tile_scheduler.mojo',
    'sm100': 'max/kernels/src/linalg/matmul/gpu/sm100/matmul.mojo',
    'pipeline': 'max/kernels/src/structured_kernels/pipeline.mojo',
    'quant_adapter': 'max/kernels/src/graph_compiler/builtin_kernels/quantization.mojo',
    'quant_gpu': 'max/kernels/src/linalg/fp8_quantization.mojo',
    'target': 'max/mojo/max/_plugin/cuda/targets.mojo',
}
TEXTS = {key: (ROOT / path).read_text() for key, path in FILES.items()}
LINKS = []


def source(key, needle='', label=None):
    """Resolve an exact source string now; never publish an invented line."""
    lines = TEXTS[key].splitlines()
    if needle:
        matches = [i + 1 for i, line in enumerate(lines) if needle in line]
        if not matches:
            raise ValueError(f'Missing source needle {key}: {needle}')
        line = matches[0]
    else:
        line = 1
    LINKS.append({'file': FILES[key], 'line': line, 'needle': needle})
    title = f'{FILES[key]} · L{line}'
    return (f'<a class="source" target="_blank" rel="noopener" '
            f'href="{{asset}}sources.html?file={key}&amp;line={line}#L{line}" '
            f'title="{html.escape(title)}">{html.escape(label or needle or key)} ↗</a>')


def refs(*pairs):
    return '<p class="proof">SOURCE · ' + ' · '.join(source(*p) for p in pairs) + '</p>'


def diagram(text):
    return '<pre class="diagram">' + html.escape(text.strip('\n')) + '</pre>'


def table(headers, rows):
    return ('<div class="table-scroll"><table><thead><tr>' +
            ''.join('<th scope="col">' + h + '</th>' for h in headers) +
            '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + c + '</td>' for c in r) + '</tr>' for r in rows) +
            '</tbody></table></div>')


def section(id_, title, body, open_=False):
    return f'<details class="section" id="{id_}"{" open" if open_ else ""}><summary>{title}</summary><div class="section-body">{body}</div></details>'


def watch(title, body):
    return f'<details class="watch"><summary>Watch + diagram · {title}</summary><div>{body}</div></details>'


def tree(text):
    # {{key|exact source substring|display label}} keeps code links in the tree.
    def replace(m):
        fields = m.group(1).split('|')
        return source(*fields)
    escaped = html.escape(text.strip('\n'))
    return '<pre class="call-tree">' + re.sub(r'\{\{([^{}]+)\}\}', replace, escaped) + '</pre>'


def render(filename, title, subtitle, body):
    asset = '../' if filename.startswith('kernels/') else ''
    nav = [('architecture.html', 'Architecture'), ('kernels/moe_concept.html', 'MoE concept'),
           ('kernels/moe.html', '00 · Call stack'), ('kernels/moe_algo_py_mojo.html', 'Python ↔ Mojo'),
           ('kernels/moe_algo_py_mojo.html#moe-chunks-warps', '07 · Chunks / warps'),
           ('kernels/moe_algo_py_mojo.html#moe-enqueued-kernels', '08 · Each kernel')]
    document = f'''<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · MiniMax M2.7</title><link rel="stylesheet" href="{asset}lesson.css"><script src="{asset}lesson.js" defer></script></head>
<body><header><div class="topline"><a href="{asset}architecture.html">MiniMax M2.7 · 230B</a><label>Theme <select id="theme"><option value="dark">Dark</option><option value="light">Light</option><option value="codex">Codex</option></select></label></div>
<h1>{title}</h1><p class="subtitle">{subtitle}</p><nav aria-label="Lesson pages">{''.join(f'<a href="{asset}{url}">{name}</a>' for url,name in nav)}</nav></header>
<main>{body}</main><footer>SOURCE · MAX {REV[:10]} · checkpoint 0a6536713b0b · researched 30 December 2026.<br>GPU-LAB · No model inference or GPU profiling was performed. Numerical examples are marked illustrative.</footer></body></html>'''
    path = OUT / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document.replace('{asset}', asset))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from content import pages
    for filename, title, subtitle, body in pages():
        render(filename, title, subtitle, body)
    for name in ['lesson.css', 'lesson.js', 'sources.html', 'sources.js']:
        shutil.copy2(HERE / name, OUT / name)
    snapshots = OUT / 'sources'
    snapshots.mkdir(exist_ok=True)
    manifest = {}
    for key, path in FILES.items():
        data = TEXTS[key]
        sha = hashlib.sha256(data.encode()).hexdigest()
        manifest[key] = {'path': path, 'lines': len(data.splitlines()), 'sha256': sha, 'revision': REV}
        (snapshots / f'{key}.js').write_text('window.SOURCE_TEXT = ' + json.dumps(data) + ';\n')
    (snapshots / 'manifest.js').write_text('window.SOURCE_MANIFEST = ' + json.dumps(manifest, indent=2) + ';\n')
    (BASE / 'evidence/source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (BASE / 'evidence/source_links.json').write_text(json.dumps(LINKS, indent=2) + '\n')
    print(f'Built {OUT}: {len(manifest)} source snapshots, {len(LINKS)} resolved links')
    # The deep readers own a separate source catalog and do not rewrite lessons.
    from deep_build import main as build_deep_readers
    build_deep_readers()


if __name__ == '__main__':
    # Import content against this very module, rather than a second build copy.
    import sys
    sys.modules['build'] = sys.modules[__name__]
    main()
