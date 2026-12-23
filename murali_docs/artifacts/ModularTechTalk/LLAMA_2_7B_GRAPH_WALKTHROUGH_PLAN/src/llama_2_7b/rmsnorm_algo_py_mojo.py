"""Build the source-linked RMSNorm object and implementation map."""

import html
import re

from catalog import HERE, REPO, REVISION, resolve


PAGE = "rmsnorm_algo_py_mojo.html"
FUSED_ALIAS = "rms_fused_residual"
FUSED_PATH = "max/kernels/src/state_space/rms_norm_fused_residual.mojo"
REFS = {
    "module": ("nn_layer", "class Module("),
    "shardable": ("nn_layer", "class Shardable("),
    "block": ("transformer", "class TransformerBlock("),
    "norm": ("norm", "class RMSNorm("),
    "norm-call": ("norm", "    def __call__("),
    "tensor-value": ("graph_value", "class TensorValue("),
    "weight": ("graph_weight", "class Weight(TensorValue):"),
    "graph-op": ("rms_graph", "def rms_norm("),
    "emit": ("rms_graph", "    return Graph.current._add_op_generated("),
    "fusion": ("rms_fusion", "struct RMSNormResidualAddPattern"),
    "standalone": ("reg_reductions", '@extensibility.register("mo.reduce.rms_norm")'),
    "fused": ("reg_reductions", '@extensibility.register("mo.composite.rms_norm_residual_add")'),
    "math": ("reg_rowwise_normalization", "def rms_norm["),
    "dispatch": ("llama_rowwise", "def launch["),
    "row": ("llama_rowwise", "struct Row["),
    "gpu": ("llama_row_gpu", "def launch["),
    "block-kernel": ("llama_row_gpu", "struct _BlockKernel["),
    "cpu": ("llama_row_cpu", "def launch["),
    "fused-kernel": (FUSED_ALIAS, "def rms_norm_fused_residual["),
    "fused-block": (FUSED_ALIAS, "struct _FusedResidualBlockKernel["),
    "fused-cpu": (FUSED_ALIAS, "def _rms_norm_fused_residual_cpu_entry["),
    "block-helper": ("llama_normalization", "def _rms_norm_gpu_block_subkernel["),
}

STYLES = """
main{padding-top:60px}
.rms-relationship{max-width:1240px;margin-inline:auto}
.rms-map-cell{margin:0;overflow:hidden;background:var(--code);border:1px solid var(--border);border-radius:8px}
.rms-map-cell summary{padding:1rem 1.2rem;font-size:1.1rem;font-weight:650;cursor:pointer}
.rms-map-cell summary:hover{background:var(--note)}
:focus-visible{outline:3px solid var(--focus);outline-offset:3px}
.rms-map{margin:0;min-width:0}
.rms-map pre{margin:0;background:var(--code);color:var(--fg);border:0;border-top:1px solid var(--border);border-radius:0;font:13px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace;overflow:auto}
.rms-map-stage,.rms-map-route,.rms-map-object{color:var(--rms-tone);background:color-mix(in srgb,var(--rms-tone) 12%,transparent);border-radius:3px;print-color-adjust:exact}
.rms-map-stage,.rms-map-route{font-weight:750}
.rms-map-stage{padding:.13em .4em}
.rms-map-python,.rms-map-object{--rms-tone:var(--link)}
.rms-map-graph{--rms-tone:var(--call)}
.rms-map-mojo,.rms-map-standalone{--rms-tone:var(--enqueue-green)}
.rms-map-fused{--rms-tone:var(--type)}
.rms-map pre a{font-weight:650;text-decoration-style:dotted}
@media(max-width:600px){.rms-map pre{font-size:12px;padding:.65rem}}
"""

THEME_PICKER = """
<label id="theme-picker" class="theme-picker" hidden>Theme <select id="theme-select" aria-label="Choose page theme"><option value="dark">VS Code dark</option><option value="light">Light</option><option value="codex">Codex CLI prompt shell</option></select></label>
"""

THEME_SCRIPT = """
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
</script>
"""


def render(sources, md):
    """Resolve each diagram label against the course's indexed source."""
    if FUSED_ALIAS not in sources:
        sources = sources | {
            FUSED_ALIAS: {"path": FUSED_PATH, "text": (REPO / FUSED_PATH).read_text()},
        }
    links = {}

    def source_link(key, label):
        alias, needle = REFS[key]
        line = resolve(sources, alias, needle)["line"]
        path = sources[alias]["path"]
        title = html.escape(f"{path}:{line}", quote=True)
        if alias == FUSED_ALIAS:
            # This file is not bundled in older course source archives.
            href = f"https://github.com/Murali806/modular/blob/{REVISION}/{path}#L{line}"
        else:
            href = f"../sources.html?file={alias}&amp;line={line}"
        return f'<a href="{href}" title="{title}">{html.escape(label)}</a>'

    def hold_link(match):
        token = f"RMSMAPREF{len(links)}END"
        links[token] = source_link(*match.groups())
        return token

    text = (HERE / "rmsnorm_algo_py_mojo.md").read_text()
    body = md(re.sub(r"\[\[([a-z-]+)\|([^\n]+?)\]\]", hold_link, text))
    for token, link in links.items():
        body = body.replace(token, link)
    assert "[[" not in body, "Unresolved RMSNorm relationship reference"
    return '<article class="rms-relationship">' + body + '</article>'


def build_page(folder, sources, md, _shell):
    """Keep the course builder interface, with a minimal standalone document."""
    page = (
        '<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        '<title>Python ↔ Mojo · one RMSNorm relationship diagram</title>'
        '<script src="gather_mojo_theme.js"></script>'
        '<link rel="stylesheet" href="gather_mojo_basics.css">'
        f'<style>{STYLES}</style></head><body>{THEME_PICKER}<main id="main">'
        + render(sources, md)
        + f'</main>{THEME_SCRIPT}</body></html>'
    )
    assert len(page.encode()) <= 100 * 1024
    (folder / PAGE).write_text(page)
