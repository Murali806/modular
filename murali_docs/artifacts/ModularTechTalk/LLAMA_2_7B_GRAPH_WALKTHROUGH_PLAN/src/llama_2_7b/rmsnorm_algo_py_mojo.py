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
.rms-relationship{max-width:1240px;margin-inline:auto}
.rms-map-cell{margin:0;overflow:hidden}
.rms-map-cell summary{font-size:1.1rem}
.rms-map{margin:0;min-width:0}
.rms-map pre{margin:0;background:#fff;color:#18252d;border:0;border-top:1px solid #cbd3d7;border-radius:0;font-size:13px;overflow:auto}
.rms-map-stage,.rms-map-route{font-weight:750;border-radius:3px;print-color-adjust:exact}
.rms-map-stage{padding:.13em .4em}
.rms-map-python{background:#dceffd;color:#193e67}
.rms-map-object{background:#eef5fb;color:#193e67;border-radius:3px}
.rms-map-graph{background:#ede2fa;color:#482d72}
.rms-map-mojo,.rms-map-standalone{background:#daf1e6;color:#09573e}
.rms-map-fused{background:#ffe9d3;color:#713909}
.rms-map pre a{font-weight:650;text-decoration-style:dotted}
@media(max-width:600px){.rms-map pre{font-size:12px;padding:.65rem}}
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
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light">'
        '<title>Python ↔ Mojo · one RMSNorm relationship diagram</title>'
        '<link rel="stylesheet" href="../reader.css">'
        f'<style>{STYLES}</style></head><body><main id="main">'
        + render(sources, md)
        + '</main></body></html>'
    )
    assert len(page.encode()) <= 100 * 1024
    (folder / PAGE).write_text(page)
