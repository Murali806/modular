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
    "fields": ("transformer", "        self.input_layernorm = attention_norm"),
    "factory": ("llama", "                attention_norm=create_norm(),"),
    "norm": ("norm", "class RMSNorm("),
    "norm-call": ("norm", "    def __call__("),
    "tensor-value": ("graph_value", "class TensorValue("),
    "weight": ("graph_weight", "class Weight(TensorValue):"),
    "graph-op": ("rms_graph", "def rms_norm("),
    "emit": ("rms_graph", "    return Graph.current._add_op_generated("),
    "fusion": ("rms_fusion", "struct RMSNormResidualAddPattern"),
    "standalone": ("reg_reductions", '@extensibility.register("mo.reduce.rms_norm")'),
    "fused": ("reg_reductions", '@extensibility.register("mo.composite.rms_norm_residual_add")'),
    "two-norm": ("reg_reductions", "struct ReduceRMSNormFusedResidualAdd:"),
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

FILES = (
    ("Build 1", "norm", "RMSNorm class. Holds the weight declaration and scalar settings; records its use."),
    ("Build 2", "graph-op", "ops.rms_norm. Inserts the graph op and returns its symbolic result."),
    ("Compile · optional", "fusion", "RMSNormResidualAddPattern. Rewrites an eligible add → norm pair."),
    ("Execute · adapter", "standalone", "ReduceRMSNorm.execute or RMSNormResidualAdd.execute. Supplies callbacks and gamma."),
    ("Standalone 1", "math", "rms_norm. Defines the math and supplies body to rowwise.launch."),
    ("Standalone 2", "dispatch", "launch and Row. Shared dispatch, traversal and reduction interface."),
    ("Standalone 3 · GPU", "gpu", "GPU row launcher and kernel structs. Assign rows and join GPU reduction states."),
    ("Standalone 3 · CPU", "cpu", "CPU row workers. Traverse rows and SIMD chunks."),
    ("Fused 1", "fused-kernel", "Fused residual kernel. Adds inputs, exposes the sum and normalizes it."),
    ("Fused 2 · GPU", "block-helper", "Block subkernel. Reduces the staged sum and writes the scaled output."),
)

STYLES = """
.rms-relationship{max-width:1240px;margin-inline:auto}
.rms-relationship h2{margin:0 0 .8rem}
.rms-map{margin:0;min-width:0}
.rms-map pre{margin:0;background:#fff;color:#18252d;border:1px solid #cbd3d7;font-size:13px;overflow:auto}
.rms-map-stage,.rms-map-route{font-weight:750;border-radius:3px;print-color-adjust:exact}
.rms-map-stage{padding:.13em .4em}
.rms-map-python{background:#dceffd;color:#193e67}
.rms-map-object{background:#eef5fb;color:#193e67;border-radius:3px}
.rms-map-graph{background:#ede2fa;color:#482d72}
.rms-map-mojo,.rms-map-standalone{background:#daf1e6;color:#09573e}
.rms-map-fused{background:#ffe9d3;color:#713909}
.rms-map pre a{font-weight:650;text-decoration-style:dotted}
.rms-map figcaption{font-size:.9rem;color:#3a4e5a;margin:.65rem 0 0}
.rms-map-notes{padding-left:1.3rem}
.rms-map-notes li{margin:.4rem 0}
.rms-map-note{font-size:.9rem;color:#3a4e5a}
.rms-file-table{margin:0 1rem}
.rms-file-table table{display:table;table-layout:fixed;margin:0}
.rms-file-table th:first-child{width:15%}
.rms-file-table th:nth-child(2){width:46%}
.rms-file-table code{padding:0;background:none}
.rms-map-evidence>p{margin:.65rem 1rem}
@media(max-width:600px){.rms-map pre{font-size:12px;padding:.65rem}.rms-file-table{margin:0 .6rem}.rms-file-table th:first-child{width:22%}.rms-file-table th:nth-child(2){width:38%}.rms-file-table th,.rms-file-table td{padding:.35rem;font-size:.8rem}}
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

    rows = []
    for stage, key, purpose in FILES:
        path = sources[REFS[key][0]]["path"]
        link = source_link(key, path)
        rows.append(f'<tr><th scope="row">{stage}</th><td><code>{link}</code></td><td>{purpose}</td></tr>')
    table = ('<table><thead><tr><th scope="col">Order / route</th><th scope="col">File</th>'
             '<th scope="col">Definition and responsibility</th></tr></thead><tbody>'
             + "".join(rows) + '</tbody></table>')
    text = (HERE / "rmsnorm_algo_py_mojo.md").read_text()
    text = text.replace("[[files]]", table)
    body = md(re.sub(r"\[\[([a-z-]+)\|([^\n]+?)\]\]", hold_link, text))
    for token, link in links.items():
        body = body.replace(token, link)
    assert "[[" not in body, "Unresolved RMSNorm relationship reference"
    return '<article class="rms-relationship">' + body + '</article>'


def build_page(folder, sources, md, shell):
    page = shell(
        "RMSNorm: Python objects, graph operations and Mojo",
        "Follow one Llama decoder norm from its weight declaration to the selected kernel.",
        render(sources, md),
    )
    page = page.replace("</head>", f"<style>{STYLES}</style></head>")
    # The chapter dropdown stores paths in option values rather than hrefs.
    page = page.replace('<option value="', '<option value="../')
    assert len(page.encode()) <= 100 * 1024
    (folder / PAGE).write_text(page)
