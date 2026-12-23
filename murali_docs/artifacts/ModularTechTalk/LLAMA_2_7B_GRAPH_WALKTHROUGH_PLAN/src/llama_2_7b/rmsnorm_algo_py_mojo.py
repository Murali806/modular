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
.rms-relationship h2{margin:1.65rem 0 .8rem}
.rms-relationship h2:first-child{margin-top:0}
.rms-map-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.85rem}
.rms-map{margin:0;min-width:0}
.rms-map-panel{--tone:#245b97;--wash:#eef5fb;min-width:0;background:white;border:1px solid #cbd3d7;border-top:4px solid var(--tone);border-radius:8px;padding:.8rem}
.rms-map-graph{--tone:#6c49a5;--wash:#f3effa}
.rms-map-standalone{--tone:#096649;--wash:#edf7f2}
.rms-map-fused{--tone:#9b5016;--wash:#fff4e9}
.rms-map-panel h3{margin:0 0 .55rem;color:var(--tone);font-size:1rem}
.rms-map pre,.rms-map-evidence pre{margin:0;background:var(--wash,#eef5fb);font-size:13px;overflow:auto}
.rms-map pre a{font-weight:650;text-decoration-style:dotted}
.rms-map figcaption{font-size:.9rem;color:#3a4e5a;margin:.65rem 0 0}
.rms-map-boundary{border-left:4px solid #6c49a5;background:#f3effa;padding:.65rem .9rem}
.rms-map-note{font-size:.9rem;color:#3a4e5a}
.rms-file-table table{display:table;table-layout:fixed;margin:0}
.rms-file-table th:first-child{width:15%}
.rms-file-table th:nth-child(2){width:46%}
.rms-file-table code{padding:0;background:none}
.rms-map-evidence>p,.rms-map-evidence>pre{margin:.35rem 1rem}
@media(max-width:860px){.rms-map-pair{grid-template-columns:1fr}}
@media(max-width:600px){.rms-file-table th:first-child{width:22%}.rms-file-table th:nth-child(2){width:38%}.rms-file-table th,.rms-file-table td{padding:.35rem;font-size:.8rem}}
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
    fields = sources["transformer"]["text"].splitlines()
    first = resolve(sources, *REFS["fields"])["line"] - 1
    excerpt = "\n".join(line.removeprefix("        ") for line in fields[first:first + 2])
    text = (HERE / "rmsnorm_algo_py_mojo.md").read_text()
    text = text.replace("[[files]]", table).replace("[[field-excerpt]]", html.escape(excerpt))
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
