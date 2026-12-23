"""Build the source-linked RMSNorm object and implementation map."""

import ast
import html
import re

from catalog import HERE, REPO, REVISION, resolve
from gather_mojo_kernel import highlighted_mojo
from gather_mojo_lessons import highlighted_gather_python
from rmsnorm_gpu_walkthrough import render as render_gpu_walkthrough


PAGE = "rmsnorm_algo_py_mojo.html"
FUSED_ALIAS = "rms_fused_residual"
FUSED_PATH = "max/kernels/src/state_space/rms_norm_fused_residual.mojo"
EXTERNAL_SOURCES = {
    FUSED_ALIAS: FUSED_PATH,
    "rms_distributed_llama": "max/python/max/pipelines/architectures/llama3/distributed_llama.py",
    "rms_distributed_transformer": "max/python/max/nn/transformer/distributed_transformer.py",
    "rms_transfer_legalize": "GraphCompiler/lib/RMODialect/Transforms/LegalizeRMOOps.cpp",
    "rms_op_schema": "GraphCompiler/include/GraphCompiler/MODialect/MOOps.td",
    "rms_op_build": "GraphCompiler/BUILD.bazel",
    "rms_op_binding": "max/python/max/_core/max_license/modules/dialects/mo.cpp",
    "rms_op_generator": "max/python/max/_core/max_license/mlir_nanobind/tblgen/backends/nanobind.py",
    "rms_input_fusion": "GraphCompiler/lib/MAPDialect/Transforms/InputFusion.cpp",
    "rms_simd": "Mojo/stdlib/std/simd.mojo",
    "rms_gpu_block": "max/mojo/max/gpu/primitives/block.mojo",
    "rms_math": "Mojo/stdlib/std/math/math.mojo",
}
REFS = {
    "pipeline": ("pipeline", "            self._pipeline_model = pipeline_model("),
    "model-init": ("model", "        self.model = self.load_model(session)"),
    "load-graphs": ("model", "    def load_graphs("),
    "single-device": ("model", "    def _single_device_spec("),
    "factory": ("llama", "            create_norm = functools.partial("),
    "block-fields": ("transformer", "        self.input_layernorm = attention_norm"),
    "compile-graphs": ("spec", "def compile_and_init_graphs("),
    "spec-trace": ("spec", "    def trace(self, module:"),
    "llama-trace": ("llama", "    def trace("),
    "graph-forward": ("graph", "                result = forward(*self.inputs, *args, **kwargs)"),
    "final-norm": ("transformer", "    last_logits = ops.cast(lm_head(norm(last_h)), DType.float32)"),
    "distributed-llama": ("rms_distributed_llama", "class DistributedLlama3("),
    "distributed-block": ("rms_distributed_transformer", "class DistributedTransformerBlock("),
    "distributed-final": ("rms_distributed_transformer", "        self.norm_shards = norm.shard(devices)"),
    "weight-shard": ("graph_weight", "    def shard(self, devices:"),
    "replicate-weight": ("graph_weight", "def replicate_sharding_strategy("),
    "weight-view": ("graph_weight", "    def _mlir_value(self)"),
    "tensor-to": ("graph_value", "    def to(self, device: DeviceRef)"),
    "transfer-to": ("graph_transfer", "def transfer_to("),
    "transfer-noop": ("graph_transfer", "    if device == x.type.device:"),
    "weight-hoist": ("exec_invariant", "static bool canBeLifted("),
    "alloc-gamma": ("reg_primitives", "def mgp_buffer_alloc("),
    "copy-gamma": ("reg_primitives", "def mgp_buffer_host_to_device["),
    "transfer-add-op": ("graph", "    def _add_op(self, op, *args, **kwargs)"),
    "transfer-insert": ("graph", "    def _add_op_get_op_with_results("),
    "graph-body": ("graph", "    def _body(self) -> mlir.Block:"),
    "transfer-build-call": ("graph", "                    results = op(*unwrapped_args, **unwrapped_kwargs)"),
    "transfer-legalize": ("rms_transfer_legalize", "struct LegalizeTransferOp :"),
    "transfer-lower": ("mogg_mgp", "LogicalResult MOGraphLowering::lower(MO::TransferOp"),
    "transfer-buffer-builder": ("mgp_buffer_builder", "Value MGPBufferBuilder::bufferTransferFromHost("),
    "transfer-emit": ("mgp_device_ops", "LogicalResult BufferHostToDeviceOp::emitMojo("),
    "transfer-enqueue": ("llama_device_context", "    def enqueue_copy["),
    "transfer-binding": ("device_bindings", "MODULAR_EXPORT const char *AsyncRT_DeviceContext_HtoD_async("),
    "transfer-cuda": ("cuda", "ErrorOrSuccess CUDADeviceContext::enqueueCopyToDevice("),
    "transfer-cuda-call": ("cuda", "  CUDA_CHECK_ERR(driver_.cuMemcpyHtoDAsync_v2(dst, src, byteSize, stream_));"),
    "module": ("nn_layer", "class Module("),
    "shardable": ("nn_layer", "class Shardable("),
    "block": ("transformer", "class TransformerBlock("),
    "norm": ("norm", "class RMSNorm("),
    "norm-call": ("norm", "    def __call__("),
    "tensor-value": ("graph_value", "class TensorValue("),
    "weight": ("graph_weight", "class Weight(TensorValue):"),
    "graph-op": ("rms_graph", "def rms_norm("),
    "emit": ("rms_graph", "    return Graph.current._add_op_generated("),
    "rms-op-schema": ("rms_op_schema", "def MO_ReduceRMSNormOp :"),
    "rms-op-build": ("rms_op_build", '    name = "MODialectNanobindInc",'),
    "rms-op-binding": ("rms_op_binding", '#include "GraphCompiler/MODialect/Nanobind/MOOps.cpp.inc"'),
    "rms-op-generator": ("rms_op_generator", "    def op_definition(self, entry: Op):"),
    "rms-op-module": ("core_module", '  Python::bindMODialect(dialects.def_submodule("mo"));'),
    "rms-op-add": ("graph", "    def _add_op_generated("),
    "rms-op-params": ("graph", "def _set_output_param_decls("),
    "rms-op-result": ("graph_value", "    def tensor(self) -> TensorValue:"),
    "rms-op-scalar": ("rms_graph", "def _float32_attr("),
    "rms-lambda-load": ("gather_tensor_access", "    def _lambda_load["),
    "rms-lambda-store": ("gather_tensor_access", "    def _lambda_store["),
    "rms-bind-input": ("gather_tensor_access", "    def _bind_to_fused_input["),
    "rms-bind-output": ("gather_tensor_access", "    def _bind_to_fused_output["),
    "rms-prologue-ir": ("mo_map", "MAP::IterPrologueOp buildLoadPrologue("),
    "rms-epilogue-ir": ("mo_map", "MAP::IterEpilogueOp buildStoreEpilogue("),
    "rms-emit-prologue": ("gather_mogg_ops", "LogicalResult TensorCreatePrologueOp::emitMojo("),
    "rms-emit-epilogue": ("gather_mogg_ops", "LogicalResult TensorCreateEpilogueOp::emitMojo("),
    "rms-emit-functor": ("gather_mogg_ops", "emitMapFusionFunctor(EmitMojoState &state,"),
    "rms-tile-view": ("gather_tensor_access", "    def to_tile_tensor["),
    "rms-row-gamma": ("reg_rowwise_normalization", "            var g_raw = strided_load["),
    "rms-fusion-pipeline": ("compiler", '  buildStage([&](auto &p) { buildMoPipeline(p, moOpts); }, "mo-pre-map");'),
    "rms-fusion-select": ("fusion_prologue", "struct FuseProloguePass :"),
    "rms-fusion-splice": ("rms_input_fusion", "void spliceIntoClosure("),
    "fusion": ("rms_fusion", "struct RMSNormResidualAddPattern"),
    "standalone": ("reg_reductions", '@extensibility.register("mo.reduce.rms_norm")'),
    "fused": ("reg_reductions", '@extensibility.register("mo.composite.rms_norm_residual_add")'),
    "math": ("reg_rowwise_normalization", "def rms_norm["),
    "flat-shape": ("mojo_coord", "    comptime is_flat = Self.rank == Self.flat_rank"),
    "accum-type": ("rms_numerics", "def get_accum_type["),
    "simd-picker": ("llama_rowwise", "def pick_simd_width["),
    "scalar-type": ("rms_simd", "comptime Scalar = SIMD["),
    "sum-state": ("llama_monoids", "struct ReduceSum["),
    "row-reduce": ("llama_rowwise", "    ](mut self, contribute: Contribute, input_fn: InputFn) -> M:"),
    "row-cached-accumulate": ("llama_rowwise", "                    state.accumulate[Self.accum, Self._W]("),
    "row-elementwise": ("llama_rowwise", "    ](mut self, g: G, input_fn: InputFn):"),
    "row-cache": ("llama_rowwise", "    comptime _fuse = ("),
    "row-join": ("llama_rowwise", "def pjoin["),
    "row-gpu-import": ("llama_rowwise", "from algorithm.gpu.rowwise import ("),
    "row-init": ("llama_rowwise", "        self.row_coord = row_coords"),
    "row-cache-layout": ("llama_rowwise", "    comptime _W = Self.params.simd_width"),
    "row-cache-field": ("llama_rowwise", "    var _row_regs: Array[SIMD[Self.dtype, Self._W], Self._NCH]"),
    "row-cache-loop": ("llama_rowwise", "            comptime for chunk in range(Self._NCH):"),
    "row-cache-load": ("llama_rowwise", "                    self._row_regs[chunk] = input_fn[Self._W, al](idx)"),
    "row-body": ("reg_rowwise_normalization", "    def body["),
    "row-load": ("reg_rowwise_normalization", "        def load["),
    "row-square": ("reg_rowwise_normalization", "        def square["),
    "row-write": ("reg_rowwise_normalization", "        def write["),
    "gpu-dispatch": ("llama_row_gpu", "def _launch["),
    "gpu-variable-block": ("llama_row_gpu", "    def dispatch_bs_one_pass["),
    "gpu-default-block": ("llama_row_gpu", "    def dispatch_bs_default() raises {"),
    "gpu-cooperative-block": ("llama_row_gpu", "            _BlockKernel[rank, coop_params, Body](body, shape_dc),"),
    "gpu-block-enqueue": ("llama_row_gpu", "                _BlockKernel[rank, block_params, Body](body, shape_dc),"),
    "gpu-block-entry": ("llama_row_gpu", "    def __call__(self):"),
    "gpu-block-body": ("llama_row_gpu", "                self.body[Self.params](row_coords, ctx)"),
    "gpu-reduce-state": ("llama_row_gpu", '    """State-carrying overload of `reduce`:'),
    "gpu-reduce-map": ("llama_row_gpu", '    """Drives the tier-aware iteration over the reduce axis,'),
    "gpu-join": ("llama_row_gpu", "def pjoin["),
    "callable-kernel": ("llama_device_context", '        """Compiles and enqueues a register-passable callable kernel.'),
    "callable-pack": ("llama_device_context", "            host_args=(func,),"),
    "sum-identity": ("llama_monoids", "        self.acc = SIMD[Self.dtype, Self.W](0)"),
    "sum-accumulate": ("llama_monoids", "        self.acc += Self.pad["),
    "sum-horizontal": ("llama_monoids", "        r.acc[0] = self.acc.reduce_add()"),
    "sum-parallel": ("llama_monoids", "            self.acc[0] = reducer.sum(self.acc[0])"),
    "gpu-block-reducer": ("llama_row_gpu", "struct BlockReducer[BLOCK_SIZE: Int]"),
    "gpu-block-sum": ("rms_gpu_block", "def sum["),
    "gpu-block-shared": ("rms_gpu_block", "def _block_reduce_with_padding["),
    "rsqrt": ("rms_math", "def rsqrt["),
    "split-callback": ("llama_rowwise", "            def splitk_reduce_tile["),
    "split-store": ("llama_row_gpu", "def _pointwise_splitk_store_partial["),
    "split-combine": ("llama_row_gpu", "def _pointwise_splitk_combine["),
    "split-kernel": ("llama_row_gpu", "struct _PointwiseSplitkKernel["),
    "split-phases": ("llama_row_gpu", "                for phase in range(num_phases):"),
    "split-threshold": ("llama_row_gpu", "comptime _SPLITK_MIN_ROW_BYTES = 224 * 1024"),
    "split-slots": ("llama_row_types", "    def phase_partial["),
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
.rms-relationship .comments-toolbar{margin-top:18px}
.rms-source-cell{margin-top:18px;scroll-margin-top:60px}
.rms-source-cell .unified-source{margin:0;border:0;border-top:1px solid var(--border);border-radius:0}
.rms-reading-guide{margin:0;padding:.65rem 1.2rem;font-size:.9rem}
.rms-walk-intro,.rms-walk-content{padding:.3rem 1.2rem 1rem;min-width:0}
.rms-kernel-topic{border-top:1px solid var(--border);scroll-margin-top:55px}
.rms-kernel-topic>summary{font-size:1rem;padding:.8rem 1.2rem}
.rms-teaching-code>code{color:var(--variable)}
.rms-snippet-source{font-size:.82rem;color:var(--comment);margin-bottom:.3rem}
.rms-snippet-source+pre{margin-top:.3rem}
.rms-walk-next{padding-top:.65rem;border-top:1px solid var(--border)}
.mojo-source>code{color:var(--variable)}
.unified-source .rms-reuse-note{color:#c00000;background:#fff;font-size:14px;font-weight:700;padding:.15em .35em;border-radius:3px}
.unified-source .rms-insert-highlight{background:#f4b8d2;color:#18252d;padding:.1em .2em;border-radius:3px;print-color-adjust:exact}
.unified-source .rms-qa-heading{color:var(--call);font-weight:700}
.unified-source .rms-qa-emphasis{color:var(--fg);font-weight:700}
@media(max-width:600px){.rms-map pre{font-size:12px;padding:.65rem}}
"""

THEME_PICKER = """
<label id="theme-picker" class="theme-picker" hidden>Theme <select id="theme-select" aria-label="Choose page theme"><option value="dark">VS Code dark</option><option value="light">Light</option><option value="codex">Codex CLI prompt shell</option></select></label>
"""

COMMENTS_TOOLBAR = """
<div class="comments-toolbar" role="group" aria-label="Explanation comments" hidden>
<button id="collapse-comments">Collapse all comments</button>
<button id="expand-comments">Expand all comments</button>
</div>
"""

SOURCE_CELLS_SCRIPT = """
<script>
(function () {
  const cells = document.querySelectorAll('.rms-source-cell, .rms-kernel-topic');
  document.getElementById('expand-comments').addEventListener('click', function () {
    cells.forEach(function (cell) { cell.open = true; });
  });
  document.getElementById('collapse-comments').addEventListener('click', function () {
    cells.forEach(function (cell) { cell.open = false; });
  });
  function revealSection() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
    const target = document.getElementById(id);
    let cell = target && target.closest('details');
    while (cell) {
      cell.open = true;
      cell = cell.parentElement.closest('details');
    }
    let body = target && target.closest('.comment-body');
    while (body) {
      const toggle = document.querySelector('[aria-controls="' + body.id + '"]');
      if (toggle && toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
      body = body.parentElement.closest('.comment-body');
    }
  }
  window.addEventListener('hashchange', revealSection);
  document.addEventListener('DOMContentLoaded', revealSection);
  revealSection();
})();
</script>
"""


def render(sources, md):
    """Resolve each diagram label against the course's indexed source."""
    sources = sources | {
        alias: {"path": path, "text": (REPO / path).read_text()}
        for alias, path in EXTERNAL_SOURCES.items() if alias not in sources
    }
    links = {}

    def source_link(key, label):
        alias, needle = REFS[key]
        line = resolve(sources, alias, needle)["line"]
        path = sources[alias]["path"]
        title = html.escape(f"{path}:{line}", quote=True)
        if alias in EXTERNAL_SOURCES:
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
    body += COMMENTS_TOOLBAR + render_source_cells(sources, source_link)
    body += render_gpu_walkthrough(sources, source_link, md)
    assert not re.search(r"\[\[[a-z-]+\|", body), "Unresolved RMSNorm relationship reference"
    return '<article class="rms-relationship">' + body + '</article>'


def render_source_cells(sources, source_link):
    """Keep Python and Mojo source with collapsible teaching comments."""
    notes = dict(re.findall(
        r"<!-- rms-comment:([a-z-]+) -->\n(.*?)(?=<!-- rms-comment:|\Z)",
        (HERE / "rmsnorm_python_comments.md").read_text()
        + "\n" + (HERE / "rmsnorm_mojo_comments.md").read_text()
        + "\n" + (HERE / "rmsnorm_rowwise_comments.md").read_text(), re.S,
    ))

    def comment_cell(slug):
        text = "# ''''\n" + "\n".join(
            ("# " + line).rstrip() for line in notes[slug].strip("\n").splitlines()
        ) + "\n# ''''\n\n"
        text = re.sub(
            r"\[\[([a-z-]+)\|([^\n]+?)\]\]",
            lambda match: source_link(match[1], html.unescape(match[2])),
            html.escape(text, quote=False),
        )
        if slug == "input-prologue" or slug in {
            "math-navigation", "flat-shape", "simd-width", "axis-scalar",
            "square-tile", "sum-squares", "inverse-rms", "row-elementwise", "row-launch",
        }:
            text = re.sub(
                r"`([^`\n]+)`",
                lambda match: '<span class="py-variable">'
                + highlighted_mojo(html.unescape(match[1])) + '</span>',
                text,
            )
            text = re.sub(r"\*\*([^*\n]+)\*\*",
                          r'<strong class="rms-qa-emphasis">\1</strong>', text)
            text = re.sub(
                r"(?m)^(# \t\t)(Q&amp;A ([12]) · .+)$",
                lambda match: match[1]
                + f'<strong class="rms-qa-heading" id="rms-input-qa-{match[3]}">'
                + match[2] + '</strong>',
                text,
            )
        text = re.sub(
            r"\[\[fold:([a-z-]+)\]\]",
            lambda match: '<button class="comment-toggle" type="button" '
            'aria-expanded="false" '
            f'aria-controls="comment-body-rms-{match[1]}" '
            f'aria-label="Expand explanation {match[1]}" hidden>▶</button>',
            text,
        )
        text = re.sub(
            r"^# &lt;!-- rms-fold:([a-z-]+) --&gt;\n(.*?)"
            r"^# &lt;!-- /rms-fold:\1 --&gt;\n",
            lambda match: '<span class="comment-body py-comment" '
            f'id="comment-body-rms-{match[1]}" data-expanded="false">'
            + match[2] + '</span>',
            text, flags=re.M | re.S,
        )
        assert "[[fold:" not in text and "rms-fold:" not in text
        text = re.sub(
            r"(?m)^# NOTE · .+$",
            lambda match: '<strong class="rms-reuse-note" id="rmsnorm-shared-object-note">'
            + match[0] + '</strong>',
            text,
        )
        if slug == "tracing":
            insertion = "construct and INSERT rmo.mo.transfer at that insertion point"
            assert text.count(insertion) == 1
            text = text.replace(
                insertion,
                '<mark class="rms-insert-highlight" id="rms-transfer-insertion">'
                + insertion + '</mark>',
            )
        return (f'<span class="comment-body py-comment" id="comment-body-rms-{slug}" '
                f'data-expanded="false">{text}</span>')

    def listing(code, alias, line, annotations, language="python"):
        raw_lines = code.splitlines()
        highlight = highlighted_mojo if language == "mojo" else highlighted_gather_python
        rendered = highlight(code).splitlines()
        assert len(raw_lines) == len(rendered)
        for slug, signature, after, *occurrence in annotations:
            matches = [i for i, value in enumerate(raw_lines) if signature in value]
            toggle_at = matches[occurrence[0] if occurrence else 0]
            body_at = next(i for i in range(toggle_at, len(raw_lines))
                           if after in raw_lines[i])
            rendered[toggle_at] += (
                '<button class="comment-toggle" type="button" aria-expanded="false" '
                f'aria-controls="comment-body-rms-{slug}" '
                f'aria-label="Expand explanation {slug}" hidden>▶</button>'
            )
            rendered[body_at] += "\n\n" + comment_cell(slug)
        path = html.escape(sources[alias]["path"])
        file_link = f'<a href="../sources.html?file={alias}&amp;line={line}">{path}</a>'
        return (f'<pre class="{language}-source unified-source" tabindex="0">'
                f'<code class="language-{language}">'
                f'<small># SOURCE · {file_link}</small>\n\n'
                + "\n".join(rendered) + '\n</code></pre>')

    norm = listing(sources["norm"]["text"], "norm", 1, (
        ("construction", "    def __init__(", "        self._sharding_strategy:"),
        ("tracing", "    def __call__(", "    def __call__("),
        ("sharding", "    def shard(", "        weight_shards = self.weight.shard(devices)"),
    ))

    graph_source = sources["rms_graph"]["text"]
    fn = next(node for node in ast.parse(graph_source).body
              if isinstance(node, ast.FunctionDef) and node.name == "rms_norm")
    doc = fn.body[0]
    assert isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant)
    lines = graph_source.splitlines()
    excerpt = "\n".join(
        lines[fn.lineno - 1:doc.lineno - 1]
        + ["    # API docstring omitted in this source excerpt."]
        + lines[doc.end_lineno:fn.end_lineno]
    ) + "\n"
    graph = listing(excerpt, "rms_graph", fn.lineno, (
        ("graph-op", "def rms_norm(", ") -> TensorValue:"),
        ("op-builder", "    return Graph.current._add_op_generated(",
         "    return Graph.current._add_op_generated("),
    ))
    mojo_lines = sources["reg_reductions"]["text"].splitlines()
    first = mojo_lines.index('@extensibility.register("mo.reduce.rms_norm")')
    last = next(i for i in range(first + 1, len(mojo_lines))
                if mojo_lines[i].startswith('@extensibility.register('))
    mojo_excerpt = "\n".join(mojo_lines[first:last]).rstrip() + "\n"
    mojo = listing(mojo_excerpt, "reg_reductions", first + 1, (
        ("input-prologue", "        def input_fn[",
         "        ](coords: Coord) {var input} -> SIMD[dtype, width]:"),
        ("output-epilogue", "        def output_fn[",
         "        ](coords: Coord, val: SIMD[dtype, width]) {var output}:"),
        ("gamma-view", "                gamma.to_tile_tensor[.int64](),",
         "                gamma.to_tile_tensor[.int64](),", -1),
    ), language="mojo")
    rowwise_lines = sources["reg_rowwise_normalization"]["text"].splitlines()
    first = rowwise_lines.index("def rms_norm[")
    last = next(i for i in range(first + 1, len(rowwise_lines))
                if rowwise_lines[i] == "    ](body, shape, context)")
    rowwise_excerpt = "\n".join(rowwise_lines[first:last + 1]) + "\n"
    rowwise = listing(rowwise_excerpt, "reg_rowwise_normalization", first + 1, (
        ("math-navigation", "def rms_norm[", ") raises:"),
        ("flat-shape", "    comptime assert shape.is_flat,",
         "    comptime assert shape.is_flat,"),
        ("simd-width", "    comptime simd_width = rowwise.pick_simd_width[", "    ]()"),
        ("axis-scalar", "    var axis_size_accum = Scalar[accum]",
         "    var axis_size_accum = Scalar[accum]"),
        ("square-tile", "        def square[", "            return tile_accum * tile_accum"),
        ("sum-squares", "        var ssq = row.reduce[", "        ).acc"),
        ("inverse-rms", "        var inv_rms = rsqrt(", "        )"),
        ("row-elementwise", "        row.elementwise(write, load)",
         "        row.elementwise(write, load)"),
        ("row-launch", "    rowwise.launch[", "    ](body, shape, context)"),
    ), language="mojo")
    return ('<details class="rms-map-cell rms-source-cell" id="rmsnorm-python">'
            '<summary>01 · RMSNorm source · construction, __call__ and shard</summary>'
            + norm + '</details>'
            '<details class="rms-map-cell rms-source-cell" id="rmsnorm-graph-op">'
            '<summary>02 · ops.rms_norm · record the graph operation</summary>'
            + graph + '</details>'
            '<details class="rms-map-cell rms-source-cell" id="rmsnorm-mojo-adapter">'
            '<summary>03 · ReduceRMSNorm · input prologue, output epilogue and gamma view</summary>'
            + mojo + '</details>'
            '<details class="rms-map-cell rms-source-cell" id="rmsnorm-rowwise">'
            '<summary>04 · rms_norm · read the source, reduce a row and write the result</summary>'
            '<p class="rms-reading-guide">Reading order: '
            '<a href="#comment-body-rms-math-navigation">callback map</a> → '
            '<a href="#comment-body-rms-row-launch">launch</a> → '
            '<a href="#comment-body-rms-sum-squares">reduce</a> → '
            '<a href="#comment-body-rms-row-elementwise">write</a>. '
            'Use the same example in '
            '<a href="#rmsnorm-gpu-walkthrough">04.1 · follow one thread</a>.</p>'
            + rowwise + '</details>')


def build_page(folder, sources, md, _shell):
    """Keep the course builder interface, with a minimal standalone document."""
    page = (
        '<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        '<title>RMSNorm · Python objects, call stacks and graph operations</title>'
        '<script src="gather_mojo_theme.js"></script>'
        '<link rel="stylesheet" href="gather_mojo_basics.css">'
        f'<style>{STYLES}</style></head><body>{THEME_PICKER}<main id="main">'
        + render(sources, md)
        + '</main>' + SOURCE_CELLS_SCRIPT
        + '<script src="gather_mojo_comments.js"></script></body></html>'
    )
    assert len(page.encode()) <= 224 * 1024
    (folder / PAGE).write_text(page)
