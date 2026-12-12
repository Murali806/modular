"""Render the ordered embedding storage and compilation Q&A with source links."""
import html
import io
import keyword
import re
import tokenize
from pathlib import Path

from catalog import resolve


ANSWER = Path(__file__).with_name("embedding_weight_qna.md")
REFERENCES = {
    "download": ("hf", "def download_weight_files("),
    "paths": ("model_config", "    def resolved_weight_paths("),
    "pipeline-load": ("pipeline", "weights=load_weights(weight_paths),"),
    "pipeline-startup": ("pipeline", "            self._pipeline_model = pipeline_model("),
    "arch-adapter": ("arch", "    pipeline_model=Llama3Model,"),
    "llama-init": ("model", "        self.model = self.load_model(session)"),
    "pipeline-state-parser": ("pipeline_model_base", "        return parse_state_dict_from_weights("),
    "parse-weights": ("pipeline_utils", "def parse_state_dict_from_weights("),
    "weights-load": ("weights_load", "def load_weights("),
    "weights-format-select": ("weights_load", "    _weights_format = weights_format(paths)"),
    "safetensors-load": ("weights_safetensors", "    def __init__("),
    "safetensors-items": ("weights_safetensors", "    def items(self):"),
    "safetensors-data-call": ("weights_safetensors", "    def data(self) -> WeightData:"),
    "safetensors-data": ("weights_safetensors", "    def _load_tensor("),
    "safetensors-native": ("safetensors_native", '      "safe_open",'),
    "mapped-storage": ("safetensors_storage", "ErrorOr<SafeTensor> SafeTensor::get(const std::filesystem::path &path,"),
    "tokenizer": ("kernel_tokenizer", "class TextTokenizer("),
    "embedding": ("llama_embedding", "    vocab_size: int,"),
    "llama-embedding-construct": ("llama", "        embedding_output_dtype = config.dtype"),
    "embedding-weight-declaration": ("llama_embedding", "        self.weight = Weight("),
    "embedding-call": ("llama_embedding", "    def __call__(self, indices: TensorValueLike)"),
    "weight-init": ("graph_weight", "    def __new__(cls, *args, **kwargs):"),
    "module-init": ("nn_layer", "    def __init__(self) -> None:"),
    "module-setattr": ("nn_layer", "    def __setattr__(self, name: str, value: Any) -> None:"),
    "transformer-embedding": ("transformer", "        self.embed_tokens = embedding"),
    "named-weights": ("nn_layer", "    def _iter_named_weights("),
    "adapter": ("adapter", "LLAMA_SAFETENSOR_MAPPING ="),
    "adapter-loop": ("adapter", "    for safetensor_name, value in state_dict.items():"),
    "single-model": ("model", "    def _single_device_spec("),
    "load-weight-helper": ("model", "def _load_weights(module: Module,"),
    "llama-load": ("model", "    def load_graphs("),
    "load-state": ("nn_layer", "    def load_state_dict("),
    "retain-weight": ("nn_layer", "                self._weight_values[full_weight_name] = data"),
    "state-dict": ("nn_layer", "    def state_dict("),
    "trace": ("nn_layer", "    def trace("),
    "spec-trace": ("spec", "    def trace(self, module: GraphModule | None = None) -> Graph:"),
    "llama-trace": ("llama", "    def trace("),
    "llama-input-tree": ("llama", "    def input_tree("),
    "token-input-type": ("batch_types", '        "tokens": TensorType('),
    "graph-inputs": ("graph", "    def inputs(self) -> Sequence[Value[Any]]:"),
    "graph-forward": ("graph", "                result = forward(*self.inputs, *args, **kwargs)"),
    "transformer-lookup": ("transformer", "        h = self.embed_tokens(tokens)"),
    "tensor-value": ("graph_value", "class TensorValue(Value[mo.TensorType]):"),
    "gather-build": ("graph_gather", "def gather("),
    "graph-op-build": ("graph", "    def _add_op_generated("),
    "stage-tokens": ("batch", "    def _stage_ragged_token_inputs("),
    "llama-execute": ("model", "    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:"),
    "weight-register": ("graph_weight", "def _add_weight_to_graph("),
    "add-weight": ("graph", "    def add_weight("),
    "graph-transfer": ("graph_transfer", "    if device == x.type.device:"),
    "compile-init": ("spec", "        compiled = session.compile_reusing_mefs("),
    "compiler-pipeline": ("compiler", '  buildStage([&](auto &p) { buildMoPipeline(p, moOpts); }, "mo-pre-map");'),
    "mgp-pipeline": ("compiler", "void M::MO::buildMgpPipeline("),
    "constant-fold": ("mo_constant_fold", "static bool isMaybeConstantFoldable("),
    "external-lower": ("mogg_mgp", "LogicalResult MOGraphLowering::lower(MO::ConstantExternalOp"),
    "transfer-lower": ("mogg_mgp", "LogicalResult MOGraphLowering::lower(MO::TransferOp"),
    "hoist": ("exec_invariant", "static bool canBeLifted("),
    "registry-lookup": ("mgp_cpu_primitives", "static void mgp_buffer_constant_external_cpu("),
    "registry-build": ("session_native", "buildWeightsFromDict(const nb::dict &weightsDict)"),
    "native-init": ("session_native", "M::Core::InferenceSession::load(const M::Model *model,"),
    "runtime-init": ("engine_context", "Engine::Context::initModel(const M::Model *model,"),
    "model-setup": ("mef", "Model::setup(CPUDevice &cpuDevice,"),
    "buffer-builder": ("mgp_buffer_builder", "Value MGPBufferBuilder::bufferTransferFromHost("),
    "copy-emission": ("mgp_device_ops", "LogicalResult BufferHostToDeviceOp::emitMojo("),
    "alloc-primitive": ("reg_primitives", "def mgp_buffer_alloc("),
    "copy-primitive": ("reg_primitives", "def mgp_buffer_host_to_device["),
    "copy-binding": ("device_bindings", "MODULAR_EXPORT const char *AsyncRT_DeviceContext_HtoD_async("),
    "cuda-copy": ("cuda", "ErrorOrSuccess CUDADeviceContext::enqueueCopyToDevice("),
    "host-release": ("pipeline_model_base", "    def _maybe_release_host_weights("),
}

STYLES = """
.embedding-qna{background:#e9edef;border-color:#bfcbd0}
.embedding-qna>summary{background:#e9edef}
.embedding-qna-body{padding:0 1.2rem 1.2rem;min-width:0}
.embedding-qna-body{font-size:1rem;line-height:1.65}
.embedding-qna-body>p{max-width:1100px}
.embedding-qna-body strong{color:inherit}
.embedding-qna-body h3{border-top:1px solid #bfcbd0;padding-top:1.3rem;margin-top:2rem;scroll-margin-top:5rem}
.embedding-scope{font-size:.9rem;color:#465963}
.embedding-qna-nav{display:flex;flex-wrap:wrap;gap:.5rem;margin:1.2rem 0}
.embedding-qna-nav a{padding:.3rem .65rem;border:1px solid #bfcbd0;border-radius:6px;background:#f2f5f6}
.embedding-qna-body .weight-values{color:#096649;border-left:4px solid #096649;padding:.5rem 1rem;margin:1rem 0;background:#f2f5f6}
.embedding-qna-body .weight-values p{margin:.4rem 0}
.embedding-qna-body pre code.language-values{color:#096649}
.embedding-qna-body pre{background:#f2f5f6;color:#18252d;font:13px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre;overflow:auto;max-width:100%}
.embedding-qna-body pre code{font:inherit;white-space:inherit;overflow-wrap:normal}
.embedding-qna-body a.source-link{display:inline;padding:0;border:0;border-radius:0;background:none;font:inherit}
.embedding-qna-table{max-width:100%;overflow-x:auto}
.embedding-qna-table table{display:table;min-width:640px;background:#fff}
.embedding-qna-body .py-keyword{color:#6c49a5}
.embedding-qna-body .py-string{color:#096649}
.embedding-qna-body .py-number{color:#9b5016}
.embedding-qna-body .py-call{color:#245b97}
.embedding-qna-body .py-comment{color:#4d606b}
@media(max-width:650px){.embedding-qna-body{padding:0 .8rem .8rem}.embedding-qna-body pre{font-size:12px}}
@media print{.embedding-qna>*{display:block}.embedding-qna::details-content{display:block;content-visibility:visible}.embedding-qna-table{overflow:visible}.embedding-qna-table table{min-width:0}.embedding-qna-body pre{white-space:pre-wrap;print-color-adjust:exact}.weight-values{print-color-adjust:exact}}
"""


def highlighted_python(code):
    """Add color spans without changing a character of the displayed code."""
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    parts, cursor = [], 0
    for i, token in enumerate(tokens):
        if token.type in (tokenize.ENDMARKER, tokenize.ENCODING):
            continue
        start = offsets[token.start[0] - 1] + token.start[1]
        end = offsets[token.end[0] - 1] + token.end[1]
        if end <= start:
            continue
        parts.append(html.escape(code[cursor:start]))
        color = None
        if token.type == tokenize.NAME:
            if keyword.iskeyword(token.string):
                color = "keyword"
            elif i + 1 < len(tokens) and tokens[i + 1].string == "(":
                color = "call"
        elif token.type == tokenize.STRING:
            color = "string"
        elif token.type == tokenize.NUMBER:
            color = "number"
        elif token.type == tokenize.COMMENT:
            color = "comment"
        text = html.escape(code[start:end])
        parts.append(f'<span class="py-{color}">{text}</span>' if color else text)
        cursor = end
    parts.append(html.escape(code[cursor:]))
    return "".join(parts)


def cell(sources, md, declaration):
    """Resolve source anchors and retain both existing section fragments."""
    body = md(ANSWER.read_text())
    body = re.sub(
        r'<pre><code class="language-python">(.*?)</code></pre>',
        lambda match: '<pre><code class="language-python">'
        + highlighted_python(html.unescape(match[1])) + '</code></pre>',
        body, flags=re.S,
    )
    def source_link(match):
        target = html.unescape(match[1])
        if not target.startswith("source:"):
            return match[0]
        alias, needle = REFERENCES[target.removeprefix("source:")]
        line = resolve(sources, alias, needle)["line"]
        return (f'<a class="source-link" href="../sources.html?file={alias}&amp;line={line}" '
                f'data-source="{alias}" data-line="{line}">{match[2]}</a>')

    body = re.sub(r'<a href="([^"]+)">(.*?)</a>', source_link, body, flags=re.S)
    body = body.replace('<table>', '<div class="embedding-qna-table"><table>')
    body = body.replace('</table>', '</table></div>')
    body = body.replace('<!-- embedding-declaration -->',
                        '<details class="embedding-declaration"><summary>Embedding class declaration · source excerpt</summary>'
                        + declaration + '</details>')
    return ('<details class="kernel-step embedding-qna" id="step-1" open>'
            '<summary>01 · Resolve embedding weight · disk → host RAM → GPU E</summary>'
            '<div class="embedding-qna-body" id="embedding-weight-qna">'
            + body + '</div></details>')
