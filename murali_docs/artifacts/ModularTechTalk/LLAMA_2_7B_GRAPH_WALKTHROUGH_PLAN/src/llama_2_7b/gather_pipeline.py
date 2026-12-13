"""Render the embedding gather's source-linked compilation and execution tree."""
import html
import json
import re
from pathlib import Path

from catalog import resolve
from embedding_qna import REFERENCES as EMBEDDING_REFS, STYLES, highlighted_python


REFERENCES = dict(EMBEDDING_REFS, **{
    "prod-packages": ("build", "    mojo_deps = PROD_MOJOPKGS,"),
    "package-aliases": ("package_aliases", '    "builtin_kernels":'),
    "builtin-build": ("pkg_builtin_kernels_build", '    name = "builtin_kernels",'),
    "nn-build": ("pkg_nn_build", '    name = "nn",'),
    "precompile": ("mojo_library_rule", "    Precompiles sources into a mojoc file."),
    "resolve-package": ("mojo_registry", "  ErrorOr<std::string> resolveBinaryPackagePath("),
    "resolve-kernel": ("mojo_registry", "MojoRegistry::getResolvedKernel("),
    "mo-passes": ("compiler", "void M::MO::buildMoPipeline("),
    "session-compile": ("engine", "    def compile_reusing_mefs("),
    "compile-capsule": ("engine", "    def _compile_module("),
    "native-compile": ("session_native", "    const nb::capsule &model,"),
    "compile-worker": ("engine_context", "Engine::Context::compileModel(CompilationRequest config) const"),
    "compile-frontend": ("frontend", "M::ErrorOr<M::BufferRef> MOFContext::compileToBinary(void *source,"),
    "target-inference": ("emit_state", "  if (paramName == MOGG::kMoggTargetParameterName)"),
    "map-lower": ("mo_map", "lowerToOpaque(Operation *op,"),
    "map-dispatch": ("mo_map", "FailureOr<Operation *> lowerOp("),
    "map-fusion": ("compiler", "void M::MO::buildMapPipeline("),
    "map-mogg": ("map_mogg", "// A `map.iter.opaque` becomes a `mogg.routine`"),
    "mogg-passes": ("compiler", "void M::MO::buildMoggPipeline("),
    "routine-lower": ("gather_mogg_ops", "RoutineOp::lowerToAsync("),
    "emit-gather": ("gather_mogg_ops", "LogicalResult CallOpaqueOp::emitMojo("),
    "jit": ("jit", "  compileMojoToBinary(ModuleOp module,"),
    "jit-miss": ("jit", "  handleCacheMisses(CompilationState &state,"),
    "llvm": ("llvm_pipeline", "void KGEN::buildLowerToLLVMPipeline("),
    "ptx": ("nvptx", "  /// Emits PTX via llc, then compiles it to a cubin"),
    "mef-serialize": ("compiler", "ErrorOr<BufferRef> M::MO::convertMGPToMEF("),
    "load-code": ("host_loader", "ErrorOrSuccess CompiledKernelsContext::load("),
    "registered-gather": ("reg_gather_scatter", '@extensibility.register("mo.gather")'),
    "gather-no-prefetch": ("llama_gather", "        has_prefetch=False,"),
    "gather-impl": ("llama_gather", "def _gather_impl["),
    "gather-coordinates": ("llama_gather", "def gather_elementwise_fn_wrapper["),
    "elementwise": ("llama_functional", "def _elementwise_impl["),
    "gpu-elementwise": ("llama_elementwise_gpu", "def _elementwise_impl_gpu["),
    "enqueue": ("device_bindings", "MODULAR_EXPORT const char *AsyncRT_DeviceContext_enqueueFunctionDirect("),
    "cuda-launch": ("cuda", "ErrorOrSuccess CUDADeviceContext::enqueueFunctionExecDirect("),
    "cuda-driver": ("cuda", "  CUDA_CHECK_ERR(moduleFunction_->cudaDriver().cuLaunchKernelEx("),
    "python-execute": ("session_native", "std::vector<Driver::Python::Buffer> ModelHandle::executePreparedDeviceTensors("),
    "driver-execute": ("execution", "executeFromDriver(const M::Engine::Context &context,"),
    "model-execute": ("mef", "ExecutableModel::execute(MutableArrayRef<AnyAsyncValueRef> args) const"),
    "mef-executor": ("invokable", "void MEFExecutor::execute("),
    "compiled-primitive": ("primitive", "mgp_generic_execute(StateContext &ctx,"),
    "rmo-syntax": ("gather_rmo_test", "mo.graph @gather_ok"),
    "map-syntax": ("gather_map_test", "// CHECK-LABEL: mo.graph @gather"),
    "mgp-syntax": ("gather_mgp_test", "// RUN: mo-opt"),
})


def build_page(sources, md):
    """Keep source links clickable inside the portable text diagram."""
    text = Path(__file__).with_suffix(".md").read_text()
    body = md(text)
    body = re.sub(
        r'<pre><code class="language-python">(.*?)</code></pre>',
        lambda m: '<pre><code class="language-python">'
        + highlighted_python(html.unescape(m[1])) + '</code></pre>',
        body, flags=re.S,
    )

    def link(match):
        key = match[1]
        alias, needle = REFERENCES[key]
        line = resolve(sources, alias, needle)["line"]
        title = html.escape(f'{sources[alias]["path"]}:{line}', quote=True)
        return (f'<a class="source-link" href="../sources.html?file={alias}&amp;line={line}" '
                f'data-source="{alias}" data-line="{line}" title="{title}">'
                f'[{html.escape(key)}]</a>')

    body = re.sub(r'\[\[([a-z0-9-]+)\]\]', link, body)
    body = body.replace('<table>', '<div class="embedding-qna-table"><table>')
    body = body.replace('</table>', '</table></div>')
    return '<article class="embedding-qna-body" id="gather-pipeline">' + body + '</article>'


def embedded_cell():
    """Read the guide inside step 02, with a portable standalone fallback."""
    return '''<div class="kernel-reference"><details class="embedding-qna" id="embedding-gather-cell">
<summary>02.1 · Deep gather call tree · startup → compiler → execution</summary>
<p class="embedding-qna-body"><a href="gather_pipeline.html#deep-call-tree">Open the complete guide in a separate page ↗</a></p>
<div id="embedding-gather-content"></div>
<noscript><p class="embedding-qna-body">Use the link above to read the complete guide without JavaScript.</p></noscript>
<script src="gather_pipeline_content.js"></script>
</details></div>'''


def embedded_script(body):
    """Share the rendered body without enlarging embedding.html or using fetch."""
    content = json.dumps(body, ensure_ascii=False).replace('</', '<\\/')
    return '''/* Generated from gather_pipeline.md; keep edits in the authoring source. */
(function () {
  'use strict';
  const host = document.getElementById('embedding-gather-content');
  if (!host) return;
  host.innerHTML = ''' + content + ''';
  function revealFragment() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    const target = document.getElementById(id);
    const cell = host.closest('details');
    if (!target || (target !== cell && !host.contains(target))) return;
    for (let node = target; node; node = node.parentElement) {
      if (node.tagName === 'DETAILS') node.open = true;
    }
    requestAnimationFrame(() => target.scrollIntoView({block: 'start'}));
  }
  revealFragment();
  window.addEventListener('hashchange', revealFragment);
})();
'''
