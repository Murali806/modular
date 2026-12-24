"""Source-linked Q projection call tree and Python/Mojo implementation guide."""
import html
import re

from catalog import HERE, resolve
from embedding_call_stack_sources import REFERENCES as SHARED_REFERENCES
from gather_mojo_kernel import highlighted_mojo
from gather_mojo_lessons import highlighted_gather_python


REFERENCES = SHARED_REFERENCES | {
    'block-attention': ('transformer', '            self.input_layernorm(x),'),
    'qkv-create': ('attention', '        q_weight_dim = self.kv_params.head_dim * num_attention_heads'),
    'qkv-call': ('attention', '        qkv = self.qkv_proj(x)'),
    'stack-weight': ('llama_stacked', '    def stacked_weight(self)'),
    'stack-concat': ('llama_stacked', '        wstacked = ops.concat(weights)'),
    'stack-call': ('llama_stacked', '    def __call__(self, x: TensorValue)'),
    'linear-call': ('linear', 'def linear('),
    'linear-default': ('linear', '        return ops.matmul(x, weight.T, out_dtype=out_dtype)'),
    'graph-body': ('stage_graph_matmul', '    lhs = TensorValue(lhs)'),
    'graph-emit': ('stage_graph_matmul', '    inferred = Graph.current._add_op_generated('),
    'gpu-adapter': ('reg_linalg', '@extensibility.register("mo.matmul", type="gpu")'),
    'cpu-adapter': ('reg_linalg', '@extensibility.register("mo.matmul", type="cpu")'),
    'matmul-impl': ('llama_matmul', 'def _matmul_impl['),
    'gpu-dispatch': ('llama_matmul_gpu', 'def _matmul_gpu_impl['),
    'vendor-forced': ('llama_matmul_gpu', '    comptime if get_defined_bool["MODULE_USE_VENDOR_BLAS", False]():'),
    'q-vendor-dispatch': ('llama_matmul_gpu', '    def _vendor_dispatch() raises {imm}:'),
    'q-vendor-wrapper': ('q_vendor_matmul', '    vendor_matmul[use_tf32=True]('),
    'q-vendor-backend': ('q_vendor_blas', 'def _resolve_backend['),
    'q-vendor-handle': ('q_vendor_blas', 'def _get_global_handle['),
    'q-vendor-stream': ('q_vendor_blas', 'def _attach_handle_to_stream('),
    'q-vendor-gemm': ('q_vendor_blas', '            cublasGemmEx('),
    'q-vendor-epilogue': ('q_vendor_matmul', '        _trace_description="elementwise_vendor_matmul_epilogue",'),
    'q-vendor-compute': ('q_vendor_matmul', 'def apply_compute_fn_in_place['),
    'q-vendor-fallback': ('llama_matmul_gpu', '        logger.info("Executing: vendor BLAS fallback")'),
    'sm100': ('llama_matmul_gpu', '    comptime if ctx.target._has_blackwell_tcgen05():'),
    'sm90': ('llama_matmul_gpu', '    comptime if ctx.default_device_info == H100:'),
    'q-sm100-impl': ('llama_gemm_sm100_dispatch', 'def _matmul_dispatch_sm100_impl['),
    'q-sm100-bf16': ('llama_gemm_sm100_dispatch', 'def matmul_dispatch_sm100_bf16['),
    'q-sm100-launch': ('llama_gemm_sm100', '        ctx.enqueue_function[kernel]('),
    'q-sm100-fallback': ('llama_gemm_sm100_dispatch', '    return _vendor_blas_matmul_sm100['),
    'q-sm90-constraints': ('llama_gemm_sm90_dispatch', '    comptime input_type_supported = is_AB_fp8 or is_AB_bf16 or is_AB_fp32'),
    'q-sm90-decode': ('llama_gemm_sm90_dispatch', '    if m == 1:'),
    'q-sm90-bf16': ('llama_gemm_sm90_dispatch', '    comptime tuning_nk_idx_list = tuning_table.query_index('),
    'q-sm90-kernel': ('llama_gemm_sm90', 'struct HopperMatmulSM90Kernel['),
    'q-generic-conditions': ('llama_matmul_gpu', '    var multi_gemm_cond = ('),
    'q-generic-config': ('llama_matmul_gpu', '                var best_config = select_config['),
    'gemv': ('llama_matmul_gpu', '        if n == 1 or m == 1:'),
    'launch': ('llama_matmul_gpu', 'def _multistage_gemm_runtime_impl['),
    'enqueue': ('llama_matmul_gpu', '            comptime gemm_kernel_type = multistage_gemm_kernel['),
    'gpu-kernel': ('llama_gemm_multistage', 'def multistage_gemm_kernel['),
    'gpu-kernel-impl': ('llama_gemm_multistage', 'def _multistage_gemm_kernel_impl['),
    'mma': ('llama_gemm_multistage', 'def multistage_mma['),
    'accumulator': ('llama_gemm_multistage', '    comptime accum_type = get_accum_type[a_type]()', 'def _multistage_gemm_kernel_impl['),
    'store': ('llama_gemm_multistage', '    def store_output['),
    'rope-call': ('attention', '        # Fused rope + split + KV store.'),
    'rope-helper': ('kernels', 'def rope_split_store_ragged('),
    'rope-kernel': ('rope_kernel', 'def rope_split_store_paged_ragged['),
    'flash-call': ('attention', '        attn_out = flash_attention_ragged('),
    'q-stack-config': ('config', '        self.stacked_qkv = ('),
    'q-create-attention': ('llama', '                attention=attention_cls('),
    'q-stack-init': ('llama_stacked', '            for name, out_dim in zip(names, out_dims, strict=True):'),
    'q-stack-single': ('llama_stacked', '            total_out = sum(out_dims)'),
    'q-omit-name': ('llama_stacked', '    def _omit_module_attr_name(self)'),
    'q-linear-weight': ('linear', '            self.weight = Weight(', 'class Linear('),
    'q-stack-children': ('llama_stacked', '        weights: list[TensorValue] = ['),
    'q-stack-place': ('llama_stacked', '        w = self.stacked_weight.to(x.device)'),
    'q-adapter-compute': ('reg_linalg', '        comptime if has_epilogue_fusion and has_compute_lambda:', 'struct MatmulGPU:'),
    'q-adapter-store': ('reg_linalg', '        elif has_epilogue_fusion:', 'struct MatmulGPU:'),
    'q-adapter-plain': ('reg_linalg', '        else:', 'struct MatmulGPU:'),
    'q-cpu-dispatch': ('llama_matmul', '        # CPU path: handle tracing and compute lambda wrapping, then'),
    'q-generic-gate': ('llama_matmul_gpu', '        if multi_gemm_cond:'),
    'q-split-k': ('llama_matmul_gpu', '    if runtime_config.num_k_partitions > 1:', 'def _multistage_gemm_runtime_impl['),
    'q-runtime-enqueue': ('llama_matmul_gpu', '            comptime gemm_kernel_type = multistage_gemm_kernel[', 'def _multistage_gemm_runtime_impl['),
    'q-block-coordinates': ('llama_gemm_multistage', '    var block_idx_swizzle = block_swizzle('),
    'q-shared-tiles': ('llama_gemm_multistage', '    # Prepare circular shared memory buffer for A and B.'),
    'q-k-loop': ('llama_gemm_multistage', '    for k_tile_id in range(num_iters):'),
    'q-rope-position': ('rope_kernel', '            var bi: Int = get_batch_from_row_offsets('),
    'q-rope-q': ('rope_kernel', '            if col < q_dim:'),
    'q-rope-kv': ('rope_kernel', '            if col < qk_offset:'),
    'q-head-reshape': ('attention', '        xq = xq.reshape((-1, self.n_heads, self.kv_params.head_dim))'),
    'q-config-finalize': ('model', '        config.finalize('),
    'q-config-normalize': ('config', '            normalized_state_dict = dict(state_dict)'),
    'q-single-create': ('model', '        single_model = Llama3(model_config)'),
    'q-rope-create': ('llama', '        rope = create_rope_embedding('),
    'q-mlp-factory': ('llama', '        mlp_cls = ('),
    'q-attention-factory': ('llama', '                AttentionWithRope,'),
    'q-linear-factory': ('llama', '                Linear, quant_config=config.quant_config'),
    'q-norm-factory': ('llama', '                RMSNorm,'),
    'q-layers-loop': ('llama', '            for i in range(config.num_hidden_layers)'),
    'q-block-init': ('transformer', '        self.self_attn = attention'),
    'q-layer-list': ('transformer', '        self.layers = LayerList(layers)'),
    'q-attention-fields': ('attention', '        self.rope = rope', 'class AttentionWithRope('),
    'q-output-projection': ('attention', '        self.o_proj = linear_cls(', 'class AttentionWithRope('),
    'q-stacked-fields': ('llama_stacked', '        self._names = list(names)'),
    'q-children-setattr': ('llama_stacked', '                setattr('),
    'q-weight-data': ('weights_safetensors', '        return WeightData('),
    'q-buffer-wrapper': ('safetensors_native', '            auto storage = std::make_shared<M::Driver::Python::BufferStorage>('),
    'q-safe-open-cpu': ('safetensors_native', '                        : Driver::Python::getCpuDevice(0);'),
    'q-file-handles': ('weights_safetensors', '            self._st_file_handles = file_handles'),
    'q-adapter-buffer': ('adapter', '        new_state_dict[max_name] = value.data()'),
    'q-load-options': ('model', '        weight_alignment=1,'),
    'q-weight-full-name': ('nn_layer', '                weight.name = full_weight_name'),
    'q-trace-layer-loop': ('transformer', '        for idx, layer in enumerate(self.layers):'),
    'q-block-call': ('transformer', '    def __call__(', 'class TransformerBlock('),
    'q-block-residual': ('transformer', '        h = x + attn_out'),
    'q-rms-call': ('norm', '    def __call__(self, x: TensorValue)'),
    'q-rms-record': ('norm', '        return ops.rms_norm('),
    'q-attention-call': ('attention', '    def __call__(', 'class AttentionWithRope('),
    'q-attention-return': ('attention', '        return self.o_proj(attn_out)'),
    'q-child-get': ('llama_stacked', '        return getattr(self, name)'),
    'q-stack-bias': ('llama_stacked', '        if not self._has_bias:'),
    'q-stack-return': ('llama_stacked', '        return result', '    def __call__(self, x: TensorValue)'),
    'q-graph-weight-type': ('graph', '        tensor_type = TensorType(', '    def add_weight('),
    'q-graph-external': ('graph', '            mo.constant_external,', '    def add_weight('),
    'q-graph-weight-ip': ('graph', '            _ip=mlir.InsertionPoint.at_block_begin(self._graph_body),'),
    'q-add-op': ('graph', '        results, _ = self._add_op_get_op_with_results(op, *args, **kwargs)'),
    'q-unwrap-op-args': ('graph', '        unwrapped_args = tuple(unwrap(arg) for arg in args)'),
    'q-insert-op': ('graph', '                    results = op(*unwrapped_args, **unwrapped_kwargs)'),
    'q-wrap-op-result': ('graph', '        if isinstance(results, mlir.Value):'),
    'q-external-schema': ('q_mo_ops', 'def MO_ConstantExternalOp :'),
    'q-external-lowering': ('mogg_mgp', 'LogicalResult MOGraphLowering::lower(MO::ConstantExternalOp constExternalOp)'),
    'q-transfer-legalize': ('q_rmo_legalize', 'struct LegalizeTransferOp :'),
    'q-transfer-buffer-lower': ('mogg_mgp', 'LogicalResult MOGraphLowering::lower(MO::TransferOp transferOp)'),
    'q-concat-legalize': ('q_rmo_legalize', 'struct LowerConcat :'),
    'q-concat-axis-zero': ('rms_fusion', 'struct ConcatZeroAxisPattern'),
    'q-concat-buffer-lower': ('gather_mogg_ops', 'LogicalResult ConcatOp::lower(MGP::MOGraphLoweringState'),
    'q-concat-primitive': ('reg_primitives', 'def mgp_buffer_concat['),
    'q-concat-fallback': ('reg_gather_scatter', '@extensibility.register("mo.concat")'),
    'q-concat-slices': ('q_concat_in_place', '        Value outSlice = bufferBuilder.bufferSlice('),
    'q-concat-pass-order': ('compiler', '  pm.addPass(MGP::createConcatInPlacePass());'),
    'q-weight-alias-route': ('graph_weight', '        force_initial_weight_on_host=not weight._has_alias,'),
    'q-tensor-wrap': ('graph_value', '            self._mlir_value = value._mlir_value', 'class TensorValue('),
    'q-tensor-to': ('graph_value', '        return ops.transfer_to(self, device)'),
    'q-transfer-same': ('graph_transfer', '    if device == x.type.device:'),
    'q-transfer-op': ('graph_transfer', '            rmo.mo_transfer,'),
    'q-concat-args': ('q_graph_concat', '    vals = [TensorValue(v) for v in original_vals]'),
    'q-concat-op': ('q_graph_concat', '    result = Graph.current._add_op(rmo.concat, vals, axis=axis_attr)[0].tensor'),
    'q-transpose-property': ('graph_value', '        return self.transpose(-1, -2)'),
    'q-transpose-op': ('q_graph_transpose', '        rmo.MoTransposeOp,'),
    'q-graph-generated': ('graph', '    def _add_op_generated('),
    'q-graph-convert': ('graph', 'def _to_mlir(o: Any)'),
    'q-graph-create': ('graph', '                op = op_type('),
    'q-graph-verify-generated': ('graph', '                self._verify_op(op)'),
    'q-graph-results': ('graph', '        return [Value.from_mlir(result) for result in op.results]'),
    'q-matmul-output-type': ('stage_graph_matmul', '    result.type = TensorType('),
    'q-compile-run': ('compiler', '  return pm.run(moduleOp);'),
    'q-compile-stages': ('compiler', '  buildStage([&](auto &p) { buildMoPipeline(p, moOpts); }, "mo-pre-map");'),
    'q-legalize-matmul': ('q_rmo_legalize', 'struct LowerMatmul :'),
    'q-replace-matmul': ('q_rmo_legalize', '    rewriter.replaceAllUsesWith(op, matmul);'),
    'q-test-rmo-matmul': ('q_rmo_matmul_test', 'mo.graph @matmul_static('),
    'q-shape-pipeline': ('compiler', 'void M::MO::buildShapeInferencePipeline('),
    'q-layout-pipeline': ('compiler', '  pm.addPass(MO::createInferLayouts());'),
    'q-map-worklist': ('mo_map', '  void runOnOperation() override {'),
    'q-map-adaptor': ('mo_map', '      MOGG::getMojoKernelAdaptor(registry, op);'),
    'q-map-epilogue': ('mo_map', 'MAP::IterEpilogueOp buildStoreEpilogue('),
    'q-map-prologue': ('mo_map', 'MAP::IterPrologueOp buildLoadPrologue('),
    'q-input-fusion-contract': ('mo_map', '    inputFusible[idx] = arg.isFusedTensorType();'),
    'q-map-call': ('mo_map', '  auto callOp = MAP::CallOpaqueOp::create('),
    'q-map-repeat': ('fusion', '    } while (fused > 0);'),
    'q-map-stores': ('compiler', '  pm.addNestedPass<GraphOp>(MAP::createAllocateAccumulatingBuffers());'),
    'q-map-routine': ('q_map_lower_ops', 'LogicalResult IterOpaqueOp::lowerToMOGG('),
    'q-map-pointers': ('q_map_lower_ops', '  // Body block args: non-chain inputs, DPS outputs, dims, contexts.'),
    'q-map-call-mogg': ('q_map_lower_ops', 'LogicalResult CallOpaqueOp::lowerToMOGG('),
    'q-conform-call': ('conform', 'LogicalResult packCall(CallOpaqueOp call,'),
    'q-outline-routine': ('q_outline_routines', 'void outlineKernel('),
    'q-mgp-lower': ('gather_mogg_ops', 'RoutineOp::lowerToAsync('),
    'q-mgp-guard': ('gather_lowering_state', 'Value MOOpLoweringState::getGuardChain('),
    'q-mgp-storage': ('gather_lowering_state', 'MOOpLoweringState::createOutputStorage(Value inChain) {'),
    'q-mgp-shape': ('gather_lowering_state', 'MOOpLoweringState::createTensorSpec('),
    'q-mgp-output': ('gather_mogg_ops', '  st.createOutputs(region->getResult(0), storage);'),
    'q-mgp-copy-order': ('mgp_buffer_builder', 'Value MGPBufferBuilder::bufferTransferFromHost('),
    'q-mgp-memory': ('compiler', '  pm.addPass(MGP::createDynamicMemoryPlanningPass());'),
    'q-emit-pass': ('compiler', '  pm.addPass(MOGG::createEmitMojo(emitMojoOptions));'),
    'q-emit-call': ('gather_mogg_ops', 'LogicalResult CallOpaqueOp::emitMojo('),
    'q-jit-parse': ('jit', '        KGEN::LIT::importMojoFile(maxContext, src, config, ts);'),
    'q-compile-dumps': ('compiler', '      pm.addPass(MO::createDumpStagePass(dumpSuffix, dumpBaseName));'),
}

# Contiguous source slices, resolved by reviewed symbols; never hand-copy code.
# The optional stop marker is excluded. Counts are used for compact signatures.
EXCERPTS = {
    'construct': ('qkv-create', 17, None),
    'stack': ('stack-call', 18, None),
    'linear': ('linear-default', 1, None),
    'graph': ('graph-body', None, '    return TensorValue(result)'),
    'adapter': ('gpu-adapter', None, '@extensibility.register("mo.batch_matmul", type="cpu")'),
    'dispatch': ('sm100', None, '    comptime if ('),
    'enqueue': ('enqueue', 23, None),
    'accumulate': ('accumulator', None, '    # Map global memory tile down to thread.'),
    'rope': ('rope-call', None, '        local_window_size = -1'),
}

PAGES = {
    'q_projection': ('03 Q projection · call stack tree',
                     'Weights → Python graph → compiler → Mojo → projected queries'),
    'q_projection_algo_py_mojo': ('03 Q projection · algorithm, Python and Mojo',
                                  'Exact source beside comments · shapes, arguments and worked values'),
}


def source_spec(sources, key):
    alias, needle, *selector = REFERENCES[key]
    occurrence = selector[0] if selector else 1
    if isinstance(occurrence, str):
        lines = sources[alias]['text'].splitlines()
        scope = next(i for i, line in enumerate(lines) if occurrence in line)
        hits = [i for i, line in enumerate(lines) if needle in line]
        occurrence = next(j + 1 for j, i in enumerate(hits) if i >= scope)
    return resolve(sources, alias, needle, occurrence)


def source_link(sources, key, label):
    ref = source_spec(sources, key)
    alias, line = ref['file'], ref['line']
    title = html.escape(f'{sources[alias]["path"]}:{line}', quote=True)
    return (f'<a href="../sources.html?file={alias}&amp;line={line}" '
            f'data-source="{alias}" data-line="{line}" title="{title}">'
            f'{html.escape(label)}</a>')


def excerpt(sources, key):
    refkey, count, stop = EXCERPTS[key]
    ref = source_spec(sources, refkey)
    alias, first = ref['file'], ref['line']
    lines = sources[alias]['text'].splitlines()
    if count is not None:
        last = first - 1 + count
        assert last <= len(lines), (key, 'excerpt extends past end of source')
    else:
        last = next(i for i in range(first, len(lines)) if lines[i].startswith(stop))
        # Include the return statement, but exclude the next definition/section.
        if key == 'graph':
            last += 1
    while last >= first and not lines[last - 1].strip():
        last -= 1
    return alias, first, last, '\n'.join(lines[first - 1:last])


def source_figure(sources, key):
    alias, first, last, raw = excerpt(sources, key)
    path = sources[alias]['path']
    language = 'python' if path.endswith('.py') else 'mojo'
    highlight = highlighted_gather_python if language == 'python' else highlighted_mojo
    return ('<figure class="rms-excerpt"><figcaption>SOURCE · '
            + source_link(sources, EXCERPTS[key][0], f'{path} · L{first}–{last}')
            + '</figcaption>'
            + f'<pre tabindex="0" data-excerpt="{key}" data-file="{alias}" '
            + f'data-first="{first}" data-last="{last}"><code class="language-{language}">'
            + highlight(raw) + '</code></pre>'
            + '<small>Exact contiguous excerpt; open the file for surrounding branches.</small></figure>')


def render(text, sources, md):
    if '[[call-stack]]' in text:
        text = text.replace('[[call-stack]]', (HERE / 'q_projection_call_stack.md').read_text())
    held = {}

    def hold(value):
        token = f'QPROJECTIONTOKEN{len(held)}END'
        held[token] = value
        return token

    def section(match):
        return hold(f'<details class="qp-section" id="{match[1]}" open>'
                    + f'<summary>{html.escape(match[2])}</summary><div class="qp-section-body">'
                    + render(match[3], sources, md) + '</div></details>')

    def panel(match):
        return hold('<div class="qp-code-grid"><section aria-label="Source code">'
                    + '<h3>Source code</h3>' + source_figure(sources, match[1])
                    + '</section><section class="qp-comments" aria-label="Comments">'
                    + '<h3>Comments · variables and examples</h3>'
                    + render(match[2], sources, md) + '</section></div>')

    text = re.sub(r'\[\[section:([a-z0-9-]+)\|([^\n]+?)\]\](.*?)\[\[/section\]\]', section, text, flags=re.S)
    text = re.sub(r'\[\[panel:([a-z-]+)\]\](.*?)\[\[/panel\]\]', panel, text, flags=re.S)
    text = re.sub(r'\[\[([a-z0-9-]+)\|([^\n]+?)\]\]',
                  lambda m: hold(source_link(sources, m[1], m[2])), text)
    assert '[[' not in text, 'Unresolved Q projection authoring marker'
    body = md(text)
    for token, value in held.items():
        body = body.replace(f'<p>{token}</p>', value).replace(token, value)
    return body


def build_pages(folder, sources, md, shell, *, slugs=None):
    folder.mkdir(parents=True, exist_ok=True)
    navigation = ('<nav class="rms-file-nav" aria-label="Q projection guides">'
                  '<a href="../architecture.html">Architecture table</a>'
                  '<a href="q_projection.html">Q call stack tree</a>'
                  '<a href="q_projection_algo_py_mojo.html">Q kernel implementation</a>'
                  '<a href="rmsnorm_algo_py_mojo.html">Previous: RMSNorm</a></nav>')
    for slug, (title, subtitle) in PAGES.items():
        if slugs is not None and slug not in slugs:
            continue
        if slug == 'q_projection_algo_py_mojo':
            from q_projection_algo_py_mojo import build_page
            build_page(folder, sources, md)
            continue
        body = ('<article class="rms-file qp-guide">' + navigation
                + '<p class="rms-scope"><b>SOURCE</b> · Checked repository source, linked offline. '
                'Scope: one device, Llama 2 7B dimensions, ordinary unquantized BF16 teaching route. '
                'Worked values are synthetic; backend selection and GPU performance are not measured.</p>'
                + '<div class="qp-controls" hidden><button type="button" data-qp-open="true">'
                'Expand all sections</button><button type="button" data-qp-open="false">'
                'Collapse all sections</button></div>'
                + render((HERE / f'{slug}.md').read_text(), sources, md) + '</article>')
        page = shell(title, subtitle, body)
        page = page.replace('</head>', '<link rel="stylesheet" href="rmsnorm_mojo.css">'
                            '<link rel="stylesheet" href="q_projection.css"></head>')
        page = page.replace('</body>', '<script src="q_projection.js"></script></body>')
        # The complete connected lifecycle includes the compiler deep dive.
        limit = 144 * 1024 if slug == 'q_projection' else 100 * 1024
        assert len(page.encode()) <= limit, (slug, 'reader size limit exceeded')
        (folder / f'{slug}.html').write_text(page)
    for asset in ('q_projection.css', 'q_projection.js', 'rmsnorm_mojo.css'):
        (folder / asset).write_text((HERE / asset).read_text())


def build_selected(*, call_stack_only=False):
    """Rebuild these guides and the architecture table without unrelated pages."""
    import copy
    import importlib

    from build import CHAPTERS, chapter_html, footer, header, md, source_ref
    from catalog import OUT, load_sources
    from kernel_pages import page_shell

    for filename in sorted(HERE.glob('chapters_*.py')):
        importlib.import_module(filename.stem)
    sources = load_sources()
    build_pages(OUT / 'kernels', sources, md,
                lambda title, subtitle, body: page_shell(header, footer, CHAPTERS, title, subtitle, body),
                slugs=('q_projection',) if call_stack_only else None)
    if call_stack_only:
        print('Built q_projection.html and its shared styles/scripts.')
        return
    index = next(i for i, chapter in enumerate(CHAPTERS) if chapter['slug'] == 'architecture')
    chapter = copy.deepcopy(CHAPTERS[index])
    chapter['number'] = index
    chapter['refs'] = [source_ref(sources, spec) for spec in chapter['refs']]
    for section in chapter['sections']:
        section['refs'] = [source_ref(sources, spec) for spec in section['refs']]
    for route in [chapter] + chapter['scenarios']:
        for step in route['steps']:
            step['refs'] = [source_ref(sources, spec) for spec in step['refs']]
    (OUT / 'architecture.html').write_text(chapter_html(chapter, CHAPTERS, index, sources))
    print('Built architecture.html and both Q projection guides.')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--call-stack-only', action='store_true',
                        help='Rebuild only the Q call stack page and its assets.')
    build_selected(call_stack_only=parser.parse_args().call_stack_only)
