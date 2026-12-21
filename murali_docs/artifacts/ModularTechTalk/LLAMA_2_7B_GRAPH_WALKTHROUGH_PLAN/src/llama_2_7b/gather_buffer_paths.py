"""Source anchors and theme-independent markup for the inline buffer paths."""

import re


LINKS = {
    'buffer-load-weights': ('pipeline', '                weights=load_weights(weight_paths),'),
    'buffer-shards': ('weights_safetensors', '        if _st_file_handles is not None:'),
    'buffer-mmap': ('safetensors_storage', '  auto result = device->memmapFile(path);'),
    'buffer-state': ('model', '        state_dict = self._load_state_dict()'),
    'buffer-adapter': ('adapter', '        new_state_dict[max_name] = value.data()'),
    'buffer-weight-data': ('weights_safetensors', '    def data(self) -> WeightData:'),
    'buffer-load-tensor': ('weights_safetensors', '    def _load_tensor('),
    'buffer-subview': ('safetensors_storage', '  auto subBuffer = parentBuffer->createSubBuffer('),
    'buffer-bind-weights': ('model', '    module.load_state_dict('),
    'buffer-graph-weight': ('graph', '    def add_weight('),
    'buffer-compile': ('spec', '        compiled = session.compile_reusing_mefs('),
    'buffer-registry': ('spec', '    def weights_registry('),
    'buffer-init': ('spec', '        by_name = session.init_all(compiled, weights_registry=weights)'),
    'buffer-transfer-lowering': ('mgp_buffer_builder', 'Value MGPBufferBuilder::bufferTransferFromHost('),
    'buffer-hoist': ('exec_invariant', 'ExecInvariantCodeMotionPass'),
    'buffer-allocate': ('reg_primitives', 'def mgp_buffer_alloc('),
    'buffer-copy-weight': ('reg_primitives', 'def mgp_buffer_host_to_device['),
    'buffer-cuda-copy': ('cuda', 'ErrorOrSuccess CUDADeviceContext::enqueueCopyToDevice('),
    'buffer-host-release': ('pipeline_model_base', '    def _maybe_release_host_weights('),
    'buffer-tokenize': ('kernel_tokenizer', '    async def new_context(self, request: TextGenerationRequest)'),
    'buffer-token-array': ('kernel_tokenizer', '            array=token_ids.astype(np.int64, copy=False),'),
    'buffer-prepare': ('batch', '    def prepare_initial_token_inputs('),
    'buffer-stage': ('batch', '    def _stage_ragged_token_inputs('),
    'buffer-token-descriptor': ('batch_types', 'def ragged_token_descriptors('),
    'buffer-stage-get': ('gather_input_stager', '    def get('),
    'buffer-device-arena': ('gather_input_stager', '    def device_buffers('),
    'buffer-stage-send': ('gather_input_stager', '    def send('),
    'buffer-batch-copy': ('gather_driver_buffer', 'def batch_inplace_copy('),
    'buffer-model-inputs': ('model', '    def buffers(self) -> tuple[Buffer, ...]:'),
    'buffer-model-execute': ('model', '        model_outputs = self.model.execute(*model_inputs.buffers)'),
    'buffer-routine': ('gather_mogg_ops', 'RoutineOp::lowerToAsync('),
    'buffer-output-storage': ('gather_lowering_state', 'MOOpLoweringState::createOutputStorage(Value inChain)'),
    'buffer-output-size': ('gather_lowering_state', 'FailureOr<BufferizedTensor> MOOpLoweringState::createBuffer('),
    'buffer-memory-plan': ('compiler', '  pm.addPass(MGP::createSimpleBufferReusePass());'),
    'buffer-runtime-args': ('gather_mogg_ops', '    // handle. For `!mogg.pointer` it emits real Mojo (`OwnedByteBuffer` -> raw'),
    'buffer-consumers': ('transformer', '            self.input_layernorm(x),'),
}


def highlight_buffer_paths(page):
    """Highlight authored comment ranges without changing tree text or spacing."""
    pattern = re.compile(r'^# BUFFERSTART\n(.*?)\n# BUFFEREND(?=\n|$)', re.M | re.S)
    page = pattern.sub(lambda m: '<mark class="buffer-handling">' + m[1] + '</mark>', page)
    assert 'BUFFERSTART' not in page and 'BUFFEREND' not in page
    return page
