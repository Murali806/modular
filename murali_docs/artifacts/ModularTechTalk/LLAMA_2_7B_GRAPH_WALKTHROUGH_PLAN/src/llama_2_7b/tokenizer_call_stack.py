"""Render the complete source-linked lifecycle inside the tokenizer lesson."""
import html
import re
from pathlib import Path

from catalog import resolve
from tokenizer_trees import SYMBOLS


REFERENCES = SYMBOLS | {
    'registry-result': ('registry', '            tokenizer=tokenizer,', 1),
    'chat-template': ('kernel_tokenizer', '        self._chat_template = chat_template', 1),
    'max-length': ('kernel_tokenizer', '        self.max_length = max_length or self.delegate.model_max_length', 1),
    'encoder-import': ('kernel_chat_encoder', '        encoder = getattr(importlib.import_module(module_path), class_name)()', 1),
    'encoder-sections': ('kernel_chat_encoder', '_ENCODE_SECTIONS = ', 1),
    'encoder-protocol': ('kernel_chat_encoder', 'class ChatEncoder(Protocol):', 1),
    'whitespace-policy': ('kernel_tokenizer', '        self._enable_llama_whitespace_fix = (', 1),
    'format-state': ('kernel_tokenizer', '        grammar_state = GrammarEnforcementState.from_response_format(', 1),
    'custom-template': ('kernel_tokenizer', 'def _render_custom_chat_template(', 1),
    'encoder-fallback': ('kernel_tokenizer', '            self._chat_encoder_outcomes["fallback"] += 1', 1),
    'submit': ('kernel_serve_tokens', '            response_stream = await self.model_worker.stream(', 1),
    'receive': ('kernel_serve_tokens', '                    async for responses, batch_id in response_stream:', 1),
    'emit': ('kernel_serve_tokens', '                            decoded_tokens=decoded_tokens,', 1),
    'string-stop': ('kernel_serve_tokens', '                                    := context.eos_tracker.is_eos_from_string(', 1),
    'scheduler': ('scheduler', '    def run_iteration(', 1),
    'pending': ('scheduler', '    def _retrieve_pending_requests(', 1),
    'batch-select': ('scheduler', '        inputs = self.batch_constructor.construct_batch()', 1),
    'schedule': ('scheduler', '    def _schedule(', 1),
    'pipeline-execute': ('scheduler', '                responses = self.pipeline.execute(inputs)', 1),
    'pipeline-body': ('pipeline', '    def _execute(', 1),
    'prepare-batch': ('pipeline', '    def prepare_batch(', 1),
    'stage-inputs-call': ('pipeline', '        model_inputs = self._pipeline_model.prepare_initial_token_inputs(', 1),
    'stager-get': ('gather_input_stager', '    def get(', 1),
    'stager-host': ('gather_input_stager', '            self._hosts[arena] = Buffer(', 1),
    'stager-device': ('gather_input_stager', '    def device_buffers(', 1),
    'pack-offsets': ('batch', '            np.cumsum(', 1),
    'pack-ids': ('batch', '                np.concatenate(', 1),
    'stager-scope': ('gather_input_stager', '    def stage(', 1),
    'stager-send': ('gather_input_stager', '    def send(', 1),
    'stager-copy': ('gather_input_stager', '        batch_inplace_copy(dsts, srcs)', 1),
    'make-inputs': ('batch', '        return self._make_inputs(', 1),
    'forward': ('pipeline', '    def _launch_forward_pass(', 1),
    'model-execute': ('pipeline', '                model_outputs = self._pipeline_model.execute(', 1),
    'embedding-call': ('transformer', '        h = self.embed_tokens(tokens)', 1),
    'embedding-gather': ('llama_embedding', '        result = ops.gather(weight, indices, axis=0)', 1),
    'gather-register': ('reg_gather_scatter', '@extensibility.register("mo.gather")', 1),
    'gather-wrapper': ('llama_gather', 'def gather_elementwise_fn_wrapper[', 1),
    'sample': ('pipeline', '                apply_logits_processors(', 1),
    'sample-body': ('sampling_processor', '    def __call__(self, inputs: BatchProcessorInputs)', 1),
    'sample-host': ('pipeline', '            generated_tokens_host.inplace_copy_from(generated_tokens_device)', 1),
    'sample-numpy': ('pipeline', '            generated_tokens_np = generated_tokens_host.to_numpy()', 1),
    'update': ('response_utils', 'def update_context_and_prepare_responses(', 1),
    'advance': ('response_utils', '            context.advance_token_buffer(', 1),
    'response': ('response_utils', '        output = context.to_generation_output()', 1),
    'release': ('scheduler', '                    self.batch_constructor.release_request(request_id)', 1),
    'return-queue': ('scheduler', '                        req_id: SchedulerResult.create(response, produced_by)', 1),
    'fast-check': ('kernel_detokenizer', 'def _is_fast_tokenizer(', 1),
    'prime-stream': ('kernel_detokenizer', '            ids=list(prompt_token_ids),', 1),
    'utf8': ('kernel_detokenizer', '        if self._buffered_tokens:', 1),
    'buffer-view': ('buffer_native', 'Python::Buffer Python::Buffer::view(', 1),
    'buffer-staging': ('buffer_native', 'usageContains(usage, Usage::Staging)', 1),
    'ragged-descriptors': ('batch_types', 'def ragged_token_descriptors(', 1),
    'stager-alignment': ('gather_input_stager', '_ALIGNMENT = 256', 1),
    'stager-layout': ('gather_input_stager', '        for descriptor in sorted(descriptors.values(), key=lambda d: d.nbytes):', 1),
    'stager-views': ('gather_input_stager', '        host, *devices = (', 1),
    'copy-api': ('gather_driver_buffer', 'def batch_inplace_copy(', 1),
    'kv-before-tokens': ('pipeline', '        kv_cache_inputs = self._kv_manager.runtime_inputs(replica_batches)', 1),
    'kv-runtime': ('legacy_manager', '    def runtime_inputs(', 1),
    'kv-jenga': ('jenga_manager', '    def runtime_inputs(', 1),
    'kv-page-table': ('legacy_manager', '            lut_table_np[batch_idx, : len(blocks)] = np.array(', 1),
    'kv-lengths': ('legacy_manager', '            cache_length = ctx.tokens.processed_length + len(', 1),
    'kv-shape': ('kv', '    def shape_per_block(self)', 1),
    'kv-schema': ('kv', '                kv_blocks=_kv_blocks(device),', 1),
    'kv-runtime-fields': ('kv', '            kv_blocks=blocks,', 1),
    'kv-page-stride': ('kv', 'def page_stride_of(', 1),
    'llama-inputs': ('model', 'class Llama3Inputs(ModelInputs):', 1),
    'llama-inputs-build': ('batch', '        return Llama3Inputs(', 1),
    'llama-inputs-buffers': ('model', '    def buffers(self)', 1),
    'llama-execute-buffers': ('model', '        model_outputs = self.model.execute(*model_inputs.buffers)', 1),
    'llama-forward-inputs': ('llama', '            kv_collections = tree.leaves(', 1),
    'batch-logits-control': ('batch', '        return_n_logits_tensor = Buffer.from_numpy(', 1),
    'batch-dp-splits': ('batch', '        if dp > 1:', 1),
    'last-row': ('transformer', '    last_h = ops.gather(h, input_row_offsets[1:] - 1, axis=0)', 1),
    'layer-inputs': ('transformer', '        for idx, layer in enumerate(self.layers):', 1),
    'attention-store': ('attention', '        xq = rope_split_store_ragged(', 1),
    'attention-read': ('attention', '        attn_out = flash_attention_ragged(', 1),
}

GUIDES = {
    'startup': ('tokenizer.html#tokenizer-startup', '01 · Startup + worked examples'),
    'request': ('tokenizer.html#tokenizer-request', '02 · Request context'),
    'encode': ('tokenizer.html#tokenizer-encode', '03 · Text / supplied-ID branches'),
    'chat': ('tokenizer.html#tokenizer-chat', '04 · Chat template and encoder'),
    'decode': ('tokenizer.html#tokenizer-decode', '05 · Streaming detokenization'),
    'embedding': ('embedding.html#embedding-call-stack', 'Embedding call stack'),
    'gather': ('gather_mojo_basics.html', 'Gather kernel implementation'),
    'gpu': ('gather_gpu_walkthrough.html', 'Gather GPU traversal'),
    'sampling': ('sampling.html', 'Sampling implementation'),
    'buffers': ('#tokenizer-buffer-views', 'Buffer views, copies, KV and model inputs'),
}


def build_body(sources, md):
    text = Path(__file__).with_suffix('.md').read_text()
    tree = re.search(r'```text\n([\s\S]*?)\n```', text)[1]
    for node in re.findall(r'[├└]─[^\n]+', tree):
        assert '[[' in node, ('unlinked tokenizer tree node', node)
    links = {}

    def link(match):
        key, label = match[1], match[2]
        if key.startswith('guide:'):
            href, title = GUIDES[key.removeprefix('guide:')]
            attributes = ''
        else:
            alias, needle, occurrence = REFERENCES[key]
            line = resolve(sources, alias, needle, occurrence)['line']
            href = f'../sources.html?file={alias}&line={line}'
            title = f'{sources[alias]["path"]}:{line}'
            attributes = f' class="source-link" data-source="{alias}" data-line="{line}"'
        token = f'TOKENIZERLINK{len(links)}END'
        links[token] = (f'<a href="{html.escape(href, quote=True)}" title="{html.escape(title, quote=True)}"'
                        f'{attributes}>{html.escape(label)}</a>')
        return token

    text = re.sub(r'\[\[([^|\]\n]+)\|([^\n]*?)\]\](?!\])', link, text)
    assert '[[' not in text, 'unresolved tokenizer marker'
    body = md(text)
    for token, value in links.items():
        body = body.replace(token, value)
    body = body.replace('<table>', '<div class="kernel-table-scroll"><table>').replace('</table>', '</table></div>')
    return '<article id="tokenizer-full-stack-body">' + body + '</article>'


def cell():
    return '''<details class="call-tree tokenizer-tree" id="tokenizer-full-call-stack" open>
<summary id="tokenizer-buffer-handoff">00 · Follow one buffer through the handoff</summary>
<p>The complete call stack and buffer walkthrough: startup → request IDs → host/device views → KV inputs → model execution → response text.</p>
<nav class="kernel-actions" aria-label="Buffer handoff sections">
<a href="#tokenizer-lifecycle-tree">Full call stack tree ↓</a>
<a href="#tokenizer-buffer-example">Two-request buffer example ↓</a>
<a href="#tokenizer-buffer-views">Host/device views, KV and _make_inputs ↓</a>
</nav>
<div id="tokenizer-full-stack-content"></div>
<noscript><p>Enable JavaScript to display the full call stack and buffer examples in this section.</p></noscript>
<script src="tokenizer_call_stack_content.js"></script>
</details>'''
