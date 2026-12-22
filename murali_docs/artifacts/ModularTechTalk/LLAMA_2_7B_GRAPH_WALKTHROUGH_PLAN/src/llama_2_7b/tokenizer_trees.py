"""Clickable tokenizer call trees, resolved against the unchanged pinned sources."""
import html
import re

from catalog import resolve


# Each symbol links its definition or the exact call/statement being explained.
# Occurrences deliberately select TextTokenizer rather than IdentityPipelineTokenizer.
SYMBOLS = {
    'PipelineRegistry.retrieve_factory': ('registry', '    def retrieve_factory(', 1),
    'arch.tokenizer = TextTokenizer': ('arch', 'tokenizer=TextTokenizer,', 1),
    'arch.tokenizer(...)': ('registry', '            tokenizer = arch.tokenizer(', 3),
    'TextTokenizer.__init__': ('kernel_tokenizer', 'self.model_path = model_path', 1),
    'AutoTokenizer.from_pretrained': ('kernel_tokenizer', 'self.delegate = AutoTokenizer.from_pretrained(', 1),
    'load_chat_encoder': ('kernel_chat_encoder', 'def load_chat_encoder(', 1),
    '_why_not_eligible': ('kernel_chat_encoder', 'def _why_not_eligible(', 1),
    'resolve_eos_token_ids': ('kernel_tokenizer', 'def resolve_eos_token_ids(', 1),
    'resolve_token_id_bound': ('kernel_tokenizer', 'def resolve_token_id_bound(', 1),
    '_llama_whitespace_fix_dummy_token': ('kernel_tokenizer', 'def _llama_whitespace_fix_dummy_token(', 1),
    'TokenGeneratorPipeline.next_token_chunk': ('kernel_serve_tokens', '    async def next_token_chunk(', 1),
    'TextTokenizer.new_context': ('kernel_tokenizer', '    async def new_context(self, request: TextGenerationRequest)', 1),
    '_generate_prompt_and_token_ids': ('kernel_tokenizer', '    async def _generate_prompt_and_token_ids(', 1),
    'TextTokenizer.encode': ('kernel_tokenizer', '    async def encode(', 2),
    '_encode_text': ('kernel_tokenizer', '    async def _encode_text(', 1),
    'run_with_default_executor': ('kernel_tokenizer', 'async def run_with_default_executor(', 1),
    'loop.run_in_executor': ('kernel_tokenizer', 'return await loop.run_in_executor(None, partial(fn, *args, **kwargs))', 1),
    '_encode_fn': ('kernel_tokenizer', '        def _encode_fn(', 1),
    'replace_unpaired_surrogates': ('kernel_tokenizer', 'def replace_unpaired_surrogates(', 1),
    'delegate.encode': ('kernel_tokenizer', 'return self.delegate.encode(', 1),
    'np.array(encoded)': ('kernel_tokenizer', 'return np.array(encoded)', 1),
    '_checked_text_ids': ('kernel_tokenizer', '    def _checked_text_ids(', 1),
    'checked_token_ids': ('kernel_tokenizer', 'def checked_token_ids(', 1),
    'PromptTooLongError': ('kernel_tokenizer', 'raise PromptTooLongError(len(encoded_prompt), self.max_length)', 1),
    'apply_chat_template': ('kernel_tokenizer', '    def apply_chat_template(', 1),
    '_encode_chat_prompt': ('kernel_tokenizer', '    async def _encode_chat_prompt(', 1),
    '_encode_with': ('kernel_tokenizer', 'def _encode_with(', 1),
    'max_tokens_to_generate': ('kernel_tokenizer', 'def max_tokens_to_generate(', 1),
    'TokenBuffer': ('kernel_tokenizer', 'token_buffer = TokenBuffer(', 1),
    'create_eos_tracker': ('kernel_tokenizer', '    async def create_eos_tracker(', 1),
    'build_eos_tracker_for_request': ('kernel_tokenizer', 'async def build_eos_tracker_for_request(', 1),
    'TextContext': ('kernel_tokenizer', 'context = TextContext(', 1),
    'prepare_initial_token_inputs': ('batch', '    def prepare_initial_token_inputs(', 1),
    '_stage_ragged_token_inputs': ('batch', '    def _stage_ragged_token_inputs(', 1),
    'create_buffered_detokenizer': ('kernel_detokenizer', 'def create_buffered_detokenizer(', 1),
    'content_detokenizer.decode': ('kernel_serve_tokens', 'await content_detokenizer.decode(tokens)', 1),
    'DecodeStreamDetokenizer': ('kernel_detokenizer', 'class DecodeStreamDetokenizer(', 1),
    '_protected_step': ('kernel_detokenizer', '    def _protected_step(', 1),
    'DecodeStream.step': ('kernel_detokenizer', 'result: str | None = self._stream.step(', 1),
    'Utf8BufferingDetokenizer': ('kernel_detokenizer', 'class Utf8BufferingDetokenizer(', 1),
    'TextTokenizer.decode': ('kernel_tokenizer', '    async def decode(self, encoded: TokenIds, **kwargs)', 1),
    '_decode_with_llama_whitespace_fix': ('kernel_tokenizer', '    def _decode_with_llama_whitespace_fix(', 1),
    'delegate.decode': ('kernel_tokenizer', 'return self.delegate.decode(encoded.tolist(), **kwargs)', 1),
    '_handle_decode_overflow': ('kernel_tokenizer', 'def _handle_decode_overflow(', 1),
}


TREES = [
    ('startup', '01 · Startup: choose and retain the tokenizer', True, '''
PipelineRegistry.retrieve_factory(pipeline_config)
├─ architecture entry: arch.tokenizer = TextTokenizer
└─ arch.tokenizer(...)                           [normal Llama branch]
   └─ TextTokenizer.__init__(model_path, pipeline_config, ...)
      ├─ AutoTokenizer.from_pretrained(...)      [BOUNDARY: Transformers]
      │  └─ checkpoint vocabulary + tokenizer config + special-token rules
      ├─ optional chat_template override → delegate.chat_template
      ├─ max_length ← caller limit OR delegate.model_max_length
      ├─ load_chat_encoder(--tokenizer-impl, ...)
      │  ├─ unset / unavailable → None          [default delegate route]
      │  └─ _why_not_eligible → compatibility checks → encoder OR None
      ├─ whitespace-fix flag + _llama_whitespace_fix_dummy_token
      ├─ resolve_eos_token_ids → tokenizer/model/generation EOS set
      └─ resolve_token_id_bound → embedding row count; here 32000

Retained object: vocabulary + policies, reused across requests.
''', 'The registry passes the model path, revision, maximum length, trust policy and optional template. For this Llama branch it leaves the whitespace-fix flag at its default False; the constructor still initializes its dummy-token metadata. Transformer vocabulary loading is an external boundary.'),
    ('request', '02 · One request: prompt → IDs → TextContext', True, '''
TokenGeneratorPipeline.next_token_chunk(request)
└─ await TextTokenizer.new_context(request)
   ├─ await _generate_prompt_and_token_ids(...)
   │  ├─ prompt is str/list → TextTokenizer.encode(..., special=True)
   │  └─ messages is list  → run_with_default_executor(apply_chat_template)
   │                         └─ await _encode_chat_prompt(rendered_text)
   ├─ response_format → JSON schema / grammar / grammar state, if supplied
   ├─ max_tokens_to_generate(T, max_length, requested_new_tokens)
   ├─ TokenBuffer(array=token_ids.astype(np.int64, copy=False))
   ├─ evaluate eos_tracker argument: await create_eos_tracker(request)
   │  └─ build_eos_tracker_for_request(..., encode_fn=self.encode)
   │     ├─ ignore_eos / extra stop IDs → configured EOS set
   │     └─ stop strings → TextTokenizer.encode(..., special=False)
   └─ TextContext(..., tokens=token_buffer, eos_tracker=..., ...)
      └─ request ID + limits + sampling + logprobs + grammar/cache metadata

return context → server submits it to the model worker / scheduler
  ... later, when the scheduler selects a batch ...
prepare_initial_token_inputs(context_batch)
└─ _stage_ragged_token_inputs
   └─ pack ctx.tokens.active + row offsets → device model inputs → embedding
''', 'Indentation shows callers and conditional branches; the “later” marker is a scheduling handoff, not a direct call from the tokenizer. T is the accepted prompt length. A 512-token prompt gives CPU IDs (512,) in a 4096-byte int64 payload; it does not create (512,4096) hidden states or KV pages.'),
    ('encode', '03 · TextTokenizer.encode: the exact text/ID branch', True, '''
await TextTokenizer.encode(prompt, add_special_tokens=True)
├─ prompt is str
│  ├─ await _encode_text(prompt, add_special_tokens)
│  │  ├─ await run_with_default_executor(_encode_fn, text, policy)
│  │  │  └─ loop.run_in_executor(None, partial(...))  [CPU thread pool]
│  │  │     └─ _encode_fn                         [executor thread]
│  │  │        └─ delegate.encode(
│  │  │             replace_unpaired_surrogates(text), policy)
│  │  │           └─ tokenizer algorithm/assets    [BOUNDARY]
│  │  └─ np.array(encoded)                       [back after await]
│  └─ _checked_text_ids
│     ├─ delegate vocab > model bound → checked_token_ids(ids, bound)
│     └─ otherwise → retain the delegate-produced array
├─ prompt already contains IDs
│  └─ checked_token_ids(prompt, bound)
│     ├─ int64 conversion + 0 ≤ ID < bound → accepted array
│     └─ out of range / integer overflow → InputError
└─ common length guard
   ├─ T > configured max_length → PromptTooLongError
   └─ accepted → return CPU ID array (T,)
''', 'add_special_tokens controls the delegate’s own policy; it does not mean “always append EOS.” Supplied IDs are validated without being tokenized or receiving extra special tokens. The executor is Python asyncio’s CPU pool. AsyncRT enters later through compiled model execution. The source comment mentions a possible tokenizer lock; this helper does not acquire one.'),
    ('chat', '04 · Chat branch: render once, then encode', False, '''
_generate_prompt_and_token_ids(messages=..., tools=..., options=...)
├─ run_with_default_executor(apply_chat_template, ...)
│  └─ flatten message contents + template/tools
│     └─ render text; tokenize=False; add_generation_prompt defaults True
└─ await _encode_chat_prompt(rendered_text)
   ├─ no custom encoder → TextTokenizer.encode(text, special=False)
   └─ eligible custom encoder configured
      ├─ run_with_default_executor(_encode_with, encoder, text)
      │  └─ sanitize → encoder.encode → u32 byte buffer → ID array
      ├─ encoder exception → count fallback → TextTokenizer.encode(..., False)
      └─ success → count custom → _checked_text_ids + length guard → IDs
''', 'Chat templates own the already-rendered special-token markers, so this branch encodes with add_special_tokens=False. A base Llama checkpoint needs a usable template or an override for chat; the prompt branch works without chat formatting. --tokenizer-impl is optional and must pass the checkpoint compatibility gate before use.'),
    ('decode', '05 · Generated IDs → streaming text: two implementation branches', False, '''
TokenGeneratorPipeline.next_token_chunk
├─ create_buffered_detokenizer(tokenizer, prompt_IDs, skip_special_tokens=True)
│  ├─ fast delegate → DecodeStreamDetokenizer(prompt-primed stream)
│  └─ otherwise     → Utf8BufferingDetokenizer(decode_func=tokenizer.decode)
└─ after model-worker output: await content_detokenizer.decode(new_IDs)
   ├─ DecodeStreamDetokenizer
   │  └─ each ID → _protected_step → DecodeStream.step  [BOUNDARY: tokenizers]
   └─ Utf8BufferingDetokenizer
      ├─ prepend pending IDs → await TextTokenizer.decode
      │  ├─ np.asarray(encoded)
      │  ├─ whitespace fix enabled AND size=1
      │  │  └─ _decode_with_llama_whitespace_fix → prepend dummy → trim text
      │  └─ ordinary branch → delegate.decode          [BOUNDARY]
      │     └─ OverflowError → _handle_decode_overflow → re-raise with context
      └─ trailing incomplete UTF-8 → buffer suffix IDs; emit completed text

Text detokenization: IDs → response characters
Model decode step:   sampled ID → embedding → 32 layers → next logits
''', 'Fast streaming can bypass TextTokenizer.decode and use the delegate’s native DecodeStream. The fallback keeps incomplete characters across chunks. Detokenization and the model’s numerical decode step have different jobs; generation feeds the sampled ID into the next model call without re-tokenizing the response text.'),
]


def linked_tree(sources, text, examples=False):
    pattern = re.compile('|'.join(re.escape(s) for s in sorted(SYMBOLS, key=len, reverse=True)))
    parts, end = [], 0
    for match in pattern.finditer(text):
        parts.append(html.escape(text[end:match.start()]))
        alias, needle, occurrence = SYMBOLS[match[0]]
        line = resolve(sources, alias, needle, occurrence)['line']
        title = html.escape(f'{sources[alias]["path"]}:{line}', quote=True)
        parts.append(f'<a class="tree-symbol source-link" href="../sources.html?file={alias}&amp;line={line}" '
                     f'data-source="{alias}" data-line="{line}" title="{title}">{html.escape(match[0])}</a>')
        end = match.end()
    parts.append(html.escape(text[end:]))
    rendered = ''.join(parts)
    if examples:
        from tokenizer_startup import BRANCH_LINKS
        lines = rendered.splitlines()
        for label, key in BRANCH_LINKS:
            matches = [i for i,line in enumerate(lines) if html.escape(label) in line]
            assert len(matches) == 1, (label, matches)
            at = matches[0]
            lines[at] += f'  <a class="tokenizer-example-link" href="#startup-{key}" data-tokenizer-example="{key}">[explain ↓]</a>'
        rendered = '\n'.join(lines)
    return rendered


def call_trees(sources):
    body = '<section id="tokenizer-call-stack"><h2>Tokenizer call-stack trees · SOURCE</h2><p>Select a function to open its exact pinned source; select [explain] for a startup branch’s examples. Read startup once, then the request and encode trees for each new prompt.</p>'
    body += '<nav class="kernel-actions" aria-label="Tokenizer call trees"><a href="#tokenizer-buffer-handoff">00 · Buffer handoff + full call stack</a>'+''.join(
        f'<a href="#tokenizer-{key}">{title.split(" · ",1)[0]} · {key.title()}</a>' for key,title,_,_,_ in TREES)+'</nav>'
    from tokenizer_call_stack import cell
    body += cell()
    for key,title,opened,tree,note in TREES:
        body += (f'<details class="call-tree tokenizer-tree" id="tokenizer-{key}" {"open" if opened else ""}>'
                 f'<summary>{html.escape(title)}</summary><pre>{linked_tree(sources,tree.strip(),examples=key=="startup")}</pre>'
                 f'<p class="tokenizer-tree-note">{html.escape(note)}</p></details>')
        if key == 'startup':
            from tokenizer_startup import explanations
            body += explanations(sources)
    body += '''<details class="call-tree tokenizer-tree" id="tokenizer-handoff"><summary>CPU executor handoff · who owns each action?</summary><pre>
Client        API coroutine       TextTokenizer       CPU executor       HF delegate      Worker / scheduler
  │ request       │                    │                  │                 │                   │
  ├──────────────►│ new_context        │                  │                 │                   │
  │               ├───────────────────►│ encode text      │                 │                   │
  │               │ awaiting           ├─────────────────►│ delegate.encode │                   │
  │               │                    │ awaiting         ├────────────────►│ vocabulary rules  │
  │               │                    │                  │◄────────────────┤ IDs               │
  │               │                    │◄─────────────────┤                 │                   │
  │               │◄───────────────────┤ TextContext + int64 TokenBuffer    │                   │
  │               ├─────────────────────────────────────────────────────────────────────────────►│
  │               │                    │                  │                 │     schedule/pack │
</pre></details><p><a href="embedding.html">Next: IDs select 4096-channel embedding rows →</a> · <a href="../asyncrt_execution.html">Later: compiled-model execution through AsyncRT →</a></p></section>'''
    return body
