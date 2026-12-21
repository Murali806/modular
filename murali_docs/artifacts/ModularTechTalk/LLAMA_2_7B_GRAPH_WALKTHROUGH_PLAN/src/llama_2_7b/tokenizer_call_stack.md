**SOURCE · ordinary Llama text-generation route.** Read A once at startup,
B–C for each new request, then D–F for scheduled generation and streamed output.
Branches show alternatives; queue handoffs are labelled explicitly. Select any
linked node for the exact repository file and line. External tokenizer internals
are marked **BOUNDARY**.

```text
Tokenizer lifecycle: checkpoint assets → request IDs → model → response text
│
├─ [[PipelineRegistry.retrieve_factory|A · STARTUP — PipelineRegistry.retrieve_factory(pipeline_config)]]
│  ├─ [[arch.tokenizer = TextTokenizer|Llama architecture registration chooses TextTokenizer]]
│  │  Vocabulary size here: 32000; hidden width 4096 belongs to the model.
│  └─ [[arch.tokenizer(...)|arch.tokenizer(model_path, pipeline_config, revision, max_length, trust, template)]]
│     └─ [[TextTokenizer.__init__|TextTokenizer.__init__ — CPU tokenizer object, retained across requests]]
│        ├─ [[AutoTokenizer.from_pretrained|AutoTokenizer.from_pretrained(model_path, revision=..., trust_remote_code=...)]]
│        │  BOUNDARY: Transformers chooses/loads its delegate from tokenizer assets.
│        │  Retains vocabulary, encoding rules and special-token policy.
│        │  This loads text-processing resources; embedding weights have a separate loader.
│        ├─ [[chat-template|Store optional chat-template override; install it on the delegate]]
│        ├─ [[max-length|max_length = caller limit OR delegate.model_max_length]]
│        ├─ [[load_chat_encoder|load_chat_encoder(pipeline_config.tokenizer_impl, delegate, model_path, revision)]]
│        │  ├─ [[load_chat_encoder|Flag unset → return None; use the Hugging Face delegate]]
│        │  └─ [[encoder-import|Flag module.path:ClassName → import module → construct class()]]
│        │     ├─ [[_why_not_eligible|_why_not_eligible: protocol, checkpoint SHA-256 and loaded-tokenizer checks]]
│        │     │  [[encoder-sections|Compare added_tokens, normalizer, pre_tokenizer and model sections.]]
│        │     ├─ [[load_chat_encoder|Import/build/check failure → log reason → return None]]
│        │     └─ [[encoder-protocol|Success → retain custom ChatEncoder; encode(text) returns little-endian u32 bytes]]
│        │        BOUNDARY: the imported encoder supplies its own implementation.
│        │        This hook alone does not identify any Mojo function or GPU launch.
│        ├─ [[whitespace-policy|Configure optional single-token whitespace workaround]]
│        │  Llama's ordinary registry branch leaves its enable flag False.
│        │  [[_llama_whitespace_fix_dummy_token|Initialize dummy-token decode metadata even when the workaround is disabled.]]
│        ├─ [[resolve_eos_token_ids|resolve_eos_token_ids → retained tokenizer/model/generation stop-ID defaults]]
│        └─ [[resolve_token_id_bound|resolve_token_id_bound → model embedding row count; here valid IDs are 0…31999]]
│           [[registry-result|Registry returns the tokenizer and a pipeline factory.]]
│           [[guide:startup|Open 01 for concrete startup examples and checkpoint details.]]
│
├─ [[TokenGeneratorPipeline.next_token_chunk|B · REQUEST — API coroutine: await TokenGeneratorPipeline.next_token_chunk(request)]]
│  └─ [[TextTokenizer.new_context|await tokenizer.new_context(request) — make state for this request]]
│     ├─ [[_generate_prompt_and_token_ids|await _generate_prompt_and_token_ids(prompt, messages, tools, template options)]]
│     │  ├─ [[TextTokenizer.encode|B1 · prompt is text → await encode(text, add_special_tokens=True)]]
│     │  │  ├─ [[_encode_text|await _encode_text(text, policy)]]
│     │  │  │  ├─ [[run_with_default_executor|await run_with_default_executor(_encode_fn, text, policy)]]
│     │  │  │  │  └─ [[loop.run_in_executor|asyncio loop.run_in_executor(None, partial(...)) — CPU thread-pool handoff]]
│     │  │  │  │     └─ [[_encode_fn|Executor thread runs _encode_fn]]
│     │  │  │  │        └─ [[delegate.encode|delegate.encode(replace_unpaired_surrogates(text), add_special_tokens=policy)]]
│     │  │  │  │           [[replace_unpaired_surrogates|Sanitation replaces lone surrogates with U+FFFD; ordinary text is retained.]]
│     │  │  │  │           BOUNDARY: delegate applies its tokenizer rules and returns IDs.
│     │  │  │  └─ [[np.array(encoded)|After await: np.array(encoded) → CPU ID array]]
│     │  │  ├─ [[_checked_text_ids|_checked_text_ids: if delegate vocabulary exceeds model bound, validate IDs]]
│     │  │  └─ [[PromptTooLongError|Common length guard: too many IDs → PromptTooLongError; otherwise return IDs]]
│     │  │     Special-token insertion follows the delegate's policy; it is not always EOS.
│     │  │     No tokenizer lock is acquired by this MAX helper.
│     │  │
│     │  ├─ [[TextTokenizer.encode|B2 · prompt is a list of IDs → encode(existing_IDs)]]
│     │  │  ├─ [[checked_token_ids|checked_token_ids → int64 array; require 0 ≤ ID < token_id_bound]]
│     │  │  │  Bad value / integer overflow → InputError with the offending position.
│     │  │  └─ [[PromptTooLongError|Same length guard → accepted ID array or PromptTooLongError]]
│     │  │     No text segmentation or extra special-token insertion on this branch.
│     │  │
│     │  └─ [[_generate_prompt_and_token_ids|B3 · messages list → render chat, then encode the rendered string]]
│     │     ├─ [[run_with_default_executor|await run_with_default_executor(apply_chat_template, messages, tools, options)]]
│     │     │  └─ [[apply_chat_template|Flatten message contents; default add_generation_prompt=True]]
│     │     │     ├─ [[custom-template|Explicit template → _render_custom_chat_template(...)]]
│     │     │     └─ [[apply_chat_template|Otherwise → delegate.apply_chat_template(..., tokenize=False)]]
│     │     │        Result is rendered text. Chat requires a usable template.
│     │     └─ [[_encode_chat_prompt|await _encode_chat_prompt(rendered_text)]]
│     │        ├─ [[_encode_chat_prompt|No custom encoder → encode(text, add_special_tokens=False), reusing B1]]
│     │        │  Template already supplied its special-token markers.
│     │        └─ [[_encode_with|Custom encoder → executor runs _encode_with(encoder, text)]]
│     │           ├─ [[_encode_with|sanitize → encoder.encode → bytes → np.frombuffer(dtype="<u4").astype(int64)]]
│     │           ├─ [[encoder-fallback|Encoder exception → count fallback → delegate encode(text, False)]]
│     │           └─ [[_encode_chat_prompt|Success → count custom outcome → text-ID check + length guard → IDs]]
│     │              The fallback handles encoder execution failure; validation errors still reject.
│     │
│     ├─ [[format-state|Read optional response schema / grammar; construct grammar state]]
│     ├─ [[max_tokens_to_generate|max_tokens_to_generate(T, max_length, requested_new_tokens)]]
│     │  Example: T=512, max_length=4096, requested=128 → generation budget 128.
│     │  A request for 5000 new tokens is limited to 4096−512=3584.
│     ├─ [[TokenBuffer|TokenBuffer(array=token_ids.astype(np.int64, copy=False))]]
│     │  Request's CPU token state; copy=False permits reuse when dtype already matches.
│     │  Active ID payload for T=512: 512×8=4096 bytes, excluding capacity/metadata.
│     └─ [[TextContext|Construct TextContext(request ID, token buffer, limits, sampling/cache metadata, ...)]]
│        └─ [[create_eos_tracker|Evaluate eos_tracker argument: await create_eos_tracker(request)]]
│           └─ [[build_eos_tracker_for_request|build_eos_tracker_for_request(defaults, request, encode_fn=self.encode)]]
│              ├─ [[build_eos_tracker_for_request|Copy default EOS IDs; ignore_eos clears them and skips extra-stop branches]]
│              ├─ [[build_eos_tracker_for_request|Otherwise add requested stop IDs and encode stop strings with special=False]]
│              └─ [[build_eos_tracker_for_request|Return request-owned EOSTracker with ID, sequence and string stop policy]]
│                 The tracker exists before TextContext construction completes.
│                 [[guide:request|Open 02]], [[guide:encode|03]] or [[guide:chat|04]] for the focused branches.
│
├─ [[TokenGeneratorPipeline.next_token_chunk|C · BEFORE SUBMISSION — resume next_token_chunk with the new context]]
│  ├─ [[create_buffered_detokenizer|Create content and reasoning detokenizers, primed with context.tokens.prompt]]
│  │  ├─ [[fast-check|HF fast delegate detected → DecodeStreamDetokenizer]]
│  │  │  └─ [[prime-stream|DecodeStream(ids=prompt_IDs, skip_special_tokens=...) retains decode context]]
│  │  └─ [[Utf8BufferingDetokenizer|Otherwise → Utf8BufferingDetokenizer(decode_func=tokenizer.decode)]]
│  └─ [[submit|await model_worker.stream(context.request_id, context) → response_stream]]
│     QUEUE / PROCESS HANDOFF: tokenizer does not call the scheduler inline.
│     Submission failure raises before the returned async generator starts streaming.
│     Tokenization failure in B prevents this submission.
│
├─ [[scheduler|D · LATER, MODEL WORKER — TextGenerationScheduler.run_iteration()]]
│  ├─ [[pending|_retrieve_pending_requests → drain incoming contexts → enqueue_new_request]]
│  ├─ [[batch-select|batch_constructor.construct_batch → select active work and cache resources]]
│  └─ [[schedule|_schedule(...) → pipeline.execute(inputs)]]
│     └─ [[pipeline-body|TextGenerationPipeline._execute → prepare inputs, forward, sample, update]]
│        ├─ [[prepare-batch|prepare_batch(inputs.batches)]]
│        │  └─ [[stage-inputs-call|_pipeline_model.prepare_initial_token_inputs(replica_batches, KV inputs)]]
│        │     └─ [[prepare_initial_token_inputs|RaggedBatchProcessor.prepare_initial_token_inputs → flatten selected contexts]]
│        │        └─ [[_stage_ragged_token_inputs|_stage_ragged_token_inputs(context_batch)]]
│        │           ├─ [[stager-scope|Open GraphInputStager.stage() for this forward]]
│        │           ├─ [[stager-get|staging.get(tokens, [total_active_IDs]); get offsets [batch_size+1]]]
│        │           │  ├─ [[stager-host|Fresh host staging arena on this forward; expose typed Buffer views]]
│        │           │  └─ [[stager-device|Allocate destination arenas lazily, then reuse their device storage]]
│        │           ├─ [[pack-offsets|np.cumsum([0, active_len_0, ...], dtype=uint32) → host row offsets]]
│        │           ├─ [[pack-ids|np.concatenate(ctx.tokens.active, ...) → host_tokens.to_numpy()]]
│        │           └─ [[stager-send|Successful scope exit → staging.send() → coalesce staged ranges]]
│        │              └─ [[stager-copy|batch_inplace_copy(destination_views, host_views) submits buffer copies]]
│        │                 GPU route: CPU IDs become device input data here.
│        │                 Failed scope body sends nothing. Submission is not proof of completion.
│        │                 [[make-inputs|_make_inputs retains device token/offset views plus KV and other metadata.]]
│        │
│        ├─ [[forward|_launch_forward_pass → _pipeline_model.execute(model_inputs)]]
│        │  Executes the already-compiled graph with this batch's input buffers.
│        │  [[embedding-call|Trace provenance: Transformer.__call__ recorded embed_tokens(tokens).]]
│        │  [[embedding-gather|Embedding.__call__ recorded ops.gather(weight, IDs, axis=0).]]
│        │  Those Python graph-building calls are not repeated per runtime ID.
│        │  └─ [[gather-register|Compiled embedding gather → registered mo.gather → numerical implementation]]
│        │     └─ [[gather-wrapper|gather_elementwise_fn_wrapper → read IDs/E → write hidden-state values]]
│        │        E[32000,4096] + IDs[T] → H[T,4096]; subsequent layers produce logits.
│        │        These are model operations after tokenization.
│        │        [[guide:embedding|Call stack tree]] · [[guide:gather|Kernel implementation]] · [[guide:gpu|GPU traversal]]
│        │
│        ├─ [[sample|apply_logits_processors(..., sampling processor) → select next token IDs]]
│        │  └─ [[sample-body|FusedSamplingProcessor.__call__ executes the configured sampler graph]]
│        │     Sampling may run on the model device or host, depending on configuration.
│        │     [[guide:sampling|Separate sampling source / kernel explanation.]]
│        ├─ [[sample-host|Copy generated IDs from sampler storage into a host-visible staging buffer]]
│        │  └─ [[sample-numpy|to_numpy() provides generated IDs to host response processing]]
│        └─ [[update|update_context_and_prepare_responses(generated_IDs, flat_batch, ...)]]
│           ├─ [[advance|Ordinary route: advance_token_buffer(new_token=ID); advance grammar state]]
│           └─ [[response|to_generation_output → return response only when there are generated tokens]]
│              Chunked-prefill work may produce no visible token for that request.
│              Continuing generation carries IDs forward; no call back to encode(text).
│
├─ [[return-queue|E · WORKER → API HANDOFF — scheduler publishes responses to its output queue]]
│  [[release|Completed requests release their scheduler/cache resources.]]
│  └─ [[receive|API generator: async for responses, batch_id in response_stream]]
│     ├─ [[content_detokenizer.decode|await content_detokenizer.decode(new_IDs), when the chunk has content IDs]]
│     │  ├─ [[DecodeStreamDetokenizer|Fast path: DecodeStreamDetokenizer.decode]]
│     │  │  └─ [[_protected_step|For each ID: _protected_step → native DecodeStream.step(tokenizer, ID)]]
│     │  │     BOUNDARY: tokenizers library buffers partial text and returns text or None.
│     │  │     It can bypass TextTokenizer.decode entirely.
│     │  │     [[_protected_step|Known invalid-prefix error resets the stream and retries; other errors propagate.]]
│     │  └─ [[Utf8BufferingDetokenizer|Fallback: Utf8BufferingDetokenizer.decode]]
│     │     ├─ [[utf8|Prepend pending IDs from an incomplete previous text fragment]]
│     │     ├─ [[TextTokenizer.decode|await TextTokenizer.decode → np.asarray → delegate.decode]]
│     │     │  ├─ [[_decode_with_llama_whitespace_fix|If workaround enabled AND one ID: prepend dummy, decode, trim dummy prefix]]
│     │     │  └─ [[_handle_decode_overflow|Ordinary delegate OverflowError → add diagnostic context and re-raise]]
│     │     └─ [[Utf8BufferingDetokenizer|Retain incomplete UTF-8 suffix IDs; emit completed text]]
│     ├─ [[string-stop|Optional string stop: check decoded text → mark EOS → cancel worker request]]
│     └─ [[emit|yield TokenGeneratorOutput(token IDs, decoded text, status, optional logprobs, ...)]]
│        API response formatting consumes the generator's text chunks.
│        [[guide:decode|Open 05 for the two detokenizer branches.]]
│
└─ [[model-execute|F · NEXT MODEL STEP — use the sampled ID as numerical input if generation continues]]
   IDs → embedding → decoder layers → logits → sampler → next ID
   Detokenization runs beside this feedback path to produce readable output.
   Model decode means another numerical forward; tokenizer decode means IDs → text.
```

### Follow one buffer through the handoff

**Illustrative supplied-ID batch:** request A has `[1,42,7]`; request B has
`[1,99]`. These values illustrate valid IDs, not the encoding of a particular sentence.

```text
API process / CPU                          Model worker / CPU staging
request A TokenBuffer [1,42,7]  ─┐
                               ├─ context handoff ─► selected active IDs
request B TokenBuffer [1,99]    ─┘                       │ pack this batch
                                                        ▼
                                             host_tokens  [1,42,7,1,99]
                                             row_offsets  [0,3,5]
                                             int64: 40 B  uint32: 12 B
                                                        │ batch_inplace_copy
                                                        ▼
                                                   GPU input views
                                             IDs[5] + row_offsets[3]
                                                        │ model embedding
retained device embedding E[32000,4096] ──────────────────┤
                                                        ▼
                                                   H[5,4096]
```

[[pack-ids|The batch processor reads each context's active window]], which can be
smaller than its whole prompt when prefill is chunked or a prefix is reused.
[[stager-get|The stager supplies backing storage and typed views]];
[[stager-copy|copy submission moves their populated ranges]]. Numeric payloads
above exclude arena alignment, unused capacity and other model inputs.

| Resource | Created / filled by | Read or updated by |
|---|---|---|
| Tokenizer delegate and policy | Startup `TextTokenizer.__init__` | Reused for new prompts and text decoding |
| CPU ID array and `TokenBuffer` | Prompt encoder / ID validator, then `new_context` | Batch processor reads active IDs; generation updates token state |
| Host staging and device ID/offset views | Input stager; NumPy fills the host views | Buffer-copy path transfers data; compiled model reads device views |
| Embedding table E and hidden states H | Separate model loading and execution paths | Gather reads E and IDs, writes selected hidden-state values |
| Generated IDs and detokenizer state | Sampler / response path and API detokenizer factory | Next model step reads IDs; detokenizer produces response text |

### Where are the Mojo kernels?

**SOURCE / BOUNDARY:** the normal text tokenizer path shown above calls the
Hugging Face delegate from Python. Its default encode/decode route has no
registered MAX tokenizer operation or tokenizer GPU enqueue in these sources.
`--tokenizer-impl` imports a class chosen by the user; this interface does not
establish the language or hardware of that external implementation.

The later numerical operations already have separate explanations:

- [[guide:embedding|Embedding call stack tree]] → [[guide:gather|Gather kernel implementation]] → [[guide:gpu|GPU traversal and enqueue explanation]].
- [[guide:sampling|Sampling implementation]] explains logits → IDs, which happens before detokenization.

The library boundary is described by the official
[Transformers tokenizer reference (v4.50.0)](https://huggingface.co/docs/transformers/v4.50.0/en/main_classes/tokenizer)
and [Tokenizers DecodeStream API](https://huggingface.co/docs/tokenizers/v0.23.3/api/decoders).
These references explain the delegate APIs; the repository links above establish
this MAX call order. This is source inspection, not a new CPU/GPU execution trace.
