<h3 id="tokenizer-lifecycle-tree">Full detailed call stack tree</h3>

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
│        │                 [[guide:buffers|Open the buffer deep dive: views → copies → KV → _make_inputs.]]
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

<h3 id="tokenizer-buffer-example">Worked example · two requests, one packed buffer</h3>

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

<h3 id="tokenizer-buffer-views">Deep dive · host/destination views, KV and _make_inputs</h3>

**SOURCE · single-GPU, ordinary paged Llama route.** The two lines in the tree
cover two different actions: `batch_inplace_copy` submits data transfers;
`_make_inputs` packages references to the buffers the model will use. The
diagrams below use illustrative IDs and symbolic addresses, not a GPU memory dump.

#### 1 · What is a view? What do host_view and dest_view point to?

A **buffer allocation** provides storage. A **view** describes a region of that
storage: its starting position, element type, shape and strides. Several views
can share the same allocation. [[buffer-view|Buffer.view builds a new descriptor over existing storage]]; it preserves the bytes and checks that the new shape
and dtype account for the same byte count. Changing a view is not a numeric cast.

```text
CPU: host allocation H                 GPU: device allocation D
┌───────────────────────────┐          ┌───────────────────────────┐
│ ... bytes ... [ID bytes] ..│          │ ... bytes ... [ID bytes] ..│
└─────────────────▲─────────┘          └─────────────────▲─────────┘
                  │                                      │
       host_tokens view                       device_tokens view
       H + byte offset                        D + byte offset
       dtype=int64, shape=[5]                  dtype=int64, shape=[5]
                  │                                      ▲
                  └──── copy populated bytes ─────────────┘

View creation: allocation → descriptor pointing into it
Data transfer: host bytes → separate destination bytes
```

**SOURCE:** [[stager-get|staging.get(name, active_shape)]] returns
`(host_view, tuple_of_destination_views)`. The tuple allows more than one
destination. [[ragged-descriptors|Llama's ragged token/offset descriptors]] each
target `runtime.devices[0]`, so this call unpacks exactly one destination:

```python
host_tokens, (device_tokens,) = staging.get(
    RAGGED_INPUT_TOKENS, (total_seq_len,)
)
host_row_offsets, (device_row_offsets,) = staging.get(
    RAGGED_INPUT_ROW_OFFSETS, (batch_size + 1,)
)
```

| Name in this example | Storage it describes | Writer → reader |
|---|---|---|
| `host_tokens` | CPU staging, `int64[T]` | CPU NumPy packing → transfer reads bytes |
| `device_tokens` | GPU destination, `int64[T]` | Transfer writes bytes → embedding reads IDs |
| `host_row_offsets` | CPU staging, `uint32[B+1]` | CPU prefix sum → transfer reads bytes; some batching paths also use it on CPU |
| `device_row_offsets` | GPU destination, `uint32[B+1]` | Transfer writes bytes → model reads sequence boundaries |

Here `B` is **batch request count**, unrelated to threads per GPU block.
`T` is the sum of the requests' active token counts for this forward.

[[stager-host|Host allocation uses Usage.STAGING | Usage.UNTRACKED]] and is
associated with the first destination device. **Its GPU device association does
not make it ordinary GPU storage:** [[buffer-staging|the staging flag selects the host transfer allocation path]]. The CPU fills this memory through
`host_view.to_numpy()`. [[stager-device|Device arenas are allocated separately and retained]]; asking for a new shape creates a view of their existing capacity.

#### 2 · Pack two requests: what are tokens and row offsets?

**SOURCE-derived example:** A's active IDs are `[1,42,7]`; B's are `[1,99]`.
[[pack-ids|np.concatenate writes the five IDs directly into host_tokens]].
[[pack-offsets|np.cumsum writes the cumulative lengths into host_row_offsets]].

```text
Active requests                 Packed token view: int64[5]
A: [1,42,7] ─────────┐          position:   0   1   2 │ 3   4
B: [1,99]   ─────────┴────────► value:     [1, 42,  7 │ 1, 99]
                                          └── A ───┘ └─ B ─┘

Lengths        [3,2]
Prefix sum     [0,3,5]  ← uint32[3] row-offset view
                │ │ └─ end of B / total active tokens
                │ └─── end of A and start of B
                └───── start of A

Request r occupies tokens[offsets[r] : offsets[r+1]]
A = tokens[0:3]           B = tokens[3:5]
```

Offsets count **token positions in this packed batch**. They are not byte
offsets and do not record how many earlier tokens are already in the KV cache.
Both GPU views receive these same values after the transfer. No padding tokens
are needed between A and B in this representation.

The model uses `tokens` to select embedding rows. For example, packed position
1 has ID 42, so `H[1,:] = E[42,:]`. [[layer-inputs|The transformer passes input_row_offsets into its layers]] to preserve request boundaries.
[[last-row|The final-position logits path also uses offsets[1:] - 1]]: here
`[3,5] - 1 = [2,4]`, the last hidden-state rows belonging to A and B.

#### 3 · What exactly gets passed to batch_inplace_copy?

There are **two levels of views**. The `staging.get` results above are typed
views for filling data and passing it to the model. Inside
[[stager-send|GraphInputStaging.send]], the lists named `dsts` and `srcs` contain
**uint8 byte-range views**, which can combine several typed inputs into one
copy range. The tree's `destination_views` and `host_views` are descriptive names
for these lists.

**SOURCE-derived small allocation example:** give the stager only these two
descriptors, both targeting GPU0. Maximum active tokens = 8; maximum requests = 2.
The actual batch still contains five tokens. This deliberately small setup makes
the addresses readable; actual offsets depend on all registered inputs and their
maximum capacities.

| Descriptor | Maximum typed capacity | Active typed shape | Active bytes |
|---|---|---|---|
| Row offsets | `uint32[3]`, 12 bytes | `[3]` | `3 × 4 = 12` |
| Tokens | `int64[8]`, 64 bytes | `[5]` | `5 × 8 = 40` |

[[stager-layout|The stager sorts descriptors by capacity, smallest first]].
Small inputs with matching destinations share an **arena**, a backing allocation
split into regions. [[stager-alignment|Each region starts on a 256-byte boundary]];
inputs larger than 64 KiB have their own arena.

```text
Two separate allocations, identical region layout (byte offsets):

                  0       12              256    296   320         512
                  │        │                │      │     │           │
Host arena H      [ offsets | alignment gap ][ IDs |spare| region pad ]
GPU arena D       [ offsets | alignment gap ][ IDs |spare| region pad ]
                  └─ 12 B ─┘                └40 B─┘
                  └──── region 0: 256 B ─────┘└── region 1: 256 B ───┘

Typed views returned by get:
  host_row_offsets   → H[0:12]       interpreted as uint32[3]
  device_row_offsets → D[0:12]       interpreted as uint32[3]
  host_tokens        → H[256:296]    interpreted as int64[5]
  device_tokens      → D[256:296]    interpreted as int64[5]

H and D are symbolic base addresses. Each allocation has 512 bytes here.
```

[[stager-views|The actual view-building expression]] is
`buffer[slot.offset:end].view(descriptor.dtype, shape)`. `end` follows the
**active** shape; the next region begins after the **maximum** capacity plus
alignment. This lets the same device allocation support different batch sizes.

```text
send() records (start, active_end, region_end):
  offsets: (  0,  12, 256)
  tokens:  (256, 296, 512)
                 │
                 └─ previous region_end == next start → merge

Copy views:  srcs = [ H[0:296] ]     uint8[296]
             dsts = [ D[0:296] ]     uint8[296]

             batch_inplace_copy(dsts, srcs)
                          │
                          ▼
             H[0:296] ───────────► D[0:296]

Meaningful input payload = 12 + 40 = 52 bytes
This merged copy span   = 296 bytes, including the 244-byte gap
Model reads the two active typed views; it does not read that gap as tokens.
```

**SOURCE:** [[stager-send|send merges adjacent staged regions]]; a skipped member
breaks a run so its previous device contents survive. Separate arenas can produce
multiple copy pairs. [[copy-api|batch_inplace_copy pairs srcs[i] with dsts[i] and groups submissions by destination device]], using that device's stream. This is
a list of buffer transfers, not a copy call per ID.

[[stager-scope|Successful exit from the with staging scope calls send()]]. A failed
scope submits nothing. Submission can finish on the host before the transfer
finishes on the GPU. [[stager-get|Each staging scope uses fresh host backing storage]], because a preceding asynchronous copy may still read the previous
host arena. The retained device arena supports stable destination addresses;
execution must order its writes before model reads and its reuse after prior use.

#### 4 · Where does KV come from, and what does it contain?

**SOURCE:** [[kv-before-tokens|prepare_batch calls the KV manager before preparing the token inputs]]. KV means the **key and value vectors** retained for attention
across forward passes. The KV manager supplies both references to those numerical
buffers and smaller metadata buffers describing this batch.

```text
prepare_batch(selected requests)
│
├─ KV manager.runtime_inputs(requests)
│  ├─ references to retained GPU K/V page storage
│  ├─ current request → physical page mappings
│  └─ processed lengths + attention dispatch metadata
│                   │ kv_cache_inputs
│                   ▼
└─ prepare_initial_token_inputs(..., kv_cache_inputs=...)
   ├─ stage active token IDs + row offsets
   └─ _make_inputs(..., kv_cache_inputs=the same bundle)
```

[[kv-runtime|The ordinary paged manager]] and [[kv-jenga|the Jenga manager]] both
construct runtime inputs from managed storage and per-batch state.
`_make_inputs` receives that bundle; it does not allocate a new KV pool.
Metadata may use the shared stager in its own staging scope. The token/offset
copy above does not transfer the entire existing KV history on every step.

| Typical per-device KV field | Location / shape | Meaning and use |
|---|---|---|
| `kv_blocks` | Retained GPU buffer; cache dtype | Actual K/V vectors. [[attention-store|RoPE/split/store writes current K/V positions]] after projection; [[attention-read|attention reads the cached vectors]]. |
| `cache_lengths` | GPU `uint32[B]` | Previous processed positions for each request in the ordinary, non-speculative route. Helps locate current sequence positions. |
| `lookup_table` | GPU `uint32[B, page_columns]` | Maps each request's logical page number to a physical page in the KV pool. Columns can include padding. |
| `page_stride` | CPU `int64[1]` | Element distance between pages; `-1` selects the packed-layout convention. |
| `max_prompt_length` | CPU `uint32[1]` | Maximum active query length used to select/configure attention work. Capture/replay may supply a compatible upper bound. |
| `max_cache_length` | CPU `uint32[1]` | Cache-length bound used for attention dispatch; capture/replay may supply an upper bound. |
| `attention_dispatch_metadata` | Additional dispatch buffer when required | Kernel-selection parameters, distinct from token IDs and page contents. |

**SOURCE:** [[kv-schema|field dtypes and devices]], [[kv-runtime-fields|binding of runtime buffers]], [[kv-page-stride|page-stride convention]], and
[[kv-runtime|runtime length/dispatch preparation]]. Quantized caches and other
architectures can add scales or per-layer buffers; the table covers the ordinary
Llama example.

**SOURCE-derived layout example:** for single-GPU Llama 2 7B with an unquantized,
multi-layer cache, [[kv-shape|the page shape formula]] gives:

```text
kv_blocks[physical_page, K_or_V, layer, slot, KV_head, channel]
         [     M,          2,     32,    S,      32,      128]

M = allocated physical pages; S = configured tokens per page
K_or_V: 0 = key, 1 = value

One physical page holds S sequence positions across the layers and KV heads.
The pool can contain pages owned by many requests.
```

The IDs `[1,42,7]` choose rows in the embedding table. **KV page IDs choose memory
pages containing computed attention vectors.** They use different address spaces
and have different meanings.

**Separate illustrative prefix example:** use page size 128. Request A already
has 130 processed tokens, and its first two logical pages map to physical pages
7 and 2. [[kv-page-table|The manager writes those physical page IDs into the lookup table]]; [[kv-lengths|it derives cache_lengths from processed token state]].

```text
Request A: cache_lengths[A] = 130
           lookup_table[A]  = [7, 2, ...]

Logical sequence                 Lookup             Physical KV pool
positions   0…127  → page 0 ────── [7] ───────────► page 7
positions 128…255  → page 1 ────── [2] ───────────► page 2

Read old position 129:
  divmod(129,128) = (logical page 1, slot 1)
  lookup_table[A,1] = 2 → kv_blocks[2, K/V, layer, 1, head, channel]

Process next position 130:
  divmod(130,128) = (logical page 1, slot 2)
  write new K/V at       kv_blocks[2, K/V, layer, 2, head, channel]
```

For request-local active position `j`, the ordinary route's absolute position is
`cache_lengths[r] + j`. Row offsets locate the request's **current input**;
cache lengths and page mappings locate its **attention history**.

#### 5 · What does _make_inputs retain? How does the model receive it?

**SOURCE:** [[llama-inputs-build|Llama3BatchProcessor._make_inputs returns a Llama3Inputs dataclass]]. It assigns buffer references to fields. Packaging
these references does not copy token values, duplicate KV pages, or enqueue the
model. In the two-request, one-GPU example, its conceptual contents are:

```text
model_inputs : Llama3Inputs          Python object on the host
│
├─ tokens ─────────────────────────► GPU int64[5] view: [1,42,7,1,99]
├─ input_row_offsets ──────────────► GPU uint32[3] view: [0,3,5]
├─ return_n_logits ────────────────► CPU int64[1] buffer: [1]
├─ signal_buffers = []              no multi-GPU collective buffers here
├─ data_parallel_splits = None      one replica in this example
└─ kv_cache_inputs                  structured bundle, per cache group/device
   ├─ kv_blocks ──────────────────► retained GPU K/V storage
   ├─ cache_lengths ──────────────► GPU uint32[2]: [0,0] for fresh prefill
   ├─ lookup_table ───────────────► GPU request-to-page mappings
   └─ page stride / limits / dispatch buffers

Arrows represent references to storage; the Python object stays on the host.
```

| Other field | Why it is passed | Example / producer |
|---|---|---|
| `return_n_logits` | Controls how many trailing sequence positions' logits are requested when that return mode is used | [[batch-logits-control|Batch preparation creates CPU int64[1]]]. Default value `[1]` means one position per request; that position still has a vocabulary-wide logits vector. |
| `signal_buffers` | Synchronization storage for communication collectives across devices | [[llama-inputs|The input type documents these buffers]]; preparation passes the runtime's existing list. Empty in this one-GPU example. |
| `data_parallel_splits` | Describes request distribution across data-parallel replicas | [[batch-dp-splits|Built when data_parallel_degree > 1]]; otherwise `None`. This is separate from token offsets within each packed input. |

```text
CPU preparation                      Runtime / device execution
──────────────────────────────────   ────────────────────────────────────
Fill host token/offset views
  ↓
Leave staging scope → submit copies ─► write GPU input ranges
  ↓                                     │ required before their reads
_make_inputs → Llama3Inputs                │
  ↓                                     ▼
LlamaModelBase.execute(model_inputs) ─► compiled graph execution
  └─ model.execute(*model_inputs.buffers)
                                        ├─ read IDs + retained E → H
                                        ├─ layers use offsets + KV inputs
                                        ├─ write current K/V; read history
                                        └─ produce requested model outputs

Logical order shown; horizontal spacing is not a timing measurement.
```

[[llama-inputs-buffers|The buffers property builds the positional argument tuple]]
for the non-DP route:
`(tokens, input_row_offsets, return_n_logits, *signal_buffers, *tree.leaves(kv_cache_inputs))`.
`tree.leaves` flattens the Python containers into their constituent buffer
arguments; it does not flatten or copy their numerical storage.
[[llama-execute-buffers|LlamaModelBase.execute passes that tuple to Model.execute]].
[[llama-forward-inputs|The graph's traced forward signature groups the KV operands back into the structure used by the transformer]].

The embedding table `E` is a separately loaded model resource. `H[T,4096]` is an
intermediate produced during graph execution, with storage supplied by the
compiled execution path. Neither is created by this `_make_inputs` call.
[[guide:embedding|Follow their allocation/binding and gather call stack here]].

#### 6 · Next step: same destinations, new active IDs and metadata

**SOURCE-derived ordinary example:** both requests continue after fresh prefill;
sampled IDs 8 and 9 are illustrative. These are the values entering each forward,
not an assertion that the same device bytes remain unchanged throughout execution.

```text
                         Fresh prefill          Next one-token decode
Active A IDs             [1,42,7]                [8]
Active B IDs             [1,99]                  [9]
Packed tokens            [1,42,7,1,99]           [8,9]
Row offsets              [0,3,5]                 [0,1,2]
Prior cache lengths      [0,0]                   [3,2]
New KV positions         A: 0,1,2; B: 0,1        A: 3; B: 2

CPU staging: new host arena → fill this step's values → submit copies
GPU inputs:  retained arena → new active views/shapes → model reads
GPU KV pool: retain previous K/V → append current positions → reuse later
```

[[advance|Response processing advances each request's token state]]. The next
[[pack-ids|packing operation reads its active window]], and
[[kv-lengths|KV preparation reads its processed length]]. This is why decode
offsets can be `[0,1,2]` while cache lengths are `[3,2]`: current work is small,
but attention still needs the history.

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
