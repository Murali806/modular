"""Small, source-linked startup explanations with reproduced tokenizer examples."""
import html
import json

from catalog import TASK

BRANCH_LINKS = [
    ('AutoTokenizer.from_pretrained', 'pretrained'),
    ('optional chat_template override', 'template'),
    ('max_length ← caller limit', 'length'),
    ('load_chat_encoder', 'encoder'),
    ('whitespace-fix flag', 'whitespace'),
    ('resolve_eos_token_ids', 'eos'),
    ('resolve_token_id_bound', 'bound'),
]


def report():
    data = json.loads((TASK/'evidence/tokenizer_startup_examples.json').read_text())
    assert data['result'] == 'PASS'
    return data


def explanations(sources):
    from build import md
    from kernel_pages import source
    data = report()
    startup, chat = data['startup'], data['chat']
    text_rows = '\n'.join(
        '| `'+r['text']+'` | `'+str(r['add_special_tokens'])+'` | `'+str(r['ids'])+'` | `'+', '.join(r['pieces'])+'` |'
        for r in data['text_cases'])
    limit_rows = '\n'.join(
        f'| {r["max_length"]} | {r["prompt_tokens"]} | {r["max_new_tokens"] if r["max_new_tokens"] is not None else "unset"} | {r["generation_budget"]} | {r["context_max_length"]} |'
        for r in data['limits'])
    lessons = [
        ('pretrained', '1 · AutoTokenizer.from_pretrained: load the text ↔ ID dictionary and rules', True, f'''
**What is created?** A Hugging Face tokenizer object becomes `self.delegate`.
It reads the checkpoint's tokenizer assets. MAX later asks this object to
encode text and decode IDs. The numerical model loads its weights elsewhere.

```text
model_path + revision
   ├─ tokenizer_config.json   → class, BOS/EOS policy, metadata limit
   ├─ tokenizer.json          → vocabulary, normalization, splitting,
   │                            BPE merges and post-processing
   ├─ special_tokens_map.json → special-token roles
   └─ tokenizer.model         → SentencePiece asset for a slow/conversion path,
                                when that selected path needs it
                ↓ AutoTokenizer chooses a compatible implementation
          self.delegate = LlamaTokenizerFast   [this CPU example]
                ↓ encode("Hello world")
             [1, 15043, 3186] → later embedding gathers three rows
```

`model_path` can name a local directory or a Hugging Face repository.
`revision` selects the asset version; a repository load resolves/downloads
missing assets into the Hugging Face cache. `trust_remote_code=False` keeps
this ordinary built-in Llama tokenizer route. Which files and implementation
are needed depends on the checkpoint and Transformers version.

**CPU-RUN · exact examples from the pinned public mirror:**

| Text | add_special_tokens | Returned IDs | Vocabulary pieces |
|---|---|---|---|
{text_rows}

Here `1 = <s>` is BOS. The asset sets `add_bos_token=True` and
`add_eos_token=False`, so this policy prepends BOS without appending EOS.
`▁` is the tokenizer's word-boundary marker, not an extra model feature.
The vocabulary maps pieces to IDs; it is distinct from the model's learned
`E(32000,4096)` embedding table.

```python
delegate = AutoTokenizer.from_pretrained(
    model_path, revision=revision,
    trust_remote_code=False, model_max_length=4096,
)
delegate.encode("Hello world", add_special_tokens=True)
# [1, 15043, 3186] for these recorded assets/version
```
''', [('kernel_tokenizer','self.delegate = AutoTokenizer.from_pretrained('),
       ('kernel_tokenizer','return self.delegate.encode(')]),
        ('template', '2 · chat_template override: messages → the exact prompt string', False, f'''
**Job:** Convert structured chat messages into the textual format expected by
the model. The template runs before text encoding.

```text
--chat-template /path/to/template.jinja
   ↓ registry reads the UTF-8 file
TextTokenizer(chat_template=template_text)
   ├─ retains self._chat_template
   └─ sets delegate.chat_template
messages → render template → one prompt string → encode(special=False)
```

**Single-user-turn demonstration template** (the `{chat["template"]}` expression):

```jinja
{chat['template']}
```

```text
messages = [{{role: "user", content: "Hello"}}]
rendered = "{chat['rendered']}"
```

**CPU-RUN IDs:** `{chat['ids']}`. The rendered `<s>` already supplies BOS.
Encoding this string with `add_special_tokens=True` instead starts with
`[1, 1, ...]` and duplicates BOS. MAX's chat branch uses `False`.

The pinned base checkpoint supplies no `chat_template`. An explicit template
provides formatting for a chat request; a plain-text prompt uses the direct
encode branch. This example handles one user turn. System messages, history
and tools require a template designed for those inputs and the model's
training format. Changing the template changes prompt IDs and prompt length;
it does not alter the model weights.

The constructor sets `delegate.chat_template`, but MAX also retains its own
override string. When supplied, `apply_chat_template` calls
`_render_custom_chat_template`, which renders through the Transformers base
implementation so a tokenizer override cannot silently discard the requested
template. `add_generation_prompt=True` is forwarded by default; it only
changes output when the selected template uses that variable.
''', [('registry','def _retrieve_chat_template('),
       ('kernel_tokenizer','self.delegate.chat_template = chat_template'),
       ('kernel_tokenizer','def _render_custom_chat_template(')]),
        ('length', '3 · max_length: accepted prompt + available generation budget', True, f'''
**Unit: tokens, after formatting and special tokens.** It counts prompt tokens
plus generated tokens in one request. It is independent of character count,
vocabulary size, hidden width and batch size.

```text
model/CLI length policy → memory planning → planned_max_length
                                      ↓ registry passes max_length
TextTokenizer.__init__:
   delegate = AutoTokenizer(..., model_max_length=max_length)
   self.max_length = max_length OR delegate.model_max_length
                                      ↓ request encode
   prompt T > limit? → PromptTooLongError (no automatic truncation)
   accepted prompt  → remaining = max(limit - T, 0)
                     budget = min(requested_new_tokens, remaining)
                     context.max_length = T + budget
```

If `max_new_tokens` is unset, the remaining budget is used. EOS can finish
earlier. The limit is a ceiling, not a command to generate exactly that many
tokens. For this serving route, the constructor's caller limit comes from
`memory_plan.planned_max_length`, which follows the model's resolved policy
and memory planning.

| Tokenizer limit | Prompt T | Requested new tokens | Allowed budget | Request context limit |
|---|---|---|---|---|
{limit_rows}

**Rejection example:** `max_length=2`, prompt `"Hello world"` with BOS has
three IDs. The actual encode helper raises `PromptTooLongError`; it does not
shorten the text to two tokens. A 4,200-token prompt similarly exceeds a
4,096-token serving limit. A prompt equal to the limit leaves zero generation
budget.

| Value | Meaning in these assets / this source |
|---|---|
| Model `max_position_embeddings=4096` | Recorded model sequence-position capacity |
| Tokenizer metadata `model_max_length={startup['model_max_length_metadata']}` | Huge unspecified-limit sentinel; not a trained context window |
| Constructor caller limit, e.g. `2048` | The usable length passed by the memory plan |
| Request `max_new_tokens=128` | Requested continuation length, capped by remaining space |

Changing the usable limit changes admission and generation budgets. Existing
KV is created as tokens are processed; changing this Python field alone does
not allocate a cache buffer. The serving configuration also feeds memory
planning. For the two-byte KV teaching route, filling 512 positions uses
256 MiB of K/V payload; filling 2,048 uses 1 GiB. Assigned capacity is page
rounded, and the shared pool has its own allocation policy. The model still
has `D=4096`, 32 layers, 32 heads and a 32,000-row vocabulary. A larger
tokenizer limit alone does not change model position support.
''', [('registry','max_length = memory_plan.planned_max_length'),
       ('kernel_tokenizer','self.max_length = max_length or self.delegate.model_max_length'),
       ('kernel_tokenizer','def max_tokens_to_generate('),
       ('kernel_tokenizer','raise PromptTooLongError(len(encoded_prompt), self.max_length)')]),
        ('encoder', '4 · load_chat_encoder: optionally replace only rendered-chat encoding', False, '''
**Default:** Leave `--tokenizer-impl` unset. `load_chat_encoder` returns `None`
and the retained Hugging Face delegate encodes chat prompts normally.

**Optional flag example:** `--tokenizer-impl my_encoders:Llama2Encoder`.
This is an illustrative import path, not a shipped module: `my_encoders`
must be an importable Python module, and `Llama2Encoder` a class constructible
without arguments. The source imports and constructs that object.

```text
messages → Hugging Face / custom chat-template rendering → prompt string
                                                    │
                   no eligible encoder ─────────────┼─► HF delegate.encode
                   eligible optional encoder ───────┘   encoder.encode
                                                        ↓ identical-ID contract
                                                      checked prompt IDs
```

| Required encoder method | Contract |
|---|---|
| `tokenizer_json_sha256()` | SHA-256 of the exact checkpoint tokenizer.json it claims to reproduce |
| `encode(text)` | Token IDs as little-endian unsigned 32-bit bytes, with special tokens not added |

For `"Hello world"`, ordinary no-special encoding returns `[15043, 3186]`.
The optional encoder must reproduce those IDs. `_encode_with` views its byte
buffer as `<u4`, then converts to an int64 array. The CPU fixture returns the
same IDs; its purpose is to demonstrate the contract, not measure speed.
An implementation may reduce per-token Python objects or release the GIL;
the flag itself does not establish either a speedup or a GPU/Mojo path.

**Eligibility gates, in source order:**

1. Object satisfies the `ChatEncoder` method protocol.
2. The selected checkpoint/revision provides `tokenizer.json`.
3. File SHA-256 equals the encoder's declared digest.
4. Delegate has a backend and `split_special_tokens` is false.
5. Loaded backend and saved JSON agree in `added_tokens`, `normalizer`,
   `pre_tokenizer` and `model` sections.

| Function | Its `None` return means |
|---|---|
| `_why_not_eligible(...)` | No rejection reason: the compatibility gate passed |
| `load_chat_encoder(...)` | No encoder selected: use the Hugging Face delegate |

Thus `_why_not_eligible` returns a reason string for an ineligible object;
the loader logs the reason and returns `None`. Import/construction failures
also fall back. A failure while encoding a later chat request similarly
falls back through `_encode_chat_prompt`. Plain-text prompts and output
detokenization continue to use the delegate.

**CPU-RUN nuance:** With the original recorded JSON and Tokenizers 0.21.4,
the backend serializes the `model` section differently, so the strict
structural gate rejects the optional encoder even though this sample's IDs
match. A separate local fixture using the backend's canonical JSON passes;
an encoder with the wrong digest fails. The fixture is not the original
checkpoint asset. Matching one input or a 32,000-entry vocabulary is not
the compatibility check performed by this source.
''', [('kernel_chat_encoder','class ChatEncoder('),
       ('kernel_chat_encoder','def load_chat_encoder('),
       ('kernel_chat_encoder','def _why_not_eligible('),
       ('kernel_tokenizer','def _encode_with('),
       ('kernel_tokenizer','async def _encode_chat_prompt(')]),
        ('whitespace', '5 · Whitespace-fix flag: preserve a leading word boundary in single-token text', False, '''
Some Llama tokenizer delegates strip a word's leading space when decoding
that token alone. MAX contains a conditional workaround.

```text
CPU example: token 350 = ▁B
   ordinary delegate decode([350]) → "B"
   conditional fix:
      prepend dummy ID 33 → decode([33, 350]) → "\\x1e B"
      remove dummy's decoded character prefix → " B"
```

The effective flag is `enable_llama_whitespace_fix AND
_strips_leading_whitespace`. The probe encodes `"A B"` and `"A"`, isolates
the B token and tests whether single-token decoding retains its space.
The constructor also computes the decoded length of dummy token 33, even
when the fix is disabled. The dummy is used for text decoding, not passed
to the model as a generated token.

**For this Llama serving branch the caller leaves the flag at its default
False.** The CPU example separately enables it to demonstrate the helper.
The workaround applies only when the flag is effective and the input has
one token; other decoding uses the delegate normally. The fast streaming
DecodeStream branch is explained in tree 05 and can bypass this helper.
''', [('kernel_tokenizer','self._enable_llama_whitespace_fix = ('),
       ('kernel_tokenizer','def _strips_leading_whitespace('),
       ('kernel_tokenizer','def _decode_with_llama_whitespace_fix(')]),
        ('eos', '6 · resolve_eos_token_ids: collect the token IDs that mean generation is finished', False, '''
**EOS = end of sequence.** For the recorded Llama 2 assets, `2 = </s>`.
Startup combines the applicable EOS declarations into one set; duplicate
declarations do not produce duplicate stop rules.

```text
tokenizer.eos_token_id          2   ─┐
target config.json             2    ├─ union → retained EOS IDs = {2}
target generation_config       2    │
draft config (if configured)   ... ─┘
                                       ↓ new request: create_eos_tracker
                                   copy defaults + apply request stop policy
                                       ↓ generated ID = 2
                                   EOSTracker → end-of-sequence status
```

`generation_config` above denotes the resolved pipeline object; its values
can come from checkpoint generation metadata. The CPU example supplies `2`
explicitly. It does not claim a downloaded generation_config.json file.
The helper also handles a list of EOS IDs or an unset field.

**Examples:**

| Policy | Effective token EOS IDs / result |
|---|---|
| Tokenizer=2, model=2, generation=2 | `{2}` |
| Illustrative generation policy `[2, 13]` | `{2,13}`; 13 is this tokenizer's newline ID, an added stop policy rather than its default EOS |
| Request `stop_token_ids=[13]`, EOS enabled | Extend defaults to stop on ID 2 or the requested newline ID |
| Request `ignore_eos=True` | This builder clears the EOS set and skips its extra-stop branches; the length ceiling still applies |

String stops are separately encoded into sequences when EOS policy is
enabled; they need not be a single token. `skip_special_tokens=True` controls
visible decoded text: decoding `[2]` gives `""` rather than `"</s>"`.
Stopping and hiding special tokens are separate decisions. BOS `1 = <s>`
marks the beginning of the prompt; it is not this default EOS ID.
''', [('kernel_tokenizer','def resolve_eos_token_ids('),
       ('kernel_tokenizer','async def build_eos_tracker_for_request('),
       ('kernel_tokenizer','async def create_eos_tracker(')]),
        ('bound', '7 · resolve_token_id_bound: IDs must fit the embedding table', False, '''
`token_id_bound` is one past the largest allowed prompt ID. The helper reads
the model's text vocabulary size, falling back to `len(delegate)` when model
metadata has none. This Llama model has 32,000 embedding rows.

```text
E.shape = (32000,4096)
valid row indices: 0 ... 31999
   ID 15043 → E[15043, :]     accepted
   ID 31999 → last row        accepted
   ID 32000 → no such row     InputError
   ID -1    → invalid prompt  InputError
```

The bound checks ID values; `max_length` checks the number of IDs. A one-ID
prompt `[32000]` can fit the length budget and still fail the value check.
Supplied IDs are checked directly. Text-derived IDs receive the extra range
check when the delegate's vocabulary can exceed the model's row count.

**Retained startup state and request state:**

```text
CPU tokenizer retained across requests
  delegate vocabulary/rules + template + usable limit + EOS set + ID bound
  optional compatible encoder + dummy-token metadata
                  │ encode current prompt
                  ▼
per-request IDs → int64 TokenBuffer + request EOS tracker + length budget
                  │ later batching / device staging
                  ▼
model execution uses separately retained weights and KV storage
```

The startup object retains policy and text-processing resources. Each request
gets its own token/context state; the retained EOS defaults are copied into
the request tracker.
''', [('kernel_tokenizer','def resolve_token_id_bound('),
       ('kernel_tokenizer','def checked_token_ids('),
       ('kernel_tokenizer','token_buffer = TokenBuffer(')]),
    ]
    text = '<section id="tokenizer-startup-examples" class="tokenizer-examples"><h2>Startup branches explained with examples</h2>'
    text += '<p>MAX call behavior is SOURCE. Concrete token IDs, template rendering, length guards and helper results are CPU-RUN against the recorded public mirror and library versions. Transformer/tokenizer internals remain BOUNDARY.</p>'
    text += '<nav class="kernel-actions" aria-label="Startup examples">'+''.join(
        f'<a href="#startup-{key}" data-tokenizer-example="{key}">{html.escape(title.split(" · ",1)[0])} · {key.title()}</a>'
        for key,title,_,_,_ in lessons)+'</nav>'
    for key,title,opened,body,refs in lessons:
        content = md(body)
        content = content.replace('<table>', '<div class="kernel-table-scroll"><table>').replace('</table>', '</table></div>')
        text += f'<details class="tokenizer-example" id="startup-{key}" {"open" if opened else ""}><summary>{html.escape(title)}</summary><div class="tokenizer-example-body">{content}'
        text += '<div class="source-refs">'+ ' '.join(source(sources,dict(alias=alias,needle=needle))[0] for alias,needle in refs)+'</div></div></details>'
    text += '<p class="tokenizer-example-provenance">CPU example assets: <code>NousResearch/Llama-2-7b-hf</code> at <code>'+html.escape(data['asset_revision'])+'</code>; Transformers 4.50.0, Tokenizers 0.21.4. <a href="../../../evidence/tokenizer_startup_examples.json">Exact inputs, outputs, hashes and scope</a>. Only tokenizer/config JSON assets were downloaded. No model weights, native MAX inference or speed measurement were used. The helper run omits MAX interface inheritance and uses stand-ins for exception/tracker types.</p></section>'
    return text
