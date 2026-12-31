"""Build one connected lifecycle/call tree with inline explanatory comments.

Existing source-linked subtrees are grafted under their shared lifecycle calls.
The resulting page deliberately has no independent per-stage chapters.
"""
import hashlib
import html
from html.parser import HTMLParser
import json
import posixpath
import re
import shutil
from urllib.parse import urlsplit, urlunsplit

from catalog import HERE, OUT, load_sources, resolve


STAGES = [
    ('Tokenizer / input IDs', 'tokenizer', 'tokenizer-full-call-stack'),
    ('Embedding', 'embedding', 'embedding-call-stack'),
    ('Pre-attention RMSNorm', 'rmsnorm', 'rmsnorm-call-stack'),
    ('Q projection · joined QKV', 'q_projection', 'q-overview'),
    ('K projection', 'weight_join', 'implementation'),
    ('V projection', 'weight_join', 'implementation'),
    ('Heads + RoPE', 'heads_rope', 'heads-stack'),
    ('Append this layer’s KV', 'kv_address', 'call-stack'),
    ('Attention scores', 'qk', 'call-stack'),
    ('Causal mask + softmax', 'causal_softmax', 'call-stack'),
    ('Weighted values + merge', 'pv', 'implementation'),
    ('Output projection', 'matmul', 'implementation'),
    ('Attention residual', 'residual_add', 'implementation'),
    ('Post-attention RMSNorm', 'rmsnorm', 'rmsnorm-call-stack'),
    ('FFN gate', 'weight_join', 'implementation'),
    ('FFN up', 'weight_join', 'implementation'),
    ('SiLU(gate) × up', 'gate_product', 'call-stack'),
    ('FFN down', 'matmul', 'implementation'),
    ('FFN residual', 'residual_add', 'implementation'),
    ('Select last active row', 'last_row', 'implementation'),
    ('Final RMSNorm', 'rmsnorm', 'rmsnorm-call-stack'),
    ('Untied LM head + cast', 'lm_head', 'implementation'),
    ('Sampling → next input', 'sampling', 'implementation'),
]

# These three existing trees were pending in the workspace when the combined
# reader was requested. Retain their exact fragments as authoring inputs so a
# clean-checkout rebuild does not depend on committing unrelated guide edits.
PRESERVED = {'kv_address', 'causal_softmax', 'gate_product'}

VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
        'meta', 'param', 'source', 'track', 'wbr'}


class Elements(HTMLParser):
    """Locate complete original HTML elements without serializing their markup."""
    def __init__(self, text):
        super().__init__(convert_charrefs=False)
        self.text, self.stack, self.ids = text, [], {}
        self.starts = [0]
        self.starts.extend(m.end() for m in re.finditer('\n', text))
        self.feed(text)

    def char_offset(self):
        row, col = self.getpos()
        return self.starts[row - 1] + col

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append((tag, dict(attrs).get('id'), self.char_offset()))

    def handle_endtag(self, tag):
        match = next((i for i in range(len(self.stack)-1, -1, -1)
                      if self.stack[i][0] == tag), None)
        if match is None:
            return
        end = self.text.index('>', self.char_offset()) + 1
        for _, ident, start in self.stack[match:]:
            if ident:
                self.ids[ident] = self.text[start:end]
        del self.stack[match:]


class Plain(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.feed(text)

    def handle_data(self, data):
        self.parts.append(data)


def plaintext(text):
    return ''.join(Plain(text).parts)


PATTERNS = {
    'launch': r'\b(?:ctx|context|dev_ctx)\.enqueue_function(?:\[[^\]\n]+\])?|\b(?:_GridStrideKernel|_WarpKernel|_BlockKernel|multistage_gemm_kernel(?:_epilogue_fn|_compute_fn)?|multistage_gemm_split_k_kernel|gemv_split_k(?:_epilogue_fn|_compute_fn)?|TopKTopPSamplingFromProbKernel|mha|mha_single_batch|TensorCore\.mma)\b',
    'sync': r'\b(?:async_copy_commit_group|async_copy_wait_group|async_copy_wait_all|barrier|andThenSync|andThenAsync|AsyncValue|synchronize|resolveIndirect)\b|graph\.device_chains\[device\]',
    'memory': r'\b(?:mo\.constant_external|memory-mapped|memory mapped|mmap|state_dict|weights_registry|_weight_values|Wstack|WStack|gamma_pre|gamma_ffn|gamma_final|Wgate|Wup|Wdown|Wgu|Wjoined|Whead|external_memory|stack_allocation|createOutputStorage|batch_inplace_copy|inplace_copy_from|enqueue_create_buffer|enqueue_copy|Usage\.STAGING|device-to-host|host-to-device|device storage|dynamic shared)\b|\b(?:layers\.\d+\.(?:input_layernorm|post_attention_layernorm|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))|norm|lm_head)\.weight\b|CPU→GPU|Device→host',
    'compiler': r'\b(?:RMO|MO|MAP|MOGG|MGP|MEF|LegalizeRMOOps|MOToMAP|MAPToMOGG|MOGGToMGP|EmitMojo|JitCompileKernels|DynamicMemoryPlanning|ExecInvariantCodeMotion|ConformCallOperands|OutlineRoutines|ConcatInPlace|SimpleBufferReuse|LoopInvariantViewMotion|AllocateAccumulatingBuffers|FuseKernels|MarkStableTensors|LegalizeRowwiseKernels|HoistParameterExpressions|PatternFusion|RemoveUnusedOps|RaiseBackContiguousViews|OutlineStructuredKernelBodies|MergeIdenticalFuncs|ConstantFold|convertMGPToMEF|translateMLIRToMEF)\b|rmo\.matmul|mo\.matmul|rewriter\.replaceAllUsesWith',
    'graph': r'symbolic tensors are prepared for compilation|Graph\.add_weight|Graph\.current\._add_op(?:_generated)?|ops\.transfer_to|ops\.concat|TensorValue|TensorType',
    'result': r'generated_tokens_host|generated_tokens_device|generated_tokens_np|to_numpy|copy_sram_to_dram|output_fn',
}
COMBINED = re.compile('|'.join(f'(?P<{key}>{pat})' for key, pat in PATTERNS.items()))


class Highlight(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=False)
        self.text, self.out, self.pre = text, [], 0
        self.stack = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.out.append(self.get_starttag_text())
        self.pre += tag == 'pre'
        # Keep the user's sky-blue/pink/red spans and marks intact: additional
        # semantic marks must not repaint text already highlighted in a source.
        classes = dict(attrs).get('class', '').split()
        protected = (tag == 'mark' or any(
            token in cls for cls in classes
            for token in ('highlight', 'dialect-prefix', 'state-summary', 'enqueue')))
        if tag not in VOID:
            self.stack.append((tag, protected))

    def handle_startendtag(self, tag, attrs):
        self.out.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        self.out.append(f'</{tag}>')
        self.pre -= tag == 'pre'
        index = next((i for i in range(len(self.stack)-1, -1, -1)
                      if self.stack[i][0] == tag), None)
        if index is not None:
            del self.stack[index:]

    def handle_data(self, data):
        if self.pre > 0 and not any(item[1] for item in self.stack):
            data = COMBINED.sub(lambda m: f'<mark class="hl-{m.lastgroup}">{m[0]}</mark>', data)
        self.out.append(data)

    def handle_entityref(self, name):
        self.out.append('&' + name + ';')

    def handle_charref(self, name):
        self.out.append('&#' + name + ';')

    def handle_comment(self, data):
        self.out.append('<!--' + data + '-->')


def decorate(text):
    result = ''.join(Highlight(text).out)
    assert plaintext(result) == plaintext(text), 'Highlight changed visible text'
    return result


def import_section(text, original, prefix):
    ids = set(re.findall(r'\bid="([^"]+)"', text))
    # Every copied ID has its own namespace, including the three RMSNorm sites.
    text = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefix}{m[1]}"', text)

    def href(match):
        url = html.unescape(match[1])
        parsed = urlsplit(url)
        if parsed.scheme or parsed.netloc:
            return match[0]
        if not parsed.path:
            if parsed.fragment in ids:
                url = '#' + prefix + parsed.fragment
            else:
                url = original + url
        else:
            path = posixpath.normpath(posixpath.join(posixpath.dirname(original), parsed.path))
            if path == original and parsed.fragment in ids:
                url = '#' + prefix + parsed.fragment
            else:
                url = urlunsplit(('', '', path, parsed.query, parsed.fragment))
        return f'href="{html.escape(url, quote=True)}"'

    text = re.sub(r'href="([^"]*)"', href, text)
    text = re.sub(r'<a\b([^>]*\bhref="[^"]*sources\.html[^>]+)>',
                  lambda m: '<a' + re.sub(r'\s(?:target|rel)="[^"]*"', '', m[1])
                  + ' target="_blank" rel="noopener">', text)
    return decorate(text)


def imported_sources(sources, md):
    from tokenizer_call_stack import build_body as tokenizer
    from embedding_call_stack import build_body as embedding
    result = {}
    for _, slug, ident in STAGES:
        if slug in result:
            continue
        if slug in PRESERVED:
            result[slug] = (HERE / 'full_call_stack_preserved' / f'{slug}.html').read_text()
        elif slug == 'tokenizer':
            result[slug] = tokenizer(sources, md)
        elif slug == 'embedding':
            result[slug] = embedding(sources, md)
        else:
            page = (OUT / 'kernels' / f'{slug}.html').read_text()
            result[slug] = Elements(page).ids[ident]
    return result


def render_notes(raw, sources, md):
    """Source tokens: [[alias|needle|label]], optionally scope >> needle."""
    held = {}

    def link(match):
        alias, needle, label = match.groups()
        needle = html.unescape(needle)
        scope, separator, scoped_needle = needle.partition(' >> ')
        if separator:
            # Repeated callback names must link inside their owning adapter.
            first = resolve(sources, alias, scope)['line']
            lines = sources[alias]['text'].splitlines()
            found = next((i + 1 for i in range(first - 1, len(lines))
                          if scoped_needle in lines[i]), None)
            if found is None:
                raise ValueError(f'Missing scoped source anchor {alias}: {needle!r}')
            ref = {'line': found}
        else:
            ref = resolve(sources, alias, needle)
        key = f'FULLSTACKREFERENCE{len(held)}END'
        held[key] = (f'<a class="source" href="sources.html?file={alias}&amp;line={ref["line"]}" '
                     f'target="_blank" rel="noopener" title="{html.escape(sources[alias]["path"])}:{ref["line"]}">'
                     + html.escape(label) + ' ↗</a>')
        return key

    raw = re.sub(r'\[\[([\w]+)\|([^\n|]+)\|([^\n]+?)\]\]', link, raw)
    assert '[[' not in raw, 'Unresolved full-stack source marker'
    body = md(raw)
    for key, value in held.items():
        body = body.replace(key, value)
    return decorate(body)


def build_page(sources=None, md=None):
    from full_call_stack_tree import build_tree, render_tree
    from full_call_stack_navigation import navigation
    if sources is None:
        sources = load_sources()
    if md is None:
        from build import md
    originals = imported_sources(sources, md)
    raw = (HERE / 'full_call_stack.md').read_text()
    sections = dict(re.findall(r'<!-- section:([\w-]+) -->\n(.*?)(?=<!-- section:|\Z)', raw, re.S))
    rendered = {key: render_notes(value, sources, md) for key, value in sections.items()}
    root = build_tree(sources, md, originals, rendered)
    body, calls = render_tree(root)

    # IDs from a shared explanatory fragment may occur at more than one use.
    # Keep one anchor, and redirect unplaced old fragment links to their source.
    seen = set()
    def unique_id(match):
        ident = match[1]
        if ident in seen:
            return ''
        seen.add(ident)
        return match[0]
    body = re.sub(r' id="([^"]+)"', unique_id, body)
    def fallback(match):
        ident = html.unescape(match[1])
        if ident in seen or not ident.startswith('orig-'):
            return match[0]
        for slug in originals:
            prefix = f'orig-{slug}-'
            if ident.startswith(prefix):
                return f'href="kernels/{slug}.html#{ident[len(prefix):]}"'
        raise AssertionError('Missing original fragment: ' + ident)
    body = re.sub(r'href="#([^"]+)"', fallback, body)
    assert len({call['id'] for call in calls}) == len(calls), 'Repeated call node'
    for i in range(23):
        assert f'stage-{i:02}' in seen, f'Missing stage {i}'

    legend = re.search(r'<div class="legend".*?</div>', rendered['intro'], re.S)[0]
    page = ('<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="dark light">'
            '<title>Llama 2 7B · One connected call stack</title><link rel="stylesheet" href="full_call_stack.css">'
            '<script defer src="full_call_stack.js"></script></head><body>'
            '<a class="skip" href="#giant-stack-root">Skip to connected tree</a><header class="toolbar">'
            '<a href="architecture.html">← Architecture</a>'
            + navigation(STAGES) +
            '<button type="button" id="open-all">Open comments</button>'
            '<button type="button" id="close-all">Close comments</button><label>Theme <select id="theme-select">'
            '<option value="dark">Dark</option><option value="light">Light</option><option value="codex">Codex</option>'
            '</select></label></header><main id="all-stages"><p class="eyebrow">SOURCE · one device · Llama 2 7B</p>'
            '<h1>One connected call stack</h1>'
            '<p class="reading-note">Read down the connected branches. Model setup owns tracing, compilation and INIT; '
            'the request then reaches the compiled decoder and returns a token to the host. '
            'Open <b>Comment</b> beside a call for its diagrams and watch variables.</p>'
            '<p class="reading-note">This is a lifecycle and dependency tree: queue submission, compiler rewriting and GPU work '
            'are labelled at their boundaries. They are not one synchronous CPU stack. '
            'The shared model uses T=512, D=4096, 32 heads ×128 and FFN width11008; launch examples are labelled.</p>'
            '<p class="reading-note">Lifecycle numbers 00–08 identify when work happens. '
            'The <b>Model stages 00–22</b> menu jumps to individual operations inside this same tree. '
            '<a href="#enhancement-decode-watch">Prefill → decode watch table</a> appears at the bottom.</p>'
            + legend + body + '</main></body></html>')
    assert len(page.encode()) < 2 * 1024 * 1024, 'Keep the complete static tree under 2 MiB'
    (OUT / 'full_call_stack.html').write_text(page)
    for ext in ['css', 'js']:
        shutil.copyfile(HERE / f'full_call_stack.{ext}', OUT / f'full_call_stack.{ext}')
    inventory = {
        'layout': 'one-connected-tree',
        'stages': [{'stage': i, 'anchor': f'stage-{i:02}', 'label': title, 'source_page': slug + '.html'}
                   for i, (title, slug, _) in enumerate(STAGES)],
        'source_sections': [{'page': slug, 'text_sha256': hashlib.sha256(plaintext(text).encode()).hexdigest(),
                             'chars': len(plaintext(text))} for slug, text in originals.items()],
        'calls': calls,
    }
    (OUT / 'full_call_stack_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(f'Built full_call_stack.html: {len(page.encode()):,} bytes; one tree, {len(calls)} calls; all {len(STAGES)} stages.')


if __name__ == '__main__':
    build_page()
