"""Build one static, source-linked page containing every architecture call tree.

Imported text is retained exactly. IDs/links are rebased and semantic highlights
are added without changing the text. This page intentionally exceeds the small
per-lesson size limit: the user requested all existing trees in one offline HTML.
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
    'launch': r'\b(?:ctx|context|dev_ctx)\.enqueue_function(?:\[[^\]\n]+\])?|\b(?:_GridStrideKernel|multistage_gemm_kernel(?:_epilogue_fn|_compute_fn)?|multistage_gemm_split_k_kernel|TopKTopPSamplingFromProbKernel|mha|mha_single_batch|TensorCore\.mma)\b',
    'sync': r'\b(?:async_copy_commit_group|async_copy_wait_group|async_copy_wait_all|barrier|andThenSync|andThenAsync|AsyncValue|synchronize|resolveIndirect)\b|graph\.device_chains\[device\]',
    'memory': r'\b(?:mo\.constant_external|memory-mapped|memory mapped|mmap|state_dict|weights_registry|_weight_values|Wstack|WStack|external_memory|stack_allocation|createOutputStorage|batch_inplace_copy|inplace_copy_from|enqueue_create_buffer|enqueue_copy|Usage\.STAGING|device-to-host|host-to-device|device storage|dynamic shared)\b|CPU→GPU|Device→host',
    'compiler': r'\b(?:RMO|MO|MAP|MOGG|MGP|MEF|LegalizeRMOOps|MOToMAP|MAPToMOGG|MOGGToMGP|EmitMojo|JitCompileKernels|DynamicMemoryPlanning|ExecInvariantCodeMotion|ConformCallOperands|OutlineRoutines|ConcatInPlace|SimpleBufferReuse|LoopInvariantViewMotion|AllocateAccumulatingBuffers|FuseKernels|MarkStableTensors)\b|rmo\.matmul|mo\.matmul|rewriter\.replaceAllUsesWith',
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
    """Source tokens: [[alias|literal source needle|reader-facing label]]."""
    held = {}

    def link(match):
        alias, needle, label = match.groups()
        ref = resolve(sources, alias, html.unescape(needle))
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
    if sources is None:
        sources = load_sources()
    if md is None:
        from build import md
    originals = imported_sources(sources, md)
    raw = (HERE / 'full_call_stack.md').read_text()
    sections = dict(re.findall(r'<!-- section:([\w-]+) -->\n(.*?)(?=<!-- section:|\Z)', raw, re.S))
    assert set(sections) == {'intro', 'objects', 'setup', 'compiler', 'runtime', 'host-result', 'references'} | {f'stage-{i:02}' for i in range(23)}
    rendered = {key: render_notes(value, sources, md) for key, value in sections.items()}
    nav = ''.join(f'<a href="#stage-{i:02}">{i:02} · {html.escape(title)}</a>'
                  for i, (title, _, _) in enumerate(STAGES))
    body = rendered['intro'] + '<nav class="stage-map" aria-label="All architecture stages">' + nav + '</nav>'
    for key, title in [('objects', 'O · Llama objects · self · weight dictionaries · graph structure'),
                       ('setup', 'S · Setup, model objects and weight ownership'),
                       ('compiler', 'C · Compilation · RMO → MO → MAP → MOGG → MGP → Mojo / MEF'),
                       ('runtime', 'R · Host execution · AsyncRT → MEF → DeviceContext → GPU')]:
        body += f'<details class="chapter" id="{key}"><summary>{title}</summary><div class="content">{rendered[key]}</div></details>'
    inventory = []
    for i, (title, slug, ident) in enumerate(STAGES):
        original = originals[slug]
        digest = hashlib.sha256(plaintext(original).encode()).hexdigest()
        copy = import_section(original, f'kernels/{slug}.html', f's{i:02}-')
        assert plaintext(copy) == plaintext(original), (slug, 'import changed text')
        entry = {'stage': i, 'page': slug + '.html', 'section': ident,
                 'text_sha256': digest, 'chars': len(plaintext(original))}
        if slug in PRESERVED:
            entry['snapshot'] = f'full_call_stack_preserved/{slug}.html'
        inventory.append(entry)
        context = rendered[f'stage-{i:02}']
        label = 'Preserved 00 call tree' if ident != 'implementation' else 'Preserved source-order walkthrough'
        original_href = f'kernels/{slug}.html' + ('' if slug in PRESERVED else '#' + ident)
        body += (f'<details class="chapter stage" id="stage-{i:02}"><summary>{i:02} · {html.escape(title)}</summary>'
                 f'<div class="content">{context}<p class="provenance">SOURCE · {label} from '
                 f'<a href="{original_href}" target="_blank" rel="noopener">{slug}.html ↗</a>.</p>'
                 f'<div class="preserved" data-origin="{slug}" data-text-sha256="{digest}">{copy}</div>'
                 '<p class="back"><a href="#all-stages">↑ All stages</a> · <a href="#compiler">Compiler detail</a> · '
                 '<a href="#runtime">Host/device handoff</a></p></div></details>')
    for key, title in [('host-result', 'H · Final device output → tracked host copy → response text'),
                       ('references', 'Sources · technical PDFs and implementation boundaries')]:
        body += f'<details class="chapter" id="{key}"><summary>{title}</summary><div class="content">{rendered[key]}</div></details>'
    page = ('<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="dark light">'
            '<title>Llama 2 7B · All stages · Full call stack</title><link rel="stylesheet" href="full_call_stack.css">'
            '<script defer src="full_call_stack.js"></script></head><body>'
            '<a class="skip" href="#all-stages">Skip to call stacks</a><header class="toolbar">'
            '<a href="architecture.html">← Architecture</a><a href="#objects">Objects / graph</a><a href="#compiler">Compiler</a><a href="#runtime">AsyncRT</a>'
            '<a href="#host-result">Host result</a><button type="button" id="open-all">Expand all</button>'
            '<button type="button" id="close-all">Collapse all</button><label>Theme <select id="theme-select">'
            '<option value="dark">Dark</option><option value="light">Light</option><option value="codex">Codex</option>'
            '</select></label></header><main id="all-stages"><p class="eyebrow">SOURCE · one device · Llama 2 7B</p>'
            '<h1>All stages · full call stack</h1>' + body + '</main></body></html>')
    assert len(page.encode()) < 2 * 1024 * 1024, 'Keep the complete static book under 2 MiB'
    (OUT / 'full_call_stack.html').write_text(page)
    for ext in ['css', 'js']:
        shutil.copyfile(HERE / f'full_call_stack.{ext}', OUT / f'full_call_stack.{ext}')
    (OUT / 'full_call_stack_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(f'Built full_call_stack.html: {len(page.encode()):,} bytes; all {len(STAGES)} stages.')


if __name__ == '__main__':
    build_page()
