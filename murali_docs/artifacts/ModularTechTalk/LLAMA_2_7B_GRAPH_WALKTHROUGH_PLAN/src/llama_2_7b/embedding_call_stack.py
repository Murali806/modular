"""Combine the embedding explanations into one linked, portable call tree."""
import html
import json
import re
from pathlib import Path

from catalog import resolve
from embedding_call_stack_sources import LEAF_SOURCES, PARENT_SOURCES, REFERENCES


SECTIONS = {
    '01': ('step-1', 'Resolve embedding weight'),
    '01.1': ('embedding-vocabulary', 'Vocabulary and trained E'),
    '01.2': ('embedding-disk', 'Checkpoint files and download'),
    '01.3': ('embedding-host', 'Host values and loader callers'),
    '01.4': ('embedding-constructor', 'Weight construction and fields'),
    '01.5': ('embedding-bind', 'Module construction and buffer association'),
    '01.6': ('embedding-graph', 'Symbolic inputs and graph recording'),
    '01.7': ('embedding-compiler', 'Compiler passes and weight lifetime'),
    '01.8': ('embedding-gpu', 'Exact host-to-GPU transfer'),
    '01.9': ('embedding-reuse', 'Execution, reuse and ownership'),
    '02': ('step-2', 'Emit gather'),
    '02.1': ('embedding-gather-cell', 'Gather compiler and execution detail'),
    '03': ('step-3', 'Registered implementation'),
    '04': ('step-4', 'Read and write selected channels'),
    '05': ('step-5', 'Encoded embedding branch'),
}


def leaf_source_specs(text, sources):
    """Resolve reviewed anchors for every structural leaf; fail on coverage drift."""
    tree = re.search(r'```text\n([\s\S]*?)\n```', text)[1]
    lines = tree.splitlines()
    nodes = [(i, match) for i, line in enumerate(lines)
             if (match := re.search(r'[├└]─ (.+)', line))]
    leaves = [(i, match) for n, (i, match) in enumerate(nodes)
              if n + 1 == len(nodes) or nodes[n + 1][1].start() <= match.start()]
    labels = {match[1] for _, match in leaves}
    assert labels == set(LEAF_SOURCES), ('leaf source coverage', labels ^ set(LEAF_SOURCES))
    refs = {}
    for i, match in leaves:
        alias, needle, *occurrence = REFERENCES[LEAF_SOURCES[match[1]]]
        refs[i] = resolve(sources, alias, needle, *(occurrence or [1]))
    return lines, refs


def node_source_specs(text, sources):
    """Resolve both parent call sites and leaves, preserving their tree order."""
    lines, leaves = leaf_source_specs(text, sources)
    nodes = [(i, match) for i, line in enumerate(lines)
             if (match := re.search(r'[├└]─ (.+)', line))]
    parents = {match[1] for i, match in nodes if i not in leaves}
    assert parents == set(PARENT_SOURCES), ('parent source coverage', parents ^ set(PARENT_SOURCES))
    refs = {}
    for i, match in nodes:
        if i in leaves:
            refs[i] = leaves[i]
        else:
            alias, needle, *occurrence = REFERENCES[PARENT_SOURCES[match[1]]]
            refs[i] = resolve(sources, alias, needle, *(occurrence or [1]))
    return lines, refs


def build_body(sources, md):
    """Keep the unchanged tree text with source links on all parent and leaf nodes."""
    text = Path(__file__).with_suffix('.md').read_text()
    markers = set(re.findall(r'\[\[([0-9.]+)\]\]', text))
    assert markers == set(SECTIONS), ('combined embedding coverage', markers)

    def link(match):
        number = match[1]
        fragment, _ = SECTIONS[number]
        return f'<a href="embedding.html#{fragment}">[{number}]</a>'

    lines, refs = node_source_specs(text, sources)
    rendered = []
    for i, line in enumerate(lines):
        if i not in refs:
            rendered.append(html.escape(line, quote=False))
            continue
        match = re.search(r'[├└]─ (.+)', line)
        prefix, label = line[:match.start(1)], match[1]
        # Keep numbered section links outside the source anchor: no nested anchors.
        marker = re.search(r'\[\[([0-9.]+)\]\]', label)
        end = marker.start() if marker else len(label)
        source_text = label[:end].rstrip()
        remainder = label[len(source_text):]
        ref = refs[i]
        # The catalog aliases contain only letters, digits and underscores;
        # &line= is not an HTML character reference. Compact native hrefs keep
        # every node linked without exceeding the file-size limit.
        rendered.append(html.escape(prefix, quote=False)
                        + f'<a href="../sources.html?file={ref["file"]}&line={ref["line"]}">'
                        + html.escape(source_text, quote=False) + '</a>'
                        + html.escape(remainder, quote=False))
    body = md(text)
    body = re.sub(r'<pre><code class="language-text">[\s\S]*?</code></pre>',
                  lambda _: '<pre><code class="language-text">'
                  + '\n'.join(rendered) + '\n</code></pre>', body, count=1)
    body = re.sub(r'\[\[([0-9.]+)\]\]', link, body)
    body = re.sub(r'\bStep[12]\*',
                  r'<span class="embedding-step-label">\g<0></span>', body)
    # Store section tooltip names once; the reader restores them on both pages.
    titles = '|'.join(number + '=' + title for number, (_, title) in SECTIONS.items())
    return ('<article class="embedding-qna-body" id="embedding-call-stack-body" '
            + 'data-section-titles="' + html.escape(titles, quote=True) + '">'
            + body + '</article>')


def cell():
    """Place the complete shared article before section 01."""
    return '''<details class="embedding-qna" id="embedding-call-stack" open>
<summary>0.0 · Full combined call stack</summary>
<p class="embedding-qna-body"><a href="embedding_call_stack.html">Open the full combined tree in a separate page ↗</a></p>
<div id="embedding-call-stack-content"></div>
<noscript><p class="embedding-qna-body">Use the link above to read the complete combined tree without JavaScript.</p></noscript>
<script src="embedding_call_stack_content.js"></script>
<script src="embedding_call_stack_compile_content.js"></script>
</details>'''


def split_body(body):
    """Keep one visible tree while storing startup and compiler text separately.

    Both static halves are readable without JavaScript. The shared continuation
    appends complete rendered lines before the reader initializes source links.
    """
    match = re.search(r'<pre><code class="language-text">([\s\S]*?)</code></pre>', body)
    lines = match[1].splitlines(keepends=True)
    pivot = next(i for i, line in enumerate(lines) if 'C · COMPILE:' in line)
    first, rest = ''.join(lines[:pivot]), ''.join(lines[pivot:])
    prefix, suffix = body[:match.start(1)], body[match.end(1):]
    payload = json.dumps(rest, ensure_ascii=False).replace('</', '<\\/')
    script = '''/* Generated continuation; keep edits in embedding_call_stack.md. */
(function () {
  'use strict';
  const code = document.querySelector('#embedding-call-stack-body pre code');
  if (code) code.insertAdjacentHTML('beforeend', ''' + payload + ''');
})();
'''
    return prefix + first + suffix, prefix + rest + suffix, script
