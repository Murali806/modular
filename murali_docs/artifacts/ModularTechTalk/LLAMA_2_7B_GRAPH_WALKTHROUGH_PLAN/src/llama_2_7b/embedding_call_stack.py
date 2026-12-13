"""Combine the embedding explanations into one linked, portable call tree."""
import html
import re
from pathlib import Path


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


def build_body(md):
    """Keep the complete tree in a single code block with section links."""
    text = Path(__file__).with_suffix('.md').read_text()
    markers = set(re.findall(r'\[\[([0-9.]+)\]\]', text))
    assert markers == set(SECTIONS), ('combined embedding coverage', markers)

    def link(match):
        number = match[1]
        fragment, title = SECTIONS[number]
        return (f'<a href="embedding.html#{fragment}" '
                f'title="{html.escape(number + " · " + title, quote=True)}">'
                f'[{number}]</a>')

    body = re.sub(r'\[\[([0-9.]+)\]\]', link, md(text))
    return '<article class="embedding-qna-body" id="embedding-call-stack-body">' + body + '</article>'


def cell():
    """Place the complete shared article before section 01."""
    return '''<details class="embedding-qna" id="embedding-call-stack" open>
<summary>0.0 · Full combined call stack</summary>
<p class="embedding-qna-body"><a href="embedding_call_stack.html">Open the full combined tree in a separate page ↗</a></p>
<div id="embedding-call-stack-content"></div>
<noscript><p class="embedding-qna-body">Use the link above to read the complete combined tree without JavaScript.</p></noscript>
<script src="embedding_call_stack_content.js"></script>
</details>'''
