"""Render the retained six-point chat answer as an offline embedding Q&A cell."""
import html
import io
import keyword
import re
import tokenize
from pathlib import Path

from catalog import REPO


ANSWER = Path(__file__).with_name("embedding_weight_qna.md")
QUESTION = """In above 4 => __call__ => only during this actual vocabulary with trained vectors is (the wiights from model path is regsitered - correct)?

In 5 => we will start storing the values as and when needed - correct?

can you explain 4 & 5 with real time examples

and then copy paste entire answer (including 1  to 6) here"""

STYLES = """
#embedding-weight-qna{background:#e9edef;border-color:#bfcbd0}
#embedding-weight-qna>summary{background:#e9edef}
.embedding-qna-question,.embedding-qna-body{padding:0 1.2rem 1.2rem;min-width:0}
.embedding-qna-question{padding-bottom:.3rem}
.embedding-qna-question pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
.embedding-qna-body{font-size:1rem;line-height:1.65}
.embedding-qna-body>p{max-width:1100px}
.embedding-qna-body strong{color:inherit}
.embedding-qna-body pre{background:#f2f5f6;color:#18252d;font:13px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre;overflow:auto;max-width:100%}
.embedding-qna-body pre code{font:inherit;white-space:inherit;overflow-wrap:normal}
.embedding-qna-body a.source-link{display:inline;padding:0;border:0;border-radius:0;background:none;font:inherit}
.embedding-qna-table{max-width:100%;overflow-x:auto}
.embedding-qna-table table{display:table;min-width:640px;background:#fff}
.embedding-qna-body .py-keyword{color:#6c49a5}
.embedding-qna-body .py-string{color:#096649}
.embedding-qna-body .py-number{color:#9b5016}
.embedding-qna-body .py-call{color:#245b97}
.embedding-qna-body .py-comment{color:#4d606b}
@media(max-width:650px){.embedding-qna-question,.embedding-qna-body{padding:0 .8rem .8rem}.embedding-qna-body pre{font-size:12px}}
@media print{#embedding-weight-qna>*{display:block}#embedding-weight-qna::details-content{display:block;content-visibility:visible}.embedding-qna-table{overflow:visible}.embedding-qna-table table{min-width:0}.embedding-qna-body pre{white-space:pre-wrap;print-color-adjust:exact}}
"""


def highlighted_python(code):
    """Add color spans without changing a character of the displayed code."""
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    parts, cursor = [], 0
    for i, token in enumerate(tokens):
        if token.type in (tokenize.ENDMARKER, tokenize.ENCODING):
            continue
        start = offsets[token.start[0] - 1] + token.start[1]
        end = offsets[token.end[0] - 1] + token.end[1]
        if end <= start:
            continue
        parts.append(html.escape(code[cursor:start]))
        color = None
        if token.type == tokenize.NAME:
            if keyword.iskeyword(token.string):
                color = "keyword"
            elif i + 1 < len(tokens) and tokens[i + 1].string == "(":
                color = "call"
        elif token.type == tokenize.STRING:
            color = "string"
        elif token.type == tokenize.NUMBER:
            color = "number"
        elif token.type == tokenize.COMMENT:
            color = "comment"
        text = html.escape(code[start:end])
        parts.append(f'<span class="py-{color}">{text}</span>' if color else text)
        cursor = end
    parts.append(html.escape(code[cursor:]))
    return "".join(parts)


def cell(sources, md):
    """Keep the answer wording while adapting source links to offline windows."""
    body = md(ANSWER.read_text())
    body = re.sub(
        r'<pre><code class="language-python">(.*?)</code></pre>',
        lambda match: '<pre><code class="language-python">'
        + highlighted_python(html.unescape(match[1])) + '</code></pre>',
        body, flags=re.S,
    )
    by_path = {row['path']: alias for alias, row in sources.items()}

    def source_link(match):
        target = html.unescape(match[1])
        if not target.startswith(str(REPO) + "/"):
            return match[0]
        path, _, line = target.rpartition(":")
        alias = by_path[str(Path(path).relative_to(REPO))]
        return (f'<a class="source-link" href="../sources.html?file={alias}&amp;line={line}" '
                f'data-source="{alias}" data-line="{line}">{match[2]}</a>')

    body = re.sub(r'<a href="([^"]+)">(.*?)</a>', source_link, body, flags=re.S)
    body = body.replace('<table>', '<div class="embedding-qna-table"><table>')
    body = body.replace('</table>', '</table></div>')
    return ('<details class="embedding-qna" id="embedding-weight-qna" open>'
            '<summary><span>01.1</span> · Q&amp;A: Weight construction, graph registration and trained vectors</summary>'
            '<div class="embedding-qna-question"><b>Question</b><pre>'
            + html.escape(QUESTION) + '</pre></div><div class="embedding-qna-body">'
            + body + '</div></details>')
