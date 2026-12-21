"""Small offline assets for comments that expand inline in the gather reader."""

import html
from html.parser import HTMLParser
import json
import re


class _CommentRange(HTMLParser):
    """Locate a cell's contents, including nested source anchors and marks."""

    def __init__(self, page, cell_id):
        super().__init__(convert_charrefs=False)
        self.page, self.cell_id = page, cell_id
        self.starts = [0]
        for line in page.splitlines(keepends=True):
            self.starts.append(self.starts[-1] + len(line))
        self.depth = 0
        self.matches = []
        self.feed(page)

    def absolute_offset(self):
        line, column = self.getpos()
        return self.starts[line - 1] + column

    def handle_starttag(self, tag, attrs):
        if tag != 'span':
            return
        if self.depth:
            self.depth += 1
            return
        attrs = dict(attrs)
        if attrs.get('id') == self.cell_id:
            self.depth = 1
            self.start = self.absolute_offset() + len(self.get_starttag_text())
            self.css = attrs['class'].replace('comment-body', '').strip()

    def handle_endtag(self, tag):
        if tag == 'span' and self.depth:
            self.depth -= 1
            if not self.depth:
                self.matches.append((self.start, self.absolute_offset(), self.css))


def externalize_comment(folder, page, *, marker, cell_id, filename, title, summary):
    """Display the full combined note inline while keeping every file small.

    A normal local script works under file:// without fetch/CORS or a server.
    The complete static HTML companion preserves access without JavaScript.
    Both forms use the exact same already-escaped/highlighted comment content.
    """
    companion_class = 'enqueue-answer'
    if marker is None:
        # Preserve raw HTML, including anchors nested in the Python startup note.
        matches = _CommentRange(page, cell_id).matches
        assert len(matches) == 1, cell_id
        start, end, companion_class = matches[0]
        full_note = page[start:end]
        before, after = page[:start], page[end:]
    else:
        start_marker, end_marker = f'# {marker}START\n', f'\n# {marker}END'
        assert page.count(start_marker) == page.count(end_marker) == 1
        before, note = page.split(start_marker, 1)
        content, after = note.split(end_marker, 1)
        assert f'id={cell_id} ' in before.rsplit('<span class="comment-body ', 1)[-1]
        full_note = "# ''''\n" + content + "\n# ''''"
    script = (
        '(function () {\n'
        f'  const cell = document.getElementById({json.dumps(cell_id)});\n'
        f'  if (cell) cell.innerHTML = {json.dumps(full_note, ensure_ascii=False)};\n'
        '})();\n'
    )
    companion = (
        '<!doctype html>\n<html lang=en data-theme=dark><head><meta charset=utf-8>\n'
        '<meta name=viewport content="width=device-width,initial-scale=1">\n'
        '<meta name=color-scheme content="light dark">\n'
        f'<title>{html.escape(title)}</title>\n'
        '<script src="gather_mojo_theme.js"></script>\n'
        '<link rel=stylesheet href="gather_mojo_basics.css">\n'
        '</head><body><main><pre class="mojo-source unified-source">'
        f'<code class=language-mojo><span class={companion_class} id={cell_id}>'
        + full_note + '</span></code></pre></main></body></html>\n'
    )
    for suffix, text in [('js', script), ('html', companion)]:
        assert len(text.encode()) < 100 * 1024, (filename, suffix)
        (folder / f'{filename}.{suffix}').write_text(text)
    fallback = (
        f'# {html.escape(summary)}\n'
        f'# <a href="{filename}.html#{cell_id}">Open the complete explanation</a> '
        '(also available without JavaScript).'
    )
    # Preserve incoming fragment targets even before the local script loads.
    anchors = re.findall(r'<span class=["\']?source-anchor\b[^>]*></span>', full_note)
    fallback = ''.join(anchors) + fallback
    page = before + fallback + after
    controls = '<script src="gather_mojo_comments.js"></script>'
    assert page.count(controls) == 1
    return page.replace(controls, f'<script src="{filename}.js"></script>\n' + controls)
