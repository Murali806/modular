"""Small offline assets for comments that expand inline in the gather reader."""

import html
import json
import re


def externalize_comment(folder, page, *, marker, cell_id, filename, title, summary):
    """Display the full combined note inline while keeping every file small.

    A normal local script works under file:// without fetch/CORS or a server.
    The complete static HTML companion preserves access without JavaScript.
    Both forms use the exact same already-escaped/highlighted comment content.
    """
    companion_class = 'enqueue-answer'
    if marker is None:
        # Existing comment cells use phrasing tags for highlighting, with no
        # nested spans. Retain their source link, whitespace and color class.
        pattern = (r'(<span class="comment-body ([^"]+)" id='
                   + re.escape(cell_id) + r' data-expanded=false>)(.*?)</span>')
        matches = list(re.finditer(pattern, page, re.S))
        assert len(matches) == 1, cell_id
        match = matches[0]
        companion_class, full_note = match[2], match[3]
        assert '<span' not in full_note, cell_id
        before, after = page[:match.start(3)], page[match.end(3):]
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
    page = before + fallback + after
    controls = '<script src="gather_mojo_comments.js"></script>'
    assert page.count(controls) == 1
    return page.replace(controls, f'<script src="{filename}.js"></script>\n' + controls)
