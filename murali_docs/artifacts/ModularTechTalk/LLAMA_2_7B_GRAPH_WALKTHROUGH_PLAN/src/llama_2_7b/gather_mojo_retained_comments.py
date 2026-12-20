"""Keep the reader's requested explanation cells without rewriting its code."""

from html.parser import HTMLParser
import re

from gather_file_walkthrough import source_link


# Keep IDs stable: other pages and lazy-loaded notes link to these anchors.
RETAINED_IDS = frozenset({
    'comment-body-mojo-closures',   # gather callback signature: closures/ABI
    'comment-body-mojo-12',         # gather callback signature: API explanation
    'comment-body-mojo-16',         # CPU error_index slot after pointer setup
    'comment-body-mojo-row-copy',   # first simd_width/alignment note
    'comment-body-mojo-elementwise',  # second simd_width/alignment note
    'comment-body-mojo-caller',     # full caller/dispatch/enqueue tree
    'comment-body-mojo-17',         # wrapper forwarding and canonicalization
    'comment-body-mojo-18',         # scalar/vector elementwise selection
    'comment-body-mojo-19',         # final CPU bounds-error report
    'comment-body-mojo-6',          # opening coordinate-worker walkthrough
})


class _ReaderRanges(HTMLParser):
    """Locate removable elements; all surviving HTML remains byte-for-byte."""

    def __init__(self, page):
        super().__init__(convert_charrefs=False)
        self.page = page
        self.starts = [0]
        for line in page.splitlines(keepends=True):
            self.starts.append(self.starts[-1] + len(line))
        self.stack = []
        self.removals = []
        self.comments = set()
        self.first_code_end = None
        self.feed(page)

    def absolute_offset(self):
        line, column = self.getpos()
        return self.starts[line - 1] + column

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        parent_kernel = self.stack[-1]['kernel'] if self.stack else False
        kernel = parent_kernel or attrs.get('id') == 'mojo-gather-kernel'
        classes = attrs.get('class', '').split()
        remove = False
        if kernel and 'comment-body' in classes:
            self.comments.add(attrs['id'])
            remove = attrs['id'] not in RETAINED_IDS
        if kernel and 'comment-toggle' in classes:
            remove = attrs['aria-controls'] not in RETAINED_IDS
        if tag == 'script' and attrs.get('src') == 'gather_mojo_overview.js':
            remove = True  # its overview cell was removed
        if tag == 'code' and self.first_code_end is None:
            self.first_code_end = self.absolute_offset() + len(self.get_starttag_text())
        if tag not in {'meta', 'link', 'br', 'hr', 'input', 'img', 'source', 'wbr'}:
            self.stack.append(dict(tag=tag, start=self.absolute_offset(), kernel=kernel,
                                   remove=remove, comment='comment-body' in classes))

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1]['tag'] == tag, tag
        node = self.stack.pop()
        if node['remove']:
            end = self.page.index('>', self.absolute_offset()) + 1
            if node['comment']:
                # Remove cell-only blank lines as well as the cell itself.
                while end < len(self.page) and self.page[end] == '\n':
                    end += 1
            self.removals.append((node['start'], end))


def curate_reader(page, sources):
    """Add the Python file path and retain only the selected third-block cells."""
    parsed = _ReaderRanges(page)
    # Older readers may not contain the newer signature/SIMD notes yet.
    # Filtering must never invent a missing note or change a surviving one.
    assert 'comment-body-mojo-caller' in parsed.comments
    assert parsed.first_code_end is not None
    for start, end in sorted(parsed.removals, reverse=True):
        page = page[:start] + page[end:]
    if 'id="gather-python-file"' not in page:
        title = source_link(sources, 'graph_gather', 1, sources['graph_gather']['path'])
        label = '<small id="gather-python-file"># ' + title + '</small>\n\n'
        # The first code block precedes every removal, so its offset is stable.
        page = page[:parsed.first_code_end] + label + page[parsed.first_code_end:]
    assert not re.search(r'aria-controls=["\']?comment-body-mojo-(?:1|2|3|4|5|11|13|14|15|20|21)(?:["\'\s>])', page)
    return page
