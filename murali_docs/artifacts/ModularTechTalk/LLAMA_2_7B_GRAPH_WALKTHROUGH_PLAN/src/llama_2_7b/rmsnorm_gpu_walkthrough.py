"""A sequential RMSNorm GPU lesson with exact, source-linked excerpts."""

import html
import re
import textwrap

from catalog import HERE
from gather_mojo_kernel import highlighted_mojo


# Inclusive line anchors; an optional fourth item scopes repeated source lines.
SNIPPETS = {
    "block-entry": ("llama_row_gpu", "    def __call__(self):",
                    "                self.body[Self.params](row_coords, ctx)"),
    "square": ("reg_rowwise_normalization", "        def square[",
               "            return tile_accum * tile_accum"),
    "state-zero": ("llama_monoids", "        self.acc = SIMD[Self.dtype, Self.W](0)",
                   "        self.acc = SIMD[Self.dtype, Self.W](0)"),
    "cached-accumulate": ("llama_rowwise", "                    state.accumulate[Self.accum, Self._W](",
                          "                    )", "        var state = M()"),
    "sum-accumulate": ("llama_monoids", "        self.acc += Self.pad[",
                       "        ](val)", "struct ReduceSum["),
    "block-join": ("llama_row_gpu", "        # Block tier: collapse to width-1, block-join the small scalar (register",
                   "        state = State(s)"),
    "inv-rms": ("reg_rowwise_normalization", "        var inv_rms = rsqrt(", "        )"),
    "gamma-load": ("reg_rowwise_normalization", "            var col = Int(idx.coord[reduce_dim])",
                   "            var normed = tile.cast[accum]() * inv_rms.slice[width]()"),
    "bounds": ("llama_row_gpu", "        comptime BLOCK_SPAN = ctx.BLOCK_SIZE * ctx.simd_width",
               "                        tile_fn[1](state, coords)", "    mut state: State,"),
    "phase-control": ("llama_rowwise", "            var i = self._reduce_index",
                      "            var partial = M()"),
    "split-callback": ("llama_rowwise", "            def splitk_reduce_tile[", "                )"),
    "split-traverse-store": ("llama_rowwise", "                _gpu_reduce(",
                             "                _pointwise_splitk_store_partial(partial, self.ctx, i)",
                             "            def splitk_reduce_tile["),
    "partial-store": ("llama_row_gpu", "def _pointwise_splitk_store_partial[", "        ] = s"),
    "partial-combine": ("llama_row_gpu", "def _pointwise_splitk_combine[", "    return State(local)"),
}


def excerpt(sources, key):
    """Copy an exact source span and remove only shared indentation."""
    alias, first, last, *scope = SNIPPETS[key]
    lines = sources[alias]["text"].splitlines()
    start_at = lines.index(scope[0]) if scope else 0
    start = lines.index(first, start_at)
    end = lines.index(last, start)
    return alias, start + 1, textwrap.dedent("\n".join(lines[start:end + 1])) + "\n"


def render(sources, source_link, md):
    text = (HERE / "rmsnorm_gpu_walkthrough.md").read_text()
    pattern = r"<!-- rms-topic:([a-z-]+)\|([^\n]+) -->\n(.*?)(?=<!-- rms-topic:|\Z)"
    topics = re.findall(pattern, text, re.S)
    assert len(topics) == 9, "The guided lesson must retain its nine steps"

    def render_text(raw):
        held = {}

        def hold(value):
            token = f"RMSWALKREF{len(held)}END"
            held[token] = value
            return token

        def snippet(match):
            key = match[1]
            alias, line, code = excerpt(sources, key)
            path = html.escape(sources[alias]["path"])
            link = f'<a href="../sources.html?file={alias}&amp;line={line}" title="{path}:{line}">{path}:{line}</a>'
            return hold(
                f'<p class="rms-snippet-source">SOURCE excerpt · {link}</p>'
                f'<pre class="rms-teaching-code" tabindex="0" data-snippet="{key}">'
                f'<code class="language-mojo">{highlighted_mojo(code)}</code></pre>'
            )

        raw = re.sub(r"\[\[snippet:([a-z-]+)\]\]", snippet, raw)
        raw = re.sub(r"\[\[([a-z-]+)\|([^\n]+?)\]\]",
                     lambda match: hold(source_link(match[1], match[2])), raw)
        result = md(raw)
        result = re.sub(
            r"<code>([^<]*?)</code>",
            lambda match: '<code class="py-variable">'
            + highlighted_mojo(html.unescape(match[1])) + '</code>', result,
        )
        for token, value in held.items():
            if value.startswith('<p class="rms-snippet-source">'):
                result = result.replace(f"<p>{token}</p>", value)
            else:
                result = result.replace(token, value)
        result = re.sub(r"(<table>.*?</table>)", r'<div class="table-scroll">\1</div>', result, flags=re.S)
        assert "RMSWALKREF" not in result and "[[snippet:" not in result
        return result

    intro = text.split("<!-- rms-topic:", 1)[0]
    content = '<div class="rms-walk-intro">' + render_text(intro) + '</div>'
    for index, (slug, title, body) in enumerate(topics, 1):
        content += (
            f'<details class="rms-kernel-topic" id="rms-kernel-{slug}">'
            f'<summary>04.1.{index} · {html.escape(title)}</summary>'
            '<div class="rms-walk-content">' + render_text(body)
        )
        if index < len(topics):
            next_slug, next_title, _ = topics[index]
            content += (
                f'<p class="rms-walk-next"><a href="#rms-kernel-{next_slug}">'
                f'Next · 04.1.{index + 1} · {html.escape(next_title)} →</a></p>'
            )
        content += '</div></details>'
    return (
        '<details class="rms-map-cell rms-source-cell" id="rmsnorm-gpu-walkthrough">'
        '<summary>04.1 · One RMSNorm kernel, step by step · threads, tiles and phases</summary>'
        + content + '</details>'
    )
