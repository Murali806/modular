"""Build the offline Puzzle 16 manual-tiling animation from pinned sources."""

import hashlib
import html
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[2]
OUT = PLAN / "link_htmls/driver_hardware/nvidia"
SOURCES = HERE / "puzzle_16_sources"
sys.path.insert(0, str(PLAN / "src/llama_2_7b"))
from gather_mojo_kernel import highlighted_mojo  # noqa: E402


def matrix(name, values, *, small=False, output=False, final=False, threads=False):
    n = len(values)
    classes = "matrix" + (" small-matrix" if small else "")
    classes += " final-matrix" if final else ""
    classes += " thread-matrix" if threads else ""
    result = [f'<table class="{classes}" id="{name}" aria-label="{name.replace("-", " ")}">']
    result.append('<thead><tr><th scope="col" aria-label="row and column"></th>')
    result.extend(f'<th scope="col">{c}</th>' for c in range(n))
    result.append('</tr></thead><tbody>')
    for r, row in enumerate(values):
        result.append(f'<tr><th scope="row">{r}</th>')
        for c, value in enumerate(row):
            borders = ("tile-left " if c % 3 == 0 else "")
            borders += "tile-top " if r % 3 == 0 else ""
            text = str(value) if value is not None else "·"
            if output:
                text = (f'<button type="button" data-output-row="{r}" data-output-col="{c}" '
                        f'aria-label="Follow C[{r},{c}], not stored yet">{text}</button>')
            if threads:
                text = (
                    f'<button type="button" class="thread-card" data-thread-row="{r}" '
                    f'data-thread-col="{c}" aria-label="Follow thread ({r},{c})" aria-pressed="false">'
                    f'<span class="thread-name">Thread ({r},{c})</span>'
                    f'<span class="thread-output">C[{r},{c}] · pending</span>'
                    f'<span class="thread-address"><span class="math-a">A[{r},k]</span> × '
                    f'<span class="math-b">B[k,{c}]</span></span>'
                    '<span class="thread-factors">Wait for the tiles</span>'
                    '<span class="thread-sum">acc = 0</span></button>'
                )
            result.append(f'<td data-row="{r}" data-col="{c}" class="{borders.strip()}">{text}</td>')
        result.append('</tr>')
    result.append('</tbody></table>')
    return ''.join(result)


def source_lines(lines, first, last, *, prefix="manual"):
    return ''.join(
        f'<span class="source-line{" blank-line" if not line else ""}" '
        f'id="{prefix}-line-{number}" data-line="{number}">'
        + highlighted_mojo(line) + '\n</span>'
        for number, line in enumerate(lines[first - 1:last], first)
    )


def build(out=OUT):
    out = Path(out)
    provenance = json.loads((SOURCES / "provenance.json").read_text())
    source_bytes = (SOURCES / "p16.mojo.txt").read_bytes()
    assert hashlib.sha256(source_bytes).hexdigest() == provenance["source_sha256"]
    lines = source_bytes.decode().splitlines()
    first, last = provenance["manual_first_line"], provenance["manual_last_line"]
    assert lines[first - 1].startswith("def matmul_tiled[")
    assert lines[last - 1].strip() == "output[tiled_row, tiled_col] = acc"
    pinned = ("https://github.com/modular/mojo-gpu-puzzles/blob/"
              + provenance["revision"] + "/solutions/p16/p16.mojo")
    a = [[9 * r + c for c in range(9)] for r in range(9)]
    b = [[2 * value for value in row] for row in a]
    c = [[sum(a[r][k] * b[k][col] for k in range(9))
          for col in range(9)] for r in range(9)]
    blank9 = [[None] * 9 for _ in range(9)]
    blank3 = [[None] * 3 for _ in range(3)]
    zero3 = [[0] * 3 for _ in range(3)]
    partials = [[[sum(a[r][k] * b[k][col] for k in range(t * 3, t * 3 + 3))
                  for col in range(3)] for r in range(3)] for t in range(3)]
    assert c[0][0] == 3672 and c[8][8] == 61272
    terms = ''.join(
        f'<tr data-k="{k}" class="future"><td>{k // 3}</td><td>{k}</td>'
        f'<td>{a[0][k]}</td><td>{b[k][0]}</td><td>{a[0][k] * b[k][0]}</td><td>·</td></tr>'
        for k in range(9)
    )
    context = []
    for title, lo, hi in (("Puzzle constants", 24, 30),
                          ("Tiled launch dimensions and layout", 100, 104),
                          ("Your exact input values", 257, 265),
                          ("Manual-tiling launch", 297, 310)):
        context.append(f'<p><strong>{title}</strong> · <a href="{pinned}#L{lo}-L{hi}">source lines {lo}–{hi}</a></p>')
        context.append('<pre><code class="unified-source">'
                       + highlighted_mojo('\n'.join(lines[lo - 1:hi])) + '</code></pre>')
    replacements = {
        "TILE_VIEW": (HERE / "puzzle_16_tile_view.html").read_text(),
        "PINNED_URL": pinned,
        "REVISION_SHORT": provenance["revision"][:12],
        "OPTIONS_9": ''.join(f'<option value="{i}">{i}</option>' for i in range(9)),
        "MATRIX_A": matrix("global-a", a),
        "MATRIX_B": matrix("global-b", b),
        "MATRIX_C": matrix("global-c", blank9, output=True),
        "SHARED_A": matrix("shared-a", blank3, small=True),
        "SHARED_B": matrix("shared-b", blank3, small=True),
        "ACCUMULATORS": matrix("accumulators", zero3, small=True),
        "PRODUCTS": matrix("products", blank3, small=True, threads=True),
        "THREAD_LOOP_ROWS": ''.join(
            f'<tr data-loop-k="{k}"><th scope="row">k = {k}</th>'
            '<td class="loop-pair">· × ·</td><td class="loop-sum">waiting</td></tr>'
            for k in range(3)
        ),
        "TERM_ROWS": terms,
        "FINAL_MATRIX": matrix("complete-c", c, final=True),
        "STATIC_PARTIALS": ''.join(
            '<figure class="matrix-card"><figcaption><strong>Input tile '
            + str(i) + ' contribution</strong></figcaption>'
            + matrix(f"complete-partial-{i}", part, small=True) + '</figure>'
            for i, part in enumerate(partials)
        ),
        "MANUAL_SOURCE": source_lines(lines, first, last),
        "TILE_ACC_SOURCE": source_lines(lines, 134, 161, prefix="tile-acc"),
        "TILE_THREAD_SOURCE": source_lines(lines, 134, 161, prefix="tile-thread"),
        "SOURCE_CONTEXT": ''.join(context),
        "REFERENCE_JSON": json.dumps({"A": a, "B": b, "C": c}, separators=(',', ':')),
    }
    for i in range(3):
        replacements[f"PARTIAL_{i}"] = matrix(f"partial-{i}", blank3, small=True)
        replacements[f"TILE_PARTIAL_{i}"] = matrix(f"tile-partial-{i}", blank3, small=True)
    replacements.update({
        "TILE_SOURCE_A": matrix("tile-source-a", a),
        "TILE_SOURCE_B": matrix("tile-source-b", b),
        "TILE_SHARED_A": matrix("tile-shared-a", blank3, small=True),
        "TILE_SHARED_B": matrix("tile-shared-b", blank3, small=True),
        "TILE_SUMS": matrix("tile-sums", zero3, small=True),
        "TILE_OUTPUT": matrix("tile-output", blank9),
        "TILE_PATH_ACC": matrix("tile-path-acc", zero3, small=True),
        "TILE_PATH_OUTPUT": matrix("tile-path-output", blank9),
        "TILE_BLOCK_OPTIONS": ''.join(
            f'<option value="{i}">Block {i} · row {i // 3}, column {i % 3}</option>'
            for i in range(9)
        ),
        "TILE_BLOCK_MAP": ''.join(
            f'<button type="button" data-tile-block="{i}" aria-pressed="false">'
            f'<strong>Block {i}</strong><span>rows {i // 3 * 3}–{i // 3 * 3 + 2}</span>'
            f'<span>cols {i % 3 * 3}–{i % 3 * 3 + 2}</span></button>' for i in range(9)
        ),
        "TILE_THREADS": ''.join(
            f'<button type="button" class="tile-thread" data-tile-thread="{i}" aria-pressed="false">'
            f'<strong class="tile-thread-name">Thread {i} · ({i // 3},{i % 3})</strong>'
            f'<span class="tile-thread-owner">C[{i // 3},{i % 3}] · pending</span>'
            '<span class="tile-thread-action">Wait for both shared tiles</span>'
            '<span class="tile-thread-terms"></span>'
            '<span class="tile-thread-acc">acc = 0</span></button>' for i in range(9)
        ),
    })
    page = (HERE / "puzzle_16_manual_tiling.html").read_text()
    for key, value in replacements.items():
        page = page.replace(f"@@{key}@@", value)
    assert "@@" not in page
    assert len(page.encode()) < 130 * 1024
    out.mkdir(parents=True, exist_ok=True)
    (out / "puzzle_16_manual_tiling.html").write_text(page)
    for asset in ("puzzle_16_manual_tiling.css", "puzzle_16_manual_tiling.js",
                  "puzzle_16_manual_tiling_model.js", "puzzle_16_tile_view.js"):
        shutil.copyfile(HERE / asset, out / asset)
    snapshot = out / "puzzle_16_sources"
    snapshot.mkdir(exist_ok=True)
    for name in ("p16.mojo.txt", "LICENSE.txt", "provenance.json"):
        shutil.copyfile(SOURCES / name, snapshot / name)
    print(f"Built {out / 'puzzle_16_manual_tiling.html'} ({len(page.encode()):,} bytes)")


if __name__ == "__main__":
    build()
