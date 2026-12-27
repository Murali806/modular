"""Build the idiomatic Puzzle 16 teaching animation and its offline evidence."""
import hashlib
import json
from pathlib import Path
import shutil

from puzzle_16_manual_tiling import HERE, OUT, SOURCES, matrix, source_lines

REPO = HERE.parents[6]


def build(out=OUT):
    out = Path(out)
    source_bytes = (SOURCES / "p16.mojo.txt").read_bytes()
    provenance = json.loads((SOURCES / "provenance.json").read_text())
    assert hashlib.sha256(source_bytes).hexdigest() == provenance["source_sha256"]
    lines = source_bytes.decode().splitlines()
    assert "load_a_layout = row_major[1, TPB]()" in lines[203]
    assert "out_tile[local_row, local_col]" in lines[235]
    a = [[9*r+c for c in range(9)] for r in range(9)]
    b = [[2*v for v in row] for row in a]
    replacements = {
        "PINNED_URL": "https://github.com/modular/mojo-gpu-puzzles/blob/" + provenance["revision"] + "/solutions/p16/p16.mojo",
        "TILE_THREAD_SOURCE": source_lines(lines, 202, 236),
        "TILE_SOURCE_A": matrix("tile-source-a", a),
        "TILE_SOURCE_B": matrix("tile-source-b", b),
        "TILE_SHARED_A": matrix("tile-shared-a", [[None]*3 for _ in range(3)], small=True),
        "TILE_SHARED_B": matrix("tile-shared-b", [[None]*3 for _ in range(3)], small=True),
        "TILE_PATH_ACC": matrix("tile-path-acc", [[0]*3 for _ in range(3)], small=True),
        "TILE_PATH_OUTPUT": matrix("tile-path-output", [[None]*9 for _ in range(9)]),
        "TILE_BLOCK_OPTIONS": ''.join(f'<option value="{i}">{i} · row {i//3}, col {i%3}</option>' for i in range(9)),
        "TILE_THREADS": ''.join(
            f'<button type="button" class="tile-thread" data-tile-thread="{i}" aria-pressed="false">'
            '<span class="tile-thread-label">'
            f'<strong class="tile-thread-name">T{i} ({i//3},{i%3})</strong>'
            f'<span class="tile-thread-role">{"Copy + math" if i<3 else "Math"}</span>'
            f'<span class="tile-thread-owner">C[{i//3},{i%3}] · pending</span></span>'
            '<span class="tile-thread-action"></span><span class="tile-thread-terms"></span>'
            '<span class="tile-thread-acc">acc = 0</span></button>' for i in range(9)),
    }
    page = (HERE / "puzzle_16_idiomatic_tiling.html").read_text()
    for key, value in replacements.items():
        page = page.replace(f"@@{key}@@", value)
    assert "@@" not in page
    out.mkdir(parents=True, exist_ok=True)
    (out / "puzzle_16_idiomatic_tiling.html").write_text(page)
    for asset in ("puzzle_16_idiomatic_tiling.css", "puzzle_16_idiomatic_tiling.js", "puzzle_16_idiomatic_tiling_model.js"):
        shutil.copyfile(HERE / asset, out / asset)
    # Keep the exact checked helper snippets available beside the pinned puzzle.
    snippets = []
    for name, spans in (("max/kernels/src/layout/tile_io.mojo", [(155,181),(873,881),(1273,1284)]),
                        ("max/kernels/src/layout/tile_tensor.mojo", [(4032,4048),(4069,4079)])):
        contents = (REPO / name).read_text().splitlines()
        for first,last in spans:
            snippets.append(f"SOURCE · {name} · L{first}–{last}\n" + '\n'.join(
                f'{n:4}: {contents[n-1]}'.rstrip() for n in range(first,last+1)))
    helper = '\n\n'.join(snippets) + '\n'
    target = out / "puzzle_16_sources"
    target.mkdir(exist_ok=True)
    (target / "idiomatic_copy_helper.txt").write_text(helper)
    print(f"Built {out / 'puzzle_16_idiomatic_tiling.html'} ({len(page.encode()):,} bytes)")


if __name__ == "__main__":
    build()
