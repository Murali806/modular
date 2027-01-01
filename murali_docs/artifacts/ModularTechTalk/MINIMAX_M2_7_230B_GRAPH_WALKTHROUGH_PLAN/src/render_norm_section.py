#!/usr/bin/env python3
"""Render only Stage 02, retaining all other published page bytes."""

import hashlib
import html
import json
import re

from deep_build import BASE, HERE, LINKS, OUT, REV, USED
from kernel_math_sections import (
    EMBEDDING_INPUT_NAMES,
    EMBEDDING_OUTPUT_NAMES,
    EMBEDDING_SNIPPETS,
    NORM_INPUT_NAMES,
    NORM_OUTPUT_NAMES,
    NORM_SNIPPETS,
    animations,
    lesson_cells,
)


def main():
    markdown = (HERE / "kernel_math.md").read_text()
    title, raw = re.search(
        r"^@@ norm-math \| ([^\n]+)\n(.*?)(?=^@@ )", markdown, re.M | re.S
    ).groups()
    page = OUT / "kernel_math_py_mojo.html"
    old = page.read_text()
    start = old.index('<details class="math-section" id="norm-math">')
    end = old.index('<details class="math-section" id="quant-math">', start)
    before, after = old[:start], old[end:]

    # The shared renderer must still produce the published Stage 01 verbatim.
    eraw = re.search(
        r"^@@ embedding-math \| [^\n]+\n(.*?)(?=^@@ )", markdown, re.M | re.S
    )[1]
    frames = animations()
    embedding = lesson_cells(
        eraw, frames["embedding-math"], "embedding-thread", EMBEDDING_SNIPPETS,
        EMBEDDING_INPUT_NAMES, EMBEDDING_OUTPUT_NAMES,
    )
    published_embedding = before.split(
        '<details class="math-section" id="embedding-math">', 1
    )[1].split('</h2></summary>', 1)[1]
    assert embedding + "</details>" == published_embedding

    LINKS.clear()
    USED.clear()
    frames = animations()  # Also register all source links inside watch scenes.
    replacement = (
        '<details class="math-section" id="norm-math"><summary><h2>'
        + html.escape(title) + '</h2></summary>'
        + lesson_cells(raw, frames["norm-math"], "norm-thread", NORM_SNIPPETS,
                       NORM_INPUT_NAMES, NORM_OUTPUT_NAMES)
        + '</details>'
    )

    manifest = BASE / "evidence/deep_source_manifest.json"
    inventory = json.loads(manifest.read_text())
    source_dir = OUT / "deep_sources"
    for alias, (path, source) in USED.items():
        digest = hashlib.sha256(source.encode()).hexdigest()
        if alias in inventory:
            assert inventory[alias]["path"] == path
            assert inventory[alias]["sha256"] == digest, alias
            continue
        inventory[alias] = dict(path=path, lines=len(source.splitlines()),
                                sha256=digest, revision=REV)
        (source_dir / f"{alias}.js").write_text(
            "window.DEEP_SOURCE_TEXT = " + json.dumps(source) + ";\n"
        )
    encoded = json.dumps(inventory, indent=2)
    manifest.write_text(encoded + "\n")
    (source_dir / "manifest.js").write_text(
        "window.DEEP_SOURCE_MANIFEST = " + encoded + ";\n"
    )

    registry = BASE / "evidence/deep_source_links.json"
    entries = json.loads(registry.read_text())
    sources = {}
    for link in LINKS:
        alias = link["alias"]
        assert inventory[alias]["path"] == link["path"]
        if alias not in sources:
            snapshot = (source_dir / f"{alias}.js").read_text()
            source = json.loads(snapshot.removeprefix("window.DEEP_SOURCE_TEXT = ")
                                .strip().removesuffix(";"))
            assert hashlib.sha256(source.encode()).hexdigest() == inventory[alias]["sha256"]
            sources[alias] = source.splitlines()
        assert link["needle"] in sources[alias][link["line"] - 1], link
        if link not in entries:
            entries.append(link)
    registry.write_text(json.dumps(entries, indent=2) + "\n")
    page.write_text(before + replacement + after)
    assert page.read_text().startswith(before)
    assert page.read_text().endswith(after)
    print(f"Stage 02 rendered; {len(LINKS)} source references checked. "
          "Stages 00, 01 and 03–22 retained byte-for-byte.")


if __name__ == "__main__":
    main()
