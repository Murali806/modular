#!/usr/bin/env python3
"""Render only Stage 03, preserving all other published sections byte-for-byte."""

import hashlib
import html
import json
import re

from deep_build import BASE, HERE, LINKS, OUT, REV, USED
from kernel_math_sections import (
    QUANT_INPUT_NAMES, QUANT_OUTPUT_NAMES, QUANT_SNIPPETS, code_color, lesson_cells,
)
from quant_watch import build as build_watch


def main():
    markdown = (HERE / "kernel_math.md").read_text()
    title, raw = re.search(
        r"^@@ quant-math \| ([^\n]+)\n(.*?)(?=^@@ )", markdown, re.M | re.S
    ).groups()
    page = OUT / "kernel_math_py_mojo.html"
    old = page.read_text()
    start = old.index('<details class="math-section" id="quant-math">')
    end = old.index('<details class="math-section" id="qkv-math">', start)
    before, after = old[:start], old[end:]
    LINKS.clear()
    USED.clear()
    replacement = (
        '<details class="math-section" id="quant-math"><summary><h2>'
        + html.escape(title) + '</h2></summary>'
        + lesson_cells(raw, build_watch(code_color, QUANT_INPUT_NAMES, QUANT_OUTPUT_NAMES),
                       "quant-thread", QUANT_SNIPPETS, QUANT_INPUT_NAMES, QUANT_OUTPUT_NAMES)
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

    registry = BASE / "evidence/deep_source_links.json"
    entries = json.loads(registry.read_text())
    snapshots = {}
    for link in LINKS:
        alias = link["alias"]
        if alias not in snapshots:
            snapshot = (source_dir / f"{alias}.js").read_text()
            source = json.loads(snapshot.removeprefix("window.DEEP_SOURCE_TEXT = ")
                                .strip().removesuffix(";"))
            assert hashlib.sha256(source.encode()).hexdigest() == inventory[alias]["sha256"]
            snapshots[alias] = source.splitlines()
        assert link["needle"] in snapshots[alias][link["line"] - 1], link
        if link not in entries:
            entries.append(link)

    encoded = json.dumps(inventory, indent=2)
    manifest.write_text(encoded + "\n")
    (source_dir / "manifest.js").write_text("window.DEEP_SOURCE_MANIFEST = " + encoded + ";\n")
    registry.write_text(json.dumps(entries, indent=2) + "\n")
    page.write_text(before + replacement + after)
    assert page.read_text().startswith(before)
    assert page.read_text().endswith(after)
    print(f"Stage 03 rendered; {len(LINKS)} source references checked. "
          "Stages 00–02 and 04–22 retained byte-for-byte.")


if __name__ == "__main__":
    main()
