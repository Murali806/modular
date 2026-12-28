"""Complete, offline source files and two views of the QKV reading path."""

import ast
import hashlib
import html
import json
import re

from catalog import HERE, PATHS, REPO, REVISION
from qkv_source_path import ALGORITHM_PATH, EXTRA_FILES, NOTES, PATH


def masked(text, language):
    """Blank strings/comments without changing offsets or line numbers."""
    comments = r"//[^\n]*|/\*[\s\S]*?\*/" if language == "cpp" else r"\#[^\n]*"
    strings = r'R"(?P<delimiter>[^\s()\\]{0,16})\([\s\S]*?\)(?P=delimiter)"|"""[\s\S]*?"""|\x27\x27\x27[\s\S]*?\x27\x27\x27|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27'
    return re.sub(strings + "|" + comments,
                  lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def complete_span(record, declaration, scope=None, occurrence=1):
    """Resolve a whole function/class, retaining decorators and body comments."""
    text = record["text"]
    lines = text.splitlines()
    start_at = next((i for i, line in enumerate(lines) if scope in line), None) if scope else 0
    if start_at is None:
        raise ValueError(f"Missing scope: {record['path']}: {scope}")
    hits = [i for i in range(start_at, len(lines)) if declaration in lines[i]]
    if len(hits) < occurrence:
        raise ValueError(f"Missing declaration: {record['path']}: {declaration} #{occurrence}")
    start = hits[occurrence - 1]
    language = "python" if record["path"].endswith(".py") else "mojo" if record["path"].endswith(".mojo") else "cpp"
    if language == "python":
        node = next((n for n in ast.walk(ast.parse(text))
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.lineno == start + 1), None)
        if node is None:
            raise ValueError(f"Anchor must name a complete Python definition: {declaration}")
        begin = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
        end = node.end_lineno
        indent = len(lines[start]) - len(lines[start].lstrip())
        while end < len(lines) and (not lines[end].strip() or
                (lines[end].lstrip().startswith("#") and len(lines[end]) - len(lines[end].lstrip()) > indent)):
            end += 1
    elif language == "mojo":
        clean = masked(text, language).splitlines()
        indent = len(lines[start]) - len(lines[start].lstrip())
        depth = 0
        header_end = None
        for i in range(start, len(clean)):
            for char in clean[i]:
                if char in "([":
                    depth += 1
                elif char in ")]":
                    depth -= 1
            if depth == 0 and clean[i].rstrip().endswith(":"):
                header_end = i
                break
        if header_end is None:
            raise ValueError(f"Missing Mojo body: {declaration}")
        end = len(lines)
        for i in range(header_end + 1, len(lines)):
            # Strings/docstrings belong to the body even when their text is unindented.
            if clean[i].strip() and len(clean[i]) - len(clean[i].lstrip()) <= indent:
                end = i
                break
        begin = start
        preceding = start - 1
        while preceding >= 0 and lines[preceding].strip():
            if lines[preceding].startswith(" " * indent + "@"):
                begin = preceding
            preceding -= 1
    else:
        clean = masked(text, language)
        offset = sum(len(line) + 1 for line in lines[:start])
        opening = clean.find("{", offset)
        if opening < 0 or ";" in clean[offset:opening]:
            raise ValueError(f"C++ anchor is not a definition: {declaration}")
        depth = 1
        closing = opening + 1
        while depth and closing < len(clean):
            depth += (clean[closing] == "{") - (clean[closing] == "}")
            closing += 1
        if depth:
            raise ValueError(f"Unclosed C++ definition: {declaration}")
        begin, end = start, clean.count("\n", 0, closing) + 1
        # Multi-line return types and template declarations belong to the definition.
        while begin and lines[begin - 1].strip() and not re.search(r"[;{}]|^\s*(?://|#)", lines[begin - 1]):
            begin -= 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    return begin + 1, end


def prepare(sources):
    records = sources | {key: {"path": path, "text": (REPO / path).read_text(), "origin": "repository"}
                         for key, path in EXTRA_FILES.items()}
    nodes, files, aliases = [], [], set()

    def visit(node, parent=None):
        item = {k: v for k, v in node.items() if k not in ("children", "declaration", "scope", "occurrence", "focus")}
        item["parent"] = parent
        if "file" in node:
            alias = node["file"]
            record = records[alias]
            first, last = complete_span(record, node["declaration"], node.get("scope"), node.get("occurrence", 1))
            lines = record["text"].splitlines()
            focus = node.get("focus", node["declaration"])
            focus_line = next((i + 1 for i in range(first - 1, last) if focus in lines[i]), None)
            if focus_line is None:
                raise ValueError(f"Missing focus within complete definition: {alias}: {focus}")
            item.update(first=first, last=last, line=focus_line)
            if alias not in aliases:
                aliases.add(alias)
                text = record["text"]
                files.append(dict(id=alias, path=record["path"], text=text,
                                  origin=record.get("origin", "repository"),
                                  sha256=hashlib.sha256(text.encode()).hexdigest(),
                                  lines=len(text.splitlines()), bytes=len(text.encode()),
                                  sourcePrefix=(f"../sources.html?file={alias}&line=" if alias in PATHS else
                                                f"https://github.com/Murali806/modular/blob/{REVISION}/{record['path']}#L"),
                                  raw=f"qkv_full_sources/{alias}.txt",
                                  script=f"qkv_full_sources/{alias}.js"))
        nodes.append(item)
        for child in node.get("children", []):
            visit(child, node["id"])

    for group in PATH:
        visit(group)
    ids = [n["id"] for n in nodes]
    assert len(ids) == len(set(ids))
    assert all(n.get("note") in NOTES for n in nodes if "file" in n)
    by_id = {node["id"]: node for node in nodes}
    algorithm_nodes = []

    def visit_algorithm(node, parent=None):
        item = by_id.get(node.get("ref", node["id"]), {}) | {k: v for k, v in node.items() if k != "children"}
        item["parent"] = parent
        if "file" in item:
            record = records[item["file"]]
            assert record["path"].endswith((".py", ".mojo"))
            assert item["file"] in aliases, "Keep complete files available in section 5"
            if "declaration" in item or "focus" in item:
                first, last = (complete_span(record, item["declaration"], item.get("scope"), item.get("occurrence", 1))
                               if "declaration" in item else (item["first"], item["last"]))
                focus = item.get("focus") or item["declaration"]
                lines = record["text"].splitlines()
                focus_line = next((i + 1 for i in range(first - 1, last) if focus in lines[i]), None)
                if focus_line is None:
                    raise ValueError(f"Missing algorithm source anchor: {item['id']}: {focus}")
                item.update(first=first, last=last, line=focus_line)
            assert all(key in NOTES for key in item.get("notes", [item.get("note")]))
        algorithm_nodes.append(item)
        for child in node.get("children", []):
            visit_algorithm(child, item["id"])

    for group in ALGORITHM_PATH:
        visit_algorithm(group)
    assert len(algorithm_nodes) == len({node["id"] for node in algorithm_nodes})
    catalog = dict(files=[{k: v for k, v in f.items() if k != "text"} for f in files],
                   nodes=nodes, algorithmNodes=algorithm_nodes, notes=NOTES, snapshotRevision=REVISION,
                   totalLines=sum(f["lines"] for f in files))
    return catalog, files


def write_assets(folder, catalog, files):
    target = folder / "qkv_full_sources"
    target.mkdir(exist_ok=True)
    # Both the browser payload and the raw download retain every source byte.
    for record in files:
        (folder / record["raw"]).write_text(record["text"])
        payload = json.dumps({"text": record["text"], "sha256": record["sha256"]}, ensure_ascii=True)
        (folder / record["script"]).write_text(
            "window.QKVCodeFiles=window.QKVCodeFiles||{};\n"
            f"window.QKVCodeFiles[{json.dumps(record['id'])}]={payload};\n")
    (folder / "qkv_source_catalog.js").write_text("window.QKVSourceCatalog=" + json.dumps(catalog, ensure_ascii=True, separators=(",", ":")) + ";\n")
    links = "".join(f'<li><a href="{html.escape(f["id"])}.txt">{html.escape(f["path"])}</a>'
                    f' · {f["lines"]:,} lines · <code>{f["sha256"]}</code></li>' for f in files)
    (target / "index.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>QKV · complete source files</title><style>body{font:16px/1.6 system-ui;margin:2rem;overflow-wrap:anywhere}li{margin:1rem 0}code{font-size:.65em}</style>'
        '</head><body><h1>QKV · complete source files</h1><p><a href="../q_projection_algo_py_mojo.html#q-full-source">Return to section 5</a></p>'
        f'<p>SOURCE · {len(files)} complete files, {catalog["totalLines"]:,} lines. Each link opens the full text, including its license, imports, comments and branches.</p><ul>'
        + links + '</ul></body></html>')
    for name in ("qkv_source_walkthrough.js", "qkv_source_walkthrough.css"):
        (folder / name).write_text((HERE / name).read_text())


def watch_contents():
    return (
        '<h4 data-view="watch-title"></h4><p class="qfs-evidence">SOURCE · calculated teaching values; no live GPU debugger.</p>'
        '<div class="qfs-example-controls"><label>Values <select data-action="fixture"><option value="dense">All 128 chunks contribute</option><option value="sparse">7.5 example</option></select></label>'
        '<label>Chunk j <input data-action="chunk" type="number" min="0" max="127" value="0"></label>'
        '<label>Half <select data-action="half"><option value="0">0 · first 16 features</option><option value="1">1 · next 16 features</option></select></label></div>'
        '<div data-view="watches"></div><pre class="qfs-diagram" data-view="diagram" aria-label="Example diagram"></pre>'
        '<p data-view="explanation"></p>'
    )


def render_inline_tree():
    return (
        '<section class="q-source-reader" id="q-source-6" data-mode="inline-tree" aria-label="QKV projection algorithm, Python and Mojo source call stack">'
        '<p class="qfs-intro">SOURCE · QKV projection: Python weight stacking and matmul → Mojo launch → tile loads → multiply and accumulate → output stores. '
        'Click a call or check to open its source in a new tab. '
        'Open <b>Watch + diagram</b> below a call for its variables and worked example.</p>'
        '<nav class="qct-phases" aria-label="Call stack phases" data-tree-view="phases"></nav>'
        '<div class="qct-controls" hidden><button type="button" data-tree-action="hide-notes">Hide watch notes</button>'
        '<output data-tree-view="count"></output></div>'
        '<div class="qct-tree" tabindex="0" aria-label="Connected call tree with source links" data-tree-view="tree">'
        '<p>Open this section to read the QKV matmul algorithm call tree.</p></div>'
        '<p class="qfs-status" data-tree-view="status" role="status"></p>'
        '<p class="qfs-fallback"><a href="qkv_full_sources/index.html">All complete source files ↗</a>'
        ' · <a href="#q-full-source">05 · File view</a></p>'
        '<template id="qct-watch-template">' + watch_contents() + '</template>'
        '<noscript><p>Open the complete-file index to read every source line without JavaScript.</p></noscript></section>'
    )


def render_shell(number):
    if number == 6:
        return render_inline_tree()
    ident = "q-source-5"
    return (
        f'<section class="q-source-reader" id="{ident}" data-mode="files" aria-label="Full file source reader">'
        '<p class="qfs-intro">SOURCE · BF16 QKV on the illustrated A100 route. '
        'Every selected file is shown in full: imports, comments, definitions and all branches.'
        ' Use <b>Watch + diagram</b> for the worked example.</p>'
        '<div class="qfs-controls" hidden><button type="button" data-action="previous">← Previous stop</button>'
        '<button type="button" data-action="next">Next stop →</button>'
        '<label>Stop <select data-action="stop" aria-label="Choose a source walkthrough stop"></select></label>'
        '<button type="button" data-action="watch" aria-expanded="false" aria-controls="'+ident+'-watch">Watch + diagram</button>'
        '<output data-view="position"></output></div>'
        '<div class="qfs-shell"><nav class="qfs-navigator" aria-label="Complete source files">'
        '<div data-view="navigation"></div></nav>'
        '<div class="qfs-main"><div class="qfs-source-title"><strong data-view="name">Full source files</strong>'
        '<span data-view="path"></span><div class="qfs-source-links"><a data-view="source-link" hidden>Source ↗</a>'
        '<a data-view="raw-link" hidden>Complete file ↗</a><span data-view="extent"></span></div></div>'
        '<div class="qfs-code-controls" hidden><label>View <select data-action="scope"><option value="file" selected>Complete file</option>'
        '<option value="definition">Complete function / class</option></select></label>'
        '<label>Line <input data-action="line" type="number" min="1" value="1"></label><button type="button" data-action="go">Go</button>'
        '<label>Find <input data-action="find" type="search" placeholder="Text in the code"></label><button type="button" data-action="find-next">Find next</button>'
        '<button type="button" data-action="copy">Copy code</button><span data-view="find-status" role="status"></span></div>'
        '<div class="qfs-workspace"><div class="qfs-code-pane" tabindex="0" aria-label="Complete source code with line numbers" data-view="code">'
        '<p>Open this section to load its source reader.</p></div>'
        f'<aside id="{ident}-watch" class="qfs-watch" hidden aria-label="Example watch variables and diagram">'
        + watch_contents() + '</aside></div>'
        '<p class="qfs-status" data-view="status" role="status">Complete source is also available in the file index below.</p>'
        '</div></div><p class="qfs-fallback"><a href="qkv_full_sources/index.html">All complete source files ↗</a>'
        ' · <a href="#q-source-call-tree">06 · Algorithm call tree</a>'
        + '</p><noscript><p>Open the complete-file index to read every source line without JavaScript.</p></noscript></section>'
    )
