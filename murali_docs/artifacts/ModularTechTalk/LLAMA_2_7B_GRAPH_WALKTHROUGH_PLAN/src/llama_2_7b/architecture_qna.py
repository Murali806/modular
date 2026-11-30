"""Preserve the supplied conversation and link its Q&A to named model blocks."""
import hashlib
import html
import json
import re
from urllib.parse import urlencode

from catalog import HERE, OUT, resolve

CONVERSATION = HERE / "qna_conversation.md"
STAGE_CONTEXT = HERE / "qna_stage_context.md"
SOURCE_NAME = "Download the new conversation transcript.md"
ASSETS = ("qna.css", "qna_reader.js", "qna_conversation.md", "qna_stage_context.md")

# The conversation combines P·V and head merge. Keep its numbering unchanged.
STAGES = ("tokenizer", "embedding", "norm1", "q", "k", "v", "rope", "kv",
          "qk", "softmax", "pv", "o", "add1", "norm2", "gate", "up",
          "swiglu", "down", "add2", "gather", "finalnorm", "head", "sample")

GROUPS = {
    "qna_lm_head": ("21 · Why the LM head is needed", [1], "head",
        "last hidden [1,4096] → final RMSNorm\n"
        "        → W_headᵀ [4096,32000] → logits [1,32000] → sampling"),
    "qna_kv_cache": ("07 · KV-cache requirements", [2], "kv",
        "layer 0:   K′ [512,32,128] | V [512,32,128]  → 8 MiB\n"
        "layer 1:   K′ [512,32,128] | V [512,32,128]  → 8 MiB\n"
        "   …       distinct cache slice for each layer\n"
        "layer 31:  K′ [512,32,128] | V [512,32,128]  → 8 MiB\n"
        "                                                     total: 256 MiB"),
    "qna_qkv_weights": ("03–05 · Per-layer Q/K/V weights", [3, 4], "q",
        "layer l: normalized X [512,4096]\n"
        "          ├─ W_Q[l]ᵀ [4096,4096] → Q [512,4096]\n"
        "          ├─ W_K[l]ᵀ [4096,4096] → K [512,4096] → retained K′\n"
        "          └─ W_V[l]ᵀ [4096,4096] → V [512,4096] → retained V\n"
        "repeat for l = 0…31: distinct learned weights in every layer"),
    "qna_rmsnorm": ("02 · RMSNorm, token by token and layer by layer", [5], "norm1",
        "X [512,4096] → square → sum over 4096 channels → mean square [512,1]\n"
        "                 → + ε → reciprocal square root [512,1]\n"
        "X × broadcast scale × γ[layer,4096] → normalized X [512,4096]"),
    "qna_rope": ("06 · Heads and RoPE: the complete stage", [6], "rope",
        "Q,K,V [512,4096] → view each as [512,32,128]\n"
        "    Q → position-dependent rotations → Q′ → current query\n"
        "    K → position-dependent rotations → K′ → retained key cache\n"
        "    V ───────────────────────────────────→ retained value cache\n"
        "Q′ × cached K′ᵀ → mask + softmax → P × cached V"),
    "qna_rope_mental_model": ("06 · RoPE mental model", [7], "rope",
        "512 tokens × 32 heads × 128 channels/head\n"
        "one head → 64 channel pairs → position-dependent rotations\n"
        "Q′ and K′ keep their shapes → compare in attention"),
    "qna_rope_rotations": ("06 → 08 · Where the 64 rotations are used", [8], "rope",
        "128 Q values → 64 pairs → rotate each pair → 128 Q′ values\n"
        "128 K values → 64 pairs → rotate each pair → 128 K′ values\n"
        "Q′ [512,128] × K′ᵀ [128,512] → scores [512,512] per head"),
    "qna_rope_qkv": ("06 → 10 · Why rotate Q/K and keep V unchanged", [9], "rope",
        "Q + position → Q′ ─┐\n"
        "                  ├→ Q′K′ᵀ → mask + softmax → P ─┐\n"
        "K + position → K′ ─┘                            ├→ P × V → context\n"
        "V ─────────────────────────────────────────────┘"),
    "qna_attention_prefill": ("09 · Causal mask and softmax during prefill", [10], "softmax",
        "one head: Q′ [512,128] × K′ᵀ [128,512] → S [512,512]\n"
        "query i → allowed keys 0…i → mask future keys → stable softmax\n"
        "P [512,512] × V [512,128] → context [512,128]\n"
        "repeat across 32 heads → merge [512,4096]"),
    "qna_attention_decode": ("09 · Causal mask and softmax during decode", [11], "softmax",
        "cached prefix: positions 0…511\n"
        "new token at 512 → append K′,V at position 512\n"
        "one head: Q′ [1,128] × K′ᵀ [128,513] → S [1,513]\n"
        "all 513 keys are legal → softmax → P [1,513]\n"
        "P [1,513] × V [513,128] → context [1,128]"),
}
TITLES = {
    1: "What is Stage 21, and why is it needed?",
    2: "How much KV cache does a 512-token prefill need?",
    3: "Are Q/K/V weights shared across layers? Is the KV formula correct?",
    4: "How many bytes are 32 × 4096 × 4096 × 2?",
    5: "What happens inside pre-attention RMSNorm? Is it layer-wise?",
    6: "What happens in Stage 06, heads and RoPE?",
    7: "What is a mental model for RoPE and causal masking?",
    8: "Where are the 64 rotations used?",
    9: "Why rotate Q and K, but leave V unchanged?",
    10: "How does Stage 09 work during prefill?",
    11: "How does Stage 09 work during decode?",
}
OWNERS = {n: slug for slug, (_, numbers, _, _) in GROUPS.items() for n in numbers}
RELATED = {
    "tokenizer": [], "embedding": [1], "norm1": [5], "q": [3, 4],
    "k": [3, 4, 2], "v": [3, 4, 9, 2], "rope": [6, 7, 8, 9],
    "kv": [2, 3, 9], "qk": [8, 10, 11], "softmax": [10, 11, 7],
    "pv": [9, 10, 11], "o": [], "add1": [], "norm2": [5], "gate": [],
    "up": [], "swiglu": [], "down": [], "add2": [], "gather": [1],
    "finalnorm": [5, 1], "head": [1], "sample": [1],
}


# This export uses plain-text exchanges separated by dashed lines. The final
# decode answer has no recorded question. Explicit answer openings disambiguate
# question 4, whose answer starts by repeating the same calculation.
ANSWER_OPENINGS = (
    "Yes. Step 21,", "For the table’s exact configuration,",
    "Your calculation is correct for one decoder layer,",
    "32×4096×4096×2\u00a0bytes32 \\times", "Yes. Stage 02,",
    "Absolutely. Stage 06 is very different", "Yes. The best mental model",
    "Exactly. The missing link is:", "Exactly. The reason is tied",
    "Yes. Stage 09 takes", "Yes. Stage 09 becomes much simpler",
)


def conversation():
    text = CONVERSATION.read_bytes().decode("utf-8")
    separators = list(re.finditer(r"^-{5,}[ \t]*$", text, re.M))
    starts = [0] + [s.end() for s in separators]
    ends = [s.start() for s in separators] + [len(text)]
    assert len(starts) == len(ANSWER_OPENINGS) == len(TITLES), "Review the full transcript's exchange boundaries"
    pairs = []
    for n, (start, end, opening) in enumerate(zip(starts, ends, ANSWER_OPENINGS), 1):
        # Remove only inter-exchange blank lines. Internal spaces and tabs stay.
        while start < end and text[start] in "\r\n":
            start += 1
        while end > start and text[end-1] in "\r\n":
            end -= 1
        block = text[start:end]
        matches = list(re.finditer(r"^" + re.escape(opening), block, re.M))
        assert len(matches) == 1, (n, "answer opening is missing or ambiguous")
        answer_start = start + matches[0].start()
        question_end = answer_start
        while question_end > start and text[question_end-1] in "\r\n":
            question_end -= 1
        question = text[start:question_end]
        assert bool(question) == (n != 11), (n, "recorded question presence changed")
        pairs.append({"id": n, "question": question, "answer": text[answer_start:end],
                      "question_span": [start, question_end] if question else None,
                      "answer_span": [answer_start, end],
                      "question_lines": [text.count("\n", 0, start)+1, text.count("\n", 0, question_end)+1] if question else None,
                      "answer_lines": [text.count("\n", 0, answer_start)+1, text.count("\n", 0, end)+1]})
    assert set(OWNERS) == {p["id"] for p in pairs}, "Every full answer needs a topic page"
    rows = []
    for line in STAGE_CONTEXT.read_text().splitlines():
        if re.match(r"\| \d{2} ", line):
            row = [c.strip() for c in line.strip().strip("|").split("|")]
            assert len(row) == 4
            rows.append(row)
    assert len(rows) == len(STAGES) == 23
    return pairs, rows


def sections(text, prefix):
    """Navigation for the numbered headings already present in an answer."""
    return [(f"{prefix}-section-{i}", m[0]) for i, m in enumerate(
        re.finditer(r"^\d{1,2}\. [^\n]+$", text, re.M), 1)]


def render_original(text, prefix="qa-text"):
    """Wrap exact source slices; keep unfenced diagrams out of Markdown.

    Concatenated DOM text equals the supplied text, including blank lines.
    Short multiline blocks scroll locally. Prose and export equations wrap.
    """
    parts, end, heading = [], 0, 0

    def block(value):
        if not value:
            return ""
        leading = len(value) - len(value.lstrip("\r\n"))
        prefix_text, value = value[:leading], value[leading:]
        if not value:
            return html.escape(prefix_text)
        if "\n" in value:
            diagram = max(len(line) for line in value.splitlines()) <= 180
            tag, cls = ("pre", "qa-diagram") if diagram else ("div", "qa-prose")
        else:
            tag = "div"
            cls = "qa-formula" if "\\" in value else "qa-prose"
        attrs = ' tabindex="0" aria-label="Original text block"' if tag == "pre" else ""
        return html.escape(prefix_text) + f'<{tag} class="{cls}"{attrs}>' + html.escape(value) + f'</{tag}>'

    for match in re.finditer(r"^\d{1,2}\. [^\n]+$|\n(?:[ \t]*\n)+", text, re.M):
        parts.append(block(text[end:match.start()]))
        if match[0].startswith("\n"):
            parts.append(html.escape(match[0]))
        else:
            heading += 1
            parts.append(f'<h3 id="{prefix}-section-{heading}">' + html.escape(match[0]) + '</h3>')
        end = match.end()
    parts.append(block(text[end:]))
    # Blank lines inside a flow should not turn one original diagram into
    # several disconnected cards. Coalesce adjacent monospaced source blocks
    # while retaining the exact intervening whitespace in the resulting pre.
    return re.sub(r'</pre>(\n(?:[ \t]*\n)+)<pre class="qa-diagram" tabindex="0" aria-label="Original text block">',
                  r'\1', "".join(parts))


def question_href(n):
    return f"{OWNERS[n]}.html#qa-{n:02d}"


def target(stage, mode="prefill"):
    if stage in ("softmax", "attention"):
        return question_href(10 if mode == "prefill" else 11)
    first = {
        "norm1": 5, "norm2": 5, "finalnorm": 5, "q": 3, "k": 3,
        "v": 3, "kv": 2, "rope": 6, "qk": 8, "pv": 9, "merge": 9,
        "head": 1, "sample": 1, "gather": 1, "layers": 3,
    }.get(stage)
    return question_href(first) if first else f"qna_index.html#stage-{stage}"


def href(stage, mode="prefill", layer=None):
    page, anchor = target(stage, mode).split("#")
    query = {"stage": stage, "pass": mode}
    if layer is not None:
        query["layer"] = layer
    return f"{page}?{urlencode(query)}#{anchor}"


def link(stage, mode="prefill", label="Q&A ↗", **attrs):
    extra = "".join(f' {html.escape(k)}="{html.escape(str(v), quote=True)}"' for k,v in attrs.items())
    return f'<a class="stage-qna" href="{html.escape(href(stage,mode), quote=True)}"{extra}>{label}</a>'


def notes(slug, sources):
    if not slug.startswith("qna_rope"):
        return ""
    r = resolve(sources, "rope", "if self.interleaved:")
    return f'''<aside class="qa-source-note"><b>SOURCE · pair ordering in this animation</b>
<p>The original answer below uses adjacent pairs <code>(0,1), (2,3), …</code>.
This animation uses the safetensors split-half layout:
<code>(0,64), (1,65), …, (63,127)</code>. Both describe 64 rotations per
128-channel head; pair ordering follows the tensor representation. The original
answers are preserved below.</p>
<a href="sources.html?file=rope&amp;line={r['line']}">Inspect the interleaved and split-half source branches ↗</a></aside>'''


def build_pages(nav, sources, header, md):
    pairs, rows = conversation()
    by_id = {p["id"]: p for p in pairs}
    sha = hashlib.sha256(CONVERSATION.read_bytes()).hexdigest()
    targets = {stage: {mode: target(stage,mode) for mode in ("prefill","decode")}
               for stage in (*STAGES, "merge", "attention", "layers")}
    data = {"source_name": SOURCE_NAME, "format": "plain-text", "sha256": sha,
            "bytes": CONVERSATION.stat().st_size,
            "lines": len(CONVERSATION.read_text().splitlines()),
            "recorded_questions": sum(bool(p["question"]) for p in pairs),
            "missing_question_ids": [p["id"] for p in pairs if not p["question"]],
            "stage_context_sha256": hashlib.sha256(STAGE_CONTEXT.read_bytes()).hexdigest(),
            "targets": targets,
            "questions": [{"id":p["id"], "title":TITLES[p["id"]], "href":question_href(p["id"]),
                           "question_sha256":hashlib.sha256(p["question"].encode()).hexdigest() if p["question"] else None,
                           "answer_sha256":hashlib.sha256(p["answer"].encode()).hexdigest(),
                           **{k:p[k] for k in ("question_span", "answer_span", "question_lines", "answer_lines")},
                           "sections": [{"anchor":a,"title":t} for a,t in sections(p["answer"],f'qa-{p["id"]:02d}') ]}
                          for p in pairs]}
    packed = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</","<\\/")
    (OUT/"qna_manifest.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    script = """/* Shared stage links generated from the preserved conversation. */
(function(data){
  'use strict';
  window.LlamaQnA={data,href(stage,pass='prefill',layer=null){
    const route=pass==='prefill'?'prefill':'decode',map=data.targets[stage];
    if(!map)return 'qna_index.html';
    const [page,anchor]=map[route].split('#'),query=new URLSearchParams({stage,pass});
    if(Number.isInteger(layer)&&layer>=0&&layer<32)query.set('layer',layer);
    return page+'?'+query+'#'+anchor;
  }};
})(DATA);
"""
    (OUT/"qna_links.js").write_text(script.replace("DATA", packed))
    original = json.dumps(CONVERSATION.read_bytes().decode("utf-8"),ensure_ascii=False).replace("</","<\\/")
    (OUT/"qna_conversation.js").write_text("window.LlamaQnAMarkdown="+original+";\n")

    def start(title, subtitle, stage="embedding", mode="prefill"):
        text = header(title, subtitle, "architecture", nav)
        text = text.replace('<main id="main">','<main id="main" class="qna-page">')
        text = text.replace("SOURCE · pinned MAX implementation · one device",
                            "SOURCE · supplied Markdown conversation")
        text = text.replace("</head>",'<link rel="stylesheet" href="qna.css"></head>')
        return text + f'''<nav class="qa-nav" aria-label="Q&A and model views">
<a href="qna_index.html">All stage Q&A</a><a data-qa-return href="architecture_math.html?stage={stage}&amp;pass={mode}#math-event">Return to animation block</a>
<a href="architecture.html">Architecture</a><a href="architecture_01_prefill.html">Prefill + costs</a>
<a href="architecture_02_decode.html">Decode + costs</a>
<a href="qna_conversation.md" download>Download full transcript (.md)</a></nav>
<details class="qa-export-note"><summary>Full transcript · source and reading format</summary>
<p>Source: <b>{html.escape(SOURCE_NAME)}</b> · {data['bytes']:,} bytes · {len(pairs)} complete answers.
The export stores diagrams and equations as plain text. Original spacing, tabs and repeated equation text are retained.
Topic headings, stage locations and source notes are added navigation context.</p></details>'''

    def finish():
        return '''<footer class="qa-footer">Questions, answers, equations and diagrams are reproduced from the supplied Markdown.
Added stage links and context notes sit outside the original answers. <a href="qna_conversation.md" download>Full transcript</a>.</footer>
</main><script src="qna_links.js"></script><script src="qna_conversation.js"></script><script src="qna_reader.js"></script></body></html>'''

    index = start("Stage-wise Q&A from your conversation",
                  f"{len(pairs)} full answers from the new transcript, grouped by model block. Original wording, equations and text diagrams.")
    index += '<p class="qa-scope">The full export includes 10 question texts and 11 answers; the final decode answer has no recorded question. Stage numbers follow the conversation: Stage 10 combines weighted values and head merge; the math animation shows merge separately. Follow block names when comparing them.</p>'
    index += '<div class="qa-topic-grid">' + "".join(
        f'<a href="{slug}.html"><b>{html.escape(title)}</b><small>{len(numbers)} original answer(s)</small></a>'
        for slug,(title,numbers,_,_) in GROUPS.items()) + '</div>'
    index += '<h2>Every identified stage · retained table context</h2><p>The full transcript refers to this table without reproducing it. Its text is retained separately from the preceding export in <a href="qna_stage_context.md">stage-table context</a>. Rows without a dedicated question link to their animation and calculation.</p>'
    index += '<div class="qa-table-scroll"><table class="qa-stage-table"><thead><tr><th>Stage</th><th>Input shape</th><th>Output shape</th><th>Key operation (original)</th><th>Related original Q&A / explore</th></tr></thead><tbody>'
    for stage, row in zip(STAGES, rows):
        links = "".join(f'<a href="{question_href(n)}">{html.escape(TITLES[n])}</a>' for n in RELATED[stage])
        cost_stage = stage
        index += f'<tr id="stage-{stage}">' + "".join(f'<td>{md(cell)}</td>' for cell in row)
        index += f'<td class="qa-stage-links">{links}<a href="architecture_math.html?stage={stage}&amp;pass=prefill#math-event">Animate this block ↗</a><a href="architecture_01_prefill.html#cost-{cost_stage}">Prefill calculation ↗</a><a href="architecture_02_decode.html#cost-{cost_stage}">Decode calculation ↗</a></td></tr>'
    index += f'</tbody></table></div><h2>All {len(pairs)} full answer entries</h2><ol class="qa-question-index">' + "".join(
        f'<li><a href="{question_href(p["id"])}">{html.escape(TITLES[p["id"]])}</a>' +
        (' <small>(answer only; question absent from export)</small>' if not p['question'] else '') + '</li>' for p in pairs) + '</ol>'
    (OUT/"qna_index.html").write_text(index+finish())
    for slug,(title,numbers,stage,route) in GROUPS.items():
        page = start(title, "Original questions and answers · preserved wording, equations and text diagrams.",
                     stage, "decode" if slug.endswith("decode") else "prefill")
        page += f'<section class="qa-location"><h2>Stage location · added navigation context</h2><pre>{html.escape(route)}</pre></section>'
        page += notes(slug,sources)
        related = [n for n, owner in OWNERS.items() if owner.startswith("qna_rope")] if slug.startswith("qna_rope") else numbers
        page += '<nav class="qa-question-nav" aria-label="Related full answers">' + "".join(
            f'<a href="{question_href(n)}">{html.escape(TITLES[n])}</a>' for n in related) + '</nav>'
        for n in numbers:
            p = by_id[n]
            page += f'<section class="qa-pair" id="qa-{n:02d}" data-qa-id="{n}"><h2>{html.escape(TITLES[n])}</h2>'
            if p["question"]:
                page += '<div class="qa-question"><b>Question · original</b><div data-qa-question-original>' + render_original(p["question"],f'question-{n:02d}') + '</div></div>'
            else:
                page += '<aside class="qa-missing-question">The full transcript contains this decode answer without its question text. The topic heading above is added navigation context.</aside>'
            a,b = p['answer_lines']
            page += f'<p class="qa-provenance">Full transcript · answer lines {a}–{b}</p>'
            headings = sections(p['answer'],f'qa-{n:02d}')
            if headings:
                page += '<details class="qa-contents"><summary>Jump to an original answer section</summary><nav aria-label="Answer sections">' + ''.join(
                    f'<a href="#{anchor}">{html.escape(t)}</a>' for anchor,t in headings) + '</nav></details>'
            page += '<div class="qa-answer"><b class="qa-answer-label">Answer · original</b><div class="qa-original" data-qa-original>' + render_original(p["answer"],f'qa-{n:02d}') + '</div></div>'
            page += '<details class="qa-markdown"><summary>Exact answer Markdown</summary><pre data-qa-markdown>' + html.escape(p["answer"]) + '</pre></details></section>'
        if slug == "qna_rope":
            page += '<section class="qa-legacy"><h2>More RoPE answers</h2>' + ''.join(
                f'<p id="qa-{n:02d}"><a data-qa-forward href="{question_href(n)}">{html.escape(TITLES[n])} ↗</a></p>' for n in (7,8,9)) + '</section>'
        page += f'<nav class="qa-nav"><a data-qa-return href="architecture_math.html?stage={stage}&amp;pass={"decode" if slug.endswith("decode") else "prefill"}#math-event">Animate this stage ↗</a><a href="architecture_01_prefill.html#cost-{stage}">Stage calculation · prefill</a><a href="architecture_02_decode.html#cost-{stage}">Stage calculation · decode</a></nav>'
        (OUT/(slug+".html")).write_text(page+finish())
    return data
