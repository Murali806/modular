"""Preserve the supplied conversation and link its Q&A to named model blocks."""
import hashlib
import html
import json
import re
from urllib.parse import urlencode

from catalog import HERE, OUT, resolve

CONVERSATION = HERE / "qna_conversation.md"
ASSETS = ("qna.css", "qna_reader.js", "qna_conversation.md")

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
    "qna_rope": ("06 · RoPE: heads, rotations and their use", [6, 7, 8, 9], "rope",
        "Q,K,V [512,4096] → view each as [512,32,128]\n"
        "    Q → position-dependent rotations → Q′ → current query\n"
        "    K → position-dependent rotations → K′ → retained key cache\n"
        "    V ───────────────────────────────────→ retained value cache\n"
        "Q′ × cached K′ᵀ → mask + softmax → P × cached V"),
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
    7: "How should I picture 32 heads and 64 RoPE pairs?",
    8: "Where are the 64 rotations used?",
    9: "Why rotate Q and K, but leave V unchanged?",
    10: "How does Stage 09 work during prefill?",
    11: "How does Stage 09 work during decode?",
}
OWNERS = {n: slug for slug, (_, numbers, _, _) in GROUPS.items() for n in numbers}
RELATED = {
    "tokenizer": [], "embedding": [1], "norm1": [5], "q": [3, 4],
    "k": [3, 4, 2], "v": [3, 4, 9, 2], "rope": [6, 7, 8, 9],
    "kv": [2, 3, 9], "qk": [8, 10, 11], "softmax": [10, 11],
    "pv": [9, 10, 11], "o": [], "add1": [], "norm2": [5], "gate": [],
    "up": [], "swiglu": [], "down": [], "add2": [], "gather": [1],
    "finalnorm": [5, 1], "head": [1], "sample": [1],
}


def conversation():
    text = CONVERSATION.read_text()
    markers = list(re.finditer(r"^## (User|Assistant)\s*$", text, re.M))
    pairs, pending = [], None
    for i, marker in enumerate(markers):
        body = text[marker.end():markers[i+1].start() if i+1 < len(markers) else len(text)]
        body = re.sub(r"\n---\s*\Z", "", body).strip()
        if marker[1] == "User":
            pending = body
        else:
            assert pending is not None, "Answer has no preceding question"
            pairs.append({"id": len(pairs)+1, "question": pending, "answer": body})
            pending = None
    assert len(pairs) == 11 and pending.startswith("Can you provide"), "Conversation structure changed"
    rows = []
    for line in pairs[0]["question"].splitlines():
        if re.match(r"\| \d{2} ", line):
            row = [c.strip() for c in line.strip().strip("|").split("|")]
            assert len(row) == 4
            rows.append(row)
    assert len(rows) == len(STAGES) == 23
    return pairs, rows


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
    if slug != "qna_rope":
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
    data = {"sha256": sha, "targets": targets,
            "questions": [{"id":p["id"], "title":TITLES[p["id"]], "href":question_href(p["id"]),
                           "answer_sha256":hashlib.sha256(p["answer"].encode()).hexdigest()}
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
    original = json.dumps(CONVERSATION.read_text(),ensure_ascii=False).replace("</","<\\/")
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
<a href="qna_conversation.md" download>Download original conversation (.md)</a></nav>'''

    def finish():
        return '''<footer class="qa-footer">Questions, answers, equations and diagrams are reproduced from the supplied Markdown.
Added stage links and context notes sit outside the original answers. <a href="qna_conversation.md" download>Original Markdown</a>.</footer>
</main><script src="qna_links.js"></script><script src="qna_conversation.js"></script><script src="qna_reader.js"></script></body></html>'''

    index = start("Stage-wise Q&A from your conversation",
                  "11 original answers, grouped by model block. Read the saved wording, equations and text diagrams.")
    index += '<p class="qa-scope">Stage numbers below follow the conversation. Its Stage 10 combines weighted values and head merge; the math animation shows merge separately. Follow block names when comparing them.</p>'
    index += '<div class="qa-topic-grid">' + "".join(
        f'<a href="{slug}.html"><b>{html.escape(title)}</b><small>{len(numbers)} original answer(s)</small></a>'
        for slug,(title,numbers,_,_) in GROUPS.items()) + '</div>'
    index += '<h2>Every identified stage · original stage-table text</h2><p>Rows without a dedicated question retain the original stage entry. Their links open the corresponding animation or calculation.</p>'
    index += '<div class="qa-table-scroll"><table class="qa-stage-table"><thead><tr><th>Stage</th><th>Input shape</th><th>Output shape</th><th>Key operation (original)</th><th>Related original Q&A / explore</th></tr></thead><tbody>'
    for stage, row in zip(STAGES, rows):
        links = "".join(f'<a href="{question_href(n)}">{html.escape(TITLES[n])}</a>' for n in RELATED[stage])
        cost_stage = stage
        index += f'<tr id="stage-{stage}">' + "".join(f'<td>{md(cell)}</td>' for cell in row)
        index += f'<td class="qa-stage-links">{links}<a href="architecture_math.html?stage={stage}&amp;pass=prefill#math-event">Animate this block ↗</a><a href="architecture_01_prefill.html#cost-{cost_stage}">Prefill calculation ↗</a><a href="architecture_02_decode.html#cost-{cost_stage}">Decode calculation ↗</a></td></tr>'
    index += '</tbody></table></div><h2>All 11 answered questions</h2><ol class="qa-question-index">' + "".join(
        f'<li><a href="{question_href(p["id"])}">{html.escape(TITLES[p["id"]])}</a></li>' for p in pairs) + '</ol>'
    (OUT/"qna_index.html").write_text(index+finish())
    for slug,(title,numbers,stage,route) in GROUPS.items():
        page = start(title, "Original questions and answers · preserved wording, equations and text diagrams.",
                     stage, "decode" if slug.endswith("decode") else "prefill")
        page += f'<section class="qa-location"><h2>Stage location</h2><pre>{html.escape(route)}</pre></section>'
        page += notes(slug,sources)
        page += '<nav class="qa-question-nav" aria-label="Questions in this lesson">' + "".join(
            f'<a href="#qa-{n:02d}">{html.escape(TITLES[n])}</a>' for n in numbers) + '</nav>'
        for n in numbers:
            p = by_id[n]
            page += f'<section class="qa-pair" id="qa-{n:02d}" data-qa-id="{n}"><h2>{html.escape(TITLES[n])}</h2>'
            if n == 1:
                page += '<details class="qa-question"><summary>Original question and its full stage-table context</summary>' + md(p["question"]) + '</details>'
            else:
                page += '<div class="qa-question"><b>Question · original</b>' + md(p["question"]) + '</div>'
            page += '<div class="qa-answer"><b class="qa-answer-label">Answer · original</b>' + md(p["answer"]) + '</div>'
            page += '<details class="qa-markdown"><summary>Exact answer Markdown</summary><pre data-qa-markdown>' + html.escape(p["answer"]) + '</pre></details></section>'
        page += f'<nav class="qa-nav"><a data-qa-return href="architecture_math.html?stage={stage}&amp;pass={"decode" if slug.endswith("decode") else "prefill"}#math-event">Animate this stage ↗</a><a href="architecture_01_prefill.html#cost-{stage}">Stage calculation · prefill</a><a href="architecture_02_decode.html#cost-{stage}">Stage calculation · decode</a></nav>'
        (OUT/(slug+".html")).write_text(page+finish())
    return data
