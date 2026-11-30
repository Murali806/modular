# Original conversation Q&A integration

Historical partial-export validation. The current pages use the full export;
see [full transcript validation](architecture_full_transcript_validation.md).

**SOURCE · supplied Markdown; CPU-RUN · PASS · 2026-11-30**

- Checkout before this change: `4c9a3f47d5ca35bdfdbd90bd7764a5b231920514`.
- Illustrated model: `meta-llama/Llama-2-7b-hf`.
- Pinned implementation: `610f7111836d9a950d45ba52ec9b3e0ed589fe3f`.
- Execution device: host Python and Chromium; no MAX/model/GPU inference.
- Browser: Chromium 156.0.8078.4, Playwright 1.64.1, Node v22.11.0.

Input: `/prj/adsp-platform/mur/Murali/Download the complete conversation as a Markdown file.md`.
The authoring and published `qna_conversation.md` snapshots match the input
byte for byte. SHA-256:
`012d214284d864d8aa28358362b42fce68f7b1bc9bca26592147622c968e0fbe`.

| New HTML | Original answered questions | Bytes |
| --- | --- | ---: |
| [Stage index](../link_htmls/llama_2_7b/qna_index.html) | Full 23-stage table; all 11 question links | 21024 |
| [LM head](../link_htmls/llama_2_7b/qna_lm_head.html) | 1 | 11318 |
| [KV-cache sizing](../link_htmls/llama_2_7b/qna_kv_cache.html) | 2 | 6783 |
| [Q/K/V weights](../link_htmls/llama_2_7b/qna_qkv_weights.html) | 3, 4 | 8160 |
| [RMSNorm](../link_htmls/llama_2_7b/qna_rmsnorm.html) | 5 | 7913 |
| [RoPE](../link_htmls/llama_2_7b/qna_rope.html) | 6, 7, 8, 9 | 14108 |
| [Prefill mask and softmax](../link_htmls/llama_2_7b/qna_attention_prefill.html) | 10 | 7704 |
| [Decode mask and softmax](../link_htmls/llama_2_7b/qna_attention_decode.html) | 11 | 7554 |

The source text ends with an unanswered export request; it remains in the
downloadable original conversation. All 11 answered questions are preserved.
Answer Markdown, rendered answers, original question text, stage-table cells
and per-answer hashes are verified. Added stage-location diagrams and the
source-specific RoPE pair-order note sit outside the original answers.

The complete model diagram has 26 secondary **?** links. Its original block
click still selects a calculation. Stage links appear in the architecture
ledger, both cost ledgers, their inspectors and all six architecture actors.
The current math-stage link updates with stage/pass/layer. Softmax links
select the prefill or decode answer. Return navigation restores the pass,
stage and selected layer; prefill, decode and the following decode were
checked at layer 31. Stages without a dedicated question link to their
original stage-table entry.

The original Markdown download was exercised in an offline `file://`
browser and matched the input SHA-256. All eight Q&A pages fit a 390px
document viewport; aligned text diagrams retain local horizontal scrolling.
Desktop and mobile screenshots were reviewed. JavaScript-disabled answers,
original-source links and printing remain usable; printing restores the
question disclosures afterward.

Commands run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/build.py
PYTHONDONTWRITEBYTECODE=1 python3 murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify.py
NODE_PATH=/tmp/max-os-playwright/node_modules node murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/verify_architecture_browser.cjs
cmp -- '/prj/adsp-platform/mur/Murali/Download the complete conversation as a Markdown file.md' 'murali_docs/artifacts/ModularTechTalk/LLAMA_2_7B_GRAPH_WALKTHROUGH_PLAN/src/llama_2_7b/qna_conversation.md'
git -c core.whitespace=-blank-at-eof diff --cached --check
```

Static validation passed: 26 lessons, 76 complete sources, 2360 local links,
244 generated files and 5,361,862 total bytes. The largest generated file
remains below 100 KiB at 49,820 bytes. The browser suite passed all 245
numerical frames, all 23 math stages, the existing 320–2560px layouts,
playback, fullscreen, source windows and the new Q&A checks. No page errors
or network requests occurred. Reports, screenshots and print PDFs stayed
under `/tmp`; no image assets, PDFs or large binaries were committed.
The unchanged Markdown snapshots retain the input's trailing blank line;
the commit whitespace check permits that original formatting while checking
the other whitespace rules.
