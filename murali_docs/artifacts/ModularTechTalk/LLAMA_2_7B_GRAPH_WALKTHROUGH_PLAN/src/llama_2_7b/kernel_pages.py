"""Generate small nested kernel readers, sharing complete offline source files."""
import html
import json
import re
import shutil

from catalog import HERE, REVISION, resolve
from kernel_lessons import OPS, STAGES

ASSETS = ('kernel_trace.js', 'kernel_trace.css', 'embedding_reader.js')
E = html.escape


def values(text, route='prefill'):
    t, s, c = (512, 512, 0) if route == 'prefill' else (1, 513, 512)
    return text.replace('{T}', str(t)).replace('{S}', str(s)).replace('{C}', str(c))


def source(sources, event, prefix='../'):
    spec = resolve(sources, event['alias'], event['needle'], event.get('occurrence', 1))
    alias, line = event['alias'], spec['line']
    return (f'<a class="source-link" href="{prefix}sources.html?file={alias}&amp;line={line}" '
            f'data-source="{alias}" data-line="{line}">{E(sources[alias]["path"])} '
            f'<small>L{line}</small></a>'), spec


def stage_table(prefix=''):
    text = '<div class="kernel-table-scroll"><table class="kernel-stage-table"><thead><tr><th>Stage</th><th>Input → output</th><th>Implementation guides · select each operation</th></tr></thead><tbody>'
    for s in STAGES:
        operations = ' → '.join(f'<a data-kernel-op="{op}" href="{prefix}{op}.html">{E(label)}</a>' for label, op in s['operations'])
        text += (f'<tr data-kernel-stage="{s["id"]}"><th><a href="{prefix}stage_{s["id"]}.html">{E(s["title"])}</a></th>'
                 f'<td><code>{E(s["shape"])}</code></td><td>{operations}</td></tr>')
    return text + '</tbody></table></div>'


def relative_shell(text):
    # Only adapt the existing shell; current-page #fragments stay local.
    return re.sub(r'\b(href|src)="([^"#][^"]*)"',
                  lambda m: f'{m[1]}="../{m[2]}"', text)


def page_shell(header, footer, nav, title, subtitle, body):
    opening = relative_shell(header(title, subtitle, '', nav))
    opening = opening.replace('</head>', '<link rel="stylesheet" href="kernel_trace.css"></head>')
    opening += '<nav class="in-page"><a href="index.html">Kernel course</a><a href="../startup_llama_kernels.html#stages">Stage implementation table</a><a href="read_mojo.html">How to read Mojo</a><a href="plan.html">Research and design</a></nav>'
    return opening + body + relative_shell(footer()) + ''


def model_strip(current=None):
    text = '<details class="kernel-model" open><summary>Full model view · stages 02–09 repeat for 32 layers</summary><div class="kernel-model-flow">'
    for s in STAGES:
        selected = ' aria-current="page"' if s['id'] == current else ''
        text += f'<a href="stage_{s["id"]}.html"{selected}><b>{s["id"][:2]}</b><span>{E(s["title"].split(" · ",1)[1])}</span></a>'
    return text + '</div></details>'


def runtime_links():
    return '''<details class="kernel-runtime"><summary>Where this fits: P1 → graph/compiler → runtime/driver</summary><pre>
P1: prepared reusable Mojo definitions; no request tensors
   ↓ graph names resolve to registered implementations
G1: Python graph + named model weights / symbolic tensors
   ↓ C1: MO → MAP → MOGG → MGP; specialize / fuse / plan memory / emit code
M1: initialized compiled model + bound weights
   ↓ execute with current tokens / metadata / retained KV pages
AsyncRT readiness → host wrapper → DeviceContext / driver → device work
   ↓ completion / ready output → sampler graph → next ID
</pre><p><a href="../startup_llama_kernels.html#prep">P1 preparation</a> · <a href="../graph_scaffold.html">Graph construction</a> · <a href="../map_to_mogg.html">Fusion and implementation calls</a> · <a href="../mgp_plan.html">Buffer planning</a> · <a href="../asyncrt_execution.html">AsyncRT</a> · <a href="../driver.html">Driver</a> · <a href="../lifetime.html">Lifetime</a></p></details>'''


def snippet(sources, event, spec):
    lines = sources[event['alias']]['text'].splitlines()
    first = spec['line']
    # An explicitly labelled excerpt; the source card always retains the full file.
    chunk = lines[first-1:first+9]
    # Closing each line's span preserves source whitespace inside the element
    # without producing trailing whitespace in the generated Git text.
    rendered = '\n'.join(f'<span class="kernel-code-line">{first+i:5d}  {E(line)}</span>' for i,line in enumerate(chunk))
    return (f'<pre class="kernel-code"><code>{rendered}</code></pre>'
            '<small>Exact excerpt, not a full definition. Select the file link for the complete unchanged source, search and held windows.</small>')


def contract_table(lesson):
    text = '<div class="kernel-table-scroll"><table><thead><tr><th>Buffer / contract</th><th>512-token prefill</th><th>First decode after 512 tokens</th><th>Owner / lifetime</th></tr></thead><tbody>'
    for name, shape, owner in lesson['inputs'] + [lesson['output']]:
        text += f'<tr><th>{E(name)}</th><td><code>{E(values(shape))}</code></td><td><code>{E(values(shape,"decode"))}</code></td><td>{E(owner)}</td></tr>'
    return text + '</tbody></table></div>'


def trace(sources, key, lesson, md):
    events = []
    transcript = '<section id="implementation"><h2>Read the implementation in source order</h2>'
    if key == 'embedding':
        from embedding_call_stack import cell as combined_cell
        transcript += combined_cell()
    elif key == 'rmsnorm':
        from rmsnorm_factory import cell as rmsnorm_factory_cell
        transcript += rmsnorm_factory_cell()
        from rmsnorm_call_stack import cell as rmsnorm_cell
        transcript += rmsnorm_cell(sources, md)
    for i, event in enumerate(lesson['steps']):
        link, spec = source(sources, event)
        events.append(dict(title=event['title'], detail=event['detail'], work=event['work'],
                           file=event['alias'], line=spec['line'], link=link))
        if key == 'embedding' and i == 0:
            from embedding_qna import cell
            transcript += cell(sources, md, link + snippet(sources, event, spec))
        else:
            companion = ''
            if key == 'embedding' and i == 1:
                from gather_pipeline import embedded_cell
                companion = embedded_cell()
            transcript += (f'<details class="kernel-step" id="step-{i+1}" {"open" if i==0 else ""}><summary>{i+1:02d} · {E(event["title"])}</summary>'
                           f'<p>{E(event["detail"])}</p><div class="kernel-effect">Visible consequence: {E(values(event["work"]))}</div>'
                           f'<div class="source-refs">{link}</div>{snippet(sources,event,spec)}{companion}</details>')
    transcript += '</section>'
    if key == 'embedding':
        return transcript
    number = list(OPS).index(key) + 1
    payload = dict(id=key, number=number, title=lesson['title'], inputs=lesson['inputs'], output=lesson['output'],
                   equation=lesson['equation'], events=events)
    scene = '''<section id="kernel-trace" class="workbench" aria-label="Source and buffer walkthrough">
<div class="scene-top"><button id="kernel-badge" class="lesson-badge" aria-label="Explain this walkthrough">K</button><strong>Follow the implementation · SOURCE</strong><span class="scene-top-right"><button id="kernel-fullscreen">Full screen</button><button id="kernel-legend" class="legend" aria-label="Buffer legend">L</button></span></div>
<div class="controls"><button id="kernel-reset">Reset</button><button id="kernel-back">← Back</button><button id="kernel-play" aria-pressed="false">Play</button><button id="kernel-next">Step →</button><label>Geometry <select id="kernel-route"><option value="prefill">Prefill · T=512, C=0</option><option value="decode">Decode · T=1, C=512</option></select></label><label>Source step <input id="kernel-seek" type="range" min="0" value="0"></label><output id="kernel-progress"></output></div>
<p class="notice">Source walkthrough, not a captured launch timeline. Geometry switches buffer dimensions; it does not assert a backend selection. Numerical animation is available through the math links.</p>
<div id="kernel-event" class="event" aria-live="polite"></div><div class="kernel-trace-scene">
<article class="kernel-buffer input" data-role="input"><h3>Inputs / retained resources</h3><div id="kernel-inputs"></div></article>
<article class="kernel-buffer work" data-role="work"><h3>Contract / working state</h3><div class="kernel-work-history" id="kernel-history"></div><strong id="kernel-work"></strong><code id="kernel-equation"></code></article>
<article class="kernel-buffer output" data-role="output"><h3>Result / side effects</h3><div id="kernel-result"></div><div class="kernel-result-status" id="kernel-result-status"></div></article>
</div><div id="kernel-source" class="source-refs"></div><a id="kernel-step-link" href="#step-1">Read this source step ↓</a>
<noscript><p>The prefill/decode buffer contracts and complete source walkthrough are available below.</p></noscript></section>'''
    scene = scene.replace('>K</button>', f'>{number:02d}</button>')
    return scene + transcript + '<script type="application/json" id="kernel-data">'+json.dumps(payload,ensure_ascii=False).replace('</','<\\/')+'</script>'


PROJECTIONS = [('Joined QKV',12288,4096,False),('O',4096,4096,False),
               ('Joined gate/up',22016,4096,False),('Down',4096,11008,False),('LM head',32000,4096,True)]


def projection_table():
    body = '<section id="projection-dimensions"><h2>Actual Llama projection dimensions and contraction counts</h2><div class="kernel-table-scroll"><table><thead><tr><th>Projection</th><th>Prefill: A × W.T → C</th><th>First single-request decode</th><th>Prefill MACs</th><th>Decode MACs</th></tr></thead><tbody>'
    for name,n,k,head in PROJECTIONS:
        m = 1 if head else 512
        body += (f'<tr><th>{name}</th><td>({m},{k}) × ({k},{n}) → ({m},{n})</td>'
                 f'<td>(1,{k}) × ({k},{n}) → (1,{n})</td><td>{m*k*n:,}</td><td>{k*n:,}</td></tr>')
    return body + '</tbody></table></div><p>Head M=B, not T. Contraction counts exclude norm/activation/sampling work and are not hardware instruction counts. For bytes, bandwidth and arithmetic intensity, use the <a href="../architecture_01_prefill.html#cost-calculator">prefill calculator</a> or <a href="../architecture_02_decode.html#cost-calculator">decode calculator</a>.</p></section>'


def backend_files(sources, key):
    from startup_llama_files import DEVICE_GROUPS, FILES
    titles = {'matmul_dispatch':'Projection implementation files and their roles',
              'attention_dispatch':'Attention implementation files and their roles'}
    if key not in titles:
        return ''
    aliases = ({r['alias'] for _,_,rows in DEVICE_GROUPS for r in rows}
               if key == 'matmul_dispatch' else set())
    if key == 'matmul_dispatch':
        rows = [r for r in FILES if r['alias'] in aliases and any(w in r['alias'] for w in ['gemm','gemv','vendor','cpu_'])]
    else:
        rows = [r for r in FILES if 'llama_attn_' in r['alias'] or r['alias'] in ('llama_mha_cpu','mha','llama_decode_partitions')]
    text = f'<section id="backend-files"><h2>{titles[key]}</h2><p>Follow dispatch acceptance before choosing a body. Each link opens a complete pinned file; these are available alternatives and cooperating modules.</p><div class="kernel-table-scroll"><table><thead><tr><th>Exact source file</th><th>Implementation job</th><th>Branch</th></tr></thead><tbody>'
    for r in rows:
        link,_ = source(sources,r | {'alias':r['alias']})
        text += f'<tr><td>{link}</td><td>{E(r["purpose"])}</td><td>{E(r["branch"])}</td></tr>'
    extra = 'matmul' if key=='matmul_dispatch' else 'attention'
    return text + f'</tbody></table></div><p><a href="../startup_llama_device_kernels.html#{extra}">Complete device acceptance conditions →</a></p></section>'


def math_stage(key, stage):
    if key == 'rmsnorm' and stage['id'] == '10_tail_norm':
        return 'finalnorm'
    return {'silu':'swiglu','gate_product':'swiglu','kv_address':'kv',
            'causal_softmax':'softmax','qk':'qk','pv':'pv'}.get(key,stage['math'])


def validate(sources):
    from kernel_mechanisms import DETAILS
    for rows in DETAILS.values():
        for _,alias,needle,_ in rows:
            resolve(sources,alias,needle)
    assert len(STAGES) == 13 and len({s['id'] for s in STAGES}) == 13
    used = {op for s in STAGES for _,op in s['operations']}
    assert used == set(OPS), (used-set(OPS), set(OPS)-used)
    for key,l in OPS.items():
        assert len(l['steps'])>=4 and l['diagram'] and l['equation'] and l['notes']
        assert set(l['related']) <= set(OPS), key
        for e in l['steps']:
            assert len(e['needle'].strip())>5, (key,'vague source needle')
            resolve(sources,e['alias'],e['needle'],e['occurrence'])
    return dict(revision=REVISION,stages=json.loads(json.dumps(STAGES)),operations={key:dict(title=l['title'],page=key+'.html',
                steps=[dict(alias=e['alias'],needle=e['needle'],occurrence=e['occurrence'],
                            line=resolve(sources,e['alias'],e['needle'],e['occurrence'])['line']) for e in l['steps']])
                for key,l in OPS.items()})


def build_pages(nav,sources,out,header,footer,md):
    manifest=validate(sources)
    folder=out/'kernels'; folder.mkdir(exist_ok=True)
    from rmsnorm_factory import content_script as rmsnorm_factory_script
    (folder/'rmsnorm_factory_content.js').write_text(rmsnorm_factory_script(sources, md))
    from rmsnorm_algo_py_mojo import build_page as build_rmsnorm_algo
    build_rmsnorm_algo(folder, sources, md,
                       lambda title, subtitle, body: page_shell(header, footer, nav, title, subtitle, body))
    for key,l in OPS.items():
        used=[s for s in STAGES if any(op==key for _,op in s['operations'])]
        body='<p class="kernel-summary">'+E(l['purpose'])+'</p>'
        body+='<div class="kernel-used"><b>Used at:</b> '+' · '.join(f'<a href="stage_{s["id"]}.html">{E(s["title"])}</a>' for s in used)+'</div>'
        if key == 'gather':
            from gather_file_walkthrough import cell as gather_file_cell
            body+=gather_file_cell(sources,md)
        body+='<details><summary>Locate this operation in the full model</summary>'+model_strip()+'</details>'
        if key == 'tokenizer':
            from tokenizer_trees import call_trees
            body+=call_trees(sources)
        body+='<section id="contract"><h2>Buffer contract · full dimensions</h2>'+contract_table(l)+'<pre class="kernel-diagram">'+E(l['diagram'])+'</pre><div class="kernel-equation">'+E(l['equation'])+'</div></section>'
        if key in ('linear','matmul','matmul_dispatch','weight_join'):
            body+=projection_table()
        body+=trace(sources,key,l,md)
        from kernel_mechanisms import microscope
        body+=microscope(sources,key)
        body+='<section id="invariants"><h2>Precision, fusion and invariants</h2><p>'+E(l['notes'])+'</p></section>'
        body+=backend_files(sources,key)
        body+='<section><h2>Continue with the connected operation</h2><p>'+' · '.join(f'<a href="{related}.html">{E(OPS[related]["title"])}</a>' for related in l['related'])+'</p><p>'
        body+=' · '.join(f'<a href="../architecture_math.html?stage={math_stage(key,s)}">Animate {E(s["title"])} math</a>' for s in used)
        body+='</p></section>'+runtime_links()
        page=page_shell(header,footer,nav,l['title'],l['purpose'],body)
        if key == 'embedding':
            from embedding_qna import STYLES
            page=page.replace('</head>', '<style>'+STYLES+'</style></head>')
        if key == 'rmsnorm':
            from rmsnorm_call_stack import STYLES as rmsnorm_styles
            page=page.replace('</head>', '<style>'+rmsnorm_styles+'</style></head>')
        if key == 'gather':
            from gather_file_walkthrough import STYLES as gather_file_styles
            page=page.replace('</head>', '<style>'+gather_file_styles+'</style><link rel="stylesheet" href="gather_mojo.css"></head>')
        controller = 'embedding_reader.js' if key == 'embedding' else 'kernel_trace.js'
        page=page.replace('</body>',f'<script src="{controller}"></script></body>')
        (folder/(key+'.html')).write_text(page)
    for i,s in enumerate(STAGES):
        body=model_strip(s['id'])+f'<section id="stage"><h2>{E(s["shape"])}</h2><p>{E(s["context"])}</p><div class="kernel-equation">{E(s["equation"])}</div></section>'
        body+='<section id="operations"><h2>Implementation chain · open each operation</h2><ol class="kernel-operation-list">'
        for label,key in s['operations']:
            l=OPS[key];link,_=source(sources,l['steps'][0])
            body+=f'<li><a href="{key}.html"><b>{E(label)}</b></a><p>{E(l["purpose"])}</p><div class="source-refs">{link}</div></li>'
        body+='</ol></section><div class="kernel-actions">'
        body+=f'<a href="../architecture_math.html?stage={s["math"]}&amp;pass=prefill">Animate prefill math</a><a href="../architecture_math.html?stage={s["math"]}&amp;pass=decode">Animate decode math</a>'
        from architecture_qna import href as qa_href
        body+=f'<a href="../{qa_href(s["qa"])}">Original prefill Q&amp;A</a><a href="../{qa_href(s["qa"],"decode")}">Original decode Q&amp;A</a></div>'
        body+=runtime_links()+'<nav class="page-turn">'
        if i: body+=f'<a href="stage_{STAGES[i-1]["id"]}.html">← Previous model stage</a>'
        if i+1<len(STAGES):body+=f'<a href="stage_{STAGES[i+1]["id"]}.html">Next model stage →</a>'
        body+='</nav>'
        (folder/('stage_'+s['id']+'.html')).write_text(page_shell(header,footer,nav,s['title'],s['shape'],body))
    body='<p>Start with a model stage. Open an operation for its equation, buffers, exact source steps and implementation invariants. These 13 implementation groups cover the math animation’s 23 steps: Q/K/V share a joined projection, and gate/up share an eligible joined projection. Repeated operations share guides; callers and dimensions remain stage-specific.</p>'+model_strip()+stage_table()
    body+='<section id="operations"><h2>Reusable implementation guides</h2><div class="kernel-guide-grid">'
    body+=''.join(f'<a href="{k}.html"><b>{E(l["title"])}</b><small>{E(l["purpose"])}</small></a>' for k,l in OPS.items())
    body+='</div></section>'+runtime_links()
    (folder/'index.html').write_text(page_shell(header,footer,nav,'Llama kernel implementation course','13 model stages · 28 reusable operation guides · exact offline source',body))
    (folder/'coverage.json').write_text(json.dumps(manifest,indent=2)+'\n')
    from kernel_reference import mojo_reader, plan_reader
    (folder/'read_mojo.html').write_text(page_shell(header,footer,nav,'Read a Mojo kernel without getting lost','Contract → parameters → views → participants → arithmetic → synchronization → output',mojo_reader(sources)))
    (folder/'plan.html').write_text(page_shell(header,footer,nav,'Kernel guide research and design','Source-grounded page plan and teaching decisions',plan_reader(sources)))
    from gather_mojo_lessons import build_pages as build_gather_lessons
    build_gather_lessons(folder, sources, md,
                        lambda title, subtitle, body: page_shell(header, footer, nav, title, subtitle, body))
    from rmsnorm_mojo import build_pages as build_rmsnorm_mojo
    build_rmsnorm_mojo(folder, sources, md,
                       lambda title, subtitle, body: page_shell(header, footer, nav, title, subtitle, body))
    from q_projection import build_pages as build_q_projection
    build_q_projection(folder, sources, md,
                       lambda title, subtitle, body: page_shell(header, footer, nav, title, subtitle, body))
    from heads_rope import build_pages as build_heads_rope
    build_heads_rope(folder, sources, md)
    from attention_ffn_guides import build_pages as build_attention_ffn_guides
    build_attention_ffn_guides(folder, sources, md, bases=('qk',))
    from gather_pipeline import build_page as gather_page, embedded_script, STYLES as gather_styles
    from tokenizer_call_stack import build_body as tokenizer_body
    combined_tokenizer = tokenizer_body(sources, md)
    # The complete article belongs to tokenizer.html; remove stale split output.
    (folder/'tokenizer_call_stack.html').unlink(missing_ok=True)
    (folder/'tokenizer_call_stack_content.js').write_text(
        embedded_script(combined_tokenizer, 'tokenizer-full-stack-content'))
    gather_body = gather_page(sources,md)
    page = page_shell(header,footer,nav,'Embedding gather: startup → compiler → execution',
                      'One source-linked call tree · graph IR and packaged Mojo · actual Llama geometry',
                      gather_body)
    page = page.replace('</head>', '<style>'+gather_styles+'</style></head>')
    (folder/'gather_pipeline.html').write_text(page)
    (folder/'gather_pipeline_content.js').write_text(embedded_script(gather_body))
    from embedding_call_stack import build_body as combined_body, split_body
    combined = combined_body(sources,md)
    startup, continuation, continuation_script = split_body(combined)
    followup = ('<script src="embedding_call_stack_compile_content.js"></script>'
                '<noscript><p><a href="embedding_call_stack_compile.html">'
                'Continue the tree: compilation → initialization → execution → reuse ↗'
                '</a></p></noscript>')
    page = page_shell(header,footer,nav,'0.0 · Full combined embedding call stack',
                      'All explanations from 01.1–01.9 and 02–05 · links return to the detailed sections',startup + followup)
    # The combined article's scoped styles live in the shared kernel stylesheet.
    (folder/'embedding_call_stack.html').write_text(page)
    (folder/'embedding_call_stack_content.js').write_text(embedded_script(startup,'embedding-call-stack-content'))
    (folder/'embedding_call_stack_compile_content.js').write_text(continuation_script)
    page = page_shell(header,footer,nav,'0.0 · Embedding tree continuation: compiler → execution',
                      'Portable second half · all source links work without JavaScript',
                      '<p><a href="embedding_call_stack.html">← Startup half / full combined tree</a></p>' + continuation)
    (folder/'embedding_call_stack_compile.html').write_text(page)
    for name in ASSETS:shutil.copyfile(HERE/name,folder/name)
