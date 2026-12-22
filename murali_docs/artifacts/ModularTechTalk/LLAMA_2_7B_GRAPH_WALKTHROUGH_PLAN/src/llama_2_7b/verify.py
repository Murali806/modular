#!/usr/bin/env python3
"""Check provenance, coverage and portable navigation without running MAX."""
import hashlib
import html
from html.parser import HTMLParser
import importlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import parse_qs, unquote, urlsplit

from catalog import HERE, OUT, REPO, REVISION, TASK, load_sources, resolve
from content import CHAPTERS
from coverage import MAPPING
from tree_links import TREE_LINKS, TREE_DETAILS


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.path, self.ids, self.links, self.refs = path, set(), [], []
        self.tree_links = 0
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids, (self.path.name, 'duplicate id', a['id'])
            self.ids.add(a['id'])
        for key in ('href', 'src'):
            if a.get(key):
                self.links.append((tag, key, a[key]))
        if 'data-source' in a:
            self.refs.append((a['data-source'], int(a['data-line'])))
        if 'tree-symbol' in a.get('class', '').split():
            self.tree_links += 1


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    for file in sorted(HERE.glob('chapters_*.py')):
        importlib.import_module(file.stem)
    sources = load_sources()
    manifest_text = (OUT/'sources/manifest.js').read_text()
    manifest = json.loads(manifest_text.removeprefix('window.LLAMA_SOURCES=').rstrip(';\n'))
    assert set(manifest) == set(sources)
    provenance = {'git_revision': 0, 'saved_snapshot': 0}
    for alias, spec in manifest.items():
        chunks = []
        for i, filename in enumerate(spec['chunks']):
            script = (OUT/filename).read_text()
            key = json.dumps(f'{alias}:{i}')
            prefix = f'window.LLAMA_CHUNKS=window.LLAMA_CHUNKS||{{}};window.LLAMA_CHUNKS[{key}]='
            assert script.startswith(prefix), filename
            chunks.append(json.loads(script[len(prefix):].rstrip(';\n')))
        text = ''.join(chunks)
        assert text == sources[alias]['text'], (alias, 'incomplete or changed source chunks')
        assert sha(text.encode()) == spec['sha256'], alias
        assert len(text.splitlines()) == spec['lines'], alias
        pinned = subprocess.run(['git', 'show', f'{REVISION}:{spec["path"]}'],
                                cwd=REPO, capture_output=True)
        if pinned.returncode == 0:
            assert sha(pinned.stdout) == spec['sha256'], (alias, 'source revision drift')
            provenance['git_revision'] += 1
        else:
            snapshot = TASK/'sources'/spec['path']
            assert snapshot.is_file() and sha(snapshot.read_bytes()) == spec['sha256'], alias
            # Compare with the tracked saved snapshot as an independent input.
            saved = subprocess.check_output(['git', 'show', f'HEAD:{snapshot.relative_to(REPO)}'], cwd=REPO)
            assert sha(saved) == spec['sha256'], (alias, 'saved snapshot drift')
            provenance['saved_snapshot'] += 1

    anchors = states = 0
    slugs = {c['slug'] for c in CHAPTERS}
    assert slugs == set(TREE_LINKS)
    for c in CHAPTERS:
        actors = {a['id'] for a in c['actors']}
        assert len(actors) == len(c['actors']), c['slug']
        assert all(a['owner'] and a['kind'] and a['purpose'] for a in c['actors'])
        specs = c['refs'] + [r for section in c['sections'] for r in section['refs']]
        for token, r in TREE_LINKS[c['slug']]:
            assert token in c['tree'], (c['slug'], token)
            specs.append(r)
        for route in [dict(id='main', steps=c['steps'])] + c['scenarios']:
            state = {a: {'state': '', 'slots': [], 'facts': []} for a in actors}
            for event in route['steps']:
                assert event['changes'] and event['refs'], (c['slug'], event['title'])
                assert set(event['changes']) <= actors
                assert all(len(edge) == 2 and set(edge) <= actors for edge in event['edges'])
                if event['transfer']:
                    assert {event['transfer'][0], event['transfer'][-1]} <= actors
                state.update(event['changes'])
                identities = [slot['id'] for value in state.values() for slot in value['slots']]
                assert len(identities) == len(set(identities)), (c['slug'], route['id'], event['title'])
                specs.extend(event['refs'])
                states += 1
        for r in specs:
            resolved = resolve(sources, r['file'], r['needle'], r.get('occurrence', 1))
            assert r['needle'] in sources[r['file']]['text'].splitlines()[resolved['line']-1]
            anchors += 1

    observed = {p.stem.removeprefix('max_example_04_') for p in (TASK/'link_htmls').glob('max_example_04*.html')}
    assert observed == set(MAPPING)
    coverage = json.loads((OUT/'coverage.json').read_text())
    assert {r['example'] for r in coverage} == {f'max_example_04_{key}.html' for key in MAPPING}
    assert all(set(r['lessons']) <= slugs for r in coverage)

    pages = {p.resolve(): Page(p) for p in OUT.rglob('*.html')}
    from architecture_pages import ledger, reports
    from architecture_stage_files import STAGE_FILES
    architecture_text = (OUT/'architecture.html').read_text()
    assert ledger(reports()[0], include_links=True, sources=sources) in architecture_text
    assert set(STAGE_FILES) == {row['id'] for row in reports()[0]['rows'] if row['id'] != 'attention'}
    assert architecture_text.count('class="ledger-file-list"') == 23
    assert '<th scope="col">Important files · top → bottom</th>' in architecture_text
    assert architecture_text.count('colspan="7"') == 2
    hardware_memory = (TASK/'link_htmls/driver_hardware/nvidia/memory_access_for_kernels.html').resolve()
    pages[hardware_memory] = Page(hardware_memory)
    assert hardware_memory.stat().st_size < 100 * 1024
    from embedding_call_stack import leaf_source_specs, node_source_specs
    _, embedding_leaf_refs = leaf_source_specs(
        (HERE/'embedding_call_stack.md').read_text(), sources)
    _, embedding_node_refs = node_source_specs(
        (HERE/'embedding_call_stack.md').read_text(), sources)
    embedding_source_links = [href
                             for filename in ('embedding_call_stack.html', 'embedding_call_stack_compile.html')
                             for tag, attr, href in pages[(OUT/'kernels'/filename).resolve()].links
                             if tag == 'a' and attr == 'href' and href.startswith('../sources.html?')]
    assert len(embedding_leaf_refs) == 185
    assert len(embedding_source_links) == len(embedding_node_refs) == 385
    expected_node_links = [f'../sources.html?file={ref["file"]}&line={ref["line"]}'
                           for ref in embedding_node_refs.values()]
    assert embedding_source_links == expected_node_links, 'embedding node source order/targets'
    startup_page = (OUT/'build_startup.html').read_text()
    assert all(f'id="q{i}"' in startup_page for i in range(1,16))
    assert startup_page.count('class="tree-symbol tree-explanation"') == len(TREE_DETAILS['build_startup'])
    for target in TREE_DETAILS['build_startup'].values():
        assert f'href="#{target}"' in startup_page
    # The exact source-derived inventory must survive generation and splitting.
    from startup_catalog import packages, registrations, describe
    from collections import Counter
    package_manifest = json.loads((OUT/'startup_packages.json').read_text())
    assert package_manifest['revision'] == REVISION
    assert [(r['name'],r['label'],r['root']) for r in package_manifest['packages']] == packages(REPO)
    inventory = [r for p in sorted(OUT.glob('startup_inventory_*.json')) for r in json.loads(p.read_text())]
    expected = registrations(sources)
    signature = lambda r: (r['file'],r['line'],r['kind'],r['op'],r['symbol'],tuple(r['device'].items()))
    assert sorted(map(signature,inventory)) == sorted(map(signature,expected)), 'registered inventory differs from source'
    assert Counter(r['kind'] for r in inventory) == {'register':402,'register_internal':49,'register_shape_function':97}
    for r in inventory:
        original = next(e for e in expected if signature(e)==signature(r))
        assert r['description'] == describe(original) and '\n' not in r['description']
        assert r['fragment'] in pages[(OUT/r['page']).resolve()].ids
        assert not ('documentation example' in r['description'].lower())
    assert len({(r['op'],tuple(r['device'].items())) for r in inventory if r['op']=='mo.matmul'}) == 3
    # Independently audit the focused map against actual pinned package inputs.
    from startup_llama_files import validate_files
    focused = validate_files(REPO,sources)
    saved_focused = json.loads((OUT/'startup_llama_kernels.json').read_text())
    assert saved_focused['revision'] == REVISION
    assert saved_focused['files'] == focused['files']
    assert saved_focused['caller_edges'] == focused['caller_edges']
    for package in saved_focused['packages']:
        prepared = json.loads((OUT/package['file_list']).read_text())
        pinned_paths = subprocess.check_output(
            ['git','ls-tree','-r','--name-only',REVISION,'--',package['root']], cwd=REPO).decode().splitlines()
        assert prepared['files'] == sorted(p for p in pinned_paths if p.endswith('.mojo')), package['name']
        assert package['count'] == len(prepared['files'])
        assert prepared == next(p for p in focused['packages'] if p['name']==package['name'])
    for row in saved_focused['files']:
        page = pages[(OUT/row['page']).resolve()]
        assert 'file-'+row['alias'] in page.ids
        assert (row['alias'],row['line']) in page.refs
        assert row['sha256'] == manifest[row['alias']]['sha256']
    assert 'startup_llama_kernels.html#prep' in startup_page
    assert 'startup_llama_device_kernels.html' in startup_page
    # New nested guides must preserve each original stage and every named operation.
    from kernel_pages import validate as validate_kernel_guides, snippet
    from kernel_lessons import OPS as KERNEL_OPS
    kernel_manifest = validate_kernel_guides(sources)
    assert json.loads((OUT/'kernels/coverage.json').read_text()) == kernel_manifest
    assert len(kernel_manifest['stages']) == 13 and len(kernel_manifest['operations']) == 28
    kernel_steps = sum(len(op['steps']) for op in kernel_manifest['operations'].values())
    for stage in kernel_manifest['stages']:
        assert f'data-kernel-stage="{stage["id"]}"' in (OUT/'startup_llama_kernels.html').read_text()
        assert (OUT/'kernels'/('stage_'+stage['id']+'.html')).is_file()
        for label, op in stage['operations']:
            assert f'data-kernel-op="{op}" href="kernels/{op}.html">{html.escape(label)}</a>' in (OUT/'startup_llama_kernels.html').read_text()
    for key, lesson in KERNEL_OPS.items():
        path = OUT/'kernels'/(key+'.html')
        text = path.read_text()
        ids = pages[path.resolve()].ids
        assert {'contract', 'implementation', 'invariants'} <= ids
        if key == 'embedding':
            assert {'embedding-call-stack', 'embedding-gather-cell'} <= ids
            assert not {'kernel-trace', 'kernel-data'} & ids
        else:
            assert {'kernel-trace', 'kernel-data'} <= ids
        for event in lesson['steps']:
            spec = resolve(sources,event['alias'],event['needle'],event['occurrence'])
            assert snippet(sources,event,spec) in text, (key,'source excerpt changed')
    # Specifically rule out the similarly-named continuous cache key accessor.
    cache_page = (OUT/'kernels/kv_address.html').read_text()
    paged_key_line = resolve(sources,'kv_types','return self._get_cache[0](layer_idx)',2)['line']
    assert ('kv_types',paged_key_line) in pages[(OUT/'kernels/kv_address.html').resolve()].refs
    # Tokenizer symbols must resolve to the real text implementation, not its
    # earlier identity tokenizer; the startup caller must be retrieve_factory.
    from tokenizer_trees import SYMBOLS, TREES
    tokenizer_page = pages[(OUT/'kernels/tokenizer.html').resolve()]
    assert {'tokenizer-call-stack', 'tokenizer-handoff'} | {'tokenizer-'+tree[0] for tree in TREES} <= tokenizer_page.ids
    for symbol, (alias, needle, occurrence) in SYMBOLS.items():
        line = resolve(sources,alias,needle,occurrence)['line']
        assert (alias,line) in tokenizer_page.refs, symbol
    text_class = resolve(sources,'kernel_tokenizer','class TextTokenizer(')['line']
    next_class = resolve(sources,'kernel_tokenizer','class ReasoningTextTokenizer(')['line']
    for symbol in ('TextTokenizer.encode', 'TextTokenizer.decode', 'TextTokenizer.new_context'):
        alias,needle,occurrence = SYMBOLS[symbol]
        assert text_class < resolve(sources,alias,needle,occurrence)['line'] < next_class
    alias,needle,occurrence = SYMBOLS['arch.tokenizer(...)']
    assert resolve(sources,alias,needle,occurrence)['line'] > resolve(sources,'registry','    def retrieve_factory(')['line']
    from tokenizer_startup import BRANCH_LINKS, report as tokenizer_example_report
    assert {'tokenizer-startup-examples'} | {'startup-'+key for _,key in BRANCH_LINKS} <= tokenizer_page.ids
    tokenizer_examples = tokenizer_example_report()
    assert tokenizer_examples['source_revision'] == REVISION
    for row in tokenizer_examples['source_bodies']:
        actual = next(s for s in sources.values() if s['path'] == row['path'])
        assert row['sha256'] == actual['sha256'], row['path']
    tokenizer_text = (OUT/'kernels/tokenizer.html').read_text()
    for row in tokenizer_examples['text_cases']:
        assert html.escape(str(row['ids'])) in tokenizer_text
    from build import md
    from gather_pipeline import embedded_script
    from tokenizer_call_stack import build_body as tokenizer_body, cell as tokenizer_cell
    combined_tokenizer = tokenizer_body(sources, md)
    assert tokenizer_cell() in tokenizer_text
    assert tokenizer_text.index('id="tokenizer-full-call-stack"') < tokenizer_text.index('id="tokenizer-startup"')
    assert 'id="tokenizer-buffer-handoff"' in tokenizer_text
    assert not (OUT/'kernels/tokenizer_call_stack.html').exists()
    assert 'tokenizer_call_stack.html' not in tokenizer_text + combined_tokenizer
    assert (OUT/'kernels/tokenizer_call_stack_content.js').read_text() == embedded_script(
        combined_tokenizer, 'tokenizer-full-stack-content')
    # Validate the assembled lesson, including article anchors and source links
    # loaded synchronously by its local script, as one navigable document.
    pages[(OUT/'kernels/tokenizer.html').resolve()].feed(combined_tokenizer)
    links = inline_refs = reading_links = 0
    for path, page in list(pages.items()):
        if path.parent == OUT.resolve() and path.stem in slugs:
            assert page.tree_links >= 2, path.name
            assert {'call-tree', 'animation', 'deep-dive', 'event-transcript'} <= page.ids
        for alias, line in page.refs:
            assert alias in manifest and 1 <= line <= manifest[alias]['lines'], (path.name, alias, line)
            inline_refs += 1
        for tag, attr, href in page.links:
            parsed = urlsplit(href)
            # Optional research citations are navigation, never page resources.
            # Keep every script/style/image and all source-reader links local.
            if (path == (OUT/'kernels/tokenizer.html').resolve()
                    and tag == 'a' and attr == 'href' and parsed.scheme == 'https'):
                assert href in {
                    'https://huggingface.co/docs/transformers/v4.50.0/en/main_classes/tokenizer',
                    'https://huggingface.co/docs/tokenizers/v0.23.3/api/decoders',
                }, ('unexpected tokenizer reading reference', href)
                reading_links += 1
                continue
            if (path == hardware_memory and tag == 'a' and attr == 'href'
                    and parsed.scheme == 'https'):
                assert parsed.netloc in {'docs.nvidia.com', 'developer.nvidia.com'}, (
                    'unexpected hardware reading reference', href)
                reading_links += 1
                continue
            if (path == (OUT/'kernels/gather_mojo_row_copy.html').resolve()
                    and tag == 'a' and attr == 'href' and parsed.scheme == 'https'):
                assert href in {
                    'https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/',
                    'https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/',
                    'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/',
                }, ('unexpected row-copy reading reference', href)
                reading_links += 1
                continue
            if (path == (OUT/'kernels/gather_mojo_helpers.html').resolve()
                    and tag == 'a' and attr == 'href' and parsed.scheme == 'https'):
                assert parsed.netloc in {
                    'www.modular.com', 'mojolang.org', 'fnands.com',
                    'kaka.bearblog.dev', 'ruhati.net',
                }, ('unexpected reading reference', href)
                reading_links += 1
                continue
            if (path == (OUT/'kernels/gather_gpu_walkthrough.html').resolve()
                    and tag == 'a' and attr == 'href' and parsed.scheme == 'https'):
                assert href in {
                    'https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html',
                    'https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html#use-in-cuda-graphs',
                    'https://max.modular.com/api/mojo/max/gpu/primitives/grid_controls/PDL/',
                    'https://docs.nvidia.com/cutlass/latest/media/docs/cpp/dependent_kernel_launch.html',
                }, ('unexpected grid-stride reading reference', href)
                reading_links += 1
                continue
            assert not parsed.scheme and not parsed.netloc, (path.name, 'nonportable link', href)
            target = (path.parent/unquote(parsed.path)).resolve() if parsed.path else path
            assert target.is_file(), (path.name, 'missing target', href)
            if parsed.fragment:
                if target not in pages:
                    pages[target] = Page(target)
                assert unquote(parsed.fragment) in pages[target].ids, (path.name, 'missing fragment', href)
            if target.name == 'sources.html' and parsed.query:
                query = parse_qs(parsed.query)
                alias, line = query['file'][0], int(query['line'][0])
                assert alias in manifest and 1 <= line <= manifest[alias]['lines']
            links += 1

    text_path = TASK/'MAX_SERVE_LLAMA2_7B_STARTUP_CALL_STACK.txt'
    startup = (TASK/'max_serve_llama2_7b_startup_call_stack.html').read_text()
    stack = json.loads(re.search(r'<script\b[^>]*id="stack-data"[^>]*>(.*?)</script>', startup, re.S)[1])
    assert stack['text'] == text_path.read_text(), 'startup embedded text differs from TXT'
    new_link = 'link_htmls/llama_2_7b/index.html'
    assert startup.count(new_link) == 3 and text_path.read_text().count(new_link) == 1
    assert re.search(r'<a class="tree-doc-link"[^>]*href="'+re.escape(new_link)+'"', startup)

    files = [p for p in OUT.rglob('*') if p.is_file()]
    from architecture_qna import CONVERSATION, STAGE_CONTEXT, SOURCE_NAME, GROUPS, OWNERS, STAGES, conversation, render_original, sections
    from build import md
    pairs, original_rows = conversation()
    qa_manifest = json.loads((OUT/'qna_manifest.json').read_text())
    assert (OUT/'qna_conversation.md').read_bytes() == CONVERSATION.read_bytes(), 'conversation snapshot drift'
    assert qa_manifest['sha256'] == sha(CONVERSATION.read_bytes())
    assert qa_manifest['source_name'] == SOURCE_NAME == 'Download the new conversation transcript.md'
    assert qa_manifest['sha256'] == 'f8acbdf9ade97aa4bdb4d604da31f5432ecd020bd8ac5dc627161c6e50bf44e8'
    assert qa_manifest['bytes'] == CONVERSATION.stat().st_size == 83028
    assert qa_manifest['recorded_questions'] == 10 and qa_manifest['missing_question_ids'] == [11]
    assert (OUT/'qna_stage_context.md').read_bytes() == STAGE_CONTEXT.read_bytes()
    assert qa_manifest['stage_context_sha256'] == sha(STAGE_CONTEXT.read_bytes())
    original_js = (OUT/'qna_conversation.js').read_text()
    assert json.loads(original_js.removeprefix('window.LlamaQnAMarkdown=').rstrip(';\n')) == CONVERSATION.read_text()
    assert len(qa_manifest['questions']) == len(pairs) == 11
    source_text = CONVERSATION.read_bytes().decode('utf-8')
    spans = []
    for pair in pairs:
        text = (OUT/(OWNERS[pair['id']]+'.html')).read_text()
        prefix = f'qa-{pair["id"]:02d}'
        if pair['question']:
            assert render_original(pair['question'], f'question-{pair["id"]:02d}') in text, ('question changed', pair['id'])
        else:
            assert 'qa-missing-question' in text and 'data-qa-question-original' not in text
        assert '<div class="qa-original" data-qa-original>'+render_original(pair['answer'],prefix)+'</div>' in text, ('answer changed', pair['id'])
        assert '<pre data-qa-markdown>'+html.escape(pair['answer'])+'</pre>' in text, ('Markdown changed', pair['id'])
        saved = next(q for q in qa_manifest['questions'] if q['id']==pair['id'])
        assert saved['answer_sha256'] == sha(pair['answer'].encode())
        for kind in ('question', 'answer'):
            span = saved[kind+'_span']
            if span is None:
                assert not pair[kind] and saved[kind+'_sha256'] is None
            else:
                spans.append(span)
                assert source_text[slice(*span)] == pair[kind], ('source slice changed', pair['id'], kind)
                assert saved[kind+'_sha256'] == sha(pair[kind].encode())
        for anchor, title in sections(pair['answer'],prefix):
            assert f'id="{anchor}"' in text
            assert {'anchor':anchor,'title':title} in saved['sections']
    # Independently prove the parser omitted only blank lines and conversation
    # separators, never an exchange, equation or diagram between source spans.
    last = 0
    for start,end in sorted(spans):
        assert re.fullmatch(r'[\r\n \t-]*', source_text[last:start]), ('unparsed transcript content',last,start)
        last = end
    assert not source_text[last:].strip()
    index = (OUT/'qna_index.html').read_text()
    for stage, original in zip(STAGES,original_rows):
        assert f'id="stage-{stage}"' in index
        assert ''.join(f'<td>{md(cell)}</td>' for cell in original) in index, ('stage-table text changed', stage)
    assert all(p.stat().st_size <= 100*1024 for p in files), 'generated file exceeds 100 KiB'
    assert not any(p.suffix in {'.png', '.pdf', '.mef', '.bin', '.safetensors'} for p in files)
    report = dict(lessons=len(CHAPTERS), routes=len(CHAPTERS)+sum(len(c['scenarios']) for c in CHAPTERS),
                  states=states, author_anchors=anchors, rendered_source_links=inline_refs,
                  embedding_leaf_source_links=len(embedding_leaf_refs),
                  embedding_parent_source_links=len(embedding_node_refs)-len(embedding_leaf_refs),
                  local_links=links, optional_reading_links=reading_links,
                  complete_sources=len(sources), provenance=provenance,
                  kernel_stage_pages=13, kernel_operation_pages=28, kernel_source_steps=kernel_steps,
                  llama_mapped_files=len(focused['files']),
                  llama_caller_edges=len(focused['caller_edges']),
                  prepared_package_lists=len(focused['packages']),
                  prepared_mojo_source_inputs=sum(len(p['files']) for p in focused['packages']),
                  example_04_companions=len(coverage), files=len(files),
                  total_bytes=sum(p.stat().st_size for p in files),
                  largest_file_bytes=max(p.stat().st_size for p in files),
                  largest_html_bytes=max(p.stat().st_size for p in OUT.rglob('*.html')),
                  original_qna_answers=len(pairs), recorded_qna_questions=qa_manifest['recorded_questions'],
                  qna_pages=len(GROUPS)+1, full_transcript_bytes=qa_manifest['bytes'],
                  original_conversation_sha256=qa_manifest['sha256'])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
