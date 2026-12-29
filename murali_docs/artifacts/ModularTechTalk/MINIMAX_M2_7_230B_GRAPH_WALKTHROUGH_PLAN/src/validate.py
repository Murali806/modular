#!/usr/bin/env python3
"""Check links, source evidence and the numerical claims in the lesson."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import hashlib
import json
import math

BASE = Path(__file__).resolve().parent.parent
ROOT = next(p for p in BASE.parents if (p/'max/python/max').is_dir())
OUT = BASE/'link_htmls/minimax_m2_7'


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.path, self.ids, self.links = path, set(), []
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids, (self.path, 'duplicate id', a['id'])
            self.ids.add(a['id'])
        for attribute in ['href', 'src']:
            if attribute in a:
                self.links.append(a[attribute])


pages = {p: Page(p) for p in OUT.rglob('*.html')}
checked = 0
for path, page in list(pages.items()):
    assert '{asset}' not in path.read_text()
    for href in page.links:
        split = urlsplit(href)
        if split.scheme or split.netloc:
            continue
        target = (path.parent/unquote(split.path)).resolve() if split.path else path
        assert target.exists(), (path, href, 'missing target')
        if split.fragment and target.suffix == '.html' and target.name != 'sources.html':
            if target not in pages:
                pages[target] = Page(target)
            assert unquote(split.fragment) in pages[target].ids, (path, href, 'missing anchor')
        checked += 1

manifest = json.loads((BASE/'evidence/source_manifest.json').read_text())
for entry in manifest.values():
    raw = (ROOT/entry['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry['sha256']
links = json.loads((BASE/'evidence/source_links.json').read_text())
for link in links:
    line = (ROOT/link['file']).read_text().splitlines()[link['line']-1]
    assert link['needle'] in line, link

cfg = json.loads((BASE/'evidence/minimax_m2_7_config.json').read_text())
assert (cfg['hidden_size'],cfg['intermediate_size'],cfg['num_local_experts'],cfg['num_experts_per_tok']) == (3072,1536,256,8)
assert (cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['rotary_dim'],cfg['head_dim']) == (48,8,64,128)
one = 3*cfg['hidden_size']*cfg['intermediate_size']
assert one == 14_155_776
assert one*256*62 == 224_680_476_672
assert one*8*62 == 7_021_264_896
assert 32*3072*3072//2**20 == 288
assert 32*3072*1536//2**20 == 144
scores = [.9,.8,.7,.6,.5,.4,.3,.2]
values = [10,20,30,40,50,60,70,80]
assert math.isclose(sum(scores),4.4)
weighted = sum(s*v for s,v in zip(scores,values))/sum(scores)
assert math.isclose(weighted,35.45454545454545)
assert 512*8 == 4096 and 32*math.ceil(16/64)*(3072//128) == 768
assert 64*128 + 128*128 == 24*1024
print(json.dumps({'html_pages':len(list(OUT.rglob('*.html'))),'local_links':checked,
                  'source_snapshots':len(manifest),'source_links':len(links),
                  'math':'PASS','result':'PASS'},indent=2))
