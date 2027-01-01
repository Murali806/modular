#!/usr/bin/env python3
"""CPU arithmetic checks for the reader's examples, not MAX model inference."""
from pathlib import Path
import hashlib
import json
import math
import re
import struct

BASE=Path(__file__).resolve().parent.parent
ROOT=next(p for p in BASE.parents if (p/'max/python/max').is_dir())
cfg=json.loads((BASE/'evidence/minimax_m2_7_config.json').read_text())
assert (cfg['hidden_size'],cfg['num_hidden_layers'],cfg['vocab_size'])==(3072,62,200064)
assert (cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['head_dim'])==(48,8,128)
assert (cfg['num_local_experts'],cfg['num_experts_per_tok'],cfg['intermediate_size'])==(256,8,1536)
assert cfg['rotary_dim']==64 and cfg.get('partial_rotary_factor',cfg['rotary_dim']/cfg['head_dim'])==.5

# Geometry and bytes are computed independently of rendered prose.
assert 48*128+2*8*128==8192
assert 200064//8==25008 and 48//8==6
assert 512*8==4096 and 256//8==32
assert math.ceil(64/4)==16 and 4*32==128 and 7*32==224
assert 3072//128==24 and 1536//128==12 and 128//32==4
assert 64*8192*2==2**20
assert 6144*3072==18*2**20
assert 200064*3072*2/2**20==1172.25
assert 25008*3072*2/2**20==146.53125
assert 2*8*128*2*62/1024==248
assert 64*128+128*128+64*4+2*8==24848

# RMSNorm watch: the two traversals cover all 3072 channels exactly once
# each. Compare the thread/warp partition with the direct whole-row sum.
values = [1 + col // 512 for col in range(cfg['hidden_size'])]
groups = [list(range(tid * 8, len(values), 256 * 8)) for tid in range(256)]
assert sorted(col for starts in groups for start in starts for col in range(start, start + 8)) == list(range(len(values)))
assert groups[12] == [96, 2144] and len(groups[128]) == 1
thread_sums = [sum(v*v for start in starts for v in values[start:start+8]) for starts in groups]
warp_sums = [sum(thread_sums[start:start+32]) for start in range(0, 256, 32)]
assert thread_sums[12] == 208
assert warp_sums == [6656, 6656, 10240, 10240, 2304, 2304, 4096, 4096]
assert sum(warp_sums) == sum(v*v for v in values) == 46592
inv_rms = 1 / math.sqrt(sum(warp_sums) / len(values) + cfg['rms_norm_eps'])

def to_bf16(value):
    bits, = struct.unpack('>I', struct.pack('>f', value))
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack('>f', struct.pack('>I', rounded))[0]

assert [to_bf16(values[start] * inv_rms) for start in groups[12]] == [0.255859375, 1.28125]

# Partial RoPE rotates prefix pairs and preserves each pair's squared norm.
original=[float(i%11-5) for i in range(128)]
rotated=original.copy()
for j in range(32):
    a,b=original[j],original[j+32]
    angle=5*(5000000**(-2*j/64))
    c,s=math.cos(angle),math.sin(angle)
    rotated[j],rotated[j+32]=a*c-b*s,a*s+b*c
    assert math.isclose(a*a+b*b,rotated[j]**2+rotated[j+32]**2,abs_tol=1e-10)
assert rotated[64:]==original[64:]

# Tile-by-tile online softmax must equal the direct six-key calculation.
scores=[.2,-.4,1.1,.6,-.8,.3];values=[2,4,-1,3,5,7]
direct=sum(math.exp(s)*v for s,v in zip(scores,values))/sum(map(math.exp,scores))
m,l,o=-math.inf,0.,0.
for j in range(0,6,2):
    tile=scores[j:j+2];new_m=max(m,max(tile))
    a=0. if m==-math.inf else math.exp(m-new_m)
    probs=[math.exp(s-new_m) for s in tile]
    l=a*l+sum(probs);o=a*o+sum(p*v for p,v in zip(probs,values[j:j+2]));m=new_m
assert math.isclose(direct,o/l,rel_tol=1e-14)

# Biased selection and unbiased mixture weights are different computations.
s=[.01]*256;bias=[0.]*256
experts=[2,35,68,101,134,167,200,233]
selected_scores=[.9,.8,.7,.6,.5,.4,.3,.2]
for e,v in zip(experts,selected_scores):s[e]=v
bias[10]=.95
selected=sorted(range(256),key=lambda e:(-(s[e]+bias[e]),e))[:8]
assert 10 in selected and 233 not in selected
weights=[s[e]/sum(s[x] for x in selected) for e in selected]
assert math.isclose(sum(weights),1)
assert weights[selected.index(10)]<.01

# The stepper's illustrative eight-route coordinate sum.
num=sum(s*v for s,v in zip(selected_scores,range(10,81,10)))
assert math.isclose(num,156) and math.isclose(sum(selected_scores),4.4)
assert math.isclose(num/sum(selected_scores),35.45454545454545)

# Round-trip routing metadata restores origin, irrespective of receive order.
messages=[]
for src in range(8):
    for token in range(64):
        for slot,e in enumerate(experts):
            messages.append((e//32,e%32,src,token,slot))
assert len(messages)==4096
restored={(src,t):[None]*8 for src in range(8) for t in range(64)}
for dest,local,src,t,slot in reversed(messages):
    assert dest*32+local==experts[slot]
    restored[src,t][slot]=10*(slot+1)
assert all(v==list(range(10,81,10)) for v in restored.values())

# Captured source hashes still equal original source bytes; links resolve.
manifest=json.loads((BASE/'evidence/deep_source_manifest.json').read_text())
for item in manifest.values():
    data=(ROOT/item['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==item['sha256'],item['path']
for name in ['full_call_stack.html','kernel_math_py_mojo.html']:
    page=(BASE/'link_htmls/minimax_m2_7'/name).read_text()
    assert not re.search(r'\[\[[^\n]*?\]\]',page),f'unresolved source token: {name}'
    # Animation watch strings deliberately keep marks for deep_reader.js.
    static_markup = re.sub(r'<script type="application/json">.*?</script>', '', page, flags=re.S)
    assert not re.search(r'\{(?:MEM|GPU|SYNC|IR|SHAPE|HOST|OUTPUT):',static_markup),f'unresolved mark: {name}'
inventory=json.loads((BASE/'link_htmls/minimax_m2_7/full_call_stack_inventory.json').read_text())
ids={n['id'] for n in inventory};assert len(ids)==len(inventory)
assert len([n for n in inventory if not n['parent']])==1
assert all(not n['parent'] or n['parent'] in ids for n in inventory)
print(f'CPU-RUN: pinned shapes, byte counts, RMSNorm watch, RoPE, online softmax, routing/combine, {len(manifest)} source hashes and {len(inventory)} connected nodes passed.')
