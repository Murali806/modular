#!/usr/bin/env python3
"""Independent CPU reference for the FP8 lesson; no MAX/GPU execution."""

from collections import Counter
from pathlib import Path
import json
import math
import struct
import subprocess

BASE = Path(__file__).resolve().parent.parent
ROOT = next(p for p in BASE.parents if (p / 'max/python/max').is_dir())
CFG = json.loads((BASE / 'evidence/minimax_m2_7_config.json').read_text())
assert CFG['hidden_size'] == 3072
assert CFG['quantization_config']['weight_block_size'] == [128,128]
assert CFG['quantization_config']['activation_scheme'] == 'dynamic'
assert CFG['quantization_config']['fmt'] == 'float8_e4m3fn'


def f32(value):
    try:
        return struct.unpack('f', struct.pack('f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def e4m3(value):
    """Round analytically using the exponent's ULP; Python round is ties-even."""
    mag = min(448, abs(value))
    if mag == 0:
        return 0.0
    step = 2 ** max(-9, math.floor(math.log2(mag)) - 3)
    rounded = min(448, round(mag / step) * step)
    return math.copysign(rounded, value)


def quant_group(values):
    maximum = max(map(abs, values))
    scale = f32(min(maximum, 1200) / 448)
    inv = 0.0 if scale == 0 else f32(1 / scale)
    inv = inv if math.isfinite(inv) else 0.0
    return scale, [e4m3(f32(x * inv)) for x in values]


def x_value(row, col):
    group, inner = divmod(col, 128)
    lane, slot = divmod(inner, 16)
    base = [1,-2,3,-4,5,-6,7,-7][lane]
    if lane == 0 and slot < 2:
        base = [1.0625,1.09375][slot]
    return base * 2 ** ((row + group) % 3 - 1)


# Validate actual launch-address coverage, including partial rows and padding.
for rows in [1,3,16,17,61,64,65]:
    padded = math.ceil(rows / 4) * 4
    writes, scale_writes = Counter(), Counter()
    for bx in range(math.ceil(rows / 16)):
        for group in range(24):
            for tid in range(128):
                warp, lane = divmod(tid, 32)
                row = 16 * bx + 4 * warp + lane // 8
                col = 128 * group + (lane % 8) * 16
                if row >= rows:
                    continue
                writes.update(row * 3072 + d for d in range(col,col+16))
                if lane % 8 == 0:
                    scale_writes[group * padded + row] += 1
    assert len(writes) == rows * 3072 and set(writes.values()) == {1}
    assert len(scale_writes) == rows * 24 and set(scale_writes.values()) == {1}
    assert all(offset % padded < rows for offset in scale_writes)

assert math.ceil(64/16)*24 == 96
assert 96*128 == 12288 and 12288*16 == 64*3072
assert 64*3072 == 192*1024 and 24*64*4 == 6*1024
assert 8192*3072 == 24*1024**2
assert (5*3072+320, (2*64+5)*4) == (15680, 532)

# Direct group maths, independent of the animation's lane ownership.
group = [x_value(5,col) for col in range(256,384)]
scale, values = quant_group(group)
assert scale == 1/64
assert values[:2] == [64,72]
assert values[64:80] == [320]*16
assert values[-16:] == [-448]*16
assert sum(group) == -47.84375
assert sum(values) * scale == -47.875
assert e4m3(68) == 64 and e4m3(70) == 72
assert e4m3(-68) == -64 and e4m3(1/1024) == 0
assert e4m3(448) == 448 and e4m3(480) == 448
assert quant_group([0.0]*128) == (0.0,[0.0]*128)
tiny_scale, tiny_values = quant_group([f32((i%8+1)*2**-130) for i in range(128)])
assert tiny_scale > 0 and tiny_values == [0.0]*128
clip_scale, clip_values = quant_group([1792.0,-1792.0]+[0.0]*126)
assert clip_values[:2] == [448,-448]
assert math.isclose(clip_scale*448,1200,rel_tol=1e-6)

# One complete 3072-term dot product; reconstructed teaching weights equal 1.
direct = sum(x_value(5,k) for k in range(3072))
terms, flat_fp8 = [], []
for b in range(24):
    s, q = quant_group([x_value(5,k) for k in range(b*128,(b+1)*128)])
    terms.append(s * (1/8) * sum(v*8 for v in q))
    flat_fp8.extend(q)
assert direct == -1339.625 and sum(terms) == -1340.5
assert sum(flat_fp8) * s != sum(terms)  # A single last-group scale gives a wrong dot product.

# The expert path's cap changes assignment, never valid row coverage.
capacity, groups, sms = 4096, 12, 148
gx = min(math.ceil(capacity/16), math.ceil(sms*12/groups))
assert gx == 148
for live_rows in [0,37,2369,4096]:
    seen = Counter()
    for bx in range(gx):
        for tile in range(16*bx, live_rows,16*gx):
            seen.update(row for row in range(tile,tile+16) if row<live_rows)
    assert set(seen) == set(range(live_rows)) and all(v==1 for v in seen.values())

# Prove preservation against the actual pre-edit checkpoint, not just the renderer.
for filename, start, end in [
    ('link_htmls/minimax_m2_7/kernel_math_py_mojo.html',
     '<details class="math-section" id="quant-math">',
     '<details class="math-section" id="qkv-math">'),
    ('src/kernel_math.md','@@ quant-math |','@@ qkv-math |'),
]:
    path = BASE / filename
    previous = subprocess.check_output(
        ['git','show',f'minimax-stage03-before-rewrite:{path.relative_to(ROOT)}'], cwd=ROOT, text=True)
    current = path.read_text()
    assert previous[:previous.index(start)] == current[:current.index(start)]
    assert previous[previous.index(end):] == current[current.index(end):]

print('CPU-RUN: all output addresses/scales for seven row counts, FP8 ties/zero/tiny/clipping, '
      'full 3072-term scaled dot product, bounded-grid coverage and unchanged other stages passed.')
