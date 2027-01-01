(() => {
  'use strict';
  const el = document.querySelector('[data-fp8-watch]');
  if (!el || el.dataset.ready) return;
  el.dataset.ready = 'true';
  const q = selector => el.querySelector(selector);
  const scenes = JSON.parse(q('[data-fp8-scenes]').textContent);
  const f32 = Math.fround;
  const safe = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const mark = (kind, value) => `<mark class="hl-${kind}">${safe(value)}</mark>`;
  const input = value => mark('shape', value), output = value => mark('output', value);
  const gpu = value => mark('gpu', value), sync = value => mark('sync', value);
  const fmt = value => value === 0 ? '0' : Number(value.toPrecision(9)).toString();
  const short = value => value === 0 ? '0' : Number(value.toPrecision(5)).toString();
  const finiteE4m3 = Array.from({length:127}, (_, code) => {
    const exponent = code >>> 3, mantissa = code & 7;
    return {code, value:exponent === 0 ? mantissa / 512 : (1 + mantissa / 8) * 2 ** (exponent - 7)};
  });
  function fp8(value) {
    const magnitude = Math.min(448, Math.abs(value));
    let best = finiteE4m3[0], distance = magnitude;
    for (const candidate of finiteE4m3) {
      const next = Math.abs(candidate.value - magnitude);
      if (next < distance || (next === distance && (candidate.code & 1) === 0)) {
        best = candidate; distance = next;
      }
    }
    return value < 0 ? -best.value : best.value;
  }
  const integer = (node, maximum, minimum = 0) => {
    const candidate = Number(node.value);
    const value = Math.max(minimum, Math.min(maximum, Number.isFinite(candidate) ? Math.trunc(candidate) : minimum));
    node.value = String(value);
    return value;
  };
  let step = 0, timer = null;
  function stop() {
    clearInterval(timer); timer = null;
    q('[data-fp8-play]').textContent = 'Play';
  }
  function render() {
    const rows = integer(q('[data-fp8-rows]'), 64, 1);
    const gx = Math.ceil(rows / 16), paddedRows = Math.ceil(rows / 4) * 4;
    q('[data-fp8-bx]').max = String(gx - 1);
    const bx = integer(q('[data-fp8-bx]'), gx - 1);
    const group = integer(q('[data-fp8-group]'), 23);
    const tid = integer(q('[data-fp8-thread]'), 127);
    const mode = q('[data-fp8-values]').value;
    const warp = Math.floor(tid / 32), lane = tid % 32, inGroup = lane % 8;
    const row = bx * 16 + warp * 4 + Math.floor(lane / 8);
    const col = group * 128 + inGroup * 16;
    const live = row < rows;
    const leader = tid - inGroup;
    const factor = mode === 'zero' ? 0 : mode === 'tiny' ? 2 ** -130 : mode === 'clip' ? 256 : 2 ** ((row + group) % 3 - 1);
    const laneValues = [1,-2,3,-4,5,-6,7,-7];
    const vectors = laneValues.map((v, l) => Array.from({length:16}, (_, j) => {
      const base = l === 0 && j < 2 ? [1.0625,1.09375][j] : v;
      return live ? f32(base * factor) : 0;
    }));
    const partials = vectors.map(values => Math.max(...values.map(Math.abs)));
    const rounds = [partials];
    for (const offset of [4,2,1]) rounds.push(rounds[rounds.length - 1].map((v, l, prior) => Math.max(v, prior[l ^ offset])));
    const amax = rounds[3][inGroup];
    const scale = f32(Math.min(amax, 1200) / 448);
    const reciprocalCandidate = scale === 0 ? 0 : f32(1 / scale);
    const reciprocal = Number.isFinite(reciprocalCandidate) ? reciprocalCandidate : 0;
    const vector = vectors[inGroup];
    const scaled = vector.map(value => f32(value * reciprocal));
    const quantized = scaled.map(fp8);
    const reconstructed = quantized.map(value => f32(value * scale));
    const scaleOffset = (group * paddedRows + row) * 4;
    const outputOffset = row * 3072 + col;
    const groupStart = group * 128;
    const coords = `[${row},${col}:${col+16}]`;
    const roundIndex = step < 5 ? 0 : Math.min(step - 4, 3);
    const offset = step >= 5 && step <= 7 ? [4,2,1][step-5] : null;
    const partner = offset === null ? null : inGroup ^ offset;
    const current = scenes[step];
    el.dataset.stage = String(step);
    el.dataset.controls = [rows,bx,group,tid,mode].join(':');
    el.dataset.audit = JSON.stringify({rows,paddedRows,gx,bx,group,tid,warp,lane,inGroup,row,col,live,leader,
      factor,vector,partials,rounds,amax,scale,reciprocal,scaled,quantized,reconstructed,scaleOffset,outputOffset});
    q('[data-fp8-step]').value = String(step);
    q('[data-fp8-stage]').textContent = `${step+1}/${scenes.length} · ${current.title}`;
    q('[data-fp8-context]').innerHTML = `${gpu(`grid=(${gx},24,1); block=(128,1,1)`)} · block=(${bx},${group}), thread ${tid} / warp ${warp} / lane ${lane}.<br>${live ? `GPU 2 local row ${row} = packed row ${64+row} in the 64-row scenario.` : `Row ${row} ≥ ${rows}: inactive; no input load or output store.`} ${rows !== 64 && live ? 'The reduced row count is a boundary-check variation of the main example.' : ''}`;
    q('[data-fp8-block]').innerHTML = Array.from({length:4}, (_, w) => `<div class="fp8-warplabel">warp ${w}</div>` + Array.from({length:4}, (_, g) => {
      const r = bx * 16 + w * 4 + g, selected = w === warp && g === Math.floor(lane/8), valid = r < rows;
      const classes = ['fp8-group',selected?'selected':'',!valid?'invalid':step>=11?'stored':step>=3?'active':''].join(' ');
      return `<div class="${classes}" data-row="${r}" data-valid="${valid}">lanes ${g*8}…${g*8+7}<br>row ${r}${valid?'':' · skip'}</div>`;
    }).join('')).join('');
    q('[data-fp8-maxima]').innerHTML = rounds[roundIndex].map((value, l) => `<div class="fp8-slot ${step>=4?'ready':''} ${l===inGroup?'selected':''} ${l===partner?'partner':''}"><small>lane ${lane-inGroup+l}</small>${step>=4?short(value):'—'}</div>`).join('');
    q('[data-fp8-partners]').textContent = offset === null ? `Your row-group: warp lanes ${lane-inGroup}…${lane-inGroup+7}.` : `Selected lane ${lane} exchanges with lane ${lane^offset} at XOR offset ${offset}. All eight lanes do this together.`;
    q('[data-fp8-total]').innerHTML = step<7 ? 'Group maximum: still reducing.' : step<8 ? `All eight lanes have amax=${fmt(amax)}.` : `${output(`scale=${fmt(scale)}`)}; reciprocal=${fmt(reciprocal)}${reciprocal===0?' (guarded zero)':''}.`;
    q('[data-fp8-vector-title]').textContent = !live ? 'Inactive row: private zeros participate; loads/stores are skipped.' : step<3 ? `Pending input[${row},${col}:${col+16}] load.` : step<10 ? 'Sixteen FP32 values after the BF16 load.' : step<11 ? 'Sixteen FP8 numeric values in this thread; global store is next.' : '✓ These sixteen FP8 values have been stored.';
    q('[data-fp8-vector]').innerHTML = vector.map((value,j) => `<div class="fp8-slot ${step>=10&&live?'done':step>=3?'ready':''}"><small>d=${col+j}</small>${step<3?'—':short(step>=10?quantized[j]:value)}</div>`).join('');
    q('[data-fp8-rounding]').textContent = step<10 ? 'The global result buffer has not received this thread’s values yet.' : !live ? 'No conversion/store is required for this inactive row.' : `First element: ${fmt(vector[0])} × ${fmt(reciprocal)} = ${fmt(scaled[0])} → FP8 ${fmt(quantized[0])} → reconstructed ${fmt(reconstructed[0])}.`;
    q('[data-fp8-stores]').innerHTML = `${output(`scales[${group},${row}]`)}: ${!live?'skip':step<9?'pending':`✓ ${fmt(scale)}, written by thread ${leader}`}<br>${output('output'+coords)}: ${!live?'skip':step<11?'pending':`✓ 16 values stored by thread ${tid}`}<br>${output('scale shape')}=[24,${paddedRows}]; ${output('value shape')}=[${rows},3072]`;
    const vars = [
      [gpu('ctx.enqueue_function(kernel, grid_dim, block_dim)'),
       `grid_dim=(${gx},24,1); block_dim=(128,1,1)`,
       `${input(`input=[${rows},3072], BF16`)}; ${output(`output=[${rows},3072], FP8`)}`,
       output(`scales=[24,${paddedRows}], FP32`),
       'kernel carries views, scale_ub=1200 and num_rows.',
       'No matrix entries are copied by constructing these views.'],
      [gpu('_QuantizeFp8Kernel.__call__ → _quantize_warp_groups'),
       'group_size=128; simd_width=16',
       'lanes_per_group=8; groups_per_warp=4',
       '4 warps × 4 rows per warp = 16 rows per block',
       sync('with PDL(): required predecessor-grid ordering before input loads')],
      [`warp=${tid}//32=${warp}; lane=${tid}%32=${lane}`,
       `lane_in_group=${lane}%8=${inGroup}`,
       `row_in_block=${warp}×4+${lane}//8=${row-bx*16}`,
       `row=${bx}×16+${row-bx*16}=${row}`,
       `col=${group}×128+${inGroup}×16=${col}`,
       `live: ${row}<${rows} → ${live}`],
      [live?input(`input_fn[16,16](${row},${col}) → input._lambda_load`):'live=False → leave input_vec as sixteen zeros',
       live?input(`input${coords} = [${vector.map(fmt).join(', ')}]`):'No out-of-range address is read.',
       'The loaded BF16 values are widened to FP32 private values.',
       `Input byte offset, if live=(${row}×3072+${col})×2=${outputOffset*2}`],
      ['abs(input_vec).reduce_max() is local to this thread.',
       `private_max=${fmt(partials[inGroup])}`,
       `Eight lane maxima=[${partials.map(fmt).join(', ')}]`,
       `Together these lanes own columns ${groupStart}…${groupStart+127}.`,
       'Other token rows have their own independent group maxima.'],
      ...[4,2,1].map((off,index) => [sync(`warp.lane_group_max[8]: XOR offset ${off}`),
        `Warp lane ${lane} ↔ lane ${lane^off}`,
        `Take max(${fmt(rounds[index][inGroup])}, ${fmt(rounds[index][inGroup^off])})`,
        `After this round=[${rounds[index+1].map(fmt).join(', ')}]`,
        'Exchange register values; no block shared array or barrier().']),
      [`group_max=${fmt(amax)}; scale_ub=1200; fp8_max=448`,
       output(`scale_factor=FP32(min(${fmt(amax)},1200)/448)=${fmt(scale)}`),
       `guarded reciprocal=${fmt(reciprocal)}`,
       reciprocal===0?'Scale is zero or its reciprocal is non-finite; return zero.':'Every lane derives this same scale and reciprocal.',
       'This group uses FP32 scales; the E8M0 branch is separate.'],
      [sync('All eight lanes already have the scale locally.'),
       !live?'live=False: no scale store.':`Leader thread ${leader} has lane_in_group=0.`,
       !live?'The padded/out-of-range destination is untouched.':output(`scales[${group},${row}]=${fmt(scale)}`),
       !live?'':`Scale byte offset=(${group}×${paddedRows}+${row})×4=${scaleOffset}`,
       !live?'':tid===leader?'Your selected thread is the one writer.':'Your selected thread does not store this scale.'],
      [live?'fp8_quantize: multiply → clamp to ±448 → nearest-even cast':'Inactive row; no FP8 store calculation is needed.',
       `scaled=[${scaled.map(fmt).join(', ')}]`,
       output(`qx=[${quantized.map(fmt).join(', ')}]`),
       `reconstructed=[${reconstructed.map(fmt).join(', ')}]`,
       'FP8 rounding can change a value even below the saturation limit.'],
      [!live?'live=False: skip output.store.':output(`output${coords} = [${quantized.map(fmt).join(', ')}]`),
       !live?'No global output bytes are written.':`FP8 output byte offset=${row}×3072+${col}=${outputOffset}`,
       `Subgroup threads ${leader}…${leader+7} cover columns ${groupStart}…${groupStart+127}.`,
       '8 threads × 16 separate stores = 128 values for this row/group.',
       'Their output vectors are not added to one another.'],
      [`Next tile=${bx*16}+${gx}×16=${(bx+gx)*16} ≥ row_end=${rows}`,
       'This block has no next row tile for this input size.',
       sync('Leave the PDL scope; required consumer work follows the dependency contract.'),
       output('The valid value slices and one scale per row-group are ready.'),
       'No device-to-host matrix copy occurs here.'],
      [live?`${input(`X[${row},${col}]`)} ≈ ${output(`qx[${row},${col}]`)} × ${output(`x_scales[${group},${row}]`)}`:'This row is outside the input: GEMM must not consume it.',
       live?`${fmt(quantized[0])} × ${fmt(scale)} ≈ ${fmt(reconstructed[0])}`:'Scale padding is not a token row.',
       'For output n=1671, weight row-scale group a=13.',
       `Matched weight scale = weight_scale[13,${group}].`,
       'GEMM sums the 24 separately scaled feature-group contributions.',
       'This entry only prepares its inputs; it performs no dot product.']
    ][step];
    q('[data-fp8-vars]').innerHTML = vars.filter(line=>line!=='').join('\n');
    q('[data-fp8-explanation]').textContent = current.explanation;
    q('[data-fp8-source]').innerHTML = current.link;
    q('[data-fp8-code]').innerHTML = current.code;
    q('[data-fp8-prev]').disabled = step === 0;
    q('[data-fp8-next]').disabled = step === scenes.length - 1;
  }
  q('[data-fp8-next]').addEventListener('click', () => {stop(); step=Math.min(step+1,scenes.length-1); render();});
  q('[data-fp8-prev]').addEventListener('click', () => {stop(); step=Math.max(step-1,0); render();});
  q('[data-fp8-first]').addEventListener('click', () => {stop(); step=0; render();});
  q('[data-fp8-step]').addEventListener('input', event => {stop(); step=Number(event.target.value); render();});
  const controls=['rows','bx','group','thread','values'];
  function updateControl(event) {
    if(event.type==='input' && event.target.value==='')return;
    const key=controls.map(name=>q(`[data-fp8-${name}]`).value).join(':');
    if(key===el.dataset.controls)return;
    stop();render();
  }
  for(const name of controls) {
    const control=q(`[data-fp8-${name}]`);
    control.addEventListener('input',updateControl);
    control.addEventListener('change',updateControl);
  }
  q('[data-fp8-play]').addEventListener('click', () => {
    if (timer) {stop(); return;}
    if (step===scenes.length-1) step=0;
    render(); q('[data-fp8-play]').textContent='Pause';
    timer=setInterval(() => {step+=1; render(); if(step===scenes.length-1)stop();},1800);
  });
  document.addEventListener('visibilitychange', () => {if(document.hidden)stop();});
  for(let parent=el.parentElement;parent;parent=parent.parentElement) {
    if(parent.tagName==='DETAILS')parent.addEventListener('toggle', () => {if(!parent.open)stop();});
  }
  render();
})();
