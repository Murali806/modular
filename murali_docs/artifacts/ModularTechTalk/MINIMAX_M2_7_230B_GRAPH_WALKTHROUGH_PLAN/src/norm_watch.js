(() => {
  'use strict';
  const el = document.querySelector('[data-rms-watch]');
  if (!el || el.dataset.ready) return;
  el.dataset.ready = 'true';
  const q = sel => el.querySelector(sel);
  const scenes = JSON.parse(q('[data-rms-scenes]').textContent);
  const warpSums = [6656, 6656, 10240, 10240, 2304, 2304, 4096, 4096];
  let step = 0, timer = null;
  const safe = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const mark = (kind, value) => `<mark class="hl-${kind}">${safe(value)}</mark>`;
  const input = s => mark('shape', s), output = s => mark('output', s);
  const gpu = s => mark('gpu', s), sync = s => mark('sync', s);
  const bf16 = value => {
    const b = new DataView(new ArrayBuffer(4));
    b.setFloat32(0, value);
    const bits = b.getUint32(0);
    b.setUint32(0, (bits + 0x7fff + ((bits >>> 16) & 1)) & 0xffff0000);
    return b.getFloat32(0);
  };
  const valueAt = col => 1 + Math.floor(col / 512);
  const inv = Math.fround(1 / Math.sqrt(Math.fround(Math.fround(46592 / 3072) + Math.fround(1e-6))));
  const integer = (node, max, fallback) => {
    const number = Number(node.value);
    const result = Math.max(0, Math.min(max, Number.isFinite(number) ? Math.trunc(number) : fallback));
    node.value = String(result);
    return result;
  };
  function stop() {
    clearInterval(timer); timer = null;
    q('[data-rms-play]').textContent = 'Play';
  }
  function render() {
    const site = q('[data-rms-site]').value;
    const rows = site === 'final' ? 8 : 64;
    q('[data-rms-block]').max = String(rows - 1);
    const row = integer(q('[data-rms-block]'), rows - 1, 5);
    const tid = integer(q('[data-rms-thread]'), 255, 12);
    const warp = Math.floor(tid / 32), lane = tid % 32;
    const cols = [tid * 8, tid * 8 + 2048];
    const valid = cols.filter(c => c < 3072);
    const values = valid.map(valueAt);
    const accSlot = values.reduce((sum, v) => sum + v * v, 0);
    const threadSum = accSlot * 8;
    const coord = c => `[${row},${c}:${c + 8}]`;
    const xgroup = c => input('input' + coord(c));
    const ygroup = c => output('output' + coord(c));
    const scene = scenes[step];
    el.dataset.stage = String(step);
    el.dataset.thread = String(tid);
    el.dataset.row = String(row);
    el.dataset.threadSum = String(threadSum);
    q('[data-rms-step]').value = String(step);
    q('[data-rms-stage]').textContent = `${step + 1}/${scenes.length} · ${scene.title}`;
    const origin = site === 'final' ? `Final row ${row}: the last token of request ${row}, after allgather.` : `GPU 2 local row ${row} = packed row ${64 + row}, after DP split.`;
    q('[data-rms-context]').innerHTML = `${safe(origin)} ${gpu(`grid=(${rows},1,1); block=(256,1,1)`)} · thread ${tid} / warp ${warp} / lane ${lane}.`;
    for (let chunk = 0; chunk < 2; chunk++) {
      q(`[data-rms-strip="${chunk}"]`).innerHTML = Array.from({length:8}, (_, w) => {
        const start = chunk * 2048 + w * 256;
        const isValid = start < 3072;
        const loaded = step >= 2 + chunk;
        const classes = ['rms-warp', w === warp ? 'selected' : '', !isValid ? 'invalid' : step >= 10 ? 'stored' : loaded ? 'active' : ''].join(' ');
        return `<div class="${classes}" data-warp="${w}" data-valid="${isValid}">warp ${w}<br>${isValid ? `${start}…${start+255}` : 'skip'}</div>`;
      }).join('');
    }
    const visibleSlot = step < 2 ? null : step === 2 ? values[0] : step === 3 ? (cols[1] < 3072 ? values[1] : null) : step >= 8 ? 46592 : accSlot;
    const vlabel = step < 2 ? 'Private cache has not been loaded.' : step === 2 ? 'Chunk 0: eight BF16 input values.' : step === 3 ? (cols[1] < 3072 ? 'Chunk 1: eight BF16 input values.' : 'Chunk 1 is out of range; no load. Chunk 0 stays cached.') : step >= 8 ? 'After pjoin: the whole-row sum is broadcast into all eight FP32 acc slots.' : 'FP32 acc vector after adding this thread’s valid chunks (not output values).';
    q('[data-rms-vector-title]').textContent = vlabel;
    q('[data-rms-vector]').innerHTML = Array.from({length:8}, (_, j) => `<div class="rms-slot ${visibleSlot === null ? '' : 'ready'}"><small>slot ${j}</small>${visibleSlot === null ? '—' : visibleSlot}</div>`).join('');
    q('[data-rms-private]').innerHTML = step < 5 ? 'Private scalar sum: pending SIMD fold.' : `Thread ${tid} scalar = ${threadSum}; warp ${warp} sum = ${step < 6 ? 'pending' : warpSums[warp]}.`;
    q('[data-rms-shared]').innerHTML = warpSums.map((v, w) => {
      let shown = step < 6 ? '—' : step >= 7 && w === 0 ? 46592 : v;
      return `<div class="rms-slot ${step < 6 ? '' : 'ready'}"><small>slot ${w}</small>${shown}</div>`;
    }).join('');
    q('[data-rms-total]').innerHTML = step < 7 ? 'Row sum: pending cross-warp reduction.' : step === 7 ? `Warp 0 wrote ssq=46,592; ${sync('barrier 2 is next')}.` : `All 256 threads have ssq=46,592 after ${sync('barriers 2 and 3')}.`;
    const vars = [
      [
        gpu(`ctx.enqueue_function(_BlockKernel(body, shape))`),
        `grid_dim=${rows}; block_dim=256; simd_width=8`,
        `${input(`input.shape=[${rows},3072]`)}; ${input('gamma.shape=[3072]')}`,
        output(`output.shape=[${rows},3072]`),
        'Captured views carry device pointers; this is not a tensor copy.'
      ],
      [
        gpu('_BlockKernel.__call__'),
        `row_idx=block_idx.x=${row}; row_coords=Coord(${row},0)`,
        `participant=thread_idx.x=${tid}; warp=${warp}; lane=${lane}`,
        'All threads in this block enter body(row_coords, ctx).',
        sync('PDL is the grid dependency scope; it is separate from block barriers.')
      ],
      [
        `chunk=0; pos=${tid}×8=${cols[0]}`,
        `${xgroup(cols[0])} = eight ${values[0]}s`,
        `${input(`input_fn[8,8](Coord(${row},${cols[0]}))`)} → ${input('input._lambda_load')}`,
        '_row_regs[0] retains these eight BF16 values.',
        'Every other thread loads its own first group at the same logical step.'
      ],
      [
        `chunk=1; pos=${tid}×8+2048=${cols[1]}`,
        cols[1] < 3072 ? `${xgroup(cols[1])} = eight ${values[1]}s` : `${cols[1]} < 3072 is false → skip this group`,
        cols[1] < 3072 ? '_row_regs[1] retains these eight BF16 values.' : 'No second load or store for this thread.',
        'Threads 0…127 have two groups; threads 128…255 have one.',
        sync('All 256 threads still participate in the reduction.')
      ],
      [
        `square(tile)=FP32(tile)×FP32(tile)`,
        `acc per SIMD slot = ${values.map(v=>`${v}²`).join(' + ')} = ${accSlot}`,
        `acc=[${Array(8).fill(accSlot).join(', ')}]`,
        'This vector is private to one thread.',
        'These are partial sums of squares, not normalized output.'
      ],
      [
        'pjoin → state.reduce() → acc.reduce_add()',
        `private scalar = 8×${accSlot} = ${threadSum}`,
        'ReduceSum.join_parallel → BlockReducer.sum',
        `Warp ${warp} needs all 32 thread contributions, not just thread ${tid}.`
      ],
      [
        'warp.sum: shuffle/add at XOR offsets 16, 8, 4, 2, 1',
        `warp ${warp}: sum 32 thread scalars → ${warpSums[warp]}`,
        `Only lane 0 writes shared_mem[${warp}]=${warpSums[warp]}.`,
        `shared_mem=[${warpSums.join(', ')}]`,
        sync('barrier 1: all eight leader stores must be ready')
      ],
      [
        sync('After barrier 1'),
        'Warp 0 lanes 0…7 load shared slots 0…7.',
        'Warp 0 lanes 8…31 start from zero.',
        `sum=${warpSums.join('+')}=46592`,
        'Warp 0 lane 0 writes shared_mem[0]=46592.',
        'Slots 1…7 retain old partials; the broadcast reads slot 0 only.'
      ],
      [
        sync('barrier 2: wait for shared_mem[0]=46592'),
        'Every thread reads this scalar → ssq=46592.',
        sync('barrier 3: all readers finish before scratch reuse'),
        'pjoin splats the scalar across the eight FP32 acc slots.',
        'Each thread now has the statistic for this same row.'
      ],
      [
        'mean_sq=46592/3072 ≈ 15.1666667',
        `inv_rms=rsqrt(mean_sq+1e−6) ≈ ${inv.toFixed(9)}`,
        ...valid.map((c,i) => `${xgroup(c)}: ${values[i]} → BF16(${values[i]}×inv_rms)=${bf16(Math.fround(values[i]*inv))}`),
        `${input('gamma[d]=1')} here; load the selected eight gamma channels.`,
        'The real gamma is learned and can vary at every channel.'
      ],
      [
        output('output_fn[8,8](idx.coord, result) → output._lambda_store'),
        ...valid.map((c,i) => `${ygroup(c)} = ${bf16(Math.fround(values[i]*inv))} per channel`),
        ...valid.map(c => `${output(`byte offset for [${row},${c}]`)} = (${row}×3072+${c})×2 = ${(row*3072+c)*2}`),
        'All threads write separate coordinates; the output vectors are not summed.'
      ],
      [
        `Next row_idx=${row}+${rows}=${row+rows} ≥ num_rows(${rows}) → stop`,
        output(`This block’s output row ${row} is complete.`),
        sync('PDL scope ends; dependent work follows its ordering contract.'),
        'No host copy is required to pass Y to the next GPU operation.',
        'Other blocks independently normalize their own rows.'
      ]
    ][step];
    q('[data-rms-vars]').innerHTML = vars.join('\n');
    q('[data-rms-explanation]').textContent = scene.explanation;
    q('[data-rms-source]').innerHTML = scene.link;
    q('[data-rms-code]').innerHTML = scene.code;
    q('[data-rms-prev]').disabled = step === 0;
    q('[data-rms-next]').disabled = step === scenes.length - 1;
  }
  q('[data-rms-next]').addEventListener('click', () => { stop(); step = Math.min(step + 1, scenes.length - 1); render(); });
  q('[data-rms-prev]').addEventListener('click', () => { stop(); step = Math.max(0, step - 1); render(); });
  q('[data-rms-first]').addEventListener('click', () => { stop(); step = 0; render(); });
  q('[data-rms-step]').addEventListener('input', event => { stop(); step = Number(event.target.value); render(); });
  for (const selector of ['[data-rms-site]', '[data-rms-block]', '[data-rms-thread]']) {
    q(selector).addEventListener('change', () => { stop(); render(); });
  }
  q('[data-rms-play]').addEventListener('click', () => {
    if (timer) { stop(); return; }
    if (step === scenes.length - 1) step = 0;
    render();
    q('[data-rms-play]').textContent = 'Pause';
    timer = setInterval(() => { step += 1; render(); if (step === scenes.length - 1) stop(); }, 2000);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
  for (let parent = el.parentElement; parent; parent = parent.parentElement) {
    if (parent.tagName === 'DETAILS') parent.addEventListener('toggle', () => { if (!parent.open) stop(); });
  }
  render();
})();
