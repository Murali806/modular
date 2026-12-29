'use strict';
(() => {
  const selector = document.getElementById('theme');
  let theme = 'dark';
  try { theme = localStorage.getItem('minimax-theme') || theme; } catch (_) {}
  if (!['dark','light','codex'].includes(theme)) theme = 'dark';
  document.documentElement.dataset.theme = theme;
  if (selector) {
    selector.value = theme;
    selector.addEventListener('change', () => {
      document.documentElement.dataset.theme = selector.value;
      try { localStorage.setItem('minimax-theme', selector.value); } catch (_) {}
    });
  }
  const revealHash = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!id) return;
    const el = document.getElementById(id);
    if (!el) return;
    for (let p = el; p; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
    requestAnimationFrame(() => el.scrollIntoView({block:'start'}));
  };
  revealHash(); window.addEventListener('hashchange', revealHash);

  const demo = document.getElementById('moe-demo');
  if (!demo) return;
  const $ = id => document.getElementById(id);
  const base = [2,35,68,101,134,167,200,233];
  const scoreValues = [.9,.8,.7,.6,.5,.4,.3,.2];
  const steps = ['Score','Select 8','Dispatch','Expert FFNs','Return','Combine'];
  let step = 0, timer = null;
  const cells = Array.from({length:256}, (_, e) => {
    const cell = document.createElement('span'); cell.className = 'expert-dot'; cell.textContent = e;
    $('expert-grid').append(cell); return cell;
  });
  const pills = steps.map(name => {
    const p = document.createElement('span'); p.textContent = name; $('demo-pills').append(p); return p;
  });
  function state() {
    const token = Number($('demo-token').value), shift = token - 5;
    const shiftId = e => (e + shift + 256) % 256;
    const ids = base.map(shiftId);
    const competitor = shiftId(3);
    const values = Array.from({length:256}, (_, e) => ({e, s:.01+(e%7)*.01, b:0, f:10*(Math.floor(e/32)+1)}));
    ids.forEach((e,i) => { values[e].s = scoreValues[i]; values[e].f = 10*(i+1); });
    values[competitor].s = .19;
    if ($('demo-bias').checked) values[competitor].b = .15;
    const selected = values.slice().sort((a,b) => (b.s+b.b)-(a.s+a.b) || a.e-b.e).slice(0,8);
    const sum = selected.reduce((n,v) => n+v.s,0);
    selected.forEach(v => v.alpha=v.s/sum);
    const result = selected.reduce((n,v) => n+v.alpha*v.f,0);
    return {token,values,selected,sum,result,competitor};
  }
  function render() {
    const s = state(), idText = s.selected.map(v => v.e).join(', ');
    pills.forEach((p,i) => p.classList.toggle('active',i===step));
    const captions = [
      `Token ${s.token}: the real router would multiply its 3072-value vector by W[256,3072], then apply sigmoid. Here the scores are synthetic so we can inspect all steps.`,
      `Rank corrected scores s+b. Keep eight expert IDs. Normalize their ORIGINAL scores; denominator = ${s.sum.toFixed(2)}.`,
      `Send this token's FP8 vector and scales to owners of [${idText}]. Keep its source rank, token and top-k slot for the return trip.`,
      'Each selected expert runs gate/up → SiLU(gate) × up → down. All eight produce a 3072-value vector. Watch coordinate 10 below.',
      'The expert outputs return to source rank 0. Restore their top-k slots; wait until the required contributions are ready.',
      `Y[${s.token},10] = Σ α × expert_answer = ${s.result.toFixed(6)}. This is one coordinate of the combined 3072-value vector. The residual add follows.`
    ];
    $('demo-banner').textContent = `${step+1}/6 · ${steps[step]} — ${captions[step]}`;
    cells.forEach((cell,e) => {
      const v = s.values[e], selected = s.selected.some(v=>v.e===e);
      cell.classList.toggle('selected',step>=1&&selected);
      cell.title = `Expert ${e} · owner ${Math.floor(e/32)} · score ${v.s.toFixed(2)} · bias ${v.b.toFixed(2)} · key ${(v.s+v.b).toFixed(2)}`;
    });
    $('demo-routes').replaceChildren();
    for (const [slot,v] of s.selected.entries()) {
      const card = document.createElement('div'); card.className = 'route'+(step>=2?' active':'');
      const strong = document.createElement('b'); strong.textContent = `Expert ${v.e}`;
      card.append(strong);
      for (const text of [`owner GPU ${Math.floor(v.e/32)}`,`top-k slot ${slot}`,`s=${v.s.toFixed(2)}, b=${v.b.toFixed(2)}`,`α=${v.alpha.toFixed(6)}`,...(step>=3?[`F[${s.token},10]=${v.f}`]:[])]) {
        const small=document.createElement('small');small.textContent=text;card.append(small);
      }
      $('demo-routes').append(card);
    }
    $('demo-watch').textContent = [
      `X shape            [64,3072] on source rank 0`,
      `token              ${s.token}`,
      `score shape        [64,256]`,
      `selected IDs       ${step>=1?'['+idText+']':'not selected yet'}`,
      `sum original scores ${step>=1?s.sum.toFixed(2):'—'}`,
      `sum α               ${step>=1?s.selected.reduce((a,v)=>a+v.alpha,0).toFixed(6):'—'}`,
      `output shape       [64,3072]`,
      `Y[token,10]        ${step===5?s.result.toFixed(6):'not combined yet'}`
    ].join('\n');
    const work = [
      'X[token,:] [3072]\n  @ router W.T [3072,256]\n    → logits[256]\n      → sigmoid scores[256]',
      'selection key = score + bias\n  → top 8 IDs\nweight = score / sum(selected scores)\n  (bias is absent from this numerator)',
      s.selected.map((v,i)=>`slot ${i}: token ${s.token} → GPU ${Math.floor(v.e/32)} / expert ${v.e}`).join('\n'),
      '[3072] @ Wgate.T → gate[1536]\n[3072] @ Wup.T   → up[1536]\nSiLU(gate) × up → h[1536]\nh @ Wdown.T    → F[3072]\n\nSame structure, eight different learned experts.',
      `src_info → source GPU 0 / token ${s.token}\nrestore slots 0…7 before weighting:\n` + s.selected.map((v,i)=>`slot ${i}: coordinate 10 = ${v.f}`).join('\n'),
      s.selected.map(v=>`${v.alpha.toFixed(6)} × ${v.f} = ${(v.alpha*v.f).toFixed(6)}`).join('\n')+`\nSUM = ${s.result.toFixed(6)}\nThen block_output[token,:] = h[token,:] + Y[token,:]`
    ];
    $('demo-work').textContent=work[step];
    $('demo-prev').disabled=step===0; $('demo-next').disabled=step===5;
    demo.dataset.step=step; demo.dataset.result=s.result;
  }
  function stop(){if(timer!==null) clearInterval(timer);timer=null;$('demo-play').textContent='Play';}
  $('demo-next').addEventListener('click',()=>{stop();step=Math.min(5,step+1);render();});
  $('demo-prev').addEventListener('click',()=>{stop();step=Math.max(0,step-1);render();});
  $('demo-reset').addEventListener('click',()=>{stop();step=0;render();});
  $('demo-play').addEventListener('click',()=>{
    if(timer!==null){stop();return;}
    if(step===5)step=0;render();$('demo-play').textContent='Pause';
    timer=setInterval(()=>{step=Math.min(5,step+1);render();if(step===5)stop();},1800);
  });
  for(const id of ['demo-token','demo-bias']) $(id).addEventListener('change',()=>{stop();render();});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  render();
})();
