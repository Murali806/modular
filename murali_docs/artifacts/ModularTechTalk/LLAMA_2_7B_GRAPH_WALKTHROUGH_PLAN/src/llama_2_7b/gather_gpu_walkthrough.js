(function(){'use strict';
  const model=window.GatherGPU,$=id=>document.getElementById(id),fmt=n=>n.toLocaleString('en-US');
  let step=0,timer=null;
  const labels=['Size','Build k','Enqueue','Coordinate','Read ID','Load E','Store H'];
  function set(id,text){$(id).textContent=text;}
  function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='Play';$('play').setAttribute('aria-pressed','false');}
  function lanes(id,filled){
    $(id).classList.toggle('selected',filled);
    [...$(id).children].forEach((n,i)=>n.textContent=filled?'e'+String.fromCharCode(0x2080+i):'·');
  }
  function describe(s){
    const slice=`H[${s.row},${s.channel}:${s.channel+s.width}]`,eslice=`E[42,${s.channel}:${s.channel+s.width}]`;
    return [
      `${s.tokens} × 4096 values / 8 = ${fmt(s.packed)} groups. ${s.block} threads per block gives ${fmt(s.grid)} blocks${s.grid===s.cap?' after applying the grid cap':''}. This launch has not read E yet.`,
      `Create the callable k with its func, shape [${s.tokens},4096], P=${fmt(s.packed)}, tail=0 and packed length=${fmt(s.length)}. Its accessors refer to existing device buffers.`,
      `Submit k with grid_dim=${s.grid}, block_dim=${s.block}. The runtime packages k as the argument to its device __call__ entry. Enqueue return alone does not prove completion.`,
      `GPU block ${s.blockIndex}, thread ${s.threadIndex}: tid=${fmt(s.tid)}. e=${s.e} selects group ${fmt(s.index)}; offset=${fmt(s.offset)} → row ${s.row}, channel ${s.channel}. Call self.func[8,8] at that coordinate.`,
      `The gather callback extracts output row ${s.row}. indices_fn[1] reads IDs[${s.row}]=42 in this example. That changes the source row to 42; the output row stays ${s.row}.`,
      `input_fn[8,8] reads ${eslice}. The eight symbolic values e₀…e₇ are now available to this thread's callback. No new kernel is enqueued.`,
      `output_fn[8,8] writes those same eight values to ${slice}. This callback returns None; the traversal continues any remaining assigned work.`
    ];
  }
  function render(){
    const s=model.snapshot($('target').value,$('workload').value,step);
    ['packed','block','grid','stride'].forEach(key=>set('metric-'+key,fmt(s[key])));
    set('progress',`${step+1} / 7`);$('seek').value=step;
    $('back').disabled=step===0;$('step').disabled=step===6;
    document.querySelectorAll('[data-step]').forEach(b=>{if(Number(b.dataset.step)===step)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');});
    set('focus-label',`${s.target} · H[${s.tokens},4096] · block ${s.blockIndex} / thread ${s.threadIndex} · e=${s.e} → group ${fmt(s.index)} → H[${s.row},${s.channel}:${s.channel+8}]. Assume IDs[${s.row}]=42.`);
    set('event-title',`${step+1} · ${labels[step]}`);set('event-detail',describe(s)[step]);
    set('host-state',s.built?`k.func = gather closure\nk.shape = [${s.tokens},4096]\nk.num_packed_elems = ${fmt(s.packed)}\nk.unpacked_tail_length = 0\nk.packed_region_length = ${fmt(s.length)}`:`B=${s.block}, G=${fmt(s.grid)}, W=8\nk not constructed yet`);
    set('queue-state',s.queued?`Entry: type_of(k).__call__\nArgument pack: (k,)\ngrid=${fmt(s.grid)}\nblock=${s.block}\n${s.running?'Selected thread executing':'Launch submitted; GPU may begin after dependencies'}`:'No launch submitted');
    const thread=s.running?`tid=${fmt(s.tid)}; stride=${fmt(s.stride)}\ne=${s.e}; idx=${fmt(s.index)}\nflat offset=${fmt(s.offset)}\nCoord = [${s.row},${s.channel}]\nself.func[8,8](...)${s.idRead?'\nselected E row = 42':''}${s.stored?'\ncallback returned None':''}`:'Waiting for a submitted launch';
    set('thread-state',thread);
    set('ids-title',`IDs[${s.tokens}]`);set('h-title',`H[${s.tokens},4096]`);
    set('ids-state',`position ${s.row} contains 42\n${s.idRead?'ID read by indices_fn[1]':'not read yet'}`);
    set('e-state',`E[42,${s.channel}:${s.channel+8}]\n${s.loaded?'8 values loaded by input_fn[8,8]':'8 trained values in device memory'}`);
    set('h-state',`H[${s.row},${s.channel}:${s.channel+8}]\n${s.stored?'8 values written by output_fn[8,8]':'not written by this callback yet'}`);
    lanes('thread-values',s.loaded);lanes('output-values',s.stored);
    ['host','queue','thread','ids','e','h'].forEach(key=>{
      const active=key==='host'?step<2:key==='queue'?step===2:key==='thread'?step===3:key==='ids'?step===4:key==='e'?step===5:step===6;
      $('actor-'+key).classList.toggle('active',active);
    });
    const body=$('attempt-body');body.replaceChildren();
    for(const attempt of s.attempts){
      const row=document.createElement('tr');row.classList.toggle('current',attempt.e===s.e);
      const values=[`${attempt.e}${attempt.e===s.e?' · selected':''}`,fmt(attempt.index),attempt.valid?'Yes':'No · skip',attempt.valid?`H[${attempt.row},${attempt.channel}:${attempt.channel+8}]`:'—'];
      values.forEach((text,i)=>{const td=document.createElement('td');td.textContent=text;if(i===2)td.className=attempt.valid?'ok':'no';row.append(td);});body.append(row);
    }
    const valid=s.attempts.filter(a=>a.valid).length;
    set('loop-note',`This iteration has ${valid} valid candidate${valid===1?'':'s'} for the selected thread. Next base_idx = ${fmt(s.tid)} + 4 × ${fmt(s.stride)} = ${fmt(s.tid+4*s.stride)}; P = ${fmt(s.packed)}. ${s.mode==='capped'?'The replay focuses on e=1, after this thread’s e=0 group. The batch combines token positions across requests.':'The replay follows e=0.'}`);
  }
  function seek(next){stop();step=next;render();}
  $('back').addEventListener('click',()=>seek(Math.max(0,step-1)));
  $('step').addEventListener('click',()=>seek(Math.min(6,step+1)));
  $('reset').addEventListener('click',()=>seek(0));
  $('seek').addEventListener('input',event=>seek(Number(event.target.value)));
  document.querySelectorAll('[data-step]').forEach(b=>b.addEventListener('click',()=>seek(Number(b.dataset.step))));
  ['target','workload'].forEach(id=>$(id).addEventListener('change',()=>seek(0)));
  $('play').addEventListener('click',()=>{
    if(timer!==null){stop();return;}
    if(step===6){step=0;render();}
    $('play').textContent='Pause';$('play').setAttribute('aria-pressed','true');
    timer=setInterval(()=>{step++;render();if(step===6)stop();},2200);
  });
  $('theme-select').value=document.documentElement.dataset.theme||'dark';
  $('theme-select').addEventListener('change',event=>{
    const theme=event.target.value;document.documentElement.dataset.theme=theme;
    try{localStorage.setItem('llama-gather-theme-vscode-2026',theme);}catch(_){}
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  window.addEventListener('pagehide',stop);
  if('IntersectionObserver' in window)new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)stop();}).observe($('replay'));
  render();
})();
