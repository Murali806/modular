/* Idiomatic Puzzle 16: source-derived work distribution, CPU arithmetic playback. */
(() => {
  'use strict';
  const M=window.Puzzle16Idiomatic, $=id=>document.getElementById(id);
  const set=(id,value)=>{$(id).textContent=value;}, pretty=n=>n.toLocaleString('en-US');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const motion=()=>$('tile-motion').checked && !reduced.matches;
  const tables={}, widths={};
  document.querySelectorAll('table.matrix').forEach(table=>{
    tables[table.id]=[...table.querySelectorAll('td[data-row]')];
    widths[table.id]=table.tHead.rows[0].cells.length-1;
  });
  const cell=(id,r,c)=>tables[id][r*widths[id]+c];
  const threads=[...document.querySelectorAll('[data-tile-thread]')];
  let block=0,step=0,selected=0,completed=new Set(),timer=null,playMode='block';
  const flights=new Set();
  const theme=$('theme-select');
  theme.value=document.documentElement.dataset.theme || 'dark';
  theme.addEventListener('change',()=>{
    document.documentElement.dataset.theme=theme.value;
    try {localStorage.setItem('llama-gather-theme-vscode-2026',theme.value);} catch (_) {}
  });
  function finish(item) {
    if (!flights.delete(item)) return;
    item.node.remove(); item.onFinish?.();
  }
  function clearFlights() {
    for (const item of [...flights]) {item.animation.cancel();finish(item);}
    document.querySelectorAll('#tile-code-comment,#tile-comment-marker,[data-watch],.loader-chip').forEach(n=>{
      for (const animation of n.getAnimations()) animation.cancel();
    });
  }
  function fly(from,to,value,role,onFinish,loader=null) {
    if (!motion()) {onFinish?.();return;}
    const a=from.getBoundingClientRect(), b=to.getBoundingClientRect();
    if (a.bottom<=0 || a.top>=innerHeight || b.bottom<=0 || b.top>=innerHeight) {onFinish?.();return;}
    const node=document.createElement('span');
    node.className=`flying-value role-${role} ${role==='c'?'tile-store-value':'tile-load-value'}`;
    node.textContent=value; node.setAttribute('aria-hidden','true');
    node.dataset.from=`${from.closest('table')?.id || ''}:${from.dataset.row},${from.dataset.col}`;
    node.dataset.to=to.closest('table')?`${to.closest('table').id}:${to.dataset.row},${to.dataset.col}`:`thread:${to.dataset.tileThread}`;
    if (loader!==null) node.dataset.loader=loader;
    node.style.width=`${Math.max(12,Math.min(a.width-2,30))}px`;
    node.style.height=`${Math.max(12,Math.min(a.height-2,22))}px`;
    document.body.append(node);
    node.style.left=`${a.left+a.width/2-node.offsetWidth/2}px`;
    node.style.top=`${a.top+a.height/2-node.offsetHeight/2}px`;
    const dx=b.left+b.width/2-a.left-a.width/2, dy=b.top+b.height/2-a.top-a.height/2;
    const animation=node.animate([
      {transform:'translate(0,0)',opacity:1},
      {transform:`translate(${dx}px,${dy}px)`,opacity:1},
      {transform:`translate(${dx}px,${dy}px)`,opacity:0}
    ],{duration:Math.min(900,Number($('tile-speed').value)*.8),easing:'ease-in-out'});
    const item={node,animation,onFinish};flights.add(item);
    animation.finished.then(()=>finish(item),()=>finish(item));
  }
  function stop(cancel=true) {
    clearInterval(timer);timer=null;
    for (const [id,label] of [['tile-play','Play block'],['tile-play-all','Play all 9']]) {
      set(id,label);$(id).setAttribute('aria-pressed','false');
    }
    if (cancel) clearFlights();
  }
  function describe(s) {
    const pair=`Atile(${s.blockRow},${s.tile}) × Btile(${s.tile},${s.blockCol})`;
    const messages={
      init:['PLAN','row_major[1,3] · three loader threads',
        'T0, T1 and T2 each copy one column across three rows. T3–T8 skip the copies. All nine threads compute their own output cell.',
        'block=(3,3) → 9 threads; shared=(3,3) → 9 values; thread_layout=(1,3) → 3 loaders'],
      load:['COPY',`Tile ${s.tile} · ${s.which?.toUpperCase()} row ${s.copyRow} · T0, T1, T2 together`,
        `${pair}. Three neighbouring loaders issue copies from adjacent columns. Dashed cells show issued copies; their completion is confirmed at the wait.`,
        `copy_dram_to_sram_async[thread_layout=row_major[1,3](), num_threads=9](${s.which}_shared, ${s.which}_tile)`],
      wait:['WAIT','Each loader waits for its issued async copies',
        'T0–T2 finish their A and B copies. T3–T8 issued none. Next, the block barrier makes every thread wait before using the tiles.',
        'async_copy_wait_all()'],
      ready:['BARRIER','All nine threads can now use both shared tiles',
        'The block has reached barrier(). Every output thread may read values supplied by the three loader threads.',
        'barrier()'],
      compute:['MATH',`Tile ${s.tile} · all 9 threads multiply · k=${s.k}`,
        'Each thread uses its fixed A row and B column, adding this k product to its own acc. Copying preserved both matrices’ orientation.',
        'acc += a_shared[local_row,k] * b_shared[k,local_col]'],
      combine:['KEEP',`Tile ${s.tile} complete · keep every private acc`,
        `The second barrier finishes all shared reads before either buffer is reused. ${s.tile<2?'Next: copy the next pair with the same three loaders.':'All three input tiles are complete. Store the answers next.'}`,
        'barrier()  # acc is retained across input tiles'],
      store:['STORE',`Block ${s.block} · nine final answers into C`,
        'Each thread writes one output cell. The nine private accumulators are independent; they are never summed together.',
        'out_tile[local_row,local_col] = acc']
    };
    return messages[s.phase];
  }
  function codeNotes(s,storing=false) {
    const pair=`Atile(${s.blockRow},${s.tile}) × Btile(${s.tile},${s.blockCol})`;
    const held=pretty(s.selectedAcc), r=s.localRow,c=s.localCol;
    if (s.phase==='init') return [
      'thread_layout.size() = 1×3 = 3; num_threads = 9.',
      s.isLoader?`worker_idx=${selected} < 3: copy column ${selected}, rows 0,1,2.`:
        `worker_idx=${selected} >= 3: skip the copy helper; still compute C[${s.row},${s.col}].`,
      'These layouts describe copy work. Each shared buffer remains 3×3.'];
    if (s.phase==='load') {
      const copy=s.copies.find(v=>v.loader===selected);
      return [pair,s.isLoader?
        `${s.which}_shared[${copy.row},${copy.col}] ← ${s.which.toUpperCase()}[${copy.globalRow},${copy.globalCol}] = ${copy.value}`:
        `worker_idx=${selected} >= 3: helper returns without copying.`,
      s.isLoader?`T${selected} copies column ${selected} for all 3 rows; now row ${s.copyRow}.`:
        'T0–T2 supply the shared values this thread will read later.',
      `acc stays ${held}; no multiplication during copying.`];
    }
    if (s.phase==='wait') return [pair,s.isLoader?
      `T${selected}: wait for my 3 A + 3 B async copies.`:
      `T${selected}: no copies issued by this thread.`,
      'Next: all nine threads meet at barrier().',`acc stays ${held}.`];
    if (s.phase==='ready') return [pair,'All nine threads reached barrier().',
      `Shared data ready: use A row ${r}, B column ${c}; acc=${held}.`];
    if (s.phase==='compute') {
      const a=M.A[s.row][s.tile*3+s.k],b=M.B[s.tile*3+s.k][s.col];
      return [pair,`a_shared[${r},${s.k}] = ${a} (loaded by T${s.k})`,
        `b_shared[${s.k},${c}] = ${b} (loaded by T${c})`,
        `acc: ${pretty(s.previous[r][c])} + ${a}×${b} = ${held}`];
    }
    if (s.phase==='combine') return [pair,
      [0,1,2].map(k=>`${M.A[s.row][s.tile*3+k]}×${M.B[s.tile*3+k][s.col]}`).join(' + ')+` = ${pretty(s.partials[s.tile][r][c])}`,
      `acc: ${pretty(s.carried[r][c])} + ${pretty(s.partials[s.tile][r][c])} = ${held}; keep it.`];
    return [s.finalPartials.map(p=>pretty(p[r][c])).join(' + ')+` = ${held}`,
      `C[${s.row},${s.col}] ← acc · ${storing?'storing…':'stored ✓'}`];
  }
  function renderCode(s,animate,storing=false) {
    set('tile-thread-code-owner',`Thread ${selected} · (${s.localRow},${s.localCol}) → C[${s.row},${s.col}] · ${s.isLoader?'loader + math':'math; skips copies'}`);
    const values={idx:['init','store'].includes(s.phase)?'—':s.tile,
      copy_row:s.phase==='load'?s.copyRow:'—',worker_idx:selected,num_busy_threads:'3 / 9',
      k:s.phase==='compute'?s.k:'—',local_row:s.localRow,local_col:s.localCol,
      tiled_row:s.row,tiled_col:s.col,acc:pretty(s.selectedAcc)};
    for (const [name,value] of Object.entries(values)) {
      const n=document.querySelector(`[data-watch="${name}"]`), changed=n.textContent!==String(value);
      n.textContent=value;
      if (changed && animate && motion()) n.animate(
        [{transform:'translateY(4px)',opacity:.3},{transform:'translateY(0)',opacity:1}],{duration:300});
    }
    document.querySelectorAll('#tile-thread-code .source-line').forEach(n=>n.classList.toggle('active-code',s.lines.includes(Number(n.dataset.line))));
    const notes=codeNotes(s,storing), comment=$('tile-code-comment'), before=comment.getBoundingClientRect().top;
    comment.textContent=`# WATCH · block ${block} · thread ${selected} → C[${s.row},${s.col}]\n`+notes.map(t=>'# '+t).join('\n');
    comment.dataset.line=s.lines[0];comment.hidden=false;
    $('tile-thread-line-'+s.lines[0]).before(comment);
    const pane=$('tile-thread-code').parentElement, last=$('tile-thread-line-'+s.lines.at(-1));
    if (comment.offsetTop<pane.scrollTop || last.offsetTop+last.offsetHeight>pane.scrollTop+pane.clientHeight)
      pane.scrollTop=Math.max(0,comment.offsetTop-5);
    if (animate && motion()) comment.animate([
      {transform:`translateY(${Math.max(-45,Math.min(45,before-comment.getBoundingClientRect().top)) || 6}px)`,opacity:.4},
      {transform:'translateY(0)',opacity:1}],{duration:350,easing:'ease-out'});
    set('tile-thread-code-explain',s.phase==='load'?
      'Copy helper: only worker_idx < 3 participates. Each loader handles a whole column.':
      s.phase==='compute'?'All nine threads run the same multiply loop with their own row, column and acc.':
      'Copy work and output work have different thread arrangements. The shared buffers are reused for every input tile.');
    set('tile-thread-code-example',notes.join('\n'));
    set('tile-thread-tile-rule',`T${selected}: fixed A row ${s.localRow} × B column ${s.localCol}; keep acc across all 3 pairs.`);
    let total=0;
    document.querySelectorAll('[data-comment-tile]').forEach((n,t)=>{
      const part=s.partials[t][s.localRow][s.localCol],terms=Math.max(0,Math.min(3,s.completedK-t*3));
      total+=part;n.dataset.terms=terms;
      n.querySelector('.tile-comment-pair').textContent=`Atile(${s.blockRow},${t}) × Btile(${t},${s.blockCol})`;
      n.querySelector('.tile-comment-sum').textContent=terms?`${terms}/3: +${pretty(part)} → acc ${pretty(total)}`:'0/3 products';
      n.classList.toggle('complete',terms===3);
      if (t===s.tile) n.setAttribute('aria-current','step');else n.removeAttribute('aria-current');
    });
    const marker=$('tile-comment-marker'),old=marker.style.transform || 'translateY(0px)';
    marker.style.transform=`translateY(${document.querySelector(`[data-comment-tile="${s.tile}"]`).offsetTop+4}px)`;
    if (animate && motion() && old!==marker.style.transform)
      marker.animate([{transform:old},{transform:marker.style.transform}],{duration:350});
  }
  function renderCopyPlan(s,animate) {
    document.querySelectorAll('.loader-chip').forEach((n,loader)=>{
      n.dataset.active=s.phase==='load';n.dataset.selected=loader===selected;
      const copy=s.copies[loader];
      n.querySelector('span').textContent=copy?`${s.which.toUpperCase()}[${copy.globalRow},${copy.globalCol}]=${copy.value}`:'rows 0, 1, 2';
      if (animate && motion() && copy) n.animate([{transform:'translateY(-2px)'},{transform:'translateY(0)'}],{duration:300});
    });
    set('copy-address-title',s.phase==='load'?`${s.which.toUpperCase()} · float32 · offsets from full matrix base`:'One column per loader; neighbouring loaders read neighbouring columns');
    set('copy-addresses',s.phase==='load'?
      `T0 / T1 / T2 → values [${s.copies.map(v=>v.value).join(', ')}]\nbyte offsets [${s.copies.map(v=>v.byteOffset).join(', ')}] · 4 bytes apart`:
      s.phase==='compute'?`Compute T${selected}: A[${s.row},${s.tile*3+s.k}] × B[${s.tile*3+s.k},${s.col}]\nLoaders: A by T${s.k}; B by T${s.localCol}.`:
      'T0 → column 0; T1 → column 1; T2 → column 2.\nBoth A and B preserve [row,column] orientation.');
  }
  function render(next=step,animate=true) {
    clearFlights();step=Math.max(0,Math.min(M.events.length-1,Number(next)));
    const s=M.snapshot(block,step,completed,selected);completed=new Set(s.finishedBlocks);
    $('tile-wise-animation').dataset.phase=s.phase;$('tile-wise-animation').dataset.step=step;$('tile-wise-animation').dataset.block=block;
    $('tile-banner').dataset.phase=s.phase;
    const [badge,title,description,formula]=describe(s);
    set('tile-badge',badge);set('tile-title',title);set('tile-description',description);set('tile-code',formula);
    $('tile-block').value=block;$('tile-input').value=s.tile;$('tile-range').value=step;
    set('tile-position',`${step+1} / ${M.events.length}`);
    $('tile-back').disabled=step===0;$('tile-next').disabled=step===M.events.length-1;
    document.querySelectorAll('[data-tile-stage]').forEach(n=>{
      if (Number(n.dataset.tileStage)===s.stage) n.setAttribute('aria-current','step');else n.removeAttribute('aria-current');
    });
    const k0=s.tile*3,isMath=s.phase==='compute',showMath=['ready','compute','combine','store'].includes(s.phase);
    set('tile-a-region',`A rows ${s.row0}–${s.row0+2} · columns ${k0}–${k0+2}`);
    set('tile-b-region',`B rows ${k0}–${k0+2} · columns ${s.col0}–${s.col0+2}`);
    for (const which of ['a','b']) {
      for (const td of tables['tile-source-'+which]) td.className=td.className.replace(/\b(in-tile|hot|thread-route-cell)\b/g,'').trim();
      const states=which==='a'?s.sharedA:s.sharedB;
      set('tile-shared-'+which+'-caption',s.phase==='load'?`${which==='a'?s.issuedA:s.issuedB}/9 copies issued · dashed = pending`:
        s.phase==='init'?'One 3×3 buffer per block':'9/9 copies complete · orientation kept');
      set('tile-'+which+'-read',isMath?which==='a'?
        `a[${s.localRow},${s.k}] = ${M.A[s.row][k0+s.k]} · loaded by T${s.k}`:
        `b[${s.k},${s.localCol}] = ${M.B[k0+s.k][s.col]} · loaded by T${s.localCol}`:
        s.phase==='load'?`T0–T2 copy columns; ${s.isLoader?'selected T'+selected+' copies column '+selected:'T'+selected+' skips copying'}.`:
        showMath?`Selected thread reads ${which==='a'?'A row '+s.localRow:'B column '+s.localCol}.`:'Await copies and block barrier.');
      for (let r=0;r<3;r++) for(let c=0;c<3;c++) {
        const gr=which==='a'?s.row0+r:k0+r,gc=which==='a'?k0+c:s.col0+c;
        const global=cell('tile-source-'+which,gr,gc),shared=cell('tile-shared-'+which,r,c),v=states[r][c];
        global.classList.add('in-tile');
        const hot=s.phase==='load'?s.which===which && s.copyRow===r:
          isMath && (which==='a'?r===s.localRow&&c===s.k:r===s.k&&c===s.localCol);
        const route=showMath?(which==='a'?r===s.localRow:c===s.localCol):s.phase==='load'&&s.isLoader&&c===selected;
        shared.textContent=v.value===null?'·':v.value;
        shared.dataset.state=v.state;shared.dataset.loader=c;
        shared.classList.toggle('copy-pending',v.state==='pending');shared.classList.toggle('copy-old',v.state==='old');
        shared.title=`${which}_shared[${r},${c}] · ${v.state} · loader T${c}`+(v.value===null?'':` · ${which.toUpperCase()}[${v.row},${v.col}]=${v.value}`);
        for (const n of [global,shared]) {n.classList.toggle('hot',hot);n.classList.toggle('thread-route-cell',route);}
      }
    }
    const storeMotion=s.phase==='store' && animate && motion();
    const pending=new Set(storeMotion?[0,1,2,3,4,5,6,7,8]:[]);
    threads.forEach((n,i)=>{
      const r=Math.floor(i/3),c=i%3,gr=s.row0+r,gc=s.col0+c;
      n.setAttribute('aria-pressed',String(i===selected));n.dataset.phase=s.phase;n.dataset.loader=i<3;n.dataset.copyActive=s.phase==='load'&&i<3;
      n.classList.remove('store-arrived');
      n.querySelector('.tile-thread-owner').textContent=`C[${gr},${gc}] · ${s.phase==='store'?(storeMotion?'storing':'stored'):'pending'}`;
      let action='';
      if (s.phase==='load') {
        const v=s.copies[i];action=i<3?`${s.which.toUpperCase()}[${v.globalRow},${v.globalCol}]=${v.value} → shared[${v.row},${v.col}]`:'Skip copying: worker_idx ≥ 3';
      } else if (s.phase==='wait') action=i<3?'Wait for my async copies':'No copies issued; approach barrier';
      else if (s.phase==='ready') action='✓ block barrier reached';
      else if (isMath) action=`A row ${r} × B column ${c}`;
      else if (s.phase==='combine') action=`Tile ${s.tile} done · keep acc`;
      else if (s.phase==='store') action=storeMotion?'Storing final answer…':'✓ final answer stored';
      else action=i<3?`Loader: column ${i}, rows 0–2`:'No copies; compute after barrier';
      n.querySelector('.tile-thread-action').textContent=action;
      const terms=n.querySelector('.tile-thread-terms');terms.replaceChildren();
      if (isMath) {
        const a=M.A[gr][k0+s.k],b=M.B[k0+s.k][gc],span=document.createElement('span');
        span.className='current-term';span.textContent=`k=${s.k}: ${a} × ${b} = ${pretty(a*b)}`;terms.append(span);
      } else if (s.phase==='load') terms.textContent=i<3?'One column per loader; acc unchanged':'Will use data loaded by T0–T2';
      else if (s.phase==='store') terms.textContent=s.finalPartials.map(p=>pretty(p[r][c])).join(' + ');
      const acc=s.accumulators[r][c];
      n.querySelector('.tile-thread-acc').textContent=isMath?`acc: ${pretty(s.previous[r][c])} + ${pretty(acc-s.previous[r][c])} = ${pretty(acc)}`:`acc = ${pretty(acc)}`;
      n.setAttribute('aria-label',`Thread ${i} (${r},${c}), C[${gr},${gc}]. ${action}. acc ${acc}.`);
      const td=cell('tile-path-acc',r,c);td.textContent=acc;td.classList.toggle('selected',i===selected);td.classList.toggle('updated',isMath);td.classList.remove('store-arrived');
    });
    set('tile-k-status',isMath?`All 9 compute · k=${s.k}`:s.phase==='load'?'T0–T2 load · T3–T8 skip copying':'Select any thread to follow its code.');
    set('tile-path-acc-caption',`Block ${block} · ${s.completedK}/9 terms`);
    set('tile-path-output-region',`Block ${block}: rows ${s.row0}–${s.row0+2}, cols ${s.col0}–${s.col0+2}`);
    set('tile-store-label',s.phase==='store'?'9 stores':'after 3 tiles');$('tile-replay-store').hidden=s.phase!=='store';
    for(let r=0;r<9;r++)for(let c=0;c<9;c++) {
      const owned=Math.floor(r/3)===s.blockRow && Math.floor(c/3)===s.blockCol;
      const value=owned&&storeMotion?null:s.output[r][c],td=cell('tile-path-output',r,c);
      td.textContent=value===null?'·':value;td.classList.toggle('in-tile',owned);td.classList.toggle('stored',value!==null);
      td.classList.toggle('store-pending',owned&&storeMotion);td.classList.toggle('selected',r===s.row&&c===s.col);td.classList.remove('store-arrived');
    }
    renderCopyPlan(s,animate);renderCode(s,animate,storeMotion);
    function storeStatus() {set('tile-path-status',s.phase==='store'?
      pending.size?`Storing: ${9-pending.size}/9 answers arrived.`:`✓ 9 final answers stored · ${s.totalStores}/81 C cells filled`:
      `${s.totalStores}/81 C cells filled · “·” = unwritten`);}
    function finishStore(i) {
      if (!pending.delete(i)) return;
      const r=Math.floor(i/3),c=i%3,td=cell('tile-path-output',s.row0+r,s.col0+c);
      td.textContent=s.accumulators[r][c];td.classList.remove('store-pending');td.classList.add('stored','store-arrived');
      threads[i].classList.add('store-arrived');threads[i].querySelector('.tile-thread-owner').textContent=`C[${s.row0+r},${s.col0+c}] · stored`;
      threads[i].querySelector('.tile-thread-action').textContent='✓ final answer stored';
      if(i===selected)renderCode(s,false,false);storeStatus();
    }
    storeStatus();
    if (animate) {
      for (const v of s.copies) fly(cell('tile-source-'+v.which,v.globalRow,v.globalCol),cell('tile-shared-'+v.which,v.row,v.col),v.value,v.which,null,v.loader);
      if (isMath) {
        fly(cell('tile-shared-a',s.localRow,s.k),threads[selected],M.A[s.row][k0+s.k],'a');
        fly(cell('tile-shared-b',s.k,s.localCol),threads[selected],M.B[k0+s.k][s.col],'b');
      }
      if (s.phase==='store')for(let i=0;i<9;i++) {
        const r=Math.floor(i/3),c=i%3;
        fly(cell('tile-path-acc',r,c),cell('tile-path-output',s.row0+r,s.col0+c),s.accumulators[r][c],'c',()=>finishStore(i));
      }
    }
  }
  function chooseBlock(value) {stop();playMode='block';block=Number(value);completed.delete(block);render(0,false);}
  function startTimer() {
    const id=playMode==='all'?'tile-play-all':'tile-play';set(id,'Pause');$(id).setAttribute('aria-pressed','true');
    timer=setInterval(()=>{
      if(step<M.events.length-1)render(step+1);
      else if(playMode==='all'&&block<8){block++;render(0);}
      else{stop(false);return;}
      if(step===M.events.length-1&&(playMode==='block'||block===8))stop(false);
    },Number($('tile-speed').value));
  }
  function play(kind) {
    if(timer!==null&&playMode===kind){stop();return;}
    stop();
    if(kind==='all'&&(playMode!=='all'||(block===8&&step===M.events.length-1))){block=0;completed.clear();render(0,false);}
    else if(kind==='block'&&step===M.events.length-1)render(0,false);
    playMode=kind;startTimer();
  }
  $('tile-play').addEventListener('click',()=>play('block'));
  $('tile-play-all').addEventListener('click',()=>play('all'));
  $('tile-next').addEventListener('click',()=>{stop();render(step+1);});
  $('tile-back').addEventListener('click',()=>{stop();render(step-1);});
  $('tile-restart').addEventListener('click',()=>chooseBlock(block));
  $('tile-replay-store').addEventListener('click',()=>{stop();render(M.events.length-1);});
  $('tile-block').addEventListener('change',e=>chooseBlock(e.target.value));
  $('tile-input').addEventListener('change',e=>{stop();render(M.stageStep(Number(e.target.value),1));});
  $('tile-range').addEventListener('input',e=>{stop();render(e.target.value,false);});
  $('tile-speed').addEventListener('change',()=>{if(timer!==null){stop();startTimer();}});
  $('tile-motion').addEventListener('change',clearFlights);
  document.querySelectorAll('[data-tile-stage]').forEach(n=>n.addEventListener('click',()=>{
    stop();render(M.stageStep(M.events[step].tile,Number(n.dataset.tileStage)));
  }));
  threads.forEach((n,i)=>{
    n.addEventListener('click',()=>{stop();selected=i;render(step,false);});
    n.addEventListener('keydown',e=>{
      const move={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
      if(!move)return;e.preventDefault();stop();
      selected=Math.max(0,Math.min(2,Math.floor(i/3)+move[0]))*3+Math.max(0,Math.min(2,i%3+move[1]));
      render(step,false);threads[selected].focus();
    });
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  addEventListener('pagehide',()=>stop());addEventListener('beforeprint',()=>stop());
  reduced.addEventListener('change',()=>{stop();$('tile-motion').checked=!reduced.matches;});
  new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)stop();}).observe($('tile-wise-animation'));
  $('tile-motion').checked=!reduced.matches;$('tile-controls').hidden=false;render(0,false);
})();
