/* Logical tile coordinates, deterministic arithmetic and cancelable visual transfers. */
(() => {
  'use strict';
  const root=document.getElementById('qkv-animation');
  if (!root) return;
  const M=window.QKVProjection, $=id=>document.getElementById('qkv-'+id);
  const text=(id,value)=>{$(id).textContent=value;};
  const fmt=n=>Number(n).toLocaleString('en-US',{maximumFractionDigits:4});
  const extent=(start,size)=>start+':'+(start+size);
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const options={rowTile:0,columnTile:1,warp:0,fixture:'dense',step:0};
  let timer=null,version=0,wholeGrid=false;
  const animations=new Set();
  $('column').innerHTML=Array.from({length:32},(_,i)=>'<option value="'+i+'">'+i+'</option>').join('');
  $('column').value='1';
  $('lanes').innerHTML=Array.from({length:32},(_,i)=>'<span data-lane="'+i+'"'+(i===21?' class="qkv-owner"':'')+'>'+i+'</span>').join('');
  $('products').innerHTML=Array.from({length:16},()=>'<div><small></small><span></span></div>').join('');
  $('peers').innerHTML=Array.from({length:4},()=>'<span><small></small><b></b></span>').join('');
  $('step').max=String(M.events.length-1);
  const productCells=[...$('products').children],peerCells=[...$('peers').children];
  const slotCells=[...$('slots').children],laneCells=[...$('lanes').children];
  const motion=()=>$('motion').checked&&!reduced.matches;

  function cancelAnimations() {
    for (const item of animations) {item.animation.cancel();item.node?.remove();}
    animations.clear();
  }
  function animate(node,frames,duration) {
    if (!motion()) return;
    const animation=node.animate(frames,{duration,easing:'ease-out'});
    const item={animation};
    animations.add(item);
    animation.finished.then(()=>animations.delete(item),()=>animations.delete(item));
  }
  function flight(from,to,label,role) {
    if (!motion()) return Promise.resolve(true);
    const start=from.getBoundingClientRect(),end=to.getBoundingClientRect();
    if (!start.width || !end.width) return Promise.resolve(true);
    const node=document.createElement('span');
    node.className='qkv-flight qkv-role-'+role;
    node.textContent=label;
    // The flight inherits the active theme's palette from a live animation node.
    const style=getComputedStyle(root);
    for (const name of ['--qa','--qw','--qc','--code']) node.style.setProperty(name,style.getPropertyValue(name));
    node.style.left=(start.left+start.width/2)+'px';
    node.style.top=(start.top+start.height/2)+'px';
    document.body.append(node);
    const dx=end.left+end.width/2-(start.left+start.width/2);
    const dy=end.top+end.height/2-(start.top+start.height/2);
    const duration=Math.min(680,Number($('speed').value)*0.7);
    const animation=node.animate([
      {transform:'translate(-50%,-50%)',opacity:0.8},
      {transform:'translate(calc(-50% + '+dx*0.45+'px),calc(-50% + '+(dy*0.45-16)+'px))',opacity:1,offset:0.45},
      {transform:'translate(calc(-50% + '+dx+'px),calc(-50% + '+dy+'px))',opacity:0.85}
    ],{duration,easing:'ease-in-out',fill:'forwards'});
    const item={animation,node};
    animations.add(item);
    return animation.finished.then(()=>{node.remove();animations.delete(item);return true;},
      ()=>{node.remove();animations.delete(item);return false;});
  }
  function stop() {
    clearTimeout(timer);timer=null;
    $('play').textContent='Play';
    $('play').setAttribute('aria-pressed','false');
  }
  function setRect(id,x,y) {$(id).setAttribute('x',String(x));$(id).setAttribute('y',String(y));}
  function describe(s) {
    const j=s.chunk,k=j*32;
    const value=s.projection+'['+s.row+','+s.feature+']';
    const half=s.half===undefined?0:s.half;
    const focus='C['+s.row+','+s.column+']';
    const descriptions={
      plan:['PLAN','Choose one output tile; zero the accumulators',
        'Logical block ('+s.rowTile+','+s.columnTile+') covers C['+extent(s.row0,128)+','+extent(s.column0,128)+']. Four warps split it into four 64 × 64 regions.',
        'grid = (12288/128, 512/128, 1) = (96,4,1); block = (4 × 32,1,1)', 'q-tile-launch'],
      prefetch:['COPY',s.initial?'Prefetch input chunk '+s.copyChunk:'Copy future chunk '+s.copyChunk+' while keeping the current sums',
        'Issue X['+extent(s.row0,128)+','+extent(s.copyChunk*32,32)+'] and Wstack['+extent(s.column0,128)+','+extent(s.copyChunk*32,32)+'] to slot '+s.sharedSlot+'. Dashed means issued; wait before reading.',
        '128×32×2 bytes + 128×32×2 bytes = 16 KiB; slot = '+s.copyChunk+' mod 4 = '+s.sharedSlot,'q-input-staging'],
      wait:['WAIT','Chunk '+j+' is ready for all threads in the block',
        'The source waits for the needed async-copy group and reaches a block barrier. All 128 threads can now use the shared operands for this chunk.',
        'read slot = '+j+' mod 4 = '+j%4+'; input features k = '+k+'…'+(k+31),'q-input-staging'],
      fragments:['LOAD','Shared memory → warp fragments · features '+s.kStart+'…'+(s.kStart+15),
        'All 32 lanes of each warp obtain operand fragments. The selected warp will update 32 small 16 × 8 output fragments, covering its 64 × 64 tile.',
        '[16×16] × [16×8] + [16×8] → [16×8]; each lane holds portions of these matrices','q-mma'],
      mma:['MMA','Add the '+(half?'second':'first')+' 16-feature contribution',
        value+' is one watched value. The four warps perform their collective matrix updates for this same feature range; each thread retains many accumulator values.',
        focus+': '+fmt(s.previous)+' + '+fmt(s.halfSum)+' = '+fmt(s.acc)+' (FP32)','q-mma'],
      keep:['KEEP','Chunk '+j+' complete · keep the accumulated values',
        'Both 16-feature halves have contributed. The same accumulators continue into chunk '+(j<127?j+1:'completion')+'. Global C is still unwritten.',
        fmt(s.carried)+' from earlier chunks + '+fmt(s.chunkSum)+' from this chunk = '+fmt(s.acc),'q-value'],
      drain:['DRAIN','No more future chunks to prefetch',
        'The remaining prefetched operands are already in the shared slots. Finish the current chunk using the same accumulator fragments.',
        'current chunk = '+j+'; future chunk '+(j+3)+' is outside 0…127','q-input-staging'],
      cast:['ROUND','All 4096 input features are accumulated; round to BF16',
        'The kernel rearranges the FP32 lane fragments into BF16 shared output staging. This reuses the input shared-memory allocation.',
        value+': FP32 '+fmt(s.final)+' → BF16 '+fmt(s.rounded)+'; output staging = 128×128×2 = 32 KiB','q-store'],
      regroup:['BARRIER','Synchronize output staging; regroup for wide stores',
        'The block barrier makes the staged output available to the storing threads. For the illustrated eight-value store width, lane 8 stores the group containing the watched value.',
        'warp '+s.warp+': accumulator lane 21 (thread '+s.ownerThread+') → shared → store lane 8 (thread '+s.storeThread+')','q-store'],
      store:['STORE','Write the finished 128 × 128 tile to C',
        'This block writes 16,384 BF16 values to its own output rectangle. Different blocks write different rectangles; their results do not need an extra sum.',
        focus+' = '+fmt(s.rounded)+'; 32 KiB stored by this block','q-store'],
      consumer:['NEXT','The QKV output feeds the attention preparation',
        'After the required execution dependency, the next stage reads C: Q and K receive RoPE, and K/V are placed in the cache. The selected block is one part of the full output.',
        'C [512,12288] = [Q | K | V]; '+value+' is feature '+s.feature+' of '+s.projection,'q-timeline']
    };
    return descriptions[s.phase];
  }
  function render(shouldAnimate=false,notice='') {
    const current=++version;
    cancelAnimations();
    const s=M.snapshot(options);
    options.step=s.step;
    root.dataset.phase=s.phase;root.dataset.step=String(s.step);
    root.dataset.block=String(s.block);root.dataset.chunk=String(s.chunk);
    root.dataset.completedK=String(s.completedK);root.dataset.acc=String(s.acc);
    root.dataset.fixture=s.fixture;
    const [badge,title,description,formula,anchor]=describe(s);
    text('badge',badge);text('title',title);
    text('description',(notice?notice+' ':'')+description);text('formula',formula);
    $('detail').href='#'+anchor;
    $('step').value=String(s.step);$('chunk').value=String(s.chunk);
    text('position',(s.step+1)+' / '+M.events.length);
    $('back').disabled=s.step===0;$('next').disabled=s.step===M.events.length-1;
    $('next-chunk').disabled=s.chunk===127;$('finish').disabled=s.completedK===4096;
    $('whole-grid').disabled=!s.stored;
    const sharedK=s.sharedChunk*32;
    setRect('a-row',0,s.rowTile*24);setRect('a-select',s.sharedChunk*3,s.rowTile*24);
    // Math view Wstack.T[k,n]: k moves down; output features align with C's columns.
    setRect('w-column',s.columnTile*4,0);setRect('w-select',s.columnTile*4,s.sharedChunk*0.75);
    setRect('c-select',s.columnTile*4,s.rowTile*24);
    setRect('c-stored',s.columnTile*4,s.rowTile*24);
    text('a-region','X rows '+s.row0+'–'+(s.row0+127)+' · k '+sharedK+'–'+(sharedK+31));
    text('w-region','k rows '+sharedK+'–'+(sharedK+31)+' · output columns '+s.column0+'–'+(s.column0+127));
    text('w-storage','Selected 32 × 128 view = stored Wstack['+extent(s.column0,128)+','+extent(sharedK,32)+']ᵀ');
    text('c-region','C['+extent(s.row0,128)+','+extent(s.column0,128)+'] · '+(s.stored?'stored':'unwritten'));
    $('all-stored').setAttribute('visibility',wholeGrid&&s.stored?'visible':'hidden');
    $('c-stored').setAttribute('visibility',s.stored?'visible':'hidden');
    text('store-status',s.stored?'✓ '+s.projection+'['+s.row+','+s.feature+'] = '+fmt(s.rounded)+' stored':'Tile columns: 0–31 Q · 32–63 K · 64–95 V');
    slotCells.forEach((cell,i)=>{
      const slot=s.slots[i];
      cell.dataset.state=slot.state;
      cell.querySelector('span').textContent=slot.chunk===null?'empty':'chunk '+slot.chunk;
      cell.querySelector('small').textContent=slot.state==='empty'?'16 KiB':slot.state;
      cell.classList.toggle('qkv-slot-active',i===s.sharedSlot&&s.phase!=='plan'&&s.completedK<4096);
      cell.title='Slot '+i+': '+(slot.chunk===null?'empty':'chunk '+slot.chunk+', features '+slot.chunk*32+'–'+(slot.chunk*32+31))+'. '+slot.state+'.';
    });
    const epilogue=['cast','regroup','store','consumer'].includes(s.phase);
    const ready=s.slots[s.sharedSlot].state==='ready'||s.slots[s.sharedSlot].state==='consumed';
    text('shared-title',epilogue?'Input storage reused for BF16 output staging':'Slot '+s.sharedSlot+' · input chunk '+s.sharedChunk+' · '+(ready?'ready':'copy issued'));
    text('sample-a-label','X['+s.row+',k]');text('sample-w-label','W['+s.column+',k]');
    text('sample-label',(epilogue?'Consumed sample: ':'Sample only: ')+'k '+s.sampleStart+'…'+(s.sampleStart+3)+'; each full input chunk has 128 × 32 values.');
    if (s.phase==='plan') text('shared-title','Shared slots are empty until copies are issued');
    for (const role of ['a','w']) {
      const parent=$('sample-'+role);
      parent.dataset.pending=String(!ready&&s.phase!=='plan');
      [...parent.children].forEach((cell,i)=>{
        cell.textContent=s.phase==='plan'?'—':fmt(s.sample[i][role]);
        cell.title=(role==='a'?'X['+s.row:'Wstack['+s.column)+','+s.sample[i].k+']';
      });
    }
    text('ring-note',s.phase==='plan'?'Next: prefetch chunks 0, 1, 2, then wait for chunk 0. Reuse these four slots throughout.':
      epilogue?'Input chunks consumed. The output-staging region reuses the same shared allocation.':
      s.copyChunk!==null?'Copy chunk '+s.copyChunk+' → slot '+s.sharedSlot+'. The same four slots serve all 128 chunks.':
      'Read chunk '+s.chunk+' → slot '+s.chunk%4+'. Prefetched chunks stay pending until their required wait.');
    document.querySelectorAll('[data-qkv-warp]').forEach(button=>button.setAttribute('aria-pressed',String(Number(button.dataset.qkvWarp)===s.warp)));
    text('warp-region','Warp '+s.warp+': C['+extent(s.warpRow,64)+','+extent(s.warpColumn,64)+']');
    $('lanes').dataset.active=String(s.phase==='mma'||s.phase==='fragments');
    laneCells.forEach((cell,lane)=>{
      cell.classList.toggle('qkv-store-lane',epilogue&&lane===8);
      cell.title='Warp '+s.warp+', lane '+lane+', block thread '+(s.warp*32+lane)+'. 128 logical accumulator values per thread.';
    });
    text('thread-note','Lane 21 = block thread '+s.ownerThread+'. Its 128 accumulators include the four shown below. Lane 8 stores the tracked value after staging.');
    peerCells.forEach((cell,i)=>{
      cell.querySelector('small').textContent='C['+s.peers[i].row+','+s.peers[i].column+']';
      cell.querySelector('b').textContent=fmt(s.peers[i].value);
    });
    text('dot-heading','Watch '+s.projection+'['+s.row+','+s.feature+'] = C['+s.row+','+s.column+']');
    for (const [id,value] of Object.entries({m:s.row,n:s.column,j:s.chunk,k:s.completedK+' / 4096',acc:fmt(s.acc)})) text('watch-'+id,value);
    const productState=s.phase==='mma'?'Added now':s.completedK>=s.kStart+16?'Already included':'Next products';
    text('products-label',productState+' · k '+s.kStart+'…'+(s.kStart+15)+' · X['+s.row+',k] × Wstack['+s.column+',k]');
    productCells.forEach((cell,i)=>{
      const p=s.products[i];
      cell.querySelector('small').textContent='k = '+p.k;
      cell.querySelector('span').innerHTML=fmt(p.a)+' × '+fmt(p.w)+' = <b>'+fmt(p.product)+'</b>';
      cell.title='X['+s.row+','+p.k+'] × Wstack['+s.column+','+p.k+'] = '+p.product;
    });
    $('products').dataset.active=String(s.phase==='mma');
    text('acc-equation',s.phase==='mma'?fmt(s.previous)+' + '+fmt(s.halfSum)+' = '+fmt(s.acc):
      s.phase==='fragments'?'Ready to add '+fmt(s.halfSum)+'; acc still '+fmt(s.acc):
      epilogue?'All chunks: '+fmt(s.final)+' → BF16 '+fmt(s.rounded):'Keep acc = '+fmt(s.acc));
    text('carried',fmt(s.carried));text('contribution',fmt(s.chunkSum));text('acc',fmt(s.acc));
    $('k-progress').value=s.completedK;
    text('output-label',s.stored?'✓ Final answer stored':epilogue?'BF16 shared output staging':'Global C: unwritten');
    text('output-value',epilogue?'FP32 '+fmt(s.final)+' → BF16 '+fmt(s.rounded):'Completed '+s.completedK+' of 4096 input features. Keep the partial sums.');
    text('handoff',epilogue?'Warp '+s.warp+' lane 21 → shared output → lane 8 → C['+s.row+','+s.column+'].':
      'FP32 lane fragments → BF16 shared output staging → wider global stores.');
    text('grid-note',wholeGrid&&s.stored?'384 completed blocks × 16,384 values = 6,291,456 outputs. Each tile is stored once.':
      'This block writes its own tile. The other 383 blocks fill the remaining C tiles.');
    if (!shouldAnimate) return;
    animate($('watches'),[{background:'var(--qtint)'},{background:'transparent'}],400);
    if (s.phase==='prefetch') {
      flight($('a-select'),slotCells[s.sharedSlot],'X chunk '+s.copyChunk+' · 8 KiB','a');
      flight($('w-select'),slotCells[s.sharedSlot],'W chunk '+s.copyChunk+' · 8 KiB','w');
    } else if (s.phase==='fragments') {
      flight(slotCells[s.sharedSlot],$('lanes'),'operand fragments → 32 lanes','a');
    } else if (s.phase==='mma') {
      animate($('lanes'),[{opacity:0.55},{opacity:1}],500);
      animate($('acc-equation'),[{transform:'translateY(5px)',opacity:.55},{transform:'translateY(0)',opacity:1}],450);
    } else if (s.phase==='cast') {
      flight($('acc-equation'),$('output-stage'),'FP32 → BF16','c');
    } else if (s.phase==='store') {
      if (motion()) {
        $('c-stored').setAttribute('visibility','hidden');
        text('store-status','Store in progress…');
        text('c-region','C['+extent(s.row0,128)+','+extent(s.column0,128)+'] · writing');
        text('output-label','Writing the final output tile…');
      }
      flight($('output-stage'),$('c-select'),'C tile · 32 KiB','c').then(()=>{
        // Hiding motion settles this state; a later render invalidates it.
        if (current!==version) return;
        $('c-stored').setAttribute('visibility','visible');
        text('store-status','✓ '+s.projection+'['+s.row+','+s.feature+'] = '+fmt(s.rounded)+' stored');
        text('c-region','C['+extent(s.row0,128)+','+extent(s.column0,128)+'] · stored');
        text('output-label','✓ Final answer stored');
      });
    }
  }
  function seek(step,notice='',shouldAnimate=true) {
    stop();wholeGrid=false;options.step=step;render(shouldAnimate,notice);
  }
  function tick() {
    options.step++;
    render(true);
    if (options.step>=M.events.length-1) {stop();return;}
    timer=setTimeout(tick,Number($('speed').value));
  }
  $('play').addEventListener('click',()=>{
    if (timer!==null) {stop();return;}
    document.dispatchEvent(new CustomEvent('qkv-main-play'));
    if (options.step===M.events.length-1) {options.step=0;wholeGrid=false;render();}
    $('play').textContent='Pause';$('play').setAttribute('aria-pressed','true');
    timer=setTimeout(tick,Number($('speed').value));
  });
  $('back').addEventListener('click',()=>seek(options.step-1));
  $('next').addEventListener('click',()=>seek(options.step+1));
  $('reset').addEventListener('click',()=>seek(0));
  $('step').addEventListener('input',()=>seek(Number($('step').value),'',false));
  $('finish').addEventListener('click',()=>seek(M.castStep,'Remaining chunks were evaluated mathematically. All 128 contributions are included.'));
  $('chunk').addEventListener('change',()=>{
    const j=Math.max(0,Math.min(127,Math.trunc(Number($('chunk').value)||0)));
    seek(M.starts[j],'Jumped to chunk '+j+'; earlier chunks are included in acc.');
  });
  $('next-chunk').addEventListener('click',()=>{
    const j=Math.min(127,M.events[options.step].chunk+1);
    seek(M.starts[j],'Advanced to chunk '+j+'; earlier chunk contributions are retained.');
  });
  for (const id of ['row','projection','column']) $(id).addEventListener('change',()=>{
    options.rowTile=Number($('row').value);
    options.columnTile=Number($('projection').value)*32+Number($('column').value);
    seek(0);
  });
  $('fixture').addEventListener('change',()=>{options.fixture=$('fixture').value;seek(0);});
  $('warps').addEventListener('click',event=>{
    const button=event.target.closest('[data-qkv-warp]');
    if (!button) return;
    options.warp=Number(button.dataset.qkvWarp);seek(options.step);
  });
  $('whole-grid').addEventListener('click',()=>{
    stop();wholeGrid=true;render(false);
    text('store-status','✓ All 384 distinct output tiles filled · [Q | K | V]');
    text('description','Whole-grid result: the same block algorithm runs for each output rectangle. This view shows completion, without imposing a GPU block scheduling order.');
  });
  $('motion').addEventListener('change',()=>{cancelAnimations();render(false);});
  $('speed').addEventListener('change',stop);
  for (let node=root.parentElement;node;node=node.parentElement) {
    if (node.tagName==='DETAILS') {
      const disclosure=node;
      disclosure.addEventListener('toggle',()=>{if (!disclosure.open) {stop();cancelAnimations();}});
    }
  }
  document.addEventListener('visibilitychange',()=>{if (document.hidden) {stop();cancelAnimations();}});
  document.addEventListener('qkv-step-play',()=>{stop();cancelAnimations();});
  window.addEventListener('beforeprint',stop);
  reduced.addEventListener('change',()=>{stop();cancelAnimations();render(false);});
  new IntersectionObserver(entries=>{if (!entries[0].isIntersecting) {stop();cancelAnimations();}}).observe(root);
  $('controls').hidden=false;
  render();
})();
