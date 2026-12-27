/* Small independent players: one visual action and its real source at a time. */
(function () {
  'use strict';
  const Model=window.QKVStepModel, MathModel=window.QKVProjection;
  if(!Model||!MathModel) return;
  const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt=Model.fmt;
  const reduce=window.matchMedia('(prefers-reduced-motion: reduce)');
  const box=(id,label,value,extra='')=>`<div class="qsp-box ${extra}" data-node="${id}"><small>${esc(label)}</small><b>${esc(value)}</b></div>`;
  const row=(items,extra='')=>`<div class="qsp-row ${extra}">${items.join('')}</div>`;
  const arrow='<span class="qsp-arrow" aria-hidden="true">→</span>';
  const bands=()=>'<div class="qsp-bands"><span>Q · 0…4095</span><span>K · 4096…8191</span><span>V · 8192…12287</span></div>';
  const lanes=(selected=21,active=false)=>'<div class="qsp-lanes" aria-label="32 lanes in warp 0">'+Array.from({length:32},(_,i)=>`<span data-node="lane-${i}" class="${i===selected?'qsp-selected':''} ${active?'qsp-cooperate':''}">${i}</span>`).join('')+'</div>';
  const warps=(selected=-1)=>'<div class="qsp-warps" data-node="warps">'+Array.from({length:4},(_,i)=>`<div class="${i===selected?'qsp-selected':''}" data-node="warp-${i}"><b>Warp ${i}</b><small>rows ${Math.floor(i/2)*64}–${Math.floor(i/2)*64+63}</small><small>cols ${i%2*64}–${i%2*64+63}</small><span>64×64 values · 32 threads</span></div>`).join('')+'</div>';
  function outputMap(columns,rows,selected=false) {
    let grid='';
    if(columns) for(let i=1;i<96;i++) grid+=`<path d="M${i*5} 0v96" class="qsp-grid-line"/>`;
    if(rows) for(let i=1;i<4;i++) grid+=`<path d="M0 ${i*24}h480" class="qsp-grid-line"/>`;
    return `<div data-node="output-map" class="qsp-output-map">${bands()}<svg viewBox="0 0 480 96" preserveAspectRatio="none" role="img" aria-label="Output matrix, 96 column tiles and four row tiles"><rect width="160" height="96" class="qsp-fill-a"/><rect x="160" width="160" height="96" class="qsp-fill-w"/><rect x="320" width="160" height="96" class="qsp-fill-c"/>${grid}${selected?'<rect x="5" y="0" width="5" height="24" class="qsp-marker"/>':''}</svg></div>`;
  }
  function fragments(active=false) {
    return '<div class="qsp-fragments" data-node="fragments" aria-label="Four rows by eight columns of MMA output fragments">'+Array.from({length:32},(_,i)=>`<span class="${active?'qsp-cooperate':''} ${i===0?'qsp-selected':''}" title="Output rows ${Math.floor(i/8)*16}–${Math.floor(i/8)*16+15}, columns ${i%8*8}–${i%8*8+7}">${i===0?'●':'16×8'}</span>`).join('')+'</div>';
  }
  function inputMap(kind,chunk) {
    const isA=kind==='a', y=isA?0:1, height=isA?24:1;
    return `<figure class="qsp-input-map" data-node="${kind}-global"><figcaption>${isA?'A · full [512,4096]':'Wstack · full [12288,4096]'}</figcaption><svg viewBox="0 0 128 96" preserveAspectRatio="none" role="img" aria-label="${isA?'A rows 0–127':'Wstack rows 128–255'}, input columns ${chunk*32}–${chunk*32+31}"><rect width="128" height="96" class="qsp-buffer-bg"/><rect y="${y}" width="128" height="${height}" class="${isA?'qsp-fill-a':'qsp-fill-w'}"/><path d="M0 ${y+height/2}h128 M${chunk+.5} 0v96" class="qsp-crosshair"/><rect x="${chunk}" y="${y}" width="1" height="${height}" class="qsp-marker"/></svg><small>${isA?'rows 0:128':'rows 128:256'} · k=${chunk*32}:${chunk*32+32}</small></figure>`;
  }
  function draw(f) {
    const d=f.data,p=d.phase,flights=[];
    let html='';
    const send=(from,to,label,tone='a')=>flights.push({from,to,label,tone});
    if(f.step===1) {
      html=outputMap(p>=1,p>=2,p>=3)+row([
        box('rows','row tiles',p>=2?'512/128 = 4':'512 rows'),
        box('cols','column tiles',p>=1?'12288/128 = 96':'12288 columns'),
        box('grid','grid_dim',p>=2?'(96,4,1)':'…')
      ]);
      html+='<div class="qsp-subtitle">Zoom into one 128 × 128 output tile</div>'+warps()+row([
        box('thread-count','threads per block',p>=4?'4 × 32 = 128':'4 warps × 32'),arrow,
        box('launch','launch',p>=5?'384 blocks · 49,152 threads':'one thread holds many values',p>=5?'qsp-selected':'')
      ]);
      if(p===1)send('output-map','cols','÷ 128');
      if(p===2)send('output-map','rows','÷ 128');
      if(p===3)send('grid','warps','one block');
      if(p===4)send('warps','thread-count','4 × 32');
      if(p===5)send('grid','launch','enqueue');
    } else if(f.step===2) {
      html=row([box('coordinate','chosen output','Q[5,130]','qsp-selected'),arrow,box('block','logical block (m,n)','(0,1)')]);
      html+='<div class="qsp-subtitle">Inside C[0:128,128:256] · labels below use block-local coordinates</div>'+warps(p>=2?0:-1);
      html+='<div class="qsp-subtitle">Warp 0 · all 32 lanes participate; amber marks the accumulator owner</div>'+lanes(p>=3?21:-1,p===3);
      html+=row([box('fragment','lane 21 · first MMA fragment',p>=4?'(5,130), (5,131), (13,130), (13,131)':'local (5,2) → global (5,130)'),box('values','logical FP32 accumulator values',p===4?'128 per thread':'4 per 16×8 fragment')]);
      if(p===1)send('coordinate','block','(5,2)');
      if(p===2)send('block','warp-0','warp 0');
      if(p===3)send('warp-0','lane-21','owner');
      if(p===4)send('lane-21','fragment','4 values');
    } else if(f.step===3) {
      html=row([inputMap('a',d.sharedChunk),inputMap('w',d.sharedChunk)],'qsp-map-row');
      html+='<div class="qsp-subtitle">One block’s shared memory · four reusable A/W slot pairs</div>';
      html+='<div class="qsp-slot-ring">'+d.slots.map((slot,i)=>`<div data-node="slot-${i}" data-state="${slot.state}" class="${i===d.sharedSlot?'qsp-selected':''}"><b>Slot ${i}</b><small>${slot.chunk===null?'empty':'chunk '+slot.chunk}</small><span class="qsp-slot-a" data-node="slot-a-${i}">A · 8 KiB</span><span class="qsp-slot-w" data-node="slot-w-${i}">W · 8 KiB</span><em>${slot.state}</em></div>`).join('')+'</div>';
      html+=row([box('wait','required copy group','wait + barrier',p===4||p===8?'qsp-selected':''),arrow,box('registers','warp operand fragments',p>=5?'ready inputs → MMA':'read only after wait')]);
      if([1,2,3,6,9].includes(p)) {
        send('a-global',`slot-a-${d.sharedSlot}`,`A · k=${d.sharedChunk*32}`, 'a');
        send('w-global',`slot-w-${d.sharedSlot}`,`W · k=${d.sharedChunk*32}`, 'w');
      }
      if(p===4||p===8)send('wait',`slot-${d.chunk%4}`,'ready','c');
      if(p===5)send(`slot-${d.chunk%4}`,'registers','operands');
      if(p===7)send('registers','slot-0','consumed','c');
    } else if(f.step===4) {
      html=row([box('shared','ready A/W chunk',`j=${d.chunk} · k=${d.chunk*32}…${d.chunk*32+31}`),arrow,box('registers','current operand fragments',`k=${d.k0}…${d.k0+15}`,d.phase==='load'?'qsp-selected':'')]);
      html+='<div class="qsp-subtitle">One warp’s 64×64 output tile · 4×8 MMA fragments (16×8 each)</div>'+fragments(d.computing);
      html+='<div class="qsp-subtitle">Zoom into ● Q[5,130] · these 16 products contribute now</div>';
      html+='<div class="qsp-products">'+d.products.map(v=>`<div><small>k=${v.k}</small><span>${v.a} × ${v.w}</span><b>${d.computing?fmt(v.product):'ready'}</b></div>`).join('')+'</div>';
      html+=row([box('delta','sum of this half-chunk',p==='zero'?0:fmt(d.halfSum)),arrow,box('acc','same FP32 accumulator',fmt(d.acc),'qsp-selected')]);
      html+=`<label class="qsp-k-progress">${d.completedK} / 4096 input features included<progress max="4096" value="${d.completedK}"></progress></label>`;
      if(d.phase==='load')send('shared','registers','16-feature operands');
      if(d.computing){send('registers','fragments','MMA');send('delta','acc','+ '+fmt(d.halfSum),'c');}
    } else if(f.step===5) {
      const a=[1,2,3,4],w=[.5,1,-1,2],products=[.5,2,-3,8];
      html='<div class="qsp-subtitle">Same output Q[5,130] · scalar view of its dot product</div><div class="qsp-scalar-products">'+a.map((v,k)=>`<div data-node="product-${k}" class="${p===k+1?'qsp-selected':''} ${d.count>k?'qsp-done':''}"><small>k=${k}</small><span>A[5,${k}]</span><b>${v}</b><span>× W[130,${k}]</span><b>${w[k]}</b><strong>${d.count>k?'= '+products[k]:'?'}</strong></div>`).join('')+'</div>';
      html+=row([box('zeros','all remaining products',p>=5?'k=4…4095: +0':'not yet included'),arrow,box('acc','accumulator Q[5,130]',fmt(d.acc),'qsp-selected')]);
      html+='<div class="qsp-running">'+[0,.5,2.5,-.5,7.5].map((v,j)=>`<span class="${j===d.count?'qsp-selected':''}">${v}</span>`).join('<span aria-hidden="true">→</span>')+'</div>';
      html+=row([box('head','view as [token,head,channel]',p===6?'[5,1,2]':'before RoPE'),box('complete','complete dot product',p>=5?'7.5':'pending')]);
      if(p>0&&p<5)send('product-'+(p-1),'acc',(products[p-1]>=0?'+':'')+products[p-1],'c');
      if(p===5)send('zeros','acc','+0','c');
      if(p===6)send('acc','head','7.5','c');
    } else if(f.step===6) {
      html=row([box('owner','lane 21 · FP32',fmt(d.final),'qsp-selected'),arrow,box('staging','shared staging · BF16',p>=1?fmt(d.rounded):'pending')]);
      html+=row([box('barrier','block synchronization',p>=2?'barrier reached':'wait for staging'),arrow,box('store-lane','output copy','lane 8 · eight BF16 values',p>=3?'qsp-selected':'')]);
      html+='<div class="qsp-subtitle">Store group C[5,128:136] · Q[5,130] is the third cell</div>';
      const vector=Array.from({length:8},(_,j)=>MathModel.bf16(MathModel.prefix(5,128+j,4096,d.fixture)));
      html+='<div class="qsp-store-vector" data-node="vector">'+vector.map((v,j)=>`<div class="${j===2?'qsp-selected':''}"><small>${128+j}</small><b>${p>=4?fmt(v):'…'}</b></div>`).join('')+'</div>';
      html+=row([box('global','global C[5,130]',d.stored?'✓ '+fmt(d.rounded):'not stored yet',d.stored?'qsp-done':''),box('stage-size','shared storage reused','32 KiB output tile within 64 KiB input area')]);
      if(p===1)send('owner','staging',fmt(d.rounded),'c');
      if(p===2)send('staging','barrier','ready','c');
      if(p===3)send('barrier','store-lane','read staging','c');
      if(p===4)send('staging','vector','8 values','c');
      if(p===5)send('vector','global',fmt(d.rounded),'c');
    } else if(f.step===7) {
      html=row([box('shape','output rows',d.rows),arrow,box('last','last block’s first row',d.start),box('valid','valid / allocated row positions',`${d.valid} / 128`)]);
      html+='<div class="qsp-subtitle">128 row positions in the last block · compact row list, not a matrix layout</div><div class="qsp-mask-grid" data-node="mask">'+Array.from({length:128},(_,j)=>`<span data-valid="${j<d.valid}" class="${j<d.valid?(d.stored?'qsp-done':'qsp-valid'):(p>=1?'qsp-masked':'')}" title="row ${d.start+j}: ${j<d.valid?'valid':'outside M'}">${d.start+j}</span>`).join('')+'</div>';
      html+=row([box('input-mask','input iterator bound',`${d.valid} valid rows`),arrow,box('store-mask','output store',p>=3?(d.valid===128?'full copy':'masked copy'):'range check pending'),arrow,box('output','valid output rows written',d.stored?d.valid:0)]);
      html+='<div class="qsp-legend"><span class="qsp-valid">valid row</span><span class="qsp-masked">outside shape · no store</span></div>';
      if(p===1)send('valid','mask','input bound');
      if(p===2)send('mask','store-mask','check M');
      if(p===3)send('store-mask','output',`${d.valid} valid rows`,'c');
    } else if(f.step===8) {
      html='<div class="qsp-subtitle">All partials below refer to the SAME output coordinate Q[5,130]</div>';
      html+=`<div class="qsp-partitions qsp-partitions-${d.partitions}">`+d.partials.map((part,j)=>`<div class="qsp-partition" data-node="part-${j}"><small>${d.mode==='grid'?'Block ':d.mode==='warp'?'Warp group ':'Block '}${j}</small><b>k=${part.start}…${part.end-1}</b><span>FP32 partial</span><strong>${p>=1?fmt(part.sum):'pending'}</strong></div>`).join('')+'</div>';
      if(d.mode==='grid') {
        html+='<div class="qsp-subtitle">Workspace [partition,token,feature] · '+d.precision.toUpperCase()+'</div><div class="qsp-partitions qsp-partitions-4">'+d.partials.map((part,j)=>box('workspace-'+j,`P${j}[5,130]`,p>=2?fmt(part.stored):'pending',p===2?'qsp-selected':'')).join('')+'</div>';
      } else html+=box('workspace',d.mode==='warp'?'one block’s shared reduction':'same private accumulator',d.mode==='warp'?'two groups → barrier → add':'no workspace');
      html+=row([box('reduce',d.mode==='ordinary'?'complete sum':'add matching partials',p>=3?fmt(d.reduced):'pending',p===3?'qsp-selected':''),arrow,box('global','one final BF16 C[5,130]',p===4?'✓ '+fmt(d.final):'pending',p===4?'qsp-done':'')]);
      if(p===1)for(let j=0;j<d.partitions;j++)send('part-'+j,d.mode==='grid'?'workspace-'+j:'workspace','partial');
      if(p===2&&d.mode==='grid')for(let j=0;j<4;j++)send('part-'+j,'workspace-'+j,fmt(d.partials[j].stored),'w');
      if(p===3)for(let j=0;j<d.partitions;j++)send(d.mode==='grid'?'workspace-'+j:'workspace','reduce','+ '+fmt(d.partials[j].stored),'c');
      if(p===4)send('reduce','global',fmt(d.final),'c');
    } else if(f.step===9) {
      html='<div class="qsp-swimlane"><b>Host</b>'+row([box('graph','traced graph','symbolic qkv → consumer'),arrow,box('submit','runtime enqueue',p>=1?'submitted':'pending')])+'</div>';
      html+='<div class="qsp-swimlane"><b>GPU</b>'+row([box('gemm','GEMM · steps 1–6',p>=2?'copy → wait → MMA':'pending'),arrow,box('stored','C [512,12288]',p>=3?'stores completed':'not ready'),arrow,box('dependency','consumer dependency',p>=4?'satisfied':'wait')])+'</div>';
      html+='<div data-node="qkv" class="qsp-handoff-bands">'+bands()+'</div>';
      html+='<div class="qsp-three-routes">'+[
        ['q-route','Q','RoPE → attention'],['k-route','K','RoPE → KV cache'],['v-route','V','KV cache']
      ].map(([id,label,route])=>box(id,label,p>=5?route:'waiting for C',p===6?'qsp-done':'')).join('')+'</div>';
      html+=box('metadata','handoff inputs','token offsets · position/frequency data · layer ID · cache metadata',p===5?'qsp-selected':'');
      if(p===1)send('graph','submit','compiled call');
      if(p===2)send('submit','gemm','launch');
      if(p===3)send('gemm','stored','C ready','c');
      if(p===4)send('stored','dependency','producer done','c');
      if(p===5)for(const id of ['q-route','k-route','v-route'])send('qkv',id,'read C','c');
      if(p===6)send('metadata','k-route','cache position','w');
    }
    return {html,flights};
  }

  const players=[];
  function makePlayer(root) {
    const n=Number(root.dataset.player),q=selector=>root.querySelector(selector);
    const action=name=>q('[data-action="'+name+'"]'),view=name=>q('[data-view="'+name+'"]');
    const sources=[...root.querySelectorAll('.qsp-source')];
    const motions=new Set();
    let index=0,timer=null,playing=false,manualSource=null,state;
    const opts=()=>Object.fromEntries(['fixture','rows','mode','precision'].filter(name=>action(name)).map(name=>[name,action(name).value]));
    const cancelMotion=()=>{for(const anim of motions)anim.cancel();motions.clear();root.querySelectorAll('.qsp-flight').forEach(el=>el.remove());};
    const stop=()=>{clearTimeout(timer);timer=null;playing=false;action('play').textContent=index===Model.counts[n]-1?'Replay':'Play';action('play').setAttribute('aria-pressed','false');};
    function source() {
      const key=manualSource||state.source;
      action('source').value=key;
      sources.forEach(figure=>{
        const shown=figure.dataset.source===key;
        figure.hidden=!shown;
        for(const line of figure.querySelectorAll('.qsp-line')) {
          const current=shown&&key===state.source&&state.highlight.some(text=>line.textContent.includes(text));
          line.classList.toggle('qsp-current',current);
          if(current)line.setAttribute('aria-current','true');else line.removeAttribute('aria-current');
        }
        if(shown) {
          const pre=figure.querySelector('pre'),line=figure.querySelector('.qsp-current');
          if(line)pre.scrollTop=Math.max(0,line.offsetTop-pre.offsetTop-45);
        }
      });
      view('code-note').textContent=manualSource&&manualSource!==state.source?'Browsing another excerpt. Next or Play follows the animation again.':
        (n===5?'Scalar math is expanded on the left; the real source uses collective MMA.':
        n===9&&index>=4?'Python records this handoff while tracing; the compiled execution performs it.':
        'Highlighted source lines correspond to the action on the left.');
    }
    function fly(spec) {
      if(reduce.matches)return;
      const parent=view('diagram'),from=parent.querySelector('[data-node="'+spec.from+'"]'),to=parent.querySelector('[data-node="'+spec.to+'"]');
      if(!from||!to)return;
      const a=from.getBoundingClientRect(),b=to.getBoundingClientRect(),p=parent.getBoundingClientRect();
      if(!a.width||!b.width)return;
      const packet=document.createElement('span');
      packet.className='qsp-flight qsp-flight-'+spec.tone;packet.textContent=spec.label;packet.setAttribute('aria-hidden','true');
      parent.append(packet);
      const width=packet.offsetWidth,height=packet.offsetHeight;
      const x=Math.max(0,Math.min(parent.clientWidth-width,a.left-p.left+a.width/2-width/2));
      const y=a.top-p.top+a.height/2-height/2;
      const destX=Math.max(0,Math.min(parent.clientWidth-width,b.left-p.left+b.width/2-width/2));
      const destY=b.top-p.top+b.height/2-height/2;
      packet.style.left=x+'px';packet.style.top=y+'px';
      const animation=packet.animate([
        {transform:'translate(0,0)',opacity:.2},
        {transform:`translate(${(destX-x)*.15}px,${(destY-y)*.15}px)`,opacity:1,offset:.2},
        {transform:`translate(${destX-x}px,${destY-y}px)`,opacity:1}
      ],{duration:1000/Number(action('speed').value),easing:'ease-in-out',fill:'forwards'});
      motions.add(animation);
      animation.finished.then(()=>{packet.remove();motions.delete(animation);}).catch(()=>{});
    }
    function render(animate=false) {
      cancelMotion();state=Model.frame(n,index,opts());
      root.dataset.frame=String(index);root.dataset.playing=String(playing);
      root.dataset.source=state.source;root.dataset.phase=String(state.data.phase);
      view('title').setAttribute('aria-live',playing?'off':'polite');
      view('title').textContent=state.title;view('description').textContent=state.description;
      view('math').textContent=state.math;view('note').textContent=state.note;
      view('watches').innerHTML=Object.entries(state.watches).map(([key,value])=>`<span><small>${esc(key)}</small><b data-watch="${esc(key)}">${esc(typeof value==='number'?fmt(value):value)}</b></span>`).join('');
      const drawing=draw(state);view('diagram').innerHTML=drawing.html;
      view('frame').textContent=(index+1)+' / '+state.count;
      action('seek').max=state.count-1;action('seek').value=index;action('seek').setAttribute('aria-valuetext',state.title);
      action('back').disabled=index===0;action('next').disabled=index===state.count-1;
      if(!playing)action('play').textContent=index===state.count-1?'Replay':'Play';
      if(action('chunk'))action('chunk').value=state.data.chunk;
      if(q('[data-workspace]'))q('[data-workspace]').hidden=state.data.mode!=='grid';
      source();
      if(animate)for(const spec of drawing.flights)fly(spec);
      root.dispatchEvent(new CustomEvent('qkv-step-rendered',{detail:{player:n,frame:index}}));
    }
    function seek(value,animate=true) {
      stop();manualSource=null;index=Math.max(0,Math.min(Model.counts[n]-1,Math.trunc(Number(value)||0)));render(animate);
    }
    function tick() {
      timer=setTimeout(()=>{
        if(!playing)return;
        if(index>=Model.counts[n]-1){stop();root.dataset.playing='false';return;}
        index++;render(true);
        if(index===Model.counts[n]-1){stop();root.dataset.playing='false';}else tick();
      },2000/Number(action('speed').value));
    }
    action('play').addEventListener('click',()=>{
      if(playing){stop();root.dataset.playing='false';cancelMotion();return;}
      players.forEach(p=>{if(p.root!==root)p.pause();});
      document.dispatchEvent(new CustomEvent('qkv-step-play'));
      if(index===Model.counts[n]-1)index=0;
      manualSource=null;playing=true;action('play').textContent='Pause';action('play').setAttribute('aria-pressed','true');render(false);tick();
    });
    action('back').addEventListener('click',()=>seek(index-1));
    action('next').addEventListener('click',()=>seek(index+1));
    action('reset').addEventListener('click',()=>seek(0,false));
    action('seek').addEventListener('input',event=>seek(event.target.value,false));
    action('speed').addEventListener('change',()=>{cancelMotion();if(playing){clearTimeout(timer);tick();}});
    if(action('chunk'))action('chunk').addEventListener('change',()=>seek(1+4*Math.max(0,Math.min(127,Math.trunc(Number(action('chunk').value)||0)))));
    if(action('finish'))action('finish').addEventListener('click',()=>seek(Model.counts[n]-1));
    for(const name of ['fixture','rows','mode','precision'])if(action(name))action(name).addEventListener('change',()=>seek(0,false));
    action('source').addEventListener('change',()=>{stop();root.dataset.playing='false';cancelMotion();manualSource=action('source').value;source();});
    const pause=()=>{stop();root.dataset.playing='false';cancelMotion();};
    root.addEventListener('keydown',event=>{if(event.key==='Escape')pause();});
    document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
    document.addEventListener('qkv-main-play',pause);
    for(let parent=root.parentElement;parent;parent=parent.parentElement)if(parent.tagName==='DETAILS') {
      const details=parent;details.addEventListener('toggle',()=>{if(!details.open)pause();});
    }
    if('IntersectionObserver' in window)new IntersectionObserver(entries=>{
      if(!entries[0].isIntersecting)pause();
    },{threshold:0}).observe(root);
    reduce.addEventListener('change',cancelMotion);
    root.dataset.ready='true';q('.qsp-controls').hidden=false;q('.qsp-source-picker').hidden=false;
    render(false);return {root,pause};
  }
  document.querySelectorAll('.q-step-player').forEach(root=>players.push(makePlayer(root)));
})();
