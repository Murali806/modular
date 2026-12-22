/* Deterministic source-reading states; no MAX execution or invented GPU timing. */
(function(){
  'use strict';
  const dataElement=document.getElementById('kernel-data');if(!dataElement)return;
  const data=JSON.parse(dataElement.textContent),$=id=>document.getElementById(id);
  const root=$('kernel-trace'),reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let index=0,route='prefill',timer=null,preview=false,dismiss=null;
  const substitute=text=>String(text).replaceAll('{T}',route==='prefill'?'512':'1')
    .replaceAll('{S}',route==='prefill'?'512':'513').replaceAll('{C}',route==='prefill'?'0':'512');
  const inputs=data.inputs.map(([name,shape,owner])=>{
    const node=document.createElement('div');node.className='kernel-buffer-item';node.dataset.buffer=name;
    const title=document.createElement('b'),extent=document.createElement('code'),lifetime=document.createElement('small');
    title.textContent=name;lifetime.textContent=owner;node.append(title,extent,lifetime);$('kernel-inputs').append(node);
    return {node,extent,shape};
  });
  const history=data.events.map((event,i)=>{
    const node=document.createElement('button');node.type='button';node.textContent=String(i+1).padStart(2,'0');
    node.title=event.title;node.setAttribute('aria-label','Read source step '+(i+1)+': '+event.title);
    node.onclick=()=>{stop();index=i;render();};$('kernel-history').append(node);return node;
  });
  const result=document.createElement('div');result.className='kernel-buffer-item';result.dataset.buffer=data.output[0];
  const resultTitle=document.createElement('b'),resultExtent=document.createElement('code'),resultOwner=document.createElement('small');
  resultTitle.textContent=data.output[0];resultOwner.textContent=data.output[2];result.append(resultTitle,resultExtent,resultOwner);$('kernel-result').append(result);
  const eventTitle=document.createElement('strong'),eventDetail=document.createElement('p');$('kernel-event').append(eventTitle,eventDetail);
  function stop(){if(timer!==null)clearInterval(timer);timer=null;$('kernel-play').textContent='Play';$('kernel-play').setAttribute('aria-pressed','false');}
  function snapshot(){return {id:data.id,index,route,playing:timer!==null,total:data.events.length,
    work:substitute(data.events[index].work),inputs:inputs.map(i=>substitute(i.shape)),
    output:substitute(data.output[1]),source:{file:data.events[index].file,line:data.events[index].line}};}
  function render(){
    const e=data.events[index];eventTitle.textContent=`${index+1}/${data.events.length} · ${e.title}`;eventDetail.textContent=e.detail;
    inputs.forEach(i=>i.extent.textContent=substitute(i.shape));resultExtent.textContent=substitute(data.output[1]);
    $('kernel-work').textContent=substitute(e.work);$('kernel-equation').textContent=substitute(data.equation);
    history.forEach((node,i)=>{node.classList.toggle('visited',i<=index);node.setAttribute('aria-pressed',String(i===index));});
    result.classList.toggle('explained',index===data.events.length-1);
    $('kernel-result-status').textContent=index===data.events.length-1?'Output contract explained · SOURCE':'Read the current source effect and destination';
    $('kernel-source').innerHTML=e.link;$('kernel-step-link').href='#step-'+(index+1);
    $('kernel-seek').max=data.events.length-1;$('kernel-seek').value=index;$('kernel-progress').textContent=(index+1)+' / '+data.events.length;
    $('kernel-back').disabled=index===0;$('kernel-next').disabled=index===data.events.length-1;
    document.dispatchEvent(new CustomEvent('kernel:step',{detail:snapshot()}));
  }
  $('kernel-next').onclick=()=>{stop();index=Math.min(index+1,data.events.length-1);render();};
  $('kernel-back').onclick=()=>{stop();index=Math.max(0,index-1);render();};
  $('kernel-reset').onclick=()=>{stop();index=0;render();};
  $('kernel-seek').oninput=()=>{stop();index=Math.min(data.events.length-1,Math.max(0,Number($('kernel-seek').value)));render();};
  $('kernel-route').onchange=()=>{stop();route=$('kernel-route').value;index=0;render();};
  $('kernel-play').onclick=()=>{
    if(timer!==null){stop();return;}if(index===data.events.length-1){index=0;render();}
    $('kernel-play').textContent='Pause';$('kernel-play').setAttribute('aria-pressed','true');
    timer=setInterval(()=>{index=Math.min(index+1,data.events.length-1);render();if(index===data.events.length-1)stop();},1800);
  };
  const card=$('detail-card'),body=$('card-body'),windows=window.CompilerCardWindows;
  function open(title,lines,isPreview=false){
    clearTimeout(dismiss);preview=isPreview;windows?.opening(card);card.hidden=false;windows?.positioned(card);
    $('card-title').textContent=title;body.replaceChildren();
    for(const [i,text]of lines.entries()){
      const p=document.createElement('p');p.textContent=text;
      if(title==='Buffers, contracts and ownership'){
        p.className='legend-entry';p.style.setProperty('--component',['var(--blue)','var(--violet)','var(--green)','var(--gray)'][i]);
      }
      body.append(p);
    }
  }
  const badge=$('kernel-badge');
  const explanation=()=>open(data.title,[
    'Follow each source step and inspect the buffer contract and visible consequence. Inputs and result keep stable identities as the working state changes.',
    'Prefill/decode controls show actual one-request dimensions. These source steps are a reading sequence, not recorded compiler passes or GPU launches.',
    'Select a file link for complete unchanged source; hold source windows to compare caller, wrapper and numerical body. Use the numerical math link to animate full-size tensor arithmetic.'
  ],true);
  const closeLater=()=>{clearTimeout(dismiss);dismiss=setTimeout(()=>{if(preview&&!windows?.isHeld(card)){card.hidden=true;windows?.closed(card);}},280);};
  badge.onmouseenter=explanation;badge.onfocus=explanation;badge.onclick=explanation;
  badge.onmouseleave=closeLater;badge.onblur=closeLater;card.addEventListener('mouseenter',()=>clearTimeout(dismiss));card.addEventListener('mouseleave',closeLater);
  $('kernel-legend').onclick=()=>open('Buffers, contracts and ownership',[
    'Blue input shelf: model weights and request inputs are different resources; each item names its actual owner/lifetime.',
    'Purple work shelf: source contracts and participant/accumulator/cache effects. This shelf does not represent another process or a host-device copy.',
    'Green result shelf: output tensor and retained cache side effects where applicable. Source explanation completion does not indicate a measured ready GPU buffer.',
    'AsyncRT readiness and driver completion are described separately in the connected runtime guides.'
  ]);
  document.addEventListener('click',event=>{
    const link=event.target.closest('a[href^="#step-"]');if(!link)return;
    const target=document.getElementById(link.getAttribute('href').slice(1));if(target)target.open=true;
  });
  function openFragment(hash=location.hash){
    const target=document.getElementById(hash.slice(1));
    if(!target)return;
    for(let node=target;node;node=node.parentElement){if(node.tagName==='DETAILS')node.open=true;}
    target.scrollIntoView({block:'start'});
  }
  openFragment();window.addEventListener('hashchange',()=>openFragment());
  document.addEventListener('click',event=>{
    const link=event.target.closest('a[href^="#tokenizer-"]');
    if(link&&!event.ctrlKey&&!event.metaKey&&!event.shiftKey)openFragment(link.getAttribute('href'));
  });
  $('kernel-fullscreen').onclick=async()=>{if(document.fullscreenElement)await document.exitFullscreen();else await root.requestFullscreen();};
  document.addEventListener('fullscreenchange',()=>{$('kernel-fullscreen').textContent=document.fullscreenElement?'Exit full screen':'Full screen';});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  window.addEventListener('beforeprint',stop);
  new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)stop();},{threshold:0}).observe(root);
  root.addEventListener('toggle',event=>{if(event.target.tagName==='DETAILS'&&!event.target.open)stop();},true);
  reduced.addEventListener('change',()=>stop());
  window.KernelTrace=Object.freeze({snapshot});render();
})();
