/* Offline return links retain the selected mathematical block and pass. */
(function(){
  'use strict';
  // Preserve old RoPE fragments after splitting the four complete answers.
  const legacy=document.getElementById(location.hash.slice(1))?.querySelector('[data-qa-forward]');
  if(legacy){
    const destination=new URL(legacy.getAttribute('href'),location.href);
    destination.search=location.search;location.replace(destination.href);return;
  }
  const params=new URLSearchParams(location.search),stage=params.get('stage'),pass=params.get('pass');
  if(window.LlamaQnA.data.targets[stage]){
    const query=new URLSearchParams({stage,pass:['prefill','decode','next'].includes(pass)?pass:'prefill'});
    const layer=Number(params.get('layer'));
    if(params.has('layer')&&Number.isInteger(layer)&&layer>=0&&layer<32)query.set('layer',layer);
    for(const a of document.querySelectorAll('[data-qa-return]'))a.href='architecture_math.html?'+query+'#math-event';
  }
  const jump=document.getElementById('chapter-select');
  if(jump)jump.onchange=()=>{location.href=jump.value;};
  for(const link of document.querySelectorAll('a[download]'))link.onclick=e=>{
    e.preventDefault();
    const url=URL.createObjectURL(new Blob([window.LlamaQnAMarkdown],{type:'text/markdown;charset=utf-8'}));
    const a=document.createElement('a');a.href=url;a.download=window.LlamaQnA.data.source_name;
    document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  let disclosures;
  window.addEventListener('beforeprint',()=>{
    disclosures=[...document.querySelectorAll('details.qa-question')].map(d=>[d,d.open]);
    for(const [d]of disclosures)d.open=true;
  });
  window.addEventListener('afterprint',()=>{for(const [d,open]of disclosures||[])d.open=open;});
})();
