/* Two offline readers share exact files; annotations never replace source lines. */
(() => {
  'use strict';
  const catalog=window.QKVSourceCatalog, math=window.QKVProjection;
  if(!catalog||!math)return;
  const files=new Map(catalog.files.map(file=>[file.id,file]));
  const nodes=new Map(catalog.nodes.map(node=>[node.id,node]));
  const stops=catalog.nodes.filter(node=>node.file);
  const children=new Map();
  for(const node of catalog.nodes) {
    const key=node.parent||'';
    if(!children.has(key))children.set(key,[]);
    children.get(key).push(node);
  }
  const pending=new Map();
  const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt=n=>Number(n).toLocaleString('en-US',{maximumFractionDigits:4});
  const integer=(value,low,high)=>Math.max(low,Math.min(high,Math.trunc(Number(value)||0)));
  const sourceLink=(file,line)=>file.sourcePrefix+line;
  function load(file) {
    if(window.QKVCodeFiles?.[file.id])return Promise.resolve(window.QKVCodeFiles[file.id]);
    if(pending.has(file.id))return pending.get(file.id);
    const promise=new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      script.src=file.script;script.async=true;
      script.onload=()=>{
        const value=window.QKVCodeFiles?.[file.id];
        if(value?.sha256===file.sha256)resolve(value);
        else {pending.delete(file.id);reject(new Error('The source asset does not match its index. Rebuild the page assets.'));}
      };
      script.onerror=()=>{script.remove();pending.delete(file.id);reject(new Error('Could not load '+file.script+'. Open the complete-file link or retry.'));};
      document.head.append(script);
    });
    pending.set(file.id,promise);return promise;
  }
  function workedValues(j,half,fixture) {
    const k0=j*32,halfK=k0+half*16;
    const previous=math.prefix(5,130,halfK,fixture);
    const acc=math.prefix(5,130,halfK+16,fixture);
    const carried=math.prefix(5,130,k0,fixture);
    const chunkAcc=math.prefix(5,130,k0+32,fixture);
    const final=math.prefix(5,130,4096,fixture);
    return {j,half,k0,kLast:k0+31,kEnd:k0+32,halfK,halfLast:halfK+15,slot:j%4,
      previous,delta:acc-previous,acc,carried,chunkSum:chunkAcc-carried,chunkAcc,final,rounded:math.bf16(final)};
  }
  function substitute(text,values) {
    return text.replace(/\{\{(\w+)\}\}/g,(_,name)=>{
      if(!(name in values))throw new Error('Unknown watch value: '+name);
      return ['j','half','k0','kLast','kEnd','halfK','halfLast','slot'].includes(name)?String(values[name]):fmt(values[name]);
    });
  }

  function reader(root) {
    const number=root.id.endsWith('6')?6:5,tree=number===6;
    const q=selector=>root.querySelector(selector),view=name=>q('[data-view="'+name+'"]'),action=name=>q('[data-action="'+name+'"]');
    const section=root.closest('.q-section');
    let current=stops[0],payload=null,renderKey='',renderedText='',version=0,selectedLine=1,initialized=false;
    let lastQuery='',lastMatch=-1;
    const nodeHash=id=>'#q-source-'+number+'-node-'+id;
    const fileHash=(id,line)=>'#q-source-'+number+'-file-'+id+'-L'+line;
    const setText=(name,text)=>{view(name).textContent=text;};
    const buttons=(selector)=>[...root.querySelectorAll(selector)];

    function treeList(parent='') {
      return '<ul class="qfs-tree">'+(children.get(parent)||[]).map(node=>{
        const branch=children.has(node.id);
        const toggle=branch?`<button type="button" class="qfs-toggle" data-toggle="${node.id}" aria-expanded="true" aria-controls="${root.id}-branch-${node.id}" aria-label="Collapse ${esc(node.label)}">▾</button>`:'<span class="qfs-leaf" aria-hidden="true">·</span>';
        const label=node.file?`<button type="button" class="qfs-stop-button" data-stop="${node.id}">${esc(node.label)}</button>`:`<strong>${esc(node.label)}</strong>`;
        return `<li data-tree-node="${node.id}"><div class="qfs-tree-row">${toggle}<span class="qfs-tree-label"><small>${esc(node.edge)}</small>${label}</span>`+
          (node.file?`<a href="${esc(sourceLink(files.get(node.file),node.line))}" target="_blank" rel="noopener" aria-label="Original source for ${esc(node.label)}">↗</a>`:'')+'</div>'+
          (branch?`<div id="${root.id}-branch-${node.id}" data-branch="${node.id}">${treeList(node.id)}</div>`:'')+'</li>';
      }).join('')+'</ul>';
    }
    function setup() {
      if(initialized)return;
      initialized=true;
      action('stop').innerHTML=stops.map((node,i)=>`<option value="${node.id}">${i+1}. ${esc(node.label)}</option>`).join('');
      view('navigation').innerHTML=tree?treeList():
        '<ol class="qfs-files">'+catalog.files.map((file,i)=>`<li><button type="button" data-file="${file.id}"><b>${i+1}. ${esc(file.path.split('/').pop())}</b><small>${esc(file.path)}</small><span>${fmt(file.lines)} lines</span></button></li>`).join('')+'</ol>';
      buttons('.qfs-controls,.qfs-code-controls,.qfs-nav-tools').forEach(el=>{el.hidden=false;});
      root.dataset.ready='true';
    }
    function markNavigation() {
      buttons('[data-stop]').forEach(button=>{
        if(button.dataset.stop===current.id)button.setAttribute('aria-current','step');else button.removeAttribute('aria-current');
      });
      buttons('[data-file]').forEach(button=>{
        if(button.dataset.file===current.file)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');
      });
      let parent=current.parent;
      while(parent) {
        const branch=q('[data-branch="'+parent+'"]'),toggle=q('[data-toggle="'+parent+'"]');
        if(branch)branch.hidden=false;
        if(toggle){toggle.setAttribute('aria-expanded','true');toggle.textContent='▾';toggle.setAttribute('aria-label','Collapse '+nodes.get(parent).label);}
        parent=nodes.get(parent)?.parent;
      }
      const active=q('.qfs-navigator [aria-current]'),nav=q('.qfs-navigator');
      if(active) {
        const top=active.getBoundingClientRect().top-nav.getBoundingClientRect().top;
        if(top<0||top>nav.clientHeight-50)nav.scrollTop+=top-40;
      }
    }
    function watches() {
      const j=integer(action('chunk').value,0,127),half=integer(action('half').value,0,1),fixture=action('fixture').value;
      action('chunk').value=j;
      const values=workedValues(j,half,fixture),note=catalog.notes[current.note];
      const noteText=note.diagram+'\n'+note.watches.map(([,value])=>value).join('\n');
      const uses=names=>names.some(name=>noteText.includes('{{'+name+'}}'));
      action('fixture').closest('label').hidden=!uses(['previous','delta','acc','carried','chunkSum','chunkAcc','final','rounded']);
      action('chunk').closest('label').hidden=!uses(['j','slot','k0','kLast','kEnd','halfK','halfLast','previous','delta','acc','carried','chunkSum','chunkAcc']);
      action('half').closest('label').hidden=!uses(['half','halfK','halfLast','previous','delta','acc']);
      q('.qfs-example-controls').hidden=!noteText.includes('{{');
      setText('watch-title',note.title);
      view('watches').innerHTML='<table><thead><tr><th>Watch</th><th>Example value</th></tr></thead><tbody>'+note.watches.map(([name,value])=>
        `<tr><th scope="row">${esc(name)}</th><td>${esc(substitute(value,values))}</td></tr>`).join('')+'</tbody></table>';
      setText('diagram',substitute(note.diagram,values));
      setText('explanation',note.explanation);
      root.dataset.exampleAcc=String(values.acc);root.dataset.exampleFinal=String(values.final);root.dataset.exampleRounded=String(values.rounded);
      root.dataset.fixture=fixture;root.dataset.chunk=String(j);root.dataset.half=String(half);
    }
    function showWatch(open) {
      q('.qfs-watch').hidden=!open;root.classList.toggle('qfs-with-watch',open);
      action('watch').setAttribute('aria-expanded',String(open));
      action('watch').textContent=open?'Hide watch + diagram':'Watch + diagram';
      if(open)watches();
    }
    function paintLine(line,scroll=true) {
      selectedLine=line;action('line').value=line;
      q('.qfs-code-line.qfs-current')?.classList.remove('qfs-current');
      const row=q('.qfs-code-line[data-line="'+line+'"]');
      if(row) {
        row.classList.add('qfs-current');
        if(scroll)view('code').scrollTop=row.offsetTop-60;
      }
      view('source-link').href=sourceLink(files.get(current.file),line);
    }
    function code(line) {
      const file=files.get(current.file),whole=action('scope').value==='file';
      const first=whole?1:current.first,last=whole?file.lines:current.last;
      const key=file.id+':'+first+':'+last;
      const all=payload.text.split('\n');
      if(key!==renderKey) {
        const inFile=stops.filter(node=>node.file===file.id);
        const markers=new Map();
        for(const node of inFile)if(!markers.has(node.line))markers.set(node.line,node);
        const lines=all.slice(first-1,last);
        renderedText=whole?payload.text:lines.join('\n')+(last<file.lines||payload.text.endsWith('\n')?'\n':'');
        view('code').innerHTML='<div class="qfs-code-content">'+lines.map((source,i)=>{
          const at=first+i,marker=markers.get(at);
          return `<div class="qfs-code-line" data-line="${at}"><span class="qfs-gutter">`+
            (marker?`<button type="button" data-comment="${marker.id}" title="Watch and diagram: ${esc(marker.label)}" aria-label="Watch and diagram for line ${at}">●</button>`:'<span aria-hidden="true"> </span>')+
            `<a href="${esc(sourceLink(file,at))}" target="_blank" rel="noopener" aria-label="Original source line ${at}">${at}</a></span><code>${esc(source)}</code></div>`;
        }).join('')+'</div>';
        renderKey=key;lastMatch=-1;lastQuery='';setText('find-status','');
      }
      root.dataset.file=file.id;root.dataset.first=String(first);root.dataset.last=String(last);
      const currentMarker=q('.qfs-code-line[data-line="'+current.line+'"] [data-comment]');
      if(currentMarker) {
        currentMarker.dataset.comment=current.id;
        currentMarker.title='Watch and diagram: '+current.label;
      }
      action('line').max=file.lines;
      setText('extent',whole?`All ${fmt(file.lines)} lines`:`Complete definition · lines ${first}–${last}`);
      setText('status',`${whole?'Full file':'Full definition'} · ${fmt(last-first+1)} consecutive lines · comments and branches retained. Click ● for an example. SHA256 ${file.sha256.slice(0,12)}…`);
      paintLine(integer(line,first,last));
      markNavigation();
    }
    async function choose(node,{line=node.line,hash=true,whole=false}={}) {
      if(!node?.file)return;
      setup();const token=++version;
      current=node;selectedLine=line;
      if(whole)action('scope').value='file';
      const file=files.get(node.file),position=stops.indexOf(node);
      root.dataset.current=node.id;root.dataset.loading='true';
      action('stop').value=node.id;
      action('previous').disabled=position===0;action('next').disabled=position===stops.length-1;
      setText('position',`${position+1} / ${stops.length}`);
      setText('name',node.label);setText('path',file.path);
      view('source-link').hidden=false;view('source-link').href=sourceLink(file,line);
      view('raw-link').hidden=false;view('raw-link').href=file.raw;
      const cross=q('.qfs-fallback a[href^="#"]');
      cross.href='#q-source-'+(tree?5:6)+'-node-'+node.id;
      watches();markNavigation();
      if(hash)history.replaceState(null,'',nodeHash(node.id));
      setText('status','Loading complete source…');
      action('copy').disabled=true;
      try {
        const result=await load(file);
        if(token!==version)return;
        payload=result;code(line);root.dataset.loading='false';action('copy').disabled=false;
      } catch(error) {
        if(token!==version)return;
        root.dataset.loading='error';renderKey='';payload=null;
        view('code').innerHTML='<p class="qfs-load-error">'+esc(error.message)+'</p><button type="button" data-action="retry">Retry source load</button>';
        setText('status','Source unavailable. The complete-file link remains available.');
      }
    }
    function jump() {
      const line=integer(action('line').value,1,files.get(current.file).lines);
      const whole=line<current.first||line>current.last||action('scope').value==='file';
      choose(current,{line,whole,hash:false}).then(()=>history.replaceState(null,'',fileHash(current.file,line)));
    }
    function findNext() {
      if(!payload)return;
      const query=action('find').value;
      if(!query){setText('find-status','Enter text to find.');return;}
      if(query!==lastQuery){lastMatch=-1;lastQuery=query;}
      const first=Number(root.dataset.first),last=Number(root.dataset.last),lines=payload.text.split('\n');
      const matches=[];
      for(let i=first-1;i<last;i++)if(lines[i].toLowerCase().includes(query.toLowerCase()))matches.push(i+1);
      if(!matches.length){setText('find-status','No match in this view.');return;}
      lastMatch=(lastMatch+1)%matches.length;paintLine(matches[lastMatch]);
      setText('find-status',`${lastMatch+1} / ${matches.length} matching lines`);
    }
    async function copy() {
      if(!payload)return;
      try {
        if(navigator.clipboard?.writeText)await navigator.clipboard.writeText(renderedText);
        else {
          const box=document.createElement('textarea');box.value=renderedText;
          box.style.position='fixed';box.style.left='-10000px';document.body.append(box);box.select();
          const copied=document.execCommand('copy');box.remove();
          if(!copied)throw new Error('Clipboard unavailable');
        }
        setText('find-status','Complete code copied.');
      } catch(_) {setText('find-status','Clipboard unavailable. Use Complete file to select or save the source.');}
    }
    root.addEventListener('click',event=>{
      const comment=event.target.closest('[data-comment]');
      if(comment){showWatch(true);choose(nodes.get(comment.dataset.comment));return;}
      const stop=event.target.closest('[data-stop]');
      if(stop){choose(nodes.get(stop.dataset.stop));return;}
      const file=event.target.closest('button[data-file]');
      if(file){choose(stops.find(node=>node.file===file.dataset.file),{whole:true});return;}
      const toggle=event.target.closest('[data-toggle]');
      if(toggle) {
        const open=toggle.getAttribute('aria-expanded')!=='true';
        toggle.setAttribute('aria-expanded',String(open));toggle.textContent=open?'▾':'▸';
        toggle.setAttribute('aria-label',(open?'Collapse ':'Expand ')+nodes.get(toggle.dataset.toggle).label);
        q('[data-branch="'+toggle.dataset.toggle+'"]').hidden=!open;return;
      }
      const button=event.target.closest('button[data-action]');if(!button)return;
      const name=button.dataset.action,index=stops.indexOf(current);
      if(name==='next'||name==='previous')choose(stops[index+(name==='next'?1:-1)]);
      if(name==='watch')showWatch(q('.qfs-watch').hidden);
      if(name==='go')jump();
      if(name==='find-next')findNext();
      if(name==='copy')copy();
      if(name==='retry')choose(current,{line:selectedLine,hash:false});
      if(name==='expand-tree'||name==='collapse-tree') {
        const open=name==='expand-tree';
        buttons('[data-toggle]').forEach(b=>{
          b.setAttribute('aria-expanded',String(open));b.textContent=open?'▾':'▸';
          b.setAttribute('aria-label',(open?'Collapse ':'Expand ')+nodes.get(b.dataset.toggle).label);
        });
        buttons('[data-branch]').forEach(branch=>{branch.hidden=!open;});
      }
    });
    root.addEventListener('change',event=>{
      const name=event.target.dataset.action;
      if(name==='stop')choose(nodes.get(event.target.value));
      if(name==='scope')choose(current,{line:current.line,hash:false});
      if(['fixture','chunk','half'].includes(name))watches();
    });
    action('find').addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();findNext();}});
    action('line').addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();jump();}});

    function revealHash() {
      const match=location.hash.match(/^#q-source-([56])-(?:node-([a-z0-9-]+)|file-([a-z0-9_]+)-L(\d+))$/);
      if(!match||Number(match[1])!==number)return false;
      const node=match[2]?nodes.get(match[2]):stops.find(n=>n.file===match[3]);
      if(!node?.file)return false;
      for(let ancestor=root.parentElement;ancestor;ancestor=ancestor.parentElement)if(ancestor.tagName==='DETAILS')ancestor.open=true;
      choose(node,{hash:false,whole:Boolean(match[3]),line:match[4]?integer(match[4],1,files.get(node.file).lines):node.line});
      section.scrollIntoView({block:'start'});return true;
    }
    window.addEventListener('hashchange',revealHash);
    section.addEventListener('toggle',()=>{if(section.open&&!initialized)choose(current,{hash:false});});
    if(!revealHash()&&section.open)choose(current,{hash:false});
  }
  document.querySelectorAll('.q-source-reader').forEach(reader);
})();
