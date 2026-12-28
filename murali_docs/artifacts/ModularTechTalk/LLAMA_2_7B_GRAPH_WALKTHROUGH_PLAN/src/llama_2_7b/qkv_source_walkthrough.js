/* The full-file reader and inline call tree share exact, offline source files. */
(() => {
  'use strict';
  const catalog=window.QKVSourceCatalog, math=window.QKVProjection;
  if(!catalog||!math)return;
  const files=new Map(catalog.files.map(file=>[file.id,file]));
  const nodes=new Map(catalog.nodes.map(node=>[node.id,node]));
  const stops=catalog.nodes.filter(node=>node.file);
  const algorithmNodes=new Map(catalog.algorithmNodes.map(node=>[node.id,node]));
  const algorithmStops=catalog.algorithmNodes.filter(node=>node.file);
  const children=new Map();
  for(const node of catalog.algorithmNodes) {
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

  function updateWatch(root,note) {
    const q=selector=>root.querySelector(selector),view=name=>q('[data-view="'+name+'"]'),action=name=>q('[data-action="'+name+'"]');
    const j=integer(action('chunk').value,0,127),half=integer(action('half').value,0,1),fixture=action('fixture').value;
    action('chunk').value=j;
    const values=workedValues(j,half,fixture);
    const noteText=note.diagram+'\n'+note.watches.map(([,value])=>value).join('\n');
    const uses=names=>names.some(name=>noteText.includes('{{'+name+'}}'));
    action('fixture').closest('label').hidden=!uses(['previous','delta','acc','carried','chunkSum','chunkAcc','final','rounded']);
    action('chunk').closest('label').hidden=!uses(['j','slot','k0','kLast','kEnd','halfK','halfLast','previous','delta','acc','carried','chunkSum','chunkAcc']);
    action('half').closest('label').hidden=!uses(['half','halfK','halfLast','previous','delta','acc']);
    q('.qfs-example-controls').hidden=!noteText.includes('{{');
    view('watch-title').textContent=note.title;
    view('watches').innerHTML='<table><thead><tr><th>Watch</th><th>Example value</th></tr></thead><tbody>'+note.watches.map(([name,value])=>
      `<tr><th scope="row">${esc(name)}</th><td>${esc(substitute(value,values))}</td></tr>`).join('')+'</tbody></table>';
    view('diagram').textContent=substitute(note.diagram,values);
    view('explanation').textContent=note.explanation;
    root.dataset.exampleAcc=String(values.acc);root.dataset.exampleFinal=String(values.final);root.dataset.exampleRounded=String(values.rounded);
    root.dataset.fixture=fixture;root.dataset.chunk=String(j);root.dataset.half=String(half);
  }
  async function writeClipboard(text) {
    if(navigator.clipboard?.writeText)await navigator.clipboard.writeText(text);
    else {
      const box=document.createElement('textarea');box.value=text;
      box.style.position='fixed';box.style.left='-10000px';document.body.append(box);box.select();
      const copied=document.execCommand('copy');box.remove();
      if(!copied)throw new Error('Clipboard unavailable');
    }
  }

  function reader(root) {
    const number=5;
    const q=selector=>root.querySelector(selector),view=name=>q('[data-view="'+name+'"]'),action=name=>q('[data-action="'+name+'"]');
    const section=root.closest('.q-section');
    let current=stops[0],payload=null,renderKey='',renderedText='',version=0,selectedLine=1,initialized=false;
    let lastQuery='',lastMatch=-1;
    const nodeHash=id=>'#q-source-'+number+'-node-'+id;
    const fileHash=(id,line)=>'#q-source-'+number+'-file-'+id+'-L'+line;
    const setText=(name,text)=>{view(name).textContent=text;};
    const buttons=(selector)=>[...root.querySelectorAll(selector)];

    function setup() {
      if(initialized)return;
      initialized=true;
      action('stop').innerHTML=stops.map((node,i)=>`<option value="${node.id}">${i+1}. ${esc(node.label)}</option>`).join('');
      view('navigation').innerHTML=
        '<ol class="qfs-files">'+catalog.files.map((file,i)=>`<li><button type="button" data-file="${file.id}"><b>${i+1}. ${esc(file.path.split('/').pop())}</b><small>${esc(file.path)}</small><span>${fmt(file.lines)} lines</span></button></li>`).join('')+'</ol>';
      buttons('.qfs-controls,.qfs-code-controls').forEach(el=>{el.hidden=false;});
      root.dataset.ready='true';
    }
    function markNavigation() {
      buttons('[data-file]').forEach(button=>{
        if(button.dataset.file===current.file)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');
      });
      const active=q('.qfs-navigator [aria-current]'),nav=q('.qfs-navigator');
      if(active) {
        const top=active.getBoundingClientRect().top-nav.getBoundingClientRect().top;
        if(top<0||top>nav.clientHeight-50)nav.scrollTop+=top-40;
      }
    }
    function watches() {
      updateWatch(root,catalog.notes[current.note]);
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
      cross.href=algorithmNodes.has(node.id)?'#q-source-6-node-'+node.id:'#q-source-call-tree';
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
        await writeClipboard(renderedText);
        setText('find-status','Complete code copied.');
      } catch(_) {setText('find-status','Clipboard unavailable. Use Complete file to select or save the source.');}
    }
    root.addEventListener('click',event=>{
      const comment=event.target.closest('[data-comment]');
      if(comment){showWatch(true);choose(nodes.get(comment.dataset.comment));return;}
      const file=event.target.closest('button[data-file]');
      if(file){choose(stops.find(node=>node.file===file.dataset.file),{whole:true});return;}
      const button=event.target.closest('button[data-action]');if(!button)return;
      const name=button.dataset.action,index=stops.indexOf(current);
      if(name==='next'||name==='previous')choose(stops[index+(name==='next'?1:-1)]);
      if(name==='watch')showWatch(q('.qfs-watch').hidden);
      if(name==='go')jump();
      if(name==='find-next')findNext();
      if(name==='copy')copy();
      if(name==='retry')choose(current,{line:selectedLine,hash:false});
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
      choose(node,{hash:false,whole:true,line:match[4]?integer(match[4],1,files.get(node.file).lines):node.line});
      section.scrollIntoView({block:'start'});return true;
    }
    window.addEventListener('hashchange',revealHash);
    section.addEventListener('toggle',()=>{if(section.open&&!initialized)choose(current,{hash:false});});
    if(!revealHash()&&section.open)choose(current,{hash:false});
  }
  function inlineTree(root) {
    const q=selector=>root.querySelector(selector),view=name=>q('[data-tree-view="'+name+'"]');
    const section=root.closest('.q-section'),metadata=new Map(),requests=new Map();
    let initialized=false,loading=null,navigation=0;
    const prefix=text=>'<span class="qct-prefix" aria-hidden="true">'+esc(text)+'</span>';
    const row=(stem,body,extra='')=>'<div class="qct-line '+extra+'">'+prefix(stem)+body+'</div>';
    const nodeId=node=>'q-source-6-'+(node.file?'node-':'phase-')+node.id;
    function rails(stem) {
      return '<span class="qct-rails" aria-hidden="true" style="width:'+stem.length+'ch">'+
        [...stem].map((char,i)=>char==='│'?'<i style="left:'+(i+.5)+'ch"></i>':'').join('')+'</span>';
    }
    function branches(parent='',ancestor='') {
      const siblings=children.get(parent)||[];
      return siblings.map((node,index)=>{
        const last=index===siblings.length-1,stem=ancestor+(last?'   ':'│  '),hasChildren=children.has(node.id);
        const file=files.get(node.file),sourceStem=stem+'│  ';
        metadata.set(node.id,{stem,sourceStem});
        const label=file?'<a href="'+esc(sourceLink(file,node.line))+'" target="_blank" rel="noopener">'+esc(node.label)+'</a>':'<strong>'+esc(node.label)+'</strong>';
        let html='<section class="qct-node" data-tree-node="'+node.id+'">'+
          '<div class="qct-line qct-call'+(file?'':' qct-phase')+'" id="'+nodeId(node)+'">'+prefix(ancestor+(last?'└─ ':'├─ '))+label+
          (file?' <small class="qct-edge">['+esc(node.edge)+']</small>':'')+'</div>';
        if(file) {
          html+=row(stem+'│  ','<span class="qct-path">FILE: '+esc(file.path)+'</span>');
          html+='<details class="qct-source" data-source="'+node.id+'" open><summary>'+prefix(stem+'├─ ')+
            '<span class="qct-disclosure-label">Source · complete definition · L'+node.first+'–'+node.last+'</span></summary>';
          html+=row(sourceStem,'<button type="button" data-tree-copy="'+node.id+'" disabled>Copy code</button> '+
            '<a href="#q-source-5-node-'+node.id+'">File view ↗</a> · <a href="'+esc(file.raw)+'" target="_blank" rel="noopener">Complete file ↗</a> '+
            '<span class="qct-copy-state" data-copy-state="'+node.id+'" role="status"></span>','qct-code-tools');
          html+='<div class="qct-source-body" data-code="'+node.id+'">'+row(sourceStem,'Loading complete definition…')+'</div></details>';
          const notes=node.notes||[node.note];
          notes.forEach((key,i)=>{
            const more=hasChildren||i<notes.length-1,noteStem=stem+(more?'│  ':'   '),noteId=i===0?node.id:node.id+'-'+key;
            html+='<details class="qct-notes" data-note="'+noteId+'" data-note-key="'+key+'"><summary>'+prefix(stem+(more?'├─ ':'└─ '))+
              '<span class="qct-disclosure-label">Watch + diagram · '+esc(catalog.notes[key].title)+'</span></summary>'+
              '<div class="qct-note-inline">'+rails(noteStem)+'<div class="qfs-watch qct-watch" data-watch="'+noteId+'" data-note-key="'+key+'"></div></div></details>';
          });
        }
        if(hasChildren)html+=branches(node.id,stem);
        return html+row(stem,'')+'</section>';
      }).join('');
    }
    function progress() {
      const done=q('.qct-tree').querySelectorAll('.qct-source[data-loaded="true"]').length;
      const failed=q('.qct-tree').querySelectorAll('.qct-source[data-loaded="error"]').length;
      root.dataset.loading=done===algorithmStops.length?'false':failed?'error':'true';
      view('count').textContent=done+' / '+algorithmStops.length+' complete algorithm definitions';
      view('status').textContent=done===algorithmStops.length?
        'Every definition is shown in full, with source line links. Watch notes open directly below their call.':
        failed?'Some definitions could not load. Use Retry or their Complete file links.':'Loading complete source into the tree…';
    }
    function populate(node) {
      const cell=q('[data-source="'+node.id+'"]'),body=q('[data-code="'+node.id+'"]');
      if(cell.dataset.loaded==='true')return Promise.resolve(true);
      if(requests.has(node.id))return requests.get(node.id);
      cell.dataset.loaded='loading';
      const file=files.get(node.file),stem=metadata.get(node.id).sourceStem;
      const request=load(file).then(payload=>{
        const lines=payload.text.split('\n').slice(node.first-1,node.last);
        body.innerHTML=lines.map((source,i)=>{
          const at=node.first+i;
          return '<div class="qct-line qct-code-line'+(at===node.line?' qct-focus':'')+'" data-line="'+at+'">'+prefix(stem)+
            '<a class="qct-line-number" href="'+esc(sourceLink(file,at))+'" target="_blank" rel="noopener" aria-label="Source line '+at+'">'+at+'</a>'+
            '<code>'+esc(source)+'</code></div>';
        }).join('');
        cell.dataset.loaded='true';cell.dataset.file=node.file;cell.dataset.first=node.first;cell.dataset.last=node.last;
        q('[data-tree-copy="'+node.id+'"]').disabled=false;
        progress();return true;
      }).catch(error=>{
        cell.dataset.loaded='error';requests.delete(node.id);
        body.innerHTML=row(stem,esc(error.message)+' <button type="button" data-tree-retry="'+node.id+'">Retry</button>');
        progress();return false;
      });
      requests.set(node.id,request);return request;
    }
    function ensure() {
      if(initialized)return loading;
      initialized=true;
      view('tree').innerHTML='<div class="qct-document">'+
        row('','<strong>QKV PROJECTION — Python + Mojo algorithm source call tree</strong>')+
        row('│  ','X[512,4096] × Wstack.T[4096,12288] → C[512,12288] = [Q | K | V]')+
        row('│  ','Illustrated A100 / BF16 · BM=BN=128, BK=32 · grid=(96,4,1), block=(128,1,1)')+
        row('│','')+branches()+'</div>';
      view('phases').innerHTML=(children.get('')||[]).map(node=>'<a href="#'+nodeId(node)+'">'+esc(node.label.split(' · ').slice(0,2).join(' · '))+'</a>').join('');
      q('.qct-controls').hidden=false;root.dataset.ready='true';progress();
      loading=Promise.all(algorithmStops.map(populate));return loading;
    }
    function showNote(cell) {
      const panel=cell.querySelector('[data-watch]');
      if(panel.dataset.ready!=='true') {
        panel.append(q('#qct-watch-template').content.cloneNode(true));panel.dataset.ready='true';
      }
      updateWatch(panel,catalog.notes[cell.dataset.noteKey]);
    }
    root.addEventListener('toggle',event=>{
      const cell=event.target;
      if(!cell.open)return;
      if(cell.matches('.qct-notes'))showNote(cell);
      if(cell.matches('.qct-source'))populate(algorithmNodes.get(cell.dataset.source));
    },true);
    root.addEventListener('change',event=>{
      const panel=event.target.closest('[data-watch]');
      if(panel&&['fixture','chunk','half'].includes(event.target.dataset.action))updateWatch(panel,catalog.notes[panel.dataset.noteKey]);
    });
    root.addEventListener('click',async event=>{
      const copy=event.target.closest('[data-tree-copy]');
      if(copy) {
        const node=algorithmNodes.get(copy.dataset.treeCopy),status=q('[data-copy-state="'+node.id+'"]');
        try {
          const payload=await load(files.get(node.file));
          const text=payload.text.split('\n').slice(node.first-1,node.last).join('\n')+
            (node.last<files.get(node.file).lines||payload.text.endsWith('\n')?'\n':'');
          await writeClipboard(text);status.textContent='Complete definition copied.';
        } catch(_) {status.textContent='Use Complete file to select or save the source.';}
        return;
      }
      const retry=event.target.closest('[data-tree-retry]');
      if(retry) {
        const file=algorithmNodes.get(retry.dataset.treeRetry).file;
        await Promise.all(algorithmStops.filter(n=>n.file===file).map(populate));return;
      }
      const control=event.target.closest('[data-tree-action]');if(!control)return;
      const action=control.dataset.treeAction;
      if(action==='hide-notes')root.querySelectorAll('.qct-notes').forEach(cell=>{cell.open=false;});
      if(action==='expand-code'||action==='collapse-code')root.querySelectorAll('.qct-source').forEach(cell=>{cell.open=action==='expand-code';});
    });
    async function revealHash() {
      const legacy=location.hash.match(/^#q-source-6-file-([a-z0-9_]+)-L(\d+)$/);
      if(legacy) {location.hash='#q-source-5-file-'+legacy[1]+'-L'+legacy[2];return;}
      const hash=location.hash,match=hash.match(/^#q-source-6-(node|phase)-([a-z0-9-]+)$/);
      if(!match)return;
      if(!algorithmNodes.has(match[2])) {
        if(nodes.get(match[2])?.file)location.hash='#q-source-5-node-'+match[2];
        return;
      }
      const token=++navigation,node=algorithmNodes.get(match[2]);section.open=true;
      await ensure();if(token!==navigation||location.hash!==hash)return;
      if(node.file)q('[data-source="'+node.id+'"]').open=true;
      root.querySelector('.qct-selected')?.classList.remove('qct-selected');
      const target=q('#'+nodeId(node));target.classList.add('qct-selected');
      root.dataset.current=node.id;target.scrollIntoView({block:'start'});
    }
    window.addEventListener('hashchange',revealHash);
    section.addEventListener('toggle',()=>{if(section.open)ensure();});
    if(section.open)ensure();revealHash();
  }
  document.querySelectorAll('.q-source-reader[data-mode="files"]').forEach(reader);
  document.querySelectorAll('.q-source-reader[data-mode="inline-tree"]').forEach(inlineTree);
})();
