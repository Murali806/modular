(() => {
 const manifest=window.DEEP_SOURCE_MANIFEST||{}, params=new URLSearchParams(location.search), select=document.querySelector('#source-select');
 Object.keys(manifest).sort().forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=`${k} · ${manifest[k].path}`;select.append(o);});
 const key=Object.hasOwn(manifest,params.get('file'))?params.get('file'):Object.keys(manifest).sort()[0];select.value=key;
 document.querySelector('#source-line').value=params.get('line')||'1';
 select.onchange=()=>{location.href=`deep_sources.html?file=${encodeURIComponent(select.value)}&line=1#L1`;};
 const theme=document.querySelector('#source-theme');try{theme.value=localStorage.getItem('minimax-deep-theme')||'dark';}catch(_){}document.documentElement.dataset.theme=theme.value;theme.onchange=()=>document.documentElement.dataset.theme=theme.value;
 const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
 function color(line){return line.split(/("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|#.*$|\/\/.*$)/).map((p,i)=>i%2?`<span class="${p.startsWith('#')||p.startsWith('//')?'tok-comment':'tok-string'}">${escape(p)}</span>`:escape(p).replace(/\b(def|class|struct|comptime|var|return|if|else|elif|for|in|while|with|from|import|raises|fn|let|pub)\b/g,'<span class="tok-key">$1</span>')).join('');}
 function goto(){const n=Math.max(1,Math.min(manifest[key].lines,Number(document.querySelector('#source-line').value)||1));location.hash=`L${n}`;document.getElementById(`L${n}`)?.scrollIntoView({block:'center'});}
 document.querySelector('#source-go').onclick=goto;
 if(!key)return;
 document.querySelector('#source-path').textContent=manifest[key].path;document.querySelector('#source-proof').textContent=`SOURCE · revision ${manifest[key].revision} · SHA-256 ${manifest[key].sha256}`;
 const script=document.createElement('script');script.src=`deep_sources/${key}.js`;script.onload=()=>{document.querySelector('#source-lines').innerHTML=window.DEEP_SOURCE_TEXT.split('\n').map((line,i)=>`<span class="source-line" id="L${i+1}"><a class="ln" href="#L${i+1}">${i+1}</a>${color(line)}</span>`).join('');requestAnimationFrame(goto);};document.head.append(script);
})();
