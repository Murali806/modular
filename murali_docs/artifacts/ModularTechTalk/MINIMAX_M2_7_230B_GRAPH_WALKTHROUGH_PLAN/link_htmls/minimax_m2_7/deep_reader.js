(() => {
  const theme = document.querySelector('#theme');
  try { theme.value = localStorage.getItem('minimax-deep-theme') || 'dark'; } catch (_) {}
  document.documentElement.dataset.theme = theme.value;
  theme.addEventListener('change', () => { document.documentElement.dataset.theme=theme.value; try { localStorage.setItem('minimax-deep-theme',theme.value); } catch (_) {} });
  function reveal(id) {
    const target=document.getElementById(id); if(!target) return;
    let p=target.parentElement; while(p){ if(p.tagName==='DETAILS') p.open=true; p=p.parentElement; }
    target.scrollIntoView({block:'start'});
  }
  document.querySelector('#jump').addEventListener('change', e => { if(e.target.value){ location.hash=e.target.value; reveal(e.target.value); } });
  document.querySelector('#close-notes').addEventListener('click',()=>document.querySelectorAll('details.comment').forEach(d=>d.open=false));
  let hits=[], pos=-1;
  const input=document.querySelector('#find');
  const candidates=[...document.querySelectorAll('.call,.math-section h2,.comment summary')];
  input.addEventListener('input',()=>{hits=candidates.filter(e=>input.value&&e.textContent.toLowerCase().includes(input.value.toLowerCase()));pos=-1;document.querySelector('#find-count').textContent=`${hits.length} matches`;});
  const next=()=>{ document.querySelectorAll('.selected-find').forEach(e=>e.classList.remove('selected-find')); if(!hits.length)return; pos=(pos+1)%hits.length; const e=hits[pos]; e.classList.add('selected-find'); if(e.closest('details'))e.closest('details').open=true;e.scrollIntoView({block:'center'});document.querySelector('#find-count').textContent=`${pos+1} / ${hits.length}`;};
  document.querySelector('#find-next').addEventListener('click',next);input.addEventListener('keydown',e=>{if(e.key==='Enter')next();});
  window.addEventListener('hashchange',()=>reveal(decodeURIComponent(location.hash.slice(1))));
  if(location.hash) requestAnimationFrame(()=>reveal(decodeURIComponent(location.hash.slice(1))));
  function renderWatch(target, watch) {
    const parts = [];
    let end = 0;
    for (const match of watch.matchAll(/\{(SHAPE|OUTPUT):([^{}]+)\}/g)) {
      parts.push(watch.slice(end, match.index));
      const mark = document.createElement('mark');
      mark.className = `hl-${match[1].toLowerCase()}`;
      mark.textContent = match[2];
      parts.push(mark);
      end = match.index + match[0].length;
    }
    parts.push(watch.slice(end));
    target.replaceChildren(...parts);
  }
  document.querySelectorAll('[data-animation]').forEach(el=>{
    const frames=JSON.parse(el.querySelector('script[type="application/json"]').textContent);let frame=0,timer=null;
    const update = () => {
      const current = frames[frame];
      el.querySelector('.anim-stage').textContent = `${frame + 1}/${frames.length} · ${current.title}`;
      renderWatch(el.querySelector('.anim-watch'), current.watch);
      el.querySelectorAll('.anim-box').forEach((box, index) => {
        box.classList.toggle('active', (current.active || []).includes(index));
        box.classList.toggle('done', (current.done || []).includes(index));
      });
    };
    const stop=()=>{clearInterval(timer);timer=null;el.querySelector('[data-play]').textContent='Play';};
    el.querySelector('[data-next]').onclick=()=>{stop();frame=(frame+1)%frames.length;update();};
    el.querySelector('[data-prev]').onclick=()=>{stop();frame=(frame+frames.length-1)%frames.length;update();};
    el.querySelector('[data-play]').onclick=()=>{if(timer){stop();return;}el.querySelector('[data-play]').textContent='Pause';timer=setInterval(()=>{frame=(frame+1)%frames.length;update();if(frame===frames.length-1)stop();},1800);};update();
    document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  });
})();
