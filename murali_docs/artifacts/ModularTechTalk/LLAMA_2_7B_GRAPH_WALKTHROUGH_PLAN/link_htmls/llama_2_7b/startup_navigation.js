/* Startup branches open their existing detailed lesson and retain source links. */
(function(){'use strict';
if(!document.querySelector('.tree-explanation'))return;
function reveal(hash,scroll=false){
  const target=document.getElementById(hash.replace(/^#/,''));
  if(!target?.matches('details.lesson-section'))return;
  target.open=true;
  if(scroll)requestAnimationFrame(()=>target.scrollIntoView({block:'start'}));
}
document.addEventListener('click',event=>{
  const anchor=event.target.closest('a[href^="#"]');
  if(anchor)reveal(anchor.getAttribute('href'));
});
window.addEventListener('hashchange',()=>reveal(location.hash,true));
reveal(location.hash,true);
for(const [actor,section] of Object.entries({BUILD:'q5',META:'q8',GATE:'q9',P1:'q7',WORK:'q10',S1:'q12'})){
  const header=document.querySelector(`[data-actor="${actor}"] .actor-header`);
  if(!header)continue;
  const anchor=document.createElement('a');anchor.href='#'+section;
  anchor.className='startup-detail';anchor.textContent='Details ↗';
  anchor.setAttribute('aria-label',`Read detailed startup explanation for ${actor}`);
  header.append(anchor);
}
})();
