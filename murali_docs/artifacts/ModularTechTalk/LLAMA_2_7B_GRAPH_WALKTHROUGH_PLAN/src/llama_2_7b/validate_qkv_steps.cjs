/* Check teaching arithmetic, exact source excerpts and actual browser controls. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL,fileURLToPath}=require('node:url');
const Steps=require('./qkv_step_model.js');
const base=path.resolve(__dirname,'../..');
const repo=path.resolve(base,'../../../..');
const folder=path.join(base,'link_htmls/llama_2_7b/kernels');
const url=pathToFileURL(path.join(folder,'q_projection_algo_py_mojo.html')).href;
const prefixes=[0];
// Independent scalar reference for the fixed Q[5,130] dense fixture.
for(let k=0;k<4096;k++) {
  const a=[2,4,6,8][k%4],w=[.375,.75,1.125][Math.floor(k/32)%3];
  prefixes.push(Math.fround(prefixes.at(-1)+a*w));
}
function bf16(value) {
  if(!value)return value;
  const quantum=2**(Math.floor(Math.log2(Math.abs(value)))-7);
  const lower=Math.floor(value/quantum),fraction=value/quantum-lower;
  return quantum*(fraction<.5?lower:fraction>.5?lower+1:lower%2?lower+1:lower);
}
assert.equal(prefixes[32],60);assert.equal(prefixes[64],180);assert.equal(prefixes[4096],15300);
for(let i=0;i<513;i++) {
  const f=Steps.frame(4,i),count=Math.floor(i/2)*16;
  assert.equal(f.data.completedK,count);
  assert.equal(f.data.acc,prefixes[count]);
  if(i) {
    const begin=f.data.k0;
    assert.equal(f.data.halfSum,prefixes[begin+16]-prefixes[begin]);
    assert.equal(f.data.products.reduce((sum,p)=>sum+p.product,0),f.data.halfSum);
  }
}
for(let i=0;i<7;i++) {
  assert.equal(Steps.frame(5,i).data.acc,[0,.5,2.5,-.5,7.5,7.5,7.5][i]);
  for(const fixture of ['sparse','dense']) {
    const f=Steps.frame(6,i,{fixture});
    assert.equal(f.data.final,fixture==='sparse'?7.5:15300);
    assert.equal(f.data.rounded,bf16(f.data.final));
    assert.equal(f.data.stored,i===6);
  }
}
for(const rows of [1,512,513]) for(let i=0;i<5;i++) {
  const d=Steps.frame(7,i,{rows}).data;
  assert.equal(d.start,(Math.ceil(rows/128)-1)*128);
  assert.equal(d.valid,rows-d.start);assert.equal(d.stored,i===4);
}
for(const mode of ['ordinary','warp','grid']) for(const precision of ['bf16','fp32']) {
  const parts=mode==='grid'?4:mode==='warp'?2:1;
  for(let i=0;i<5;i++) {
    const d=Steps.frame(8,i,{mode,precision}).data;
    assert.equal(d.partials.length,parts);
    let combined=0;
    d.partials.forEach((p,n)=>{
      const start=n*4096/parts,end=(n+1)*4096/parts;
      assert.equal(p.start,start);assert.equal(p.end,end);
      const value=prefixes[end]-prefixes[start];
      assert.equal(p.sum,value);
      const stored=mode==='grid'&&precision==='bf16'?bf16(value):value;
      assert.equal(p.stored,stored);combined=Math.fround(combined+stored);
    });
    assert.equal(d.reduced,combined);assert.equal(d.final,bf16(combined));
  }
}
const slots=new Map();
for(let i=0;i<10;i++) {
  const d=Steps.frame(3,i).data;
  for(let slot=0;slot<4;slot++) {
    const current=d.slots[slot],previous=slots.get(slot);
    if(previous&&previous.chunk!==null&&current.chunk!==previous.chunk) {
      assert.equal(previous.state,'consumed','A live shared slot cannot be overwritten');
    }
    slots.set(slot,current);
  }
}
for(let i=0;i<7;i++) {
  const d=Steps.frame(9,i).data;
  assert.equal(d.ready,i>=3);assert.equal(d.consumer,i>=4);assert.equal(d.cache,i===6);
}
for(const name of ['qkv_step_model.js','qkv_step_players.js','qkv_step_players.css']) {
  assert.equal(fs.readFileSync(path.join(folder,name),'utf8'),fs.readFileSync(path.join(__dirname,name),'utf8'));
}
console.log('Math PASS: all 513 MMA states, scalar example, both rounding fixtures, three bounds cases, three K schedules / both workspace dtypes, shared-slot reuse and handoff.');
if(process.argv.includes('--math-only'))process.exit(0);

const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const shots=process.env.QKV_SCREENSHOTS;
if(shots)fs.mkdirSync(shots,{recursive:true});
const seek=(page,step,index)=>page.locator('#q-step-'+step+' [data-action=seek]').evaluate((input,value)=>{
  input.value=value;input.dispatchEvent(new Event('input',{bubbles:true}));
},index);
const set=(page,step,name,value)=>page.locator('#q-step-'+step+' [data-action='+name+']').selectOption(String(value));
function dedent(value) {
  const lines=value.split('\n'),populated=lines.filter(line=>line.trim());
  const indent=Math.min(...populated.map(line=>line.match(/^ */)[0].length));
  return lines.map(line=>line.trim()?line.slice(indent):'').join('\n');
}
(async()=>{
  const browser=await chromium.launch({headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1000}});
  const page=await context.newPage(),errors=[],network=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',req=>{if(/^https?:/.test(req.url()))network.push(req.url());});
  await page.goto(url+'#q-step-1');
  assert.equal(await page.locator('.q-step-player[data-ready=true]').count(),9);
  assert(await page.locator('#q-math-overview').evaluate(el=>el.open));
  const excerpts=await page.locator('.qsp-source').evaluateAll(nodes=>nodes.map(el=>({
    path:el.dataset.path,first:Number(el.dataset.first),last:Number(el.dataset.last),text:el.querySelector('code').textContent,
    lines:[...el.querySelectorAll('.qsp-line')].map(n=>Number(n.dataset.line))
  })));
  for(const excerpt of excerpts) {
    const actual=fs.readFileSync(path.join(repo,excerpt.path),'utf8').split('\n').slice(excerpt.first-1,excerpt.last).join('\n');
    assert.equal(excerpt.text,dedent(actual),`Verbatim source: ${excerpt.path}:${excerpt.first}`);
    assert.deepEqual(excerpt.lines,Array.from({length:excerpt.last-excerpt.first+1},(_,i)=>excerpt.first+i));
  }
  let sourceFrames=await page.evaluate(()=>{
    let count=0;const failures=[];
    const check=(root,index)=>{
      const range=root.querySelector('[data-action=seek]');range.value=index;range.dispatchEvent(new Event('input',{bubbles:true}));
      const shown=root.querySelectorAll('.qsp-source:not([hidden])');
      if(shown.length!==1||!shown[0].querySelector('.qsp-current'))failures.push([root.id,index,'highlight']);
      if(shown[0]?.dataset.source!==root.dataset.source)failures.push([root.id,index,'wrong excerpt']);
      if((root.id==='q-step-4'&&index>0&&index%2===0)||(root.id==='q-step-5'&&index<6)) {
        if(![...shown[0].querySelectorAll('.qsp-current')].some(line=>line.textContent.includes('mma(')))failures.push([root.id,index,'MMA call must be highlighted']);
      }
      if(!root.querySelector('[data-view=title]').textContent||!root.querySelector('[data-view=diagram]').children.length)failures.push([root.id,index,'missing visual']);
      count++;
    };
    for(let s=1;s<=9;s++) {
      const root=document.getElementById('q-step-'+s);
      for(let i=0;i<window.QKVStepModel.counts[s];i++)check(root,i);
    }
    for(const mode of ['ordinary','warp','grid']) {
      const root=document.getElementById('q-step-8'),select=root.querySelector('[data-action=mode]');
      select.value=mode;select.dispatchEvent(new Event('change',{bubbles:true}));
      for(let i=0;i<5;i++)check(root,i);
    }
    return {count,failures};
  });
  assert.deepEqual(sourceFrames.failures,[]);
  const idInfo=await page.evaluate(()=>{
    const ids=[...document.querySelectorAll('[id]')].map(el=>el.id);
    const anchors=[...document.querySelectorAll('.q-step-player a[href]')].map(el=>el.href);
    return {ids,anchors,unresolved:/\[\[qkv-step|QIMPLREF/.test(document.body.textContent)};
  });
  assert.equal(new Set(idInfo.ids).size,idInfo.ids.length);assert.equal(idInfo.unresolved,false);
  for(const href of idInfo.anchors) {
    const link=new URL(href);
    if(link.protocol==='file:')assert(fs.existsSync(fileURLToPath(link)),href);
    if(link.pathname===new URL(url).pathname&&link.hash)assert.equal(await page.locator(link.hash).count(),1);
  }

  // Every player produces a real moving packet and cancels it on Reset.
  for(let s=1;s<=9;s++) {
    await seek(page,s,0);
    await page.locator('#q-step-'+s).scrollIntoViewIfNeeded();
    await page.locator('#q-step-'+s+' [data-action=next]').click();
    const packet=page.locator('#q-step-'+s+' .qsp-flight').first();
    await packet.waitFor({state:'visible'});
    const before=await packet.boundingBox();await page.waitForTimeout(140);const after=await packet.boundingBox();
    assert(Math.hypot(before.x-after.x,before.y-after.y)>1,`Step ${s} packet moves`);
    await page.locator('#q-step-'+s+' [data-action=reset]').click();
    assert.equal(await page.locator('#q-step-'+s+' .qsp-flight').count(),0);
    assert.equal(await page.locator('#q-step-'+s).getAttribute('data-frame'),'0');
  }
  // Complete K via its convenience control and verify the unrounded result.
  await page.locator('#q-step-4 [data-action=chunk]').fill('127');
  await page.locator('#q-step-4 [data-action=chunk]').dispatchEvent('change');
  assert.equal(await page.locator('#q-step-4').getAttribute('data-frame'),'509');
  await page.locator('#q-step-4 [data-action=finish]').click();
  assert.equal(await page.locator('#q-step-4 [data-watch="acc Q[5,130]"]').textContent(),'15,300');
  await set(page,6,'fixture','dense');await seek(page,6,5);
  assert.equal(await page.locator('#q-step-6 [data-watch="global C[5,130]"]').textContent(),'pending');
  await page.locator('#q-step-6 [data-action=next]').click();
  assert.equal(await page.locator('#q-step-6 [data-watch="global C[5,130]"]').textContent(),'15,296');
  for(const rows of [512,513,1]) {
    await set(page,7,'rows',rows);await seek(page,7,4);
    assert.equal(await page.locator('#q-step-7 [data-valid=true]').count(),rows===512?128:1);
    assert.equal(await page.locator('#q-step-7 [data-valid=false].qsp-done').count(),0);
  }
  for(const precision of ['bf16','fp32']) {
    await set(page,8,'mode','grid');await set(page,8,'precision',precision);await seek(page,8,2);
    for(let j=0;j<4;j++) {
      const raw=prefixes[(j+1)*1024]-prefixes[j*1024];
      assert.equal(await page.locator('#q-step-8 [data-node=workspace-'+j+'] b').textContent(),Steps.fmt(precision==='bf16'?bf16(raw):raw));
    }
  }
  // Playback, explicit pause, Escape, source browsing and collapsed/offscreen pause.
  await seek(page,5,0);await set(page,5,'speed','2');
  await page.locator('#q-step-5 [data-action=play]').click();
  await page.waitForFunction(()=>document.getElementById('q-step-5').dataset.frame!=='0');
  await page.locator('#q-step-5 [data-action=play]').click();
  const paused=await page.locator('#q-step-5').getAttribute('data-frame');
  await page.waitForTimeout(1150);assert.equal(await page.locator('#q-step-5').getAttribute('data-frame'),paused);
  await page.locator('#q-step-5 [data-action=play]').click();
  await page.locator('#q-step-5 [data-action=play]').press('Escape');
  assert.equal(await page.locator('#q-step-5').getAttribute('data-playing'),'false');
  await set(page,5,'source','step-lane');
  assert.equal(await page.locator('#q-step-5 .qsp-source:not([hidden])').getAttribute('data-source'),'step-lane');
  await page.locator('#q-step-5 [data-action=next]').click();
  assert.equal(await page.locator('#q-step-5 .qsp-source:not([hidden])').getAttribute('data-source'),'step-mma-loop');
  await page.locator('#q-step-5 [data-action=play]').click();
  await page.locator('#q-math-overview').evaluate(el=>{el.open=false;});
  await page.waitForFunction(()=>document.getElementById('q-step-5').dataset.playing==='false');
  await page.locator('#q-math-overview').evaluate(el=>{el.open=true;});
  await page.locator('#q-step-5 [data-action=play]').click();
  await page.locator('#q-step-1').scrollIntoViewIfNeeded();
  await page.waitForFunction(()=>document.getElementById('q-step-5').dataset.playing==='false');
  // Keyboard range control remains available, with a visible focus indicator.
  await seek(page,1,0);await page.locator('#q-step-1 [data-action=seek]').focus();
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.locator('#q-step-1').getAttribute('data-frame'),'1');

  for(const theme of ['dark','light','codex']) {
    await page.selectOption('#theme-select',theme);
    for(const width of [1440,1280,768,390,320]) {
      await page.setViewportSize({width,height:1000});
      for(let s=1;s<=9;s++) {
        await seek(page,s,s===4?4:Math.min(3,Steps.counts[s]-1));
        const bounds=await page.locator('#q-step-'+s).evaluate(root=>({
          page:document.documentElement.scrollWidth,viewport:innerWidth,
          root:root.clientWidth,scroll:root.scrollWidth,
          figure:root.querySelector('.qsp-source:not([hidden])').getBoundingClientRect().width,
          visual:root.querySelector('.qsp-visual').getBoundingClientRect().width
        }));
        assert(bounds.page<=bounds.viewport+1,`Page overflow: ${theme}/${width}/step ${s}`);
        assert(bounds.scroll<=bounds.root+1,`Player overflow: ${theme}/${width}/step ${s}`);
        assert(bounds.figure>100&&bounds.visual>100,`Panels visible: ${theme}/${width}/step ${s}`);
      }
      if(shots&&(width===1440||width===390)) {
        const step=width===390?6:theme==='light'?5:theme==='codex'?8:4;
        await page.locator('#q-step-'+step).scrollIntoViewIfNeeded();
        await page.locator('#q-step-'+step).screenshot({path:path.join(shots,`steps-${theme}-${width}.png`)});
      }
    }
  }
  await page.setViewportSize({width:1440,height:1000});
  await page.emulateMedia({reducedMotion:'reduce'});await seek(page,3,0);
  await page.locator('#q-step-3 [data-action=next]').click();
  assert.equal(await page.locator('#q-step-3 .qsp-flight').count(),0);
  assert.equal(await page.locator('#q-step-3').getAttribute('data-frame'),'1');
  await context.setOffline(true);await page.reload();
  assert.equal(await page.locator('.q-step-player[data-ready=true]').count(),9);
  await context.setOffline(false);
  const staticPage=await browser.newPage({javaScriptEnabled:false});
  await staticPage.goto(url);
  const fallback=await staticPage.locator('.q-step-player').evaluateAll(nodes=>({
    count:nodes.length,
    controlsHidden:nodes.every(n=>n.querySelector('.qsp-controls').hidden),
    sources:nodes.every(n=>n.querySelector('.qsp-source code').textContent.length>20)
  }));
  assert.deepEqual(fallback,{count:9,controlsHidden:true,sources:true});
  assert.deepEqual(network,[],'The page must not request external dependencies');
  assert.deepEqual(errors,[]);
  await browser.close();
  console.log(`Browser PASS: ${sourceFrames.count} source/highlight states; ${excerpts.length} verbatim excerpts; nine moving/cancelable animations; playback, keyboard, all themes at five widths, bounds/rounding/split-K choices, offline and no-JS.`);
})().catch(error=>{console.error(error);process.exit(1);});
