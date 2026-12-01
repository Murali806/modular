/* Offline browser validation of the architecture additions, including real playback. */
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url'),{chromium}=require('playwright');
const tensor=require('./architecture_tensor.js'),cost=require('./architecture_model.js');
const out=path.resolve(__dirname,'../../link_htmls/llama_2_7b');
const artifacts=process.env.LLAMA_ARTIFACT_DIR||'/tmp';
fs.mkdirSync(artifacts,{recursive:true});
const artifact=name=>path.join(artifacts,name);
const url=slug=>pathToFileURL(path.join(out,slug+'.html')).href;
const errors=[],network=[],report={checks:[],numericalFrames:0,mathPasses:0,mobilePages:0,noJavaScriptPages:0};
let browser,page;
async function context(options={}){
  const ctx=await browser.newContext({viewport:{width:1440,height:1100},offline:true,...options});
  ctx.on('page',p=>{p.on('pageerror',e=>errors.push(p.url()+': '+e.message));p.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});});return ctx;
}
async function open(slug,p=page){await p.goto(url(slug));}
async function seek(i,p=page){await p.locator('#math-seek').evaluate((el,i)=>{el.value=i;el.dispatchEvent(new Event('input',{bubbles:true}));},i);}
async function fit(p=page){
  const dims=await p.evaluate(()=>{
    const containers=[document.documentElement,...document.querySelectorAll('.matrix-scroll')];
    if(document.querySelector('#model-overview')?.open&&!document.querySelector('#model-map-enlarge')?.checked)
      containers.push(document.querySelector('.model-map-scroll'));
    return containers.map(e=>({name:e.className||e.tagName,width:e.clientWidth,scroll:e.scrollWidth}));
  });
  for(const d of dims)assert.ok(d.scroll<=d.width+1,p.url()+': '+JSON.stringify(d));
}
async function stage(id){await page.selectOption('#math-stage',id);}
async function number(id,v,p=page){await p.locator('#'+id).fill(String(v));await p.locator('#'+id).press('Tab');}
const close=(a,b)=>assert.ok(Math.abs(a-b)<=1e-10*Math.max(1,Math.abs(a),Math.abs(b)),`${a} != ${b}`);
function arraysClose(a,b){assert.equal(a.length,b.length);a.forEach((x,i)=>Array.isArray(x)?arraysClose(x,b[i]):close(x,b[i]));}

async function calculations(){
  await open('architecture');
  assert.equal(await page.locator('.architecture-ledger tbody tr:not(.layer-band)').count(),23);
  assert.ok((await page.locator('#kv-in-one-picture').textContent()).includes('256 MiB'));
  assert.ok((await page.locator('.architecture-ledger').textContent()).includes('[512, 4096]'));
  await page.locator('.architecture-ledger a[href$="#cost-q"]').click();
  await page.waitForURL('**/architecture_01_prefill.html#cost-q');
  await page.waitForFunction(()=>window.LlamaCosts);
  assert.ok(page.url().endsWith('architecture_01_prefill.html#cost-q'));
  assert.equal(await page.locator('#cost-stage').inputValue(),'q');
  assert.ok((await page.locator('#cost-formula').textContent()).includes('8,589,934,592 MACs'));
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().totals.mac),3350272671744);
  await page.selectOption('#setting-traffic','materialized');
  assert.equal(await page.locator('#cost-attention').count(),0);
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().totals.traffic),cost.calculate({traffic:'materialized'}).totals.traffic);
  await page.selectOption('#setting-pairs','rectangle');
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().totals.mac),3384565301248);
  await page.locator('[data-cost-stage="qk"]').click();
  assert.ok((await page.locator('#cost-formula').textContent()).includes('1,073,741,824 MACs'));
  assert.ok((await page.locator('#cost-formula').textContent()).includes('Required average BW'));
  await page.locator('#setting-budgetMs').fill('5');
  close(await page.evaluate(()=>LlamaCosts.snapshot().totals.requiredGBs),cost.calculate({traffic:'materialized',pairs:'rectangle',budgetMs:5}).totals.requiredGBs);
  await page.selectOption('#setting-traffic','boundary');
  await page.selectOption('#cost-stage','attention');
  assert.ok((await page.locator('#cost-formula').textContent()).includes('MACs already counted in 08 and 10'));
  await page.locator('#setting-T').fill('4096');await page.locator('#setting-C').fill('1');
  assert.equal(await page.evaluate(()=>LlamaCosts.valid()),false);
  assert.equal(await page.locator('#cost-summary').isVisible(),false);
  assert.equal(await page.locator('#cost-export').isDisabled(),true);
  assert.ok((await page.locator('#cost-error').textContent()).includes('4096-token'));
  await page.locator('#cost-reset').click();
  assert.equal(await page.evaluate(()=>LlamaCosts.valid()),true);
  assert.equal(await page.locator('#setting-budgetMs').inputValue(),'10');
  await page.locator('[data-cost-preset="chunk"]').click();
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().settings.C),384);
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().memory.pages),4);
  await page.locator('[data-cost-preset="decode"]').click();
  await page.selectOption('#setting-w','0.5');await page.selectOption('#setting-k','1');
  assert.ok((await page.locator('#cost-assumptions').textContent()).includes('quantization metadata'));
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().memory.usedKV),128.25*2**20);
  await page.locator('#cost-reset').click();
  const dlPromise=page.waitForEvent('download');await page.locator('#cost-export').click();
  const download=await dlPromise,data=JSON.parse(fs.readFileSync(await download.path(),'utf8'));
  assert.equal(data.totals.mac,3350272671744);assert.ok(data.scope.includes('not measured'));
  await page.locator('.architecture-nav a[href="architecture_02_decode.html"]').click();
  await page.waitForFunction(()=>window.LlamaCosts);
  assert.equal(await page.locator('#setting-T').inputValue(),'1');assert.equal(await page.locator('#setting-C').inputValue(),'512');
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().totals.mac),6741557248);
  assert.equal(await page.locator('.real-cache-page').count(),5);
  assert.ok((await page.locator('[data-logical-page="4"]').textContent()).includes('0 retained · 1 new · 127 unused'));
  await page.selectOption('#cost-stage','kv');
  assert.ok((await page.locator('#cost-formula').textContent()).includes('16,384 bytes/layer'));
  await page.locator('#setting-B').fill('3');
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().memory.pages),15);
  assert.equal(await page.evaluate(()=>LlamaCosts.snapshot().memory.weights),13476831232);
  await page.locator('#cost-reset').click();await page.locator('#cost-calculator').scrollIntoViewIfNeeded();
  await page.screenshot({path:artifact('llama_architecture_costs_desktop.png')});await fit();
  report.checks.push('Architecture stage links; prefill/decode/chunk presets; per-stage MAC/byte/BW/AI formulas; materialized vs fused accounting; invalid inputs; precision controls; page rounding; JSON export');
}

async function modelOverview(){
  await open('architecture_math');
  const stageIds=await page.locator('#model-map [data-model-stage]').evaluateAll(nodes=>[...new Set(nodes.map(n=>n.dataset.modelStage))].sort());
  assert.deepEqual(stageIds,Object.keys(tensor.definitions).sort(),'each mathematical stage is reachable from the full model');
  for(const id of stageIds){
    await page.locator('#model-map [data-model-stage="'+id+'"]').last().click();
    assert.equal(await page.evaluate(()=>LlamaMath.snapshot().stage),id);
    assert.equal(await page.locator('#math-stage').inputValue(),id);
    assert.ok(await page.locator('#model-map [data-model-stage="'+id+'"].active').count());
    assert.ok((await page.locator('#model-map-selected').textContent()).includes(tensor.definitions[id][0]));
  }
  // Keyboard activation and the return link use the same stage state.
  await page.locator('#model-head').focus();await page.keyboard.press('Enter');
  assert.equal(await page.evaluate(()=>LlamaMath.snapshot().stage),'head');
  await page.locator('.model-return').click();
  assert.equal(await page.locator('#model-overview').getAttribute('open'),'');
  for(const name of ['prefill','decode','next']){
    await page.selectOption('#math-pass',name);await stage('kv');await page.selectOption('#math-layer','31');
    const r=tensor.route(name);
    assert.equal(await page.locator('#model-map [data-model-text="scores"]').textContent(),'[32,'+r.T+','+r.L+']');
    assert.equal(await page.locator('#model-map [data-model-text="gate"]').textContent(),'G ['+r.T+',11008]');
    assert.ok((await page.locator('#model-map [data-model-text="cache-valid"]').textContent()).includes(r.C+' / '+r.L));
    await page.locator('#math-finish').click();
    assert.ok((await page.locator('#model-map [data-model-text="cache-valid"]').textContent()).includes(r.L+' / '+r.L));
    assert.equal(await page.locator('#model-map [data-model-text="next-layer"]').textContent(),'Next: last-row gather');
    const overflow=await page.locator('#model-map .model-node').evaluateAll(nodes=>nodes.flatMap(n=>{
      const r=n.querySelector('rect').getBBox();
      return [...n.querySelectorAll('text')].filter(t=>{const b=t.getBBox();return b.x<r.x+2||b.x+b.width>r.x+r.width-2||b.y+b.height>r.y+r.height-2;}).map(t=>({node:n.id,text:t.textContent}));
    }));
    assert.deepEqual(overflow,[],'SVG labels fit their blocks');
  }
  await page.locator('#model-map').screenshot({path:artifact('llama_model_map_decode.png')});
  await page.selectOption('#math-pass','prefill');await stage('qk');
  await page.locator('#model-map').screenshot({path:artifact('llama_model_map_prefill.png')});
  await page.locator('#model-overview>summary').click();
  assert.equal(await page.locator('#model-map').isVisible(),false);
  await page.locator('.model-return').click();
  assert.equal(await page.locator('#model-map').isVisible(),true);
  report.checks.push('Full model: every stage clickable; keyboard drill-down; return/collapse; live pass/layer shapes and cache counts; SVG label bounds');
}

async function timelines(){
  await open('architecture_math');
  assert.equal(await page.evaluate(()=>LlamaMath.snapshot().playing),false);
  await page.evaluate(()=>{window.savedCacheSlot=document.querySelector('.cache-slot');window.savedBuffer=document.querySelector('[data-buffer="weights"]');window.savedMatrix=document.querySelector('#math-left table');});
  for(const name of ['prefill','decode','next']){
    await page.selectOption('#math-pass',name);
    for(const id of Object.keys(tensor.definitions)){
      await stage(id);
      if(tensor.block.includes(id))await page.selectOption('#math-layer','31');
      if(['rope','kv','qk','softmax','pv','merge'].includes(id))await page.selectOption('#math-head','31');
      await page.locator('#math-last-row').click();await page.locator('#math-last-col').click();
      let state=await page.evaluate(()=>LlamaMath.snapshot()),event=tensor.events[state.eventIndex],op=tensor.operation(name,event,state.head);
      const ref=tensor.probe(op,state.row,state.col);
      assert.deepEqual(state.shapes,{left:op.left.shape,right:op.right.shape,result:op.result.shape});
      const href=await page.locator('#math-cost-link a').getAttribute('href'),[file,hash]=href.split('#');
      assert.ok(fs.readFileSync(path.join(out,file),'utf8').includes('id="'+hash+'"'),href);
      for(const at of new Set([0,Math.floor(op.steps/2),op.steps-1,op.steps])){
        await seek(at);state=await page.evaluate(()=>LlamaMath.snapshot());
        assert.equal(state.step,at);assert.equal(state.inner,op.inner);
        if(op.inner&&Number.isFinite(ref.prefix[at]))close(state.partial,ref.prefix[at]);
        close(state.expected,ref.expected);
        assert.deepEqual(state.cache,tensor.cacheState(name,event,at));
        const valid=state.cache.lengths[state.layer];
        assert.equal(await page.locator('.cache-slot:not([data-state="empty"])').count(),valid);
        assert.equal(await page.locator('.layer-chip').count(),32);
        assert.equal(await page.locator('.layer-chip.active small').textContent(),String(valid));
        if(at===op.steps){
          const shown=Number(await page.locator('#math-result td.target button').textContent());
          assert.ok(Math.abs(shown-state.expected)<.00051);
        }
        // Rendering stays bounded even for [4096,32000] weights.
        assert.ok(await page.locator('.math-matrices td').count()<=45);
        assert.ok(await page.locator('body *').count()<3100);
        report.numericalFrames++;
      }
      await fit();
    }
    await page.locator('#math-reset').click();
    assert.equal(await page.evaluate(()=>LlamaMath.snapshot().eventIndex),0);
    assert.equal(await page.evaluate(()=>savedCacheSlot===document.querySelector('.cache-slot')&&savedBuffer===document.querySelector('[data-buffer="weights"]')&&savedMatrix===document.querySelector('#math-left table')),true);
    report.mathPasses++;
  }
  // Complete 11008-term reduction, exact coordinate navigation and reversible progress.
  await page.selectOption('#math-pass','prefill');await stage('down');
  await number('math-row',511);await number('math-col',4095);await seek(11007);
  assert.equal(await page.locator('#math-result td.target button').textContent(),'…');
  await page.selectOption('#math-chunk','1');await page.locator('#math-step').click();
  let final=await page.evaluate(()=>LlamaMath.snapshot());assert.equal(final.step,11008);close(final.partial,final.expected);
  await page.locator('#math-back').click();assert.equal(await page.evaluate(()=>LlamaMath.snapshot().step),11007);
  await page.locator('#math-step').click();assert.deepEqual(await page.evaluate(()=>LlamaMath.snapshot()),final);
  await page.locator('#math-result .tensor-overview').click({position:{x:40,y:15}});
  let moved=await page.evaluate(()=>LlamaMath.snapshot());assert.ok(moved.row<511&&moved.col<4095);
  await number('math-row',-9);assert.equal(await page.locator('#math-row').inputValue(),'0');
  await number('math-col',999999);assert.equal(await page.locator('#math-col').inputValue(),'4095');
  await page.locator('#math-result td:not(.target) button').first().click();
  const clicked=await page.evaluate(()=>LlamaMath.snapshot());assert.notEqual(clicked.col,4095);
  await number('math-row',511);await number('math-col',4095);await seek(5632);
  await page.locator('#math-matrices').scrollIntoViewIfNeeded();await page.screenshot({path:artifact('llama_tensor_down_desktop.png')});

  // All 32 layers really select distinct cache slices, with last layer completion.
  await page.selectOption('#math-pass','decode');await stage('kv');
  const old=await page.locator('.cache-slot[data-position="511"]').getAttribute('data-state');assert.equal(old,'retained');
  for(let l=0;l<32;l++){
    await page.selectOption('#math-layer',String(l));
    assert.equal(await page.locator('.cache-slot[data-position="512"]').getAttribute('data-state'),'empty');
    await page.locator('#math-finish').click();
    assert.equal(await page.locator('.cache-slot[data-position="512"]').getAttribute('data-state'),'write');
    const state=await page.evaluate(()=>LlamaMath.snapshot());
    assert.equal(state.cache.lengths[l],513);assert.equal(state.cache.completed,l===31?513:512);
  }
  assert.equal(await page.evaluate(()=>LlamaMath.snapshot().cache.used),256.5*2**20);
  assert.equal(await page.evaluate(()=>LlamaMath.snapshot().cache.assigned),320*2**20);
  await number('math-cache-channel',127);await number('math-cache-position',512);
  const retained=await page.locator('#math-cache-vector').textContent();
  await page.selectOption('#math-pass','next');await stage('kv');await page.selectOption('#math-layer','31');await number('math-cache-channel',127);await number('math-cache-position',512);
  assert.equal(await page.locator('#math-cache-vector').textContent(),retained);
  await page.locator('#math-finish').click();assert.equal(await page.locator('.cache-slot[data-position="513"]').getAttribute('data-state'),'write');
  await page.locator('.cache-slot[data-position="639"]').click();
  assert.ok((await page.locator('#math-cache-vector').textContent()).includes('unwritten'));
  await number('math-cache-position',513);
  await page.locator('.math-cache').scrollIntoViewIfNeeded();await page.waitForTimeout(220);await page.screenshot({path:artifact('llama_tensor_cache_desktop.png')});

  // Full causal row and connected online attention, including masked tiles.
  await page.selectOption('#math-pass','prefill');await stage('softmax');await page.selectOption('#math-head','31');
  await number('math-row',0);await number('math-col',511);await page.locator('#math-finish').click();
  assert.equal(await page.locator('#math-result td.target button').textContent(),'0');
  assert.equal(await page.locator('#math-left td[data-row="0"][data-col="511"]').textContent(),'−∞');
  await number('math-row',511);assert.notEqual(await page.locator('#math-result td.target button').textContent(),'0');
  await page.locator('#math-online summary').click();await number('online-query',511);
  for(let i=0;i<3;i++)await page.locator('#online-step').click();
  assert.equal(await page.locator('#online-step').isDisabled(),true);
  assert.ok((await page.locator('#online-result').textContent()).includes('All tiles included'));
  await page.locator('#online-back').click();assert.equal(await page.evaluate(()=>LlamaMath.snapshot().onlineIndex),2);
  await page.locator('#math-online').scrollIntoViewIfNeeded();await page.screenshot({path:artifact('llama_tensor_online_desktop.png')});
  await number('online-query',0);await page.locator('#online-step').click();
  assert.ok((await page.locator('#online-result').textContent()).includes('α = exp(old m − m′) = 1'));
  await stage('rope');await page.selectOption('#math-head','31');await page.selectOption('#math-rope-kind','K');
  await number('math-row',511);await number('math-col',127);await seek(3);
  assert.ok((await page.locator('#math-equation').textContent()).includes('pair (63, 127)'));
  await page.locator('#math-equation').scrollIntoViewIfNeeded();await page.screenshot({path:artifact('llama_tensor_rope_desktop.png')});
  report.checks.push('All 23 operations across three passes; actual shapes and full reductions; bounded DOM; every layer slice; complete down projection; viewports and last coordinates; stable DOM; retained KV values and 4→5 page boundary; causal mask; online 128-channel vectors; exact cost links');
}

async function playbackAndWindows(){
  await open('architecture_math');await stage('q');await page.selectOption('#math-speed','400');
  await page.locator('#math-play').click();await page.waitForFunction(()=>LlamaMath.snapshot().step>=128);
  await page.locator('#math-play').click();const paused=await page.evaluate(()=>LlamaMath.snapshot().step);
  await page.waitForTimeout(650);assert.equal(await page.evaluate(()=>LlamaMath.snapshot().step),paused);
  await page.locator('#math-play').click();await page.waitForFunction(i=>LlamaMath.snapshot().step>i,paused);
  await page.locator('#math-play').click();await stage('sample');await seek(31999);
  await page.locator('#math-play').click();await page.waitForFunction(()=>!LlamaMath.snapshot().playing&&LlamaMath.snapshot().step===32000);
  await page.locator('#math-play').click();assert.equal(await page.evaluate(()=>LlamaMath.snapshot().eventIndex),0);
  await page.locator('#math-play').click();await page.locator('#math-play').click();
  await page.locator('#math-transcript').evaluate(n=>n.scrollIntoView({block:'start'}));await page.waitForFunction(()=>!LlamaMath.snapshot().playing);
  await page.locator('#math-badge').hover();await page.locator('#detail-card').waitFor({state:'visible'});
  const title=await page.locator('#card-title').textContent();await page.locator('#detail-card [data-window-hold]').click();
  await page.locator('#math-legend').click();assert.equal(await page.locator('[data-held-window] header strong').textContent(),title);
  await page.keyboard.press('Escape');assert.equal(await page.locator('#detail-card').isVisible(),false);
  await page.locator('[data-held-window] [data-window-close]').click();
  await stage('qk');await page.locator('#math-fullscreen').click();await page.waitForFunction(()=>document.fullscreenElement?.id==='math-animation');
  await fit();
  await page.locator('#math-sources [data-source]').click();await page.locator('#source-body .source-line.target').waitFor({state:'visible'});
  assert.equal(await page.locator('#source-card').evaluate(n=>n.parentElement.id),'math-animation');
  await page.locator('#source-card [data-window-expand]').click();assert.equal(await page.locator('#source-card').getAttribute('data-card-expanded'),'true');
  await page.locator('#source-card [data-window-close]').click();await page.locator('#math-fullscreen').click();
  await page.waitForFunction(()=>!document.fullscreenElement);await fit();
  // Crossing a layer boundary updates cache and layer identity.
  await stage('add2');await page.selectOption('#math-layer','0');await page.locator('#math-next').click();
  assert.equal(await page.evaluate(()=>LlamaMath.snapshot().layer),1);assert.equal(await page.evaluate(()=>LlamaMath.snapshot().stage),'norm1');
  report.checks.push('Actual Play/Pause/resume/end/replay; offscreen pause; badge/legend/Hold/Escape; fullscreen exact source and Expand; next-layer transition');
}

async function layouts(){
  await open('architecture_math');report.mathWidths=[];
  for(const width of [2560,1920,1440,1280,1024,1001,1000,900,851,768,650,550,390,320]){
    await page.setViewportSize({width,height:1100});
    for(const id of ['embedding','q','down','qk','pv','head']){
      await stage(id);await page.locator('#math-last-row').click();await page.locator('#math-last-col').click();await fit();
    }
    const workbench=await page.locator('#math-animation').boundingBox();
    assert.ok(workbench.width>=width-41,'Math explorer should use the available window width');
    report.mathWidths.push({viewport:width,workbench:workbench.width});
  }
  await page.setViewportSize({width:1024,height:1100});
  await page.locator('#model-overview').screenshot({path:artifact('llama_model_fit_1024.png')});
  await page.locator('#model-map-enlarge').check();await fit();
  assert.ok(await page.locator('.model-map-scroll').evaluate(e=>e.scrollWidth>e.clientWidth));
  await page.locator('#model-sample').click();assert.equal(await page.evaluate(()=>LlamaMath.snapshot().stage),'sample');
  await page.locator('.model-return').click();await page.locator('#model-map-enlarge').uncheck();await fit();
  await page.locator('#model-map-enlarge').focus();await page.keyboard.press('Space');
  assert.equal(await page.locator('#model-map-enlarge').isChecked(),true);
  await page.emulateMedia({media:'print'});
  assert.equal(await page.locator('#model-map-enlarge').isVisible(),false);
  assert.ok(await page.locator('#model-map').evaluate(e=>e.getBoundingClientRect().width<=e.parentElement.clientWidth+1));
  await page.emulateMedia({media:'screen'});await page.locator('#model-map-enlarge').uncheck();
  await page.setViewportSize({width:1440,height:1100});
  report.checks.push('320–2560px: full window width, complete default diagram and matrix values; optional enlargement, keyboard toggle, return to fit; print overrides enlargement');
  const mobile=await context({viewport:{width:390,height:844}}),p=await mobile.newPage();
  for(const slug of ['architecture','architecture_01_prefill','architecture_02_decode','architecture_math']){
    await open(slug,p);await fit(p);report.mobilePages++;
    if(slug==='architecture_02_decode'){
      await p.locator('#cost-calculator').scrollIntoViewIfNeeded();await p.screenshot({path:artifact('llama_architecture_costs_mobile.png'),fullPage:true});
    }
    if(slug==='architecture_math'){
      assert.equal(await p.locator('#model-map').isVisible(),true);
      await p.locator('#model-head').click();assert.equal(await p.evaluate(()=>LlamaMath.snapshot().stage),'head');
      await p.locator('.model-return').click();
      await p.screenshot({path:artifact('llama_model_map_mobile.png')});
      await p.locator('#model-overview>summary').click();
      await p.selectOption('#math-stage','pv');await p.locator('#math-last-row').click();await p.locator('#math-last-col').click();
      await seek(256,p);await fit(p);
      await p.locator('#math-matrices').scrollIntoViewIfNeeded();await p.screenshot({path:artifact('llama_tensor_math_mobile.png'),fullPage:true});
      await p.locator('#math-legend').click();const box=await p.locator('#detail-card').boundingBox();assert.ok(box.x>=0&&box.x+box.width<=391);
      await p.locator('#detail-card [data-window-close]').click();
      await p.selectOption('#math-pass','decode');await p.selectOption('#math-stage','kv');await p.selectOption('#math-layer','31');await p.locator('#math-finish').click();
      await p.locator('.math-cache').scrollIntoViewIfNeeded();await p.waitForTimeout(220);await p.screenshot({path:artifact('llama_tensor_cache_mobile.png')});await fit(p);
    }
  }
  await mobile.close();
  const reduced=await context({reducedMotion:'reduce'}),r=await reduced.newPage();await open('architecture_math',r);
  await r.selectOption('#math-stage','q');await r.locator('#math-step').click();assert.equal(await r.evaluate(()=>LlamaMath.snapshot().step),128);await reduced.close();
  const nojs=await context({javaScriptEnabled:false}),n=await nojs.newPage();
  for(const slug of ['architecture','architecture_01_prefill','architecture_02_decode','architecture_math']){
    await open(slug,n);await fit(n);report.noJavaScriptPages++;
    if(slug==='architecture_math'){
      assert.ok((await n.locator('#math-transcript').textContent()).includes('sampling itself writes no K/V'));
      assert.ok((await n.locator('#math-transcript').textContent()).includes('11008'));
      assert.equal(await n.locator('#model-map').isVisible(),true);
      assert.ok((await n.locator('.model-portable').textContent()).includes('REPEAT ×32'));
      await n.setViewportSize({width:390,height:844});await fit(n);
      await n.locator('#model-map-enlarge').check();
      assert.ok(await n.locator('.model-map-scroll').evaluate(e=>e.scrollWidth>e.clientWidth));
      await n.locator('#model-map-enlarge').uncheck();await fit(n);
    }else assert.equal(await n.locator('.architecture-ledger tbody tr:not(.layer-band)').count(),23);
  }
  await nojs.close();await open('architecture_math');await stage('softmax');
  await page.pdf({path:artifact('llama_tensor_print.pdf'),format:'A4',printBackground:true});
  assert.equal(await page.locator('#math-online').getAttribute('open'),null,'printing restores disclosures');
  report.checks.push('390px full-size viewports, page grid and card bounds; reduced motion; four no-JavaScript pages; real print and restored disclosures');
}
async function originalQnA(){
  const crypto=require('node:crypto'),manifest=JSON.parse(fs.readFileSync(path.join(out,'qna_manifest.json'),'utf8'));
  const hash=s=>crypto.createHash('sha256').update(s).digest('hex');
  const original=fs.readFileSync(path.join(__dirname,'qna_conversation.md'));
  assert.equal(hash(original),manifest.sha256);
  assert.equal(manifest.source_name,'Download the new conversation transcript.md');
  assert.equal(original.length,83028);assert.equal(manifest.recorded_questions,10);
  assert.deepEqual(manifest.missing_question_ids,[11]);
  const source=original.toString('utf8');
  for(const slug of new Set(manifest.questions.map(q=>q.href.split('.html')[0]))){
    await open(slug);await fit();
    for(const q of manifest.questions.filter(q=>q.href.startsWith(slug+'.html'))){
      const pair=page.locator('#qa-'+String(q.id).padStart(2,'0'));
      const answer=source.slice(...q.answer_span);
      assert.equal(await pair.locator('[data-qa-original]').textContent(),answer);
      assert.equal(hash(await pair.locator('[data-qa-original]').textContent()),q.answer_sha256);
      assert.equal(hash(await pair.locator('[data-qa-markdown]').textContent()),q.answer_sha256);
      if(q.question_span){
        assert.equal(await pair.locator('[data-qa-question-original]').textContent(),source.slice(...q.question_span));
        assert.equal(hash(await pair.locator('[data-qa-question-original]').textContent()),q.question_sha256);
      }else{
        assert.equal(await pair.locator('[data-qa-question-original]').count(),0);
        assert.equal(await pair.locator('.qa-missing-question').isVisible(),true);
      }
      for(const section of q.sections)assert.equal(await pair.locator('[id="'+section.anchor+'"]').textContent(),section.title);
      for(const diagram of await pair.locator('.qa-answer .qa-diagram').all()){
        assert.ok(answer.includes(await diagram.textContent()));
        assert.equal(await diagram.evaluate(e=>getComputedStyle(e).whiteSpace),'pre');
      }
      if(q.id===11){
        const flow=pair.locator('.qa-diagram').filter({hasText:'Old tokens →'});
        assert.equal(await flow.count(),1);
        assert.ok((await flow.textContent()).includes('weighted combination of'));
      }
    }
    assert.equal(await page.locator('a[download]').count(),2);
  }
  await open('qna_index');
  assert.equal(await page.locator('.qa-stage-table tbody tr').count(),23);
  const downloading=page.waitForEvent('download');await page.locator('a[download]').first().click();
  const download=await downloading;assert.equal(hash(fs.readFileSync(await download.path())),manifest.sha256);
  assert.equal(download.suggestedFilename(),manifest.source_name);

  // Old RoPE answer fragments continue to resolve after page splitting and
  // retain the animation's query state. Section links land on original text.
  for(const id of [7,8,9]){
    const q=manifest.questions.find(q=>q.id===id);
    await page.goto(url('qna_rope')+'?stage=rope&pass=next&layer=31#qa-'+String(id).padStart(2,'0'));
    await page.waitForURL('**/'+q.href.split('#')[0]+'*');
    assert.ok(page.url().endsWith(q.href.split('.html')[1]));
    assert.ok(page.url().includes('layer=31'));
    const pair=page.locator('#qa-'+String(id).padStart(2,'0'));
    await pair.locator('.qa-contents summary').click();
    await pair.locator('.qa-contents a').last().click();
    assert.ok(page.url().endsWith('#'+q.sections.at(-1).anchor));
  }

  await open('architecture');assert.equal(await page.locator('.actor-header .stage-qna').count(),6);
  assert.equal(await page.locator('.architecture-ledger .stage-qna').count(),23);
  await page.locator('[data-actor="LOG"] .stage-qna').click();await page.waitForURL('**/qna_lm_head.html*');
  assert.equal(await page.locator('#qa-01').isVisible(),true);
  for(const slug of ['architecture_01_prefill','architecture_02_decode']){
    await open(slug);await page.selectOption('#cost-stage','softmax');
    const suffix=slug.includes('01')?'prefill':'decode';
    assert.ok((await page.locator('#cost-qna').getAttribute('href')).startsWith('qna_attention_'+suffix+'.html'));
    assert.equal(await page.locator('#cost-rows .stage-qna').count(),await page.locator('#cost-rows tr').count());
  }
  await page.locator('[data-cost-preset="prefill"]').click();
  assert.ok((await page.locator('#cost-qna').getAttribute('href')).startsWith('qna_attention_prefill.html'));
  for(const pass of ['prefill','decode','next']){
    await open('architecture_math');await page.selectOption('#math-pass',pass);await stage('softmax');await page.selectOption('#math-layer','31');
    assert.equal(await page.locator('.model-qna').count(),26);
    const links=await page.locator('.model-qna').evaluateAll(es=>es.map(e=>e.getAttribute('href')));
    for(const href of links)assert.ok(fs.existsSync(path.join(out,href.split(/[?#]/)[0])));
    const expected=pass==='prefill'?'qna_attention_prefill':'qna_attention_decode';
    assert.ok((await page.locator('#math-qna').getAttribute('href')).startsWith(expected+'.html'));
    await page.locator('.model-qna[data-qna-stage="softmax"]').click();await page.waitForURL('**/'+expected+'.html*');
    await page.locator('[data-qa-return]').first().click();await page.waitForURL('**/architecture_math.html*');
    const state=await page.evaluate(()=>LlamaMath.snapshot());
    assert.equal(state.stage,'softmax');assert.equal(state.pass,pass);assert.equal(state.layer,31);assert.equal(state.playing,false);
  }
  await page.getByRole('link',{name:'Read original Q&A for SiLU on gate',exact:true}).click();await page.waitForURL('**/qna_index.html*');
  assert.ok(page.url().endsWith('#stage-swiglu'));
  const mobile=await context({viewport:{width:390,height:844}}),p=await mobile.newPage();
  for(const slug of ['qna_index',...new Set(manifest.questions.map(q=>q.href.split('.html')[0]))]){await open(slug,p);await fit(p);}
  await open('qna_rope',p);await p.screenshot({path:artifact('llama_qna_rope_mobile.png'),fullPage:true});await mobile.close();
  const nojs=await context({javaScriptEnabled:false}),n=await nojs.newPage();
  await open('qna_rope',n);await fit(n);
  assert.equal(await n.locator('.qa-pair').count(),1);
  const rope=manifest.questions.find(q=>q.id===6);
  assert.equal(hash(await n.locator('[data-qa-original]').textContent()),rope.answer_sha256);
  await n.locator('.qa-question-nav a').nth(2).click();
  assert.equal(hash(await n.locator('[data-qa-original]').textContent()),manifest.questions.find(q=>q.id===8).answer_sha256);
  await nojs.close();await open('qna_lm_head');
  await page.pdf({path:artifact('llama_qna_print.pdf'),format:'A4',printBackground:true});
  assert.equal(await page.locator('.qa-contents').getAttribute('open'),null);
  Object.assign(report,{qnaAnswers:manifest.questions.length,qnaRecordedQuestions:manifest.recorded_questions,
    qnaPages:1+new Set(manifest.questions.map(q=>q.href.split('.html')[0])).size,
    qnaBlockLinks:26,qnaTranscriptBytes:original.length,qnaConversationSHA256:manifest.sha256});
  report.checks.push('All complete answer text and hashes, 10 exact question texts, unfenced diagram spacing and section links; retained 23-stage table; exact full-transcript Markdown download; old RoPE fragment routing; 26 block Q&A links; actors and ledgers; prefill/decode/next return to layer 31; all mobile Q&A pages; no-JavaScript answers and print');
}
(async()=>{
  browser=await chromium.launch({headless:true,args:['--no-sandbox']});page=await (await context()).newPage();
  const qnaOnly=process.argv.includes('--qna-only');
  if(!qnaOnly){
    await calculations();console.log('Calculators and navigation passed');
    await modelOverview();console.log('Full model block diagram passed');
    await timelines();console.log(report.numericalFrames+' actual-dimension frames passed');
    await playbackAndWindows();await layouts();
  }
  await originalQnA();
  assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
  Object.assign(report,{chromium:browser.version(),node:process.version,playwright:require('playwright/package.json').version,offline:true,pageErrors:errors,networkRequests:network,result:'PASS'});
  fs.writeFileSync(qnaOnly?artifact('llama_qna_browser_report.json'):artifact('llama_architecture_browser_report.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report,null,2));await browser.close();
})().catch(async e=>{console.error(e);console.error({errors,network});if(browser)await browser.close();process.exit(1);});
