/* Verify startup explanations and packaged source navigation in real file:// mode. */
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url'),{chromium}=require('playwright');
const out=path.resolve(__dirname,'../../link_htmls/llama_2_7b');
const artifacts=process.env.LLAMA_ARTIFACT_DIR||'/tmp';
fs.mkdirSync(artifacts,{recursive:true});
const artifact=name=>path.join(artifacts,name);
const uri=(name,fragment='')=>pathToFileURL(path.join(out,name+'.html')).href+fragment;
const errors=[],network=[],checks=[];
async function fit(page){
  const size=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth}));
  assert.ok(size.scroll<=size.width+1,JSON.stringify({url:page.url(),...size}));
}
(async()=>{
  const browser=await chromium.launch({headless:true});
  try{
    const ctx=await browser.newContext({offline:true,viewport:{width:1440,height:1050}});
    const page=await ctx.newPage();
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    await page.goto(uri('build_startup'));
    await page.waitForFunction(()=>window.LlamaReader);
    assert.equal(await page.locator('.lesson-section').count(),15);
    assert.equal(await page.locator('.startup-detail').count(),6);
    for(const anchor of await page.locator('.tree-explanation').all()){
      const href=await anchor.getAttribute('href');
      await page.locator(href).evaluate(el=>el.open=false);
      await anchor.click();
      assert.equal(await page.locator(href).getAttribute('open'),'');
      assert.ok(await page.locator(href+' .section-body').isVisible());
    }
    await page.goto(uri('build_startup','#q6'));
    await page.waitForFunction(()=>document.querySelector('#q6').open);
    checks.push('All 12 tree explanation links and direct closed-section fragments open correctly; six actor detail links exist.');
    for(const route of ['main','fp16']){
      await page.selectOption('#scenario',route);
      const total=await page.evaluate(()=>LlamaModel.route(LlamaReader.data,LlamaReader.getState().scenario).length);
      for(let i=0;i<total;i++){
        await page.locator('#seek').evaluate((el,value)=>{el.value=value;el.dispatchEvent(new Event('input',{bubbles:true}));},i);
        assert.equal(await page.locator('#progress').textContent(),`${i+1} / ${total}`);
        const expected=await page.evaluate(()=>LlamaReader.getState().snapshot);
        for(const [actor,state]of Object.entries(expected)){
          assert.equal(await page.locator(`[data-actor="${actor}"] .actor-state`).textContent(),state.state);
          assert.deepEqual(await page.locator(`[data-actor="${actor}"] .value-chip`).allTextContents(),state.slots.map(x=>x.label));
        }
      }
      if(route==='fp16')assert.equal(await page.locator('[data-actor="S1"] .value-chip').count(),0);
      await page.locator('#reset').click();
      assert.equal(await page.evaluate(()=>LlamaReader.getState().index),0);
    }
    await page.selectOption('#scenario','main');
    await page.locator('#animation').scrollIntoViewIfNeeded();
    await page.locator('#play').click();
    await page.waitForFunction(()=>LlamaReader.getState().index===1);
    await page.locator('#play').click();
    const stopped=await page.evaluate(()=>LlamaReader.getState().index);
    await page.waitForTimeout(2350);
    assert.equal(await page.evaluate(()=>LlamaReader.getState().index),stopped);
    await fit(page);
    checks.push('Compatible and FP16 routes preserve all actor states/slots, stop before S1 on rejection, reset and live Play/Pause.');
    await page.locator('.tree-source').first().click();
    await page.locator('#source-body .source-line.target').waitFor({state:'visible'});
    assert.equal(await page.locator('#source-body').getAttribute('data-file'),'build');
    await page.locator('#source-card [data-window-close]').click();
    await page.goto(uri('startup_packages'));
    assert.equal(await page.locator('[data-package]').count(),26);
    assert.equal(await page.locator('#registrations tbody tr').count(),23);
    await page.locator('[data-package="nn"] [data-source="pkg_nn_build"]').click();
    await page.locator('#source-body .source-line.target').waitFor({state:'visible'});
    await page.locator('#source-body [data-source-all]').click();
    await page.waitForFunction(()=>document.querySelector('#source-body').dataset.sourceComplete==='true');
    const fileLines=await page.evaluate(()=>LLAMA_SOURCES.pkg_nn_build.lines);
    assert.equal(await page.locator('#source-body .source-line').count(),fileLines);
    await page.locator('#source-card [data-window-close]').click();
    checks.push('All 26 package roots and 23 inventories are present; complete unchanged package BUILD opens offline.');
    const inventories=fs.readdirSync(out).filter(f=>/^startup_inventory_.*\.json$/.test(f));
    let entries=0;
    for(const file of inventories){
      const rows=JSON.parse(fs.readFileSync(path.join(out,file),'utf8'));
      await page.goto(pathToFileURL(path.join(out,rows[0].page)).href);
      assert.equal(await page.locator('[data-registration]').count(),rows.length);
      entries+=rows.length;
      const row=rows.find(r=>r.op==='mo.matmul'&&r.device.type==='gpu')||rows[0];
      await page.locator(`#${row.fragment} [data-source]`).click();
      await page.locator('#source-body .source-line.target').waitFor({state:'visible'});
      assert.equal(await page.locator('#source-body').getAttribute('data-file'),row.file);
      assert.equal(await page.locator('#source-body .target').getAttribute('data-line'),String(row.line));
      await page.locator('#source-card [data-window-close]').click();
      await fit(page);
    }
    assert.equal(entries,548);
    checks.push('All 548 entries across 23 inventory pages render; each module opens its exact declaration line offline.');
    const focused=JSON.parse(fs.readFileSync(path.join(out,'startup_llama_kernels.json'),'utf8'));
    await page.goto(uri('build_startup','#q7'));
    await page.locator('#q7 a[href="startup_llama_kernels.html#prep"]').click();
    assert.ok(page.url().endsWith('startup_llama_kernels.html#prep'));
    assert.equal(await page.locator('[data-prepared-package]').count(),focused.packages.length);
    for(const name of ['startup_llama_kernels','startup_llama_device_kernels']){
      await page.goto(uri(name));
      const rows=focused.files.filter(r=>r.page===name+'.html');
      assert.equal(await page.locator('[data-kernel-file]').count(),rows.length);
      for(const row of rows){
        await page.locator(`#file-${row.alias} [data-source]`).click();
        await page.locator('#source-body .source-line.target').waitFor({state:'visible'});
        assert.equal(await page.locator('#source-body').getAttribute('data-file'),row.alias);
        assert.equal(await page.locator('#source-body .target').getAttribute('data-line'),String(row.line));
        await page.locator('#source-card [data-window-close]').click();
      }
      await fit(page);
    }
    await page.goto(uri('startup_llama_kernels','#file-llama_stacked'));
    await page.locator('#file-llama_stacked [data-source]').click();
    await page.locator('#source-body .source-line.target').waitFor({state:'visible'});
    await page.locator('#source-body [data-source-all]').click();
    await page.waitForFunction(()=>document.querySelector('#source-body').dataset.sourceComplete==='true');
    assert.equal(await page.locator('#source-body .source-line').count(),
      await page.evaluate(()=>LLAMA_SOURCES.llama_stacked.lines));
    await page.locator('#source-card [data-window-close]').click();
    await page.locator('a[href="startup_llama_device_kernels.html"]').first().click();
    assert.ok(page.url().endsWith('startup_llama_device_kernels.html'));
    checks.push(`${focused.files.length} model/backend file links open their exact source entries offline; package inputs, full StackedLinear source and companion navigation pass.`);
    await page.setViewportSize({width:390,height:844});
    for(const name of ['build_startup','startup_packages','startup_kernels_attention','startup_kernels_linalg','startup_llama_kernels','startup_llama_device_kernels']){
      await page.goto(uri(name));await fit(page);
      if(name==='build_startup'){
        await page.locator('[data-actor="P1"] .startup-detail').click();
        assert.ok(await page.locator('#q7 .section-body').isVisible());
      }
    }
    await page.goto(uri('startup_llama_kernels','#qkv'));
    await page.locator('#qkv [data-source="llama_stacked"]').first().click();
    await page.locator('#source-body .source-line.target').waitFor({state:'visible'});
    await fit(page);
    await page.locator('#source-card [data-window-close]').click();
    checks.push('Both focused kernel pages, their scrollable tables and a mobile source card fit 390px.');
    checks.push('Startup/package/attention/matmul guides fit a 390px viewport; mobile actor details open P1.');
    await page.goto(uri('build_startup'));
    await page.emulateMedia({media:'print'});
    assert.ok(await page.locator('#q6 .section-body').isVisible());
    assert.ok(await page.locator('#event-transcript').isVisible());
    await page.emulateMedia({media:'screen'});
    const plain=await browser.newContext({offline:true,javaScriptEnabled:false,viewport:{width:390,height:844}});
    const nojs=await plain.newPage();
    for(const name of ['build_startup','startup_packages','startup_kernels_linalg','startup_llama_kernels','startup_llama_device_kernels']){
      await nojs.goto(uri(name));await fit(nojs);
    }
    await nojs.goto(uri('startup_llama_kernels','#cache'));
    assert.ok(await nojs.locator('#cache').isVisible());
    await nojs.emulateMedia({media:'print'});
    assert.ok(await nojs.locator('#qkv').isVisible());
    assert.ok(await nojs.locator('#cache').isVisible());
    await fit(nojs);
    await nojs.emulateMedia({media:'screen'});
    checks.push('Focused stage chains, ASCII diagrams and source tables remain readable without JavaScript and in print.');
    await nojs.goto(uri('build_startup'));
    await nojs.locator('#q6 summary').click();
    assert.ok(await nojs.locator('#q6 .section-body').isVisible());
    assert.equal(await nojs.locator('.tree-source').count(),12);
    checks.push('Print exposes explanations/transcript; native disclosures, package and kernel inventories remain readable without JavaScript.');
    await plain.close();
    await page.goto(uri('build_startup','#q7'));
    await page.setViewportSize({width:1440,height:1050});
    await page.screenshot({path:artifact('llama-startup-packages.png'),fullPage:false});
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    console.log(JSON.stringify({checks,errors,externalRequests:network},null,2));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
