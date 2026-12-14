/* Exercise the nested kernel readers in actual offline file:// mode. */
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url'),{chromium}=require('playwright');
const out=path.resolve(__dirname,'../../link_htmls/llama_2_7b');
const manifest=JSON.parse(fs.readFileSync(path.join(out,'kernels/coverage.json'),'utf8'));
const url=name=>{const [file,fragment]=name.split('#');return pathToFileURL(path.join(out,file)).href+(fragment?'#'+fragment:'');};
const artifacts=process.env.LLAMA_KERNEL_ARTIFACT_DIR||'/tmp';
const errors=[],network=[],results=[];
const shape=(s,route)=>s.replaceAll('{T}',route==='prefill'?'512':'1').replaceAll('{S}',route==='prefill'?'512':'513').replaceAll('{C}',route==='prefill'?'0':'512');
async function fit(page){
  const size=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth}));
  assert.ok(size.scroll<=size.width+1,JSON.stringify({url:page.url(),...size}));
}
async function checkEmbedding(page,nojs){
  await page.emulateMedia({media:'screen'});
  await page.goto(url('kernels/embedding.html'));await fit(page);
  assert.equal(await page.locator('#kernel-trace,#kernel-data').count(),0);
  assert.equal(await page.evaluate(()=>typeof window.KernelTrace),'undefined');
  assert.equal(await page.locator('#implementation > details').first().getAttribute('id'),'embedding-call-stack');
  assert.equal(await page.locator('#implementation > .kernel-step').count(),5);
  const tree=fs.readFileSync(path.join(__dirname,'embedding_call_stack.md'),'utf8').match(/```text\n([\s\S]*?)\n```/)[1];
  const expected=tree.replace(/\[\[([0-9.]+)\]\]/g,'[$1]')+'\n';
  assert.equal(await page.locator('#embedding-call-stack-body pre code').textContent(),expected);
  const targets=await page.locator('#embedding-call-stack-body a[href^="embedding.html#"]').evaluateAll(nodes=>[...new Set(nodes.map(n=>new URL(n.href).hash))]);
  assert.equal(targets.length,15);
  for(const hash of targets){
    await page.locator('#implementation details:not(#embedding-call-stack)').evaluateAll(nodes=>nodes.forEach(n=>n.open=false));
    await page.locator(`#embedding-call-stack-body a[href="embedding.html${hash}"]`).first().click();
    assert.ok(await page.locator(hash).isVisible(),hash);
    assert.ok(await page.locator(hash).evaluate(n=>{
      for(let p=n;p;p=p.parentElement)if(p.tagName==='DETAILS'&&!p.open)return false;
      return true;
    }),hash);
  }
  const standalone=await page.context().newPage();
  await standalone.goto(url('kernels/embedding_call_stack.html'));
  assert.equal(await page.locator('#embedding-call-stack-body').innerHTML(),await standalone.locator('#embedding-call-stack-body').innerHTML());
  assert.equal(await standalone.locator('#embedding-call-stack-body a[data-source]').count(),371);
  await standalone.close();
  const sourceLinks=page.locator('#embedding-call-stack-body a[data-source]');
  const sourceTargets=await sourceLinks.evaluateAll(nodes=>nodes.map(n=>{
    const q=new URL(n.href).searchParams;
    return {file:q.get('file'),line:q.get('line'),dataset:{file:n.dataset.source,line:n.dataset.line},title:n.title};
  }));
  assert.equal(sourceTargets.length,371);
  const styles=await page.locator('#embedding-call-stack-body a').evaluateAll(nodes=>nodes.map(n=>{
    const s=getComputedStyle(n);return {color:s.color,weight:s.fontWeight};
  }));
  assert.ok(styles.every(s=>s.color==='rgb(6, 69, 173)'&&s.weight==='700'));
  for(const [text,file,line] of [
    ['B · PYTHON STARTUP: TextGenerationPipeline.__init__','pipeline','208'],
    ['Graph.add_weight(weight, force_initial_weight_on_host=True)','graph','1619'],
    ['JitCompileKernels::compileMojoToBinary','jit','530'],
    ['Model::setup → initFn->invoke','mef','185'],
    ['ctx.enqueue_function(kernel,...)','llama_device_context','5076'],
  ]){
    const root=sourceLinks.filter({hasText:text}).first();
    assert.equal(await root.getAttribute('data-source'),file);
    assert.equal(await root.getAttribute('data-line'),line);
  }
  const hoveredRoot=sourceLinks.filter({hasText:'TextGenerationPipeline.__init__'}).first();
  await hoveredRoot.hover();
  assert.deepEqual(await hoveredRoot.evaluate(n=>({color:getComputedStyle(n).color,weight:getComputedStyle(n).fontWeight})),
    {color:'rgb(6, 69, 173)',weight:'700'});
  for(let i=0;i<sourceTargets.length;i++){
    const target=sourceTargets[i];
    assert.deepEqual(target.dataset,{file:target.file,line:target.line});
    assert.ok(target.title.endsWith(':'+target.line));
    await sourceLinks.nth(i).click();
    await page.waitForFunction(t=>{
      const body=document.querySelector('#source-body');
      return body?.dataset.file===t.file&&body.querySelector('.target')?.dataset.line===t.line;
    },target);
    await page.locator('#source-card [data-window-close]').click();
  }
  const ids=await page.locator('[id]').evaluateAll(nodes=>nodes.map(n=>n.id));
  assert.equal(new Set(ids).size,ids.length);
  await page.goto(url('kernels/embedding.html#deep-call-tree'));
  assert.ok(await page.locator('#deep-call-tree').isVisible());
  assert.equal(await page.locator('#step-2').evaluate(n=>n.open),true);
  assert.equal(await page.locator('#embedding-gather-cell').evaluate(n=>n.open),true);
  const ref=page.locator('#gather-pipeline a[data-source="graph_gather"]').first();
  const line=await ref.getAttribute('data-line');
  await ref.click();
  await page.waitForFunction(line=>document.querySelector('#source-body .target')?.dataset.line===line,line);
  assert.equal(await page.locator('#source-body').getAttribute('data-file'),'graph_gather');
  await page.locator('#source-card [data-window-close]').click();
  await page.goto(url('kernels/embedding.html#embedding-graph'));
  assert.ok(await page.locator('#embedding-graph').isVisible());
  for(const width of [1440,768,390,320]){
    await page.setViewportSize({width,height:1000});await fit(page);
  }
  await page.setViewportSize({width:1440,height:1000});
  await page.goto(url('kernels/embedding.html#embedding-call-stack'));
  await page.screenshot({path:path.join(artifacts,'llama-embedding-combined.png')});
  await page.emulateMedia({media:'print'});
  assert.ok(await page.locator('#embedding-call-stack-body pre').isVisible());
  if(nojs){
    await nojs.goto(url('kernels/embedding.html'));
    await nojs.locator('#embedding-call-stack a[href="embedding_call_stack.html"]').click();
    let text='',count=0;
    for(let part=0;part<2;part++){
      text+=await nojs.locator('#embedding-call-stack-body pre code').textContent();
      const plainLinks=nojs.locator('#embedding-call-stack-body a[href*="sources.html?"]');
      count+=await plainLinks.count();
      assert.ok(await plainLinks.evaluateAll(nodes=>nodes.every(n=>{
        const s=getComputedStyle(n);return s.color==='rgb(6, 69, 173)'&&s.fontWeight==='700';
      })));
      await fit(nojs);
      if(!part)await nojs.locator('noscript a[href="embedding_call_stack_compile.html"]').click();
    }
    assert.equal(text,expected);
    assert.equal(count,371);
  }
  await page.emulateMedia({media:'screen'});
  results.push('Embedding 0.0 preserves the complete authored tree across shared content files; all 371 source links (192 parent nodes and 179 leaves) open the exact line, links are bold blue, all 15 section destinations open enclosing cells, and mobile/print/two-part no-JavaScript fallback pass.');
}
async function checkTokenizer(page,nojs){
  await page.emulateMedia({media:'screen'});
  await page.goto(url('kernels/tokenizer.html'));await page.waitForFunction(()=>window.KernelTrace);await fit(page);
  assert.equal(await page.locator('#tokenizer-call-stack .tokenizer-tree').count(),6);
  for(const [id,label,file,needle] of [
    ['startup','arch.tokenizer(...)','registry','tokenizer = arch.tokenizer('],
    ['request','TextTokenizer.new_context','kernel_tokenizer','async def new_context'],
    ['encode','TextTokenizer.encode','kernel_tokenizer','async def encode'],
    ['chat','_encode_chat_prompt','kernel_tokenizer','async def _encode_chat_prompt'],
    ['decode','DecodeStreamDetokenizer','kernel_detokenizer','class DecodeStreamDetokenizer']
  ]){
    await page.locator('#tokenizer-'+id).evaluate(el=>el.open=true);
    await page.locator('#tokenizer-'+id+' a[data-source]').filter({hasText:label}).first().click();
    await page.waitForFunction(()=>document.querySelector('#source-body .source-code'));
    assert.equal(await page.locator('#source-body').getAttribute('data-file'),file);
    assert.ok((await page.locator('#source-body .target').textContent()).includes(needle));
    await page.locator('#source-card [data-window-close]').click();
  }
  const keys=['pretrained','template','length','encoder','whitespace','eos','bound'];
  assert.equal(await page.locator('.tokenizer-example').count(),7);
  assert.equal(await page.locator('#tokenizer-startup .tokenizer-example-link').count(),7);
  for(const key of keys){
    const card=page.locator('#startup-'+key);
    await card.evaluate(el=>el.open=false);
    await page.locator('#tokenizer-startup .tokenizer-example-link[data-tokenizer-example="'+key+'"]').click();
    await page.waitForFunction(key=>document.getElementById('startup-'+key).open,key);
    assert.ok(await card.locator('.tokenizer-example-body').isVisible());
    const source=card.locator('a[data-source]').first(),file=await source.getAttribute('data-source'),line=await source.getAttribute('data-line');
    await source.click();await page.waitForFunction(()=>document.querySelector('#source-body .source-code'));
    assert.equal(await page.locator('#source-body').getAttribute('data-file'),file);
    assert.equal(await page.locator('#source-body .target').getAttribute('data-line'),line);
    await page.locator('#source-card [data-window-close]').click();await fit(page);
  }
  await page.goto(url('kernels/tokenizer.html#startup-encoder'));assert.equal(await page.locator('#startup-encoder').getAttribute('open'),'');
  assert.ok((await page.locator('#startup-pretrained').textContent()).includes('[1, 15043, 3186]'));
  assert.ok((await page.locator('#startup-template').textContent()).includes('[1, 1, ...]'));
  assert.ok((await page.locator('#startup-length').textContent()).includes('1000000000000000019884624838656'));
  await page.locator('#startup-length').evaluate(el=>el.open=true);
  await page.evaluate(()=>document.activeElement?.blur());
  await page.locator('#startup-length').screenshot({path:path.join(artifacts,'llama-tokenizer-length-desktop.png')});
  await page.setViewportSize({width:390,height:844});
  for(const key of keys){await page.locator('#startup-'+key).evaluate(el=>el.open=true);await fit(page);}
  await page.evaluate(()=>document.activeElement?.blur());
  await page.locator('#startup-pretrained').screenshot({path:path.join(artifacts,'llama-tokenizer-pretrained-mobile.png')});
  await nojs.goto(url('kernels/tokenizer.html'));await fit(nojs);
  assert.ok(await nojs.locator('#tokenizer-encode pre').isVisible());
  await nojs.locator('#tokenizer-chat summary').click();assert.ok(await nojs.locator('#tokenizer-chat pre').isVisible());
  await nojs.locator('#tokenizer-decode summary').click();assert.ok(await nojs.locator('#tokenizer-decode pre').isVisible());
  for(const key of keys){
    if(!await nojs.locator('#startup-'+key+' .tokenizer-example-body').isVisible())await nojs.locator('#startup-'+key+' summary').click();
    assert.ok(await nojs.locator('#startup-'+key+' .tokenizer-example-body').isVisible());await fit(nojs);
  }
  await page.emulateMedia({media:'print'});assert.ok(await page.locator('#tokenizer-decode pre').isVisible());
  await nojs.emulateMedia({media:'print'});assert.ok(await nojs.locator('#startup-encoder .tokenizer-example-body').isVisible());
  results.push('Tokenizer call trees and all seven startup explain links open exact source and examples; direct fragments, 390px, no-JavaScript and print preserve diagrams/tables.');
}
(async()=>{
  const browser=await chromium.launch({headless:true});
  try{
    const ctx=await browser.newContext({offline:true,viewport:{width:1440,height:1000}}),page=await ctx.newPage();
    page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    if(process.argv.includes('--embedding-only')){
      const plain=await browser.newContext({offline:true,javaScriptEnabled:false,viewport:{width:390,height:844}}),nojs=await plain.newPage();
      await checkEmbedding(page,nojs);
      assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
      const report={result:'PASS',pages:2,sectionTargets:15,results,errors,network,chromium:browser.version()};
      fs.writeFileSync(path.join(artifacts,'llama-embedding-combined-browser.json'),JSON.stringify(report,null,2)+'\n');
      console.log(JSON.stringify(report,null,2));return;
    }
    if(process.argv.includes('--tokenizer-only')){
      const plain=await browser.newContext({offline:true,javaScriptEnabled:false,viewport:{width:390,height:844}}),nojs=await plain.newPage();
      await checkTokenizer(page,nojs);
      assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
      const report={result:'PASS',pages:1,startupExamples:7,results,errors,network,chromium:browser.version()};
      fs.writeFileSync(path.join(artifacts,'llama-tokenizer-startup-browser.json'),JSON.stringify(report,null,2)+'\n');
      console.log(JSON.stringify(report,null,2));return;
    }
    await page.goto(url('startup_llama_kernels.html#stages'));
    assert.equal(await page.locator('[data-kernel-stage]').count(),13);
    for(const stage of manifest.stages){
      const row=page.locator(`[data-kernel-stage="${stage.id}"]`);
      assert.equal(await row.locator('a').first().getAttribute('href'),'kernels/stage_'+stage.id+'.html');
      assert.equal(await row.locator('[data-kernel-op]').count(),stage.operations.length);
      for(const [label,op]of stage.operations){
        assert.ok(await row.locator(`[data-kernel-op="${op}"]`).filter({hasText:label}).count());
      }
    }
    await page.locator('[data-kernel-stage="04_rope_store"] a').first().click();
    assert.ok(page.url().endsWith('kernels/stage_04_rope_store.html'));
    await page.locator('#operations a[href="rope_split_store.html"]').first().click();
    await page.waitForFunction(()=>window.KernelTrace);
    results.push('Every original stage row and operation is linked; actual parent → stage → implementation clicks work.');
    let states=0,sourceFiles=0;
    for(const [key,op]of Object.entries(manifest.operations)){
      if(key==='embedding'){
        const plain=await browser.newContext({offline:true,javaScriptEnabled:false,viewport:{width:390,height:844}});
        await checkEmbedding(page,await plain.newPage());await plain.close();sourceFiles++;continue;
      }
      await page.goto(url('kernels/'+op.page));await page.waitForFunction(()=>window.KernelTrace);await fit(page);
      const original=await page.locator('#kernel-data').textContent(),data=JSON.parse(original);
      assert.equal(data.events.length,op.steps.length);assert.equal(await page.locator('#implementation .kernel-step').count(),op.steps.length);
      for(const route of ['prefill','decode']){
        await page.selectOption('#kernel-route',route);
        for(let index=0;index<op.steps.length;index++){
          await page.locator('#kernel-seek').evaluate((el,value)=>{el.value=value;el.dispatchEvent(new Event('input',{bubbles:true}));},index);
          const state=await page.evaluate(()=>KernelTrace.snapshot());
          assert.equal(state.index,index);assert.equal(state.route,route);
          assert.equal(await page.locator('#kernel-work').textContent(),shape(data.events[index].work,route));
          assert.deepEqual(await page.locator('#kernel-inputs code').allTextContents(),data.inputs.map(i=>shape(i[1],route)));
          assert.equal(await page.locator('#kernel-result code').textContent(),shape(data.output[1],route));
          assert.equal(state.source.file,op.steps[index].alias);assert.equal(state.source.line,op.steps[index].line);
          assert.equal(await page.locator('#kernel-source [data-source]').getAttribute('data-line'),String(op.steps[index].line));states++;
        }
        await page.locator('#kernel-back').click();assert.equal((await page.evaluate(()=>KernelTrace.snapshot())).index,op.steps.length-2);
        await page.locator('#kernel-reset').click();assert.equal((await page.evaluate(()=>KernelTrace.snapshot())).index,0);
        await page.locator('#kernel-next').click();assert.equal((await page.evaluate(()=>KernelTrace.snapshot())).index,1);
      }
      // Actual source card, full file and nested-source explorer URL on every operation.
      await page.locator('#kernel-source [data-source]').click();
      await page.waitForFunction(()=>document.querySelector('#source-body .source-code'));
      assert.equal(await page.locator('#source-body .target').getAttribute('data-line'),String(op.steps[1].line));
      await page.locator('#source-body [data-source-all]').click();
      await page.waitForFunction(()=>document.querySelector('#source-body').dataset.sourceComplete==='true'&&document.querySelector('#source-body .source-code'));
      const lines=await page.locator('#source-body .source-line').count();
      const expected=await page.evaluate(alias=>LLAMA_SOURCES[alias].lines,op.steps[1].alias);assert.equal(lines,expected);
      const explorer=await page.locator('#source-body .source-actions a').getAttribute('href');
      assert.ok(explorer.startsWith(url('sources.html')+'?file='),explorer);sourceFiles++;
      await page.locator('#source-card [data-window-close]').click();
      await page.setViewportSize({width:390,height:844});await fit(page);
      await page.setViewportSize({width:1440,height:1000});
    }
    results.push(`${states} source states agree with displayed buffers/work and exact anchors across both geometries; ${sourceFiles} complete source files open correctly from nested pages.`);
    for(const stage of manifest.stages){
      await page.goto(url('kernels/stage_'+stage.id+'.html'));await fit(page);
      assert.equal(await page.locator('#operations li').count(),stage.operations.length);
      await page.setViewportSize({width:390,height:844});await fit(page);await page.setViewportSize({width:1440,height:1000});
    }
    for(const name of ['index','plan','read_mojo']){
      await page.goto(url('kernels/'+name+'.html'));await fit(page);
      await page.setViewportSize({width:390,height:844});await fit(page);await page.setViewportSize({width:1440,height:1000});
    }
    await page.goto(url('kernels/rope_split_store.html'));await page.waitForFunction(()=>window.KernelTrace);
    await page.locator('#kernel-trace').scrollIntoViewIfNeeded();
    await page.locator('#kernel-play').click();await page.waitForFunction(()=>KernelTrace.snapshot().index>=1);
    await page.locator('#kernel-play').click();const paused=(await page.evaluate(()=>KernelTrace.snapshot())).index;
    await page.waitForTimeout(1950);assert.equal((await page.evaluate(()=>KernelTrace.snapshot())).index,paused);
    await page.locator('#kernel-play').click();await page.waitForFunction(p=>KernelTrace.snapshot().index>p,paused);await page.locator('#kernel-play').click();
    await page.locator('#kernel-legend').click();assert.ok(await page.locator('#detail-card').isVisible());await page.keyboard.press('Escape');assert.ok(await page.locator('#detail-card').isHidden());
    await page.locator('#kernel-badge').hover();assert.ok(await page.locator('#detail-card').isVisible());
    await page.locator('#detail-card').hover();await page.waitForTimeout(350);assert.ok(await page.locator('#detail-card').isVisible());
    await page.mouse.move(1,1);await page.waitForTimeout(400);assert.ok(await page.locator('#detail-card').isHidden());
    await page.locator('#kernel-step-link').click();const target=await page.locator('#kernel-step-link').getAttribute('href');assert.equal(await page.locator(target).getAttribute('open'),'');
    await page.goto(url('kernels/rope_split_store.html#step-4'));assert.equal(await page.locator('#step-4').getAttribute('open'),'');
    await page.emulateMedia({reducedMotion:'reduce'});const beforeReduced=await page.evaluate(()=>KernelTrace.snapshot().index);await page.locator('#kernel-next').click();assert.equal((await page.evaluate(()=>KernelTrace.snapshot())).index,beforeReduced+1);
    await page.locator('#kernel-trace').scrollIntoViewIfNeeded();await page.screenshot({path:path.join(artifacts,'llama-kernel-rope.png')});
    await page.emulateMedia({media:'print'});assert.ok(await page.locator('#kernel-trace').isHidden());assert.ok(await page.locator('#step-4 .kernel-effect').isVisible());
    results.push('Play/Pause resumes deterministically; badge/card hover and dismissal, legend/Escape, source-step fragment, reduced motion, print and all mobile page widths pass.');
    const plain=await browser.newContext({offline:true,javaScriptEnabled:false,viewport:{width:390,height:844}}),nojs=await plain.newPage();
    await nojs.goto(url('kernels/rope_split_store.html'));await fit(nojs);
    await nojs.locator('#step-4 summary').click();assert.ok(await nojs.locator('#step-4 .kernel-effect').isVisible());
    assert.equal(await nojs.locator('#contract td').filter({hasText:'(512,12288)'}).count(),1);
    assert.ok(await nojs.locator('noscript').isVisible());
    await page.emulateMedia({media:'screen'});await page.goto(url('kernels/stage_05_attention.html'));
    await page.locator('.kernel-actions a').first().click();await page.waitForFunction(()=>window.LlamaMath);
    assert.equal(await page.evaluate(()=>LlamaMath.snapshot().stage),'qk');assert.equal(await page.evaluate(()=>LlamaMath.snapshot().pass),'prefill');
    const mathStages=await page.locator('#math-stage option').evaluateAll(options=>options.map(o=>o.value));assert.equal(mathStages.length,23);
    for(const pass of ['prefill','decode','next']){
      await page.selectOption('#math-pass',pass);
      for(const stage of mathStages){
        await page.selectOption('#math-stage',stage);
        const link=await page.locator('#math-kernel-link').getAttribute('href');
        assert.ok(link.startsWith('kernels/')&&!link.includes('undefined'),stage+': '+link);
        assert.ok(fs.existsSync(path.join(out,link)),stage+': '+link);
      }
    }
    results.push('Every mathematical block links an existing kernel guide across prefill and both decode passes (69 destinations).');
    results.push('No-JavaScript source/ASCII contract reading and linked actual-dimension prefill math work.');
    await checkTokenizer(page,nojs);
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);console.log(JSON.stringify({pages:44,states,sourceFiles,results,errors,network},null,2));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
