const fs=require('fs'),path=require('path'),assert=require('assert');
const {chromium}=require('playwright');
const base=path.resolve(__dirname,'..'), out=path.join(base,'link_htmls/minimax_m2_7');
const screenshots=process.env.DEEP_DOCS_SCREENSHOTS || process.env.TMPDIR || require('os').tmpdir();
const inventory=JSON.parse(fs.readFileSync(path.join(out,'full_call_stack_inventory.json')));
const routines=JSON.parse(fs.readFileSync(path.join(base,'src/full_call_stack_routines.json')));
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const errors=[],report=[];
 const context=await browser.newContext({viewport:{width:1440,height:1000}});
 const page=await context.newPage();page.on('pageerror',e=>errors.push(String(e)));
 for(const name of ['full_call_stack.html','kernel_math_py_mojo.html']){
  if(!fs.existsSync(path.join(out,name)))continue;
  await page.goto('file://'+path.join(out,name));await page.waitForLoadState('load');
  const ids=await page.locator('[id]').evaluateAll(es=>es.map(e=>e.id));assert.equal(ids.length,new Set(ids).size,'duplicate IDs');
  const links=await page.locator('a[href]').evaluateAll(es=>es.map(e=>e.getAttribute('href')));
  for(const href of links){if(/^(https?:|#)/.test(href))continue;const file=decodeURIComponent(href.split(/[?#]/)[0]);if(file==='kernel_math_py_mojo.html'&&!fs.existsSync(path.join(out,file)))continue;assert(fs.existsSync(path.resolve(out,file)),`missing ${href}`);}
  await page.selectOption('#theme','light');assert.equal(await page.locator('html').getAttribute('data-theme'),'light');
  await page.selectOption('#theme','codex');await page.selectOption('#theme','dark');
  if(name==='full_call_stack.html'){
   assert.equal(await page.locator('.call-tree').count(),1);
   assert.equal(await page.locator('.call').count(),inventory.length);
   assert(inventory.length>=5000,'expanded source/control flow is missing');
   const maxDepth=Math.max(...inventory.map(n=>n.depth));assert(maxDepth>=15,'deep callee nesting is missing');
   for(const id of ['startup','trace','compile','initialization','request','gpu','return'])assert.equal(await page.locator('#'+id).count(),1,`missing lifecycle ${id}`);
   assert(routines.length>=130);
   for(const routine of routines){
    const entry=page.locator('#'+routine.id);
    assert.equal(await entry.count(),1,`missing routine ${routine.id}`);
    assert(await entry.locator(':scope > .call > a.source').count(),`missing source for ${routine.id}`);
    assert(await entry.locator(':scope > details.comment').count(),`missing watch for ${routine.id}`);
   }
   for(const selectedTheme of ['light','codex','dark']){
    await page.selectOption('#theme',selectedTheme);
    const colours=await page.evaluate(()=>{
     const levels=new Map();
     for(const li of document.querySelectorAll('.call-tree li')){
      const depth=Number(li.style.getPropertyValue('--depth'));
      if(depth>0&&!levels.has(depth))levels.set(depth,getComputedStyle(li,'::before').borderTopColor);
     }
     return [...levels.values()];
    });
    assert.equal(colours.length,maxDepth);assert.equal(new Set(colours).size,maxDepth,`repeated depth colour: ${selectedTheme}`);
    assert(colours.every(c=>c!=='rgba(0, 0, 0, 0)'),`invisible connector: ${selectedTheme}`);
   }
   await page.selectOption('#jump','gpu');assert.equal(await page.evaluate(()=>location.hash),'#gpu');
   const comment=page.locator('#gpu-gemm > details.comment').first();await comment.locator('summary').click();assert(await comment.evaluate(e=>e.open));
   await page.fill('#find','constant_external');await page.click('#find-next');assert.equal(await page.locator('.selected-find').count(),1);
   await page.click('#close-notes');assert.equal(await page.locator('details.comment[open]').count(),0);
  }else{
   assert((await page.locator('.math-section').count())>=15);
   for(const a of await page.locator('[data-animation]').all()){
    const before=await a.locator('.anim-stage').textContent();
    await a.locator('[data-next]').click();assert.notEqual(await a.locator('.anim-stage').textContent(),before);
    await a.locator('[data-prev]').click();assert.equal(await a.locator('.anim-stage').textContent(),before);
   }
   const first=page.locator('[data-animation]').first();
   await first.locator('[data-play]').click();assert.equal(await first.locator('[data-play]').textContent(),'Pause');
   await first.locator('[data-play]').click();assert.equal(await first.locator('[data-play]').textContent(),'Play');
  }
  if(name==='full_call_stack.html'){
   await page.evaluate(()=>{
    for(const id of ['object-modules','compiler-accessors','gpu-gemm-pipeline-detail','r-gemm-device','r-attention-kernel']){
     document.querySelectorAll('#'+id+' > details.comment').forEach(d=>d.open=true);
    }
   });
  }
  for(const width of [1440,820,390]){
   await page.setViewportSize({width,height:1000});await page.waitForTimeout(60);
   const extent=await page.evaluate(()=>({w:innerWidth,sw:document.documentElement.scrollWidth}));
   assert(extent.sw<=extent.w+2,`page overflow ${name}@${width}: ${JSON.stringify(extent)}`);
   if(name==='full_call_stack.html'){
    const clipped=await page.locator('details.comment[open]').evaluateAll(es=>es.filter(e=>{
     const r=e.getBoundingClientRect();return r.left<0||r.right>innerWidth+1;
    }).map(e=>e.parentElement.id));
    assert.deepEqual(clipped,[],`open comments overflow at ${width}: ${clipped}`);
    if(width===1440||width===390){
     await page.locator('#gpu-gemm-pipeline-detail > .call').evaluate(e=>e.scrollIntoView({block:'start'}));
     await page.screenshot({path:path.join(screenshots,`full_call_stack.deep.${width}.png`)});
    }
   }
  }
  if(name==='full_call_stack.html'){
   await page.setViewportSize({width:1440,height:1000});
   await page.locator('#r-attention-kernel > .call').evaluate(e=>e.scrollIntoView({block:'start'}));
   await page.screenshot({path:path.join(screenshots,'full_call_stack.attention.png')});
   await page.click('#close-notes');
   report.push(`${inventory.length} connected entries, ${routines.length} routine watches, distinct depth colours in all themes and open deep comments passed`);
  }
  await page.setViewportSize({width:1440,height:1000});await page.evaluate(()=>scrollTo(0,0));
  await page.screenshot({path:path.join(screenshots,name+'.png')});
  report.push(`${name}: IDs, local links, themes, navigation, widths1440/820/390 passed`);
 }
 await page.goto('file://'+path.join(out,'architecture.html'));
 for(const name of ['full_call_stack.html','kernel_math_py_mojo.html'])assert.equal(await page.locator(`nav[aria-label="Deep MiniMax walkthroughs"] a[href="${name}"]`).count(),1);
 report.push('Architecture links to both deep readers passed');
 const manifest=JSON.parse(fs.readFileSync(path.join(base,'evidence/deep_source_manifest.json')));
 const sourceLinks=JSON.parse(fs.readFileSync(path.join(base,'evidence/deep_source_links.json')));
 const sourceLines=new Map();
 for(const link of sourceLinks){
  if(!sourceLines.has(link.alias)){
   const raw=fs.readFileSync(path.join(out,'deep_sources',link.alias+'.js'),'utf8');
   sourceLines.set(link.alias,JSON.parse(raw.slice('window.DEEP_SOURCE_TEXT = '.length).trim().slice(0,-1)).split('\n'));
  }
  assert(sourceLines.get(link.alias)[link.line-1].includes(link.needle),`bad source anchor ${link.alias}:${link.line}`);assert(manifest[link.alias]);
 }
 const link=sourceLinks.find(x=>x.needle==='def rope_fn');assert(link);
 await page.goto(`file://${out}/deep_sources.html?file=${link.alias}&line=${link.line}#L${link.line}`);await page.waitForFunction(()=>window.DEEP_SOURCE_TEXT);assert((await page.locator('#L'+link.line).textContent()).includes('rope_fn'));
 assert.equal(errors.length,0,errors.join('\n'));report.push(`${sourceLinks.length} exact source anchors and offline source viewer passed; no JS exceptions`);
 await browser.close();console.log(report.join('\n'));
})().catch(e=>{console.error(e);process.exit(1);});
