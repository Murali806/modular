const fs=require('fs'),path=require('path'),assert=require('assert');
const {chromium}=require('playwright');
const base=path.resolve(__dirname,'..'), out=path.join(base,'link_htmls/minimax_m2_7');
const screenshots=process.env.DEEP_DOCS_SCREENSHOTS || process.env.TMPDIR || require('os').tmpdir();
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
   assert((await page.locator('.call').count())>=500);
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
  for(const width of [1440,820,390]){await page.setViewportSize({width,height:1000});await page.waitForTimeout(60);const extent=await page.evaluate(()=>({w:innerWidth,sw:document.documentElement.scrollWidth}));assert(extent.sw<=extent.w+2,`page overflow ${name}@${width}: ${JSON.stringify(extent)}`);}
  await page.setViewportSize({width:1440,height:1000});await page.evaluate(()=>scrollTo(0,0));
  await page.screenshot({path:path.join(screenshots,name+'.png')});
  report.push(`${name}: IDs, local links, themes, navigation, widths1440/820/390 passed`);
 }
 await page.goto('file://'+path.join(out,'architecture.html'));
 for(const name of ['full_call_stack.html','kernel_math_py_mojo.html'])assert.equal(await page.locator(`nav[aria-label="Deep MiniMax walkthroughs"] a[href="${name}"]`).count(),1);
 report.push('Architecture links to both deep readers passed');
 const manifest=JSON.parse(fs.readFileSync(path.join(base,'evidence/deep_source_manifest.json')));
 const sourceLinks=JSON.parse(fs.readFileSync(path.join(base,'evidence/deep_source_links.json')));
 for(const link of sourceLinks){const raw=fs.readFileSync(path.join(out,'deep_sources',link.alias+'.js'),'utf8');const text=JSON.parse(raw.slice('window.DEEP_SOURCE_TEXT = '.length).trim().slice(0,-1));assert(text.split('\n')[link.line-1].includes(link.needle),`bad source anchor ${link.alias}:${link.line}`);assert(manifest[link.alias]);}
 const link=sourceLinks.find(x=>x.needle==='def rope_fn');assert(link);
 await page.goto(`file://${out}/deep_sources.html?file=${link.alias}&line=${link.line}#L${link.line}`);await page.waitForFunction(()=>window.DEEP_SOURCE_TEXT);assert((await page.locator('#L'+link.line).textContent()).includes('rope_fn'));
 assert.equal(errors.length,0,errors.join('\n'));report.push(`${sourceLinks.length} exact source anchors and offline source viewer passed; no JS exceptions`);
 await browser.close();console.log(report.join('\n'));
})().catch(e=>{console.error(e);process.exit(1);});
