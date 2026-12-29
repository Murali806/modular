/* Browser checks: file://, themes, deep links, routing and source viewer. */
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || '/local/mnt/workspace/MyTools/.codex/tmp/llama-kernel-playwright/node_modules/playwright');
const base = path.resolve(__dirname,'..');
const out = path.join(base,'link_htmls/minimax_m2_7');

(async()=>{
  const browser = await chromium.launch({headless:true});
  const context = await browser.newContext({viewport:{width:1440,height:1000}});
  const page = await context.newPage();
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  page.on('requestfailed',r=>errors.push(r.url()+': '+r.failure().errorText));
  for(const file of ['architecture.html','kernels/moe.html','kernels/moe_algo_py_mojo.html','kernels/moe_concept.html']){
    await page.goto(pathToFileURL(path.join(out,file)).href);
    assert.equal(await page.locator('h1').count(),1);
    for(const theme of ['dark','light','codex']){
      await page.selectOption('#theme',theme);
      assert.equal(await page.locator('html').getAttribute('data-theme'),theme);
    }
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,file);
  }
  await page.goto(pathToFileURL(path.join(out,'kernels/moe_concept.html')).href+'#moe-explorer');
  assert.equal(await page.locator('#moe-explorer').getAttribute('open'),'');
  assert.equal(await page.locator('.expert-dot').count(),256);
  for(let i=0;i<5;i++)await page.click('#demo-next');
  assert.equal(await page.locator('.expert-dot.selected').count(),8);
  assert(Math.abs(Number(await page.locator('#moe-demo').getAttribute('data-result'))-35.45454545454545)<1e-10);
  await page.check('#demo-bias');
  assert.match(await page.locator('#demo-watch').innerText(),/4.39/);
  assert.match(await page.locator('#demo-watch').innerText(),/1.000000/);
  assert.equal(await page.locator('.expert-dot.selected').allTextContents().then(a=>a.includes('3')),true);
  assert.equal(await page.locator('.expert-dot.selected').allTextContents().then(a=>a.includes('233')),false);
  for(const token of ['0','21','63']){
    await page.selectOption('#demo-token',token);
    assert.equal(await page.locator('.expert-dot.selected').count(),8);
    assert.match(await page.locator('#demo-watch').innerText(),/1.000000/);
  }
  await page.click('#demo-reset');await page.click('#demo-play');
  await page.waitForTimeout(1950);assert.equal(await page.locator('#moe-demo').getAttribute('data-step'),'1');
  await page.click('#demo-play');
  await page.selectOption('#demo-token','5');await page.uncheck('#demo-bias');
  for(const theme of ['dark','light','codex']){
    await page.selectOption('#theme',theme);
    await page.screenshot({path:path.join('/tmp',`minimax-moe-${theme}.png`),fullPage:false});
  }
  await page.setViewportSize({width:390,height:844});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,'mobile concept');
  await page.goto(pathToFileURL(path.join(out,'kernels/moe_algo_py_mojo.html')).href+'#launch-gate-up');
  assert.equal(await page.locator('#moe-enqueued-kernels').getAttribute('open'),'');
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,'mobile algo');
  await page.setViewportSize({width:1440,height:1000});
  const link=page.locator('a.source').first();
  const [popup] = await Promise.all([context.waitForEvent('page'),link.click()]);
  popup.on('pageerror',e=>errors.push(e.message));
  await popup.waitForSelector('.source-line.selected');
  assert.match(await popup.locator('#source-meta').innerText(),/SHA256/);
  assert((await popup.locator('.source-line').count())>100);
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({result:'PASS',offline:true,themes:3,expert_cells:256,selected:8,
    routing_and_combine:'PASS',responsive:'1440 and 390',source_popup:'PASS',browser_errors:errors},null,2));
  await browser.close();
})().catch(e=>{console.error(e);process.exit(1);});
