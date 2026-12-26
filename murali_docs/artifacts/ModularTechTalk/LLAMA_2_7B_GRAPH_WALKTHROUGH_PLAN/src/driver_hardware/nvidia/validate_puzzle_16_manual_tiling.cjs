/* CPU-only numerical and browser validation of the documentation animation. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {pathToFileURL, fileURLToPath} = require('node:url');
const M = require('./puzzle_16_manual_tiling_model.js');
const plan = path.resolve(__dirname, '../../..');
const output = path.join(plan, 'link_htmls/driver_hardware/nvidia');
const url = pathToFileURL(path.join(output, 'puzzle_16_manual_tiling.html')).href;
const provenance = JSON.parse(fs.readFileSync(path.join(__dirname, 'puzzle_16_sources/provenance.json'), 'utf8'));
const source = fs.readFileSync(path.join(__dirname, 'puzzle_16_sources/p16.mojo.txt'), 'utf8');
assert.equal(crypto.createHash('sha256').update(source).digest('hex'), provenance.source_sha256);

// Independent closed form: sum((9*r+k)*(18*k+2*c), k=0..n-1).
function reference(r, c, n = 9) {
  return 18*r*c*n + (162*r+2*c)*n*(n-1)/2 + 18*n*(n-1)*(2*n-1)/6;
}
assert.equal(M.PER_BLOCK, 70);
assert.equal(M.TOTAL, 630);
for (let r=0;r<9;r++) for (let c=0;c<9;c++) {
  assert.equal(M.A[r][c],9*r+c);
  assert.equal(M.B[r][c],18*r+2*c);
  assert.equal(M.C[r][c],reference(r,c));
}
assert.equal(M.C[0][0],3672);
assert.equal(M.C[8][8],61272);
let prior = null;
for (let frame=0;frame<M.TOTAL;frame++) {
  const s=M.snapshot(frame,frame%3,Math.floor(frame/3)%3);
  for (let r=0;r<3;r++) for (let c=0;c<3;c++) {
    assert.equal(s.accumulators[r][c],reference(s.row0+r,s.col0+c,s.completedK));
    assert.equal(s.partials.reduce((sum,p)=>sum+p[r][c],0),s.accumulators[r][c]);
    for (let t=0;t<3;t++) {
      const end=Math.max(t*3,Math.min(s.completedK,t*3+3));
      assert.equal(s.partials[t][r][c],reference(s.row0+r,s.col0+c,end)-reference(s.row0+r,s.col0+c,t*3));
    }
    for (const [data,matrix] of [[s.sharedA,M.A],[s.sharedB,M.B]]) {
      const x=data[r][c];
      if (x.state==='empty') assert.equal(x.value,null);
      else assert.equal(x.value,matrix[x.row][x.col]);
    }
  }
  assert.equal(s.output.flat().filter(v=>v!==null).length,s.totalStores);
  for(let r=0;r<9;r++)for(let c=0;c<9;c++)if(s.output[r][c]!==null)assert.equal(s.output[r][c],reference(r,c));
  for(const term of s.terms) assert.equal(term.running,reference(s.row,s.col,term.k+1));
  if(prior && prior.block===s.block) {
    if(s.phase!=='add')assert.deepEqual(s.accumulators,prior.accumulators);
    assert.equal(s.loads-prior.loads,s.phase==='load'?2:0);
    assert.equal(s.stored-prior.stored,s.phase==='store'?1:0);
  }
  prior=s;
}
const overwritten=M.snapshot(21);
assert.equal(overwritten.sharedA[0][0].value,3);
assert.equal(overwritten.sharedA[0][0].state,'current');
assert.equal(overwritten.sharedA[0][1].value,1);
assert.equal(overwritten.sharedA[0][1].state,'old');
assert.equal(overwritten.selectedAcc,90);
assert.equal(M.snapshot(20).selectedAcc,90);
assert.equal(M.snapshot(40).selectedAcc,990);
assert.equal(M.snapshot(60).selectedAcc,3672);
assert.equal(M.snapshot(60).output[0][0],null);
assert.equal(M.snapshot(61).output[0][0],3672);
assert.equal(M.snapshot(629).totalLoads,486);
assert.equal(M.snapshot(629).totalStores,81);
console.log('PASS: all 630 states, 81 answers, partial sums, exact inputs, retained accumulators, stale shared slots, read/store counts and pinned source hash.');

if(process.argv.includes('--math-only'))process.exit(0);
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
async function step(page,value) {
  await page.locator('#step-range').evaluate((n,v)=>{n.value=v;n.dispatchEvent(new Event('input',{bubbles:true}));},String(value));
}
(async()=>{
  const browser=await chromium.launch({headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1100}});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    await page.clock.install();
    await page.goto(url);
    const imported=JSON.parse(await page.locator('#puzzle-reference').textContent());
    assert.deepEqual(imported.A,M.A);assert.deepEqual(imported.B,M.B);assert.deepEqual(imported.C,M.C);
    assert.equal(await page.locator('#manual-code').textContent(),source.split('\n').slice(107,161).join('\n')+'\n');
    assert(await page.locator('#player-controls').isVisible());
    assert.equal(await page.locator('#manual-solution').getAttribute('open'),null);
    assert.equal(await page.locator('#tiling-animation').getAttribute('data-frame'),'0');
    await page.locator('#motion').uncheck();
    await page.locator('#step-next').click();
    assert.equal(await page.locator('#shared-a [data-row="0"][data-col="0"]').textContent(),'0');
    assert.match(await page.locator('#stage-description').innerText(),/A\[0,0\]=0/);
    await step(page,10);assert.equal(await page.locator('#tiling-animation').getAttribute('data-phase'),'ready');
    assert.equal(await page.locator('#shared-a td[data-state="current"]').count(),9);
    // Every thread's operands and private sum must follow its own output cell.
    const pretty = n=>n.toLocaleString('en-US');
    for(const start of [0,6]) {
      await page.selectOption('#output-row',String(start));
      await page.selectOption('#output-col',String(start));
      for(let tile=0;tile<3;tile++)for(let k=0;k<3;k++)for(let phase=0;phase<3;phase++) {
        await step(page,11+tile*20+k*3+phase);
        const cards=await page.locator('#products button').evaluateAll(nodes=>nodes.map(n=>({
          address:n.querySelector('.thread-address').textContent,
          output:n.querySelector('.thread-output').textContent,
          factors:n.querySelector('.thread-factors').textContent,
          sum:n.querySelector('.thread-sum').textContent
        })));
        for(let r=0;r<3;r++)for(let c=0;c<3;c++) {
          const i=r*3+c, row=start+r, col=start+c, globalK=tile*3+k;
          const a=9*row+globalK, b=18*globalK+2*col, product=a*b;
          const before=reference(row,col,globalK), after=reference(row,col,globalK+1);
          assert.equal(cards[i].address,`A[${r},${k}] × B[${k},${c}]`);
          assert.equal(cards[i].output,`C[${row},${col}] · pending`);
          assert.equal(cards[i].factors,`${a} × ${b}${phase?` = ${pretty(product)}`:''}`);
          assert.equal(cards[i].sum,phase===2?`acc: ${pretty(before)} + ${pretty(product)} = ${pretty(after)}`:`acc stays ${pretty(before)}`);
        }
      }
    }
    await page.locator('#restart').click();
    await page.locator('#start-multiplying').click();
    assert.equal(await page.locator('#step-number').innerText(),'12 / 70');
    await page.locator('[data-thread-row="1"][data-thread-col="1"]').click();
    assert.equal(await page.locator('#output-row').inputValue(),'1');
    assert.equal(await page.locator('#output-col').inputValue(),'1');
    assert.match(await page.locator('#selected-a-row').innerText(),/\[9, 10, 11\]/);
    assert.match(await page.locator('#selected-b-col').innerText(),/\[2, 20, 38\]/);
    assert.match(await page.locator('#tile-dot-product').innerText(),/9×2 \+ 10×20 \+ 11×38 = 636/);
    assert.equal(await page.locator('#shared-a td.thread-route-cell').count(),3);
    assert.equal(await page.locator('#shared-b td.thread-route-cell').count(),3);
    await page.locator('[data-inner-k="1"]').click();
    assert.equal(await page.locator('#step-range').inputValue(),'14');
    assert.equal(await page.locator('#thread-loop tr[aria-current="step"]').getAttribute('data-loop-k'),'1');
    assert.match(await page.locator('#acc-equation').innerText(),/acc = 18/);
    await page.locator('#step-next').click();
    assert.match(await page.locator('#acc-equation').innerText(),/10 × 20 = 200; acc still 18/);
    await page.locator('#step-next').click();
    assert.match(await page.locator('#acc-equation').innerText(),/18 \+ 200 = 218/);
    await page.locator('[data-inner-k="2"]').click();
    assert.equal(await page.locator('#thread-loop tr[aria-current="step"]').getAttribute('data-loop-k'),'2');
    await step(page,19);assert.match(await page.locator('#acc-equation').innerText(),/218 \+ 418 = 636/);
    await step(page,31);
    assert.match(await page.locator('#thread-route').innerText(),/Carried in 636/);
    assert.equal(await page.locator('#thread-loop [data-loop-k="0"] .loop-pair').innerText(),'12 × 56');
    await page.locator('[data-thread-row="1"][data-thread-col="1"]').focus();
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.locator('#output-col').inputValue(),'2');
    assert.equal(await page.locator('#step-range').inputValue(),'31');
    console.log('PASS: all nine thread calculations across all k positions and tiles in two different output blocks; compact loop, thread selection, keyboard, step-12/k jumps and retained sums.');
    await page.locator('#restart').click();
    // Reproduce the reported 18-versus-90 confusion without changing the maths.
    await step(page,16);
    assert.match(await page.locator('#cell-title').innerText(),/private running sum/);
    assert.match(await page.locator('#acc-equation').innerText(),/Running acc: 0 \+ 18 = 18/);
    assert.match(await page.locator('#output-status').innerText(),/C\[0,0\] has not been written · 2\/9/);
    assert.equal(await page.locator('#global-c [data-output-row="0"][data-output-col="0"]').textContent(),'·');
    assert.match(await page.locator('#tile-dot-product').innerText(),/Tile 0 only · preview after all 3 terms/);
    assert.match(await page.locator('#tile-dot-product').innerText(),/0×0 \+ 1×18 \+ 2×36 = 90/);
    assert.match(await page.locator('.answer-reference').innerText(),/90 \+ 900 \+ 2,682 = 3,672/);
    await step(page,18);
    assert.equal(await page.locator('#product-value').innerText(),'product · 72');
    assert.match(await page.locator('#acc-equation').innerText(),/Product: 2 × 36 = 72; acc still 18/);
    await step(page,19);
    assert.match(await page.locator('#acc-equation').innerText(),/Running acc: 18 \+ 72 = 90/);
    assert.match(await page.locator('#tile-dot-product').innerText(),/complete contribution \(3\/3 terms\)/);
    assert.match(await page.locator('#output-status').innerText(),/has not been written · 3\/9/);
    await step(page,60);
    assert.match(await page.locator('#output-status').innerText(),/has not been written · 9\/9.*ready to store/);
    assert.match(await page.locator('#selected-contributions').innerText(),/Final acc for C\[0,0\].*waiting to store/);
    await step(page,61);
    assert.match(await page.locator('#output-status').innerText(),/Stored C\[0,0\] = 3,672/);
    assert.equal(await page.locator('[data-thread-row="0"][data-thread-col="0"] .thread-output').innerText(),'C[0,0] · stored');
    await page.locator('[data-thread-row="1"][data-thread-col="1"]').click();
    assert.match(await page.locator('#output-status').innerText(),/C\[1,1\] has not been written/);
    assert.equal(await page.locator('#acc-equation').innerText(),`Final acc = ${pretty(reference(1,1))} · waiting to store`);
    await step(page,65);
    assert.match(await page.locator('#output-status').innerText(),/Stored C\[1,1\] = 9,738/);
    console.log('PASS: 18 is labelled as a partial sum, 90 as the first-tile contribution, and 3672 as the full result; C is only labelled stored after that thread writes it.');
    await page.locator('#restart').click();
    await step(page,12);assert.match(await page.locator('#acc-equation').innerText(),/acc still 0/);
    await step(page,19);assert.match(await page.locator('#acc-equation').innerText(),/18 \+ 72 = 90/);
    await step(page,21);assert.equal(await page.locator('#shared-a td[data-state="old"]').count(),8);
    assert.match(await page.locator('#acc-equation').innerText(),/90/);
    await step(page,60);assert.equal(await page.locator('#global-c [data-output-row="0"][data-output-col="0"]').textContent(),'·');
    await step(page,61);assert.equal(await page.locator('#global-c [data-output-row="0"][data-output-col="0"]').textContent(),'3672');
    await step(page,69);assert.match(await page.locator('#selected-contributions').innerText(),/90 \+ 900 \+ 2,682 = 3,672/);
    await page.selectOption('#output-row','8');await page.selectOption('#output-col','8');
    await step(page,69);assert.match(await page.locator('#acc-equation').innerText(),/61,272/);
    await page.locator('#finish').click();
    const displayed=await page.locator('#global-c button').allTextContents();
    assert.deepEqual(displayed.map(Number),M.C.flat());
    await page.locator('#restart').click();
    await page.selectOption('#play-speed','350');
    await page.locator('#play-block').click();
    await page.clock.runFor(350*70);
    assert.equal(await page.locator('#tiling-animation').getAttribute('data-frame'),'69');
    assert.equal(await page.locator('#play-block').getAttribute('aria-pressed'),'false');
    await page.locator('#play-all').click();
    await page.clock.runFor(350*630);
    assert.equal(await page.locator('#tiling-animation').getAttribute('data-frame'),'629');
    assert.equal(await page.locator('#play-all').getAttribute('aria-pressed'),'false');
    console.log('PASS: browser played all nine blocks through all 630 teaching states.');
    await page.locator('#restart').click();
    await page.locator('#play-block').click();await page.clock.runFor(350);
    await page.locator('#play-block').click();const paused=await page.locator('#tiling-animation').getAttribute('data-frame');
    await page.clock.runFor(3500);assert.equal(await page.locator('#tiling-animation').getAttribute('data-frame'),paused);
    // Timer checks are complete. Let browser layout/observer callbacks run normally.
    await page.clock.resume();
    await page.locator('#step-range').focus();await page.keyboard.press('End');
    assert.equal(await page.locator('#step-range').inputValue(),'69');
    await page.locator('#global-c [data-output-row="0"][data-output-col="0"]').focus();
    await page.keyboard.press('ArrowRight');assert.equal(await page.locator('#output-col').inputValue(),'1');
    await page.locator('#shared-workbench').evaluate(n=>n.scrollIntoView({block:'start'}));
    await page.waitForFunction(()=>!document.getElementById('floating-player').hidden, null, {timeout:5000});
    await page.locator('#floating-back').click();
    assert.equal(await page.locator('#step-range').inputValue(),'68');
    const screenshotDir=process.env.PUZZLE16_SCREENSHOTS;
    if(screenshotDir)fs.mkdirSync(screenshotDir,{recursive:true});
    for(const theme of ['dark','light','codex']) {
      await page.setViewportSize({width:1440,height:1100});
      await page.selectOption('#theme-select',theme);
      assert.equal(await page.locator('html').getAttribute('data-theme'),theme);
      await step(page,39);await page.locator('#shared-workbench').scrollIntoViewIfNeeded();
      if(screenshotDir)await page.screenshot({path:path.join(screenshotDir,`puzzle16-${theme}.png`)});
      for(const width of [1440,390,320]) {
        await page.setViewportSize({width,height:950});
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`${theme} overflow at ${width}`);
      }
    }
    await page.setViewportSize({width:390,height:844});
    await page.locator('#thread-calculation').evaluate(n=>n.scrollIntoView({block:'start'}));
    if(screenshotDir)await page.screenshot({path:path.join(screenshotDir,'puzzle16-mobile.png')});
    await page.setViewportSize({width:1440,height:1100});
    await page.locator('#restart').click();
    await page.locator('#play-block').click();
    await page.locator('#manual-solution').evaluate(n=>{n.open=true;n.scrollIntoView({block:'start'});});
    await page.waitForFunction(()=>document.getElementById('play-block').getAttribute('aria-pressed')==='false', null, {timeout:5000});
    await page.goto(url+'#manual-solution');
    assert.equal(await page.locator('#manual-solution').getAttribute('open'),'');
    const ids=await page.locator('[id]').evaluateAll(nodes=>nodes.map(n=>n.id));
    assert.equal(new Set(ids).size,ids.length,'duplicate IDs');
    const links=await page.locator('a[href],script[src],link[href]').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('href')||n.getAttribute('src')));
    for(const href of links) {
      const target=new URL(href,url);
      if(target.protocol==='file:')assert(fs.existsSync(fileURLToPath(target)),`missing local target ${href}`);
      if(href.startsWith('#'))assert(ids.includes(decodeURIComponent(href.slice(1))),`missing fragment ${href}`);
    }
    const reduced=await browser.newPage({reducedMotion:'reduce'});await reduced.goto(url);
    assert.equal(await reduced.locator('#motion').isChecked(),false);
    const plain=await browser.newPage({javaScriptEnabled:false});await plain.goto(url);
    assert.equal(await plain.locator('#global-a td').count(),81);
    await plain.locator('#complete-result>summary').click();
    assert.equal(await plain.locator('#complete-c td').last().textContent(),'61272');
    await plain.locator('#manual-solution>summary').click();assert(await plain.locator('#manual-code').isVisible());
    assert.deepEqual(errors,[]);
    console.log(`PASS: Chromium ${browser.version()}, exact source text, all-block playback, play/pause/seek, keyboard, floating controls, 3 themes, 320/390-pixel layouts, links, reduced motion, no-JS and no browser errors.`);
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exit(1);});
