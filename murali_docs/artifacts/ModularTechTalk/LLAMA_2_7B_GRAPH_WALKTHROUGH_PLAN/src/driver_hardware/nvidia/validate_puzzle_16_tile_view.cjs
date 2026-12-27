/* Check the cooperative view against independent dot-product arithmetic. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const M = require('./puzzle_16_manual_tiling_model.js');
const plan = path.resolve(__dirname, '../../..');
const output = path.join(plan, 'link_htmls/driver_hardware/nvidia');
const url = pathToFileURL(path.join(output, 'puzzle_16_manual_tiling.html')).href;
const pretty = n => n.toLocaleString('en-US');
// Closed form, independent of the model's loops and grouped-frame mapping.
const reference = (r, c, n = 9) => 18*r*c*n + (162*r+2*c)*n*(n-1)/2 + 18*n*(n-1)*(2*n-1)/6;
const counts = [0,0,0,1,2,3,3,3,3,4,5,6,6,6,6,7,8,9,9,9];
assert.equal(M.tileEvents.length, 20);
for (let block = 0; block < 9; block++) {
  const row0 = Math.floor(block / 3) * 3, col0 = block % 3 * 3;
  let previous = null;
  for (let step = 0; step < 20; step++) {
    const s = M.tileSnapshot(block, step);
    assert.equal(s.completedK, counts[step]);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      assert.equal(s.accumulators[r][c], reference(row0+r, col0+c, counts[step]));
      assert.equal(s.carried[r][c], reference(row0+r, col0+c, s.tile*3));
      assert.equal(s.partials.reduce((sum, p) => sum + p[r][c], 0), s.accumulators[r][c]);
      if (step === 0) {
        assert.equal(s.sharedA[r][c].value, null);
        assert.equal(s.sharedB[r][c].value, null);
      } else {
        assert.equal(s.sharedA[r][c].value, 9*(row0+r)+s.tile*3+c);
        assert.equal(s.sharedB[r][c].value, 18*(s.tile*3+r)+2*(col0+c));
      }
    }
    assert.equal(s.output.flat().filter(x => x !== null).length, step === 19 ? 9 : 0);
    if (previous && s.phase !== 'compute') assert.deepEqual(s.accumulators, previous.accumulators);
    previous = s;
  }
}
assert.equal(M.tileSnapshot(0, 5).selectedAcc, 90);
assert.equal(M.tileSnapshot(0, 7).selectedAcc, 90);
assert.equal(M.tileSnapshot(0, 11).selectedAcc, 990);
assert.equal(M.tileSnapshot(0, 17).selectedAcc, 3672);
assert.equal(M.tileSnapshot(0, 18).output[0][0], null);
assert.equal(M.tileSnapshot(0, 19).output[0][0], 3672);
const final = M.tileSnapshot(8, 19, [0,1,2,3,4,5,6,7]);
assert.deepEqual(final.output, M.C);
const isolated = M.tileSnapshot(8, 19);
assert.equal(isolated.output[0][0], null);
assert.equal(isolated.output[8][8], 61272);
for (const asset of ['puzzle_16_manual_tiling_model.js', 'puzzle_16_manual_tiling.css', 'puzzle_16_tile_view.js']) {
  assert.equal(fs.readFileSync(path.join(__dirname, asset), 'utf8'), fs.readFileSync(path.join(output, asset), 'utf8'));
}
console.log('PASS: 180 grouped states across nine blocks; all shared loads, carried sums, contributions, barriers and stores match independent arithmetic.');
if (process.argv.includes('--math-only')) process.exit(0);

const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
async function seek(page, value) {
  await page.locator('#tile-range').evaluate((n, v) => { n.value = v; n.dispatchEvent(new Event('input', {bubbles:true})); }, String(value));
}
(async () => {
  const browser = await chromium.launch({headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1200}});
    const errors = []; page.on('pageerror', e => errors.push(e.message));
    await page.clock.install();
    await page.goto(url + '#tile-wise-animation');
    assert(await page.locator('#tile-controls').isVisible());
    assert.equal(await page.locator('#tile-play').getAttribute('aria-pressed'), 'false');
    assert.equal(await page.locator('#tile-block option').count(), 9);
    await page.locator('#tile-motion').uncheck();
    for (let block = 0; block < 9; block++) {
      await page.selectOption('#tile-block', String(block));
      const row0 = Math.floor(block / 3) * 3, col0 = block % 3 * 3;
      for (let step = 0; step < 20; step++) {
        await seek(page, step);
        const displayed = await page.evaluate(() => ({
          phase: document.getElementById('tile-wise-animation').dataset.phase,
          a: [...document.querySelectorAll('#tile-shared-a td')].map(n => n.textContent),
          b: [...document.querySelectorAll('#tile-shared-b td')].map(n => n.textContent),
          acc: [...document.querySelectorAll('#tile-sums td')].map(n => Number(n.textContent)),
          c: [...document.querySelectorAll('#tile-output td')].map(n => n.textContent),
          threads: [...document.querySelectorAll('[data-tile-thread]')].map(n => ({
            owner: n.querySelector('.tile-thread-owner').textContent,
            action: n.querySelector('.tile-thread-action').textContent,
            sum: n.querySelector('.tile-thread-acc').textContent
          }))
        }));
        const tile = step === 0 ? 0 : Math.min(2, Math.floor((step - 1) / 6));
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
          const i = r*3+c, gr = row0+r, gc = col0+c;
          assert.equal(displayed.acc[i], reference(gr, gc, counts[step]));
          assert.equal(displayed.a[i], step ? String(9*gr+tile*3+c) : '·');
          assert.equal(displayed.b[i], step ? String(18*(tile*3+r)+2*gc) : '·');
          assert.equal(displayed.threads[i].owner, `C[${gr},${gc}] · ${step === 19 ? 'stored' : 'pending'}`);
          if (displayed.phase === 'compute') {
            const k = counts[step]-1, a = 9*gr+k, b = 18*k+2*gc;
            assert.equal(displayed.threads[i].sum, `acc: ${pretty(reference(gr,gc,k))} + ${pretty(a*b)} = ${pretty(reference(gr,gc,k+1))}`);
          }
          if (displayed.phase === 'ready') assert.equal(displayed.threads[i].action, '✓ barrier reached');
          if (displayed.phase === 'load') {
            assert(displayed.threads[i].action.includes(`A[${gr},${tile*3+c}]=${9*gr+tile*3+c} → a[${r},${c}]`));
            assert(displayed.threads[i].action.includes(`B[${tile*3+r},${gc}]=${18*(tile*3+r)+2*gc} → b[${r},${c}]`));
          }
          assert.equal(displayed.c[gr*9+gc], step === 19 ? String(reference(gr,gc)) : '·');
        }
      }
    }
    console.log('PASS: every browser thread and shared slot across all 180 tile states; all C cells stay pending until STORE.');
    // Restart into a single fresh block to check navigation and the reported sums.
    await page.reload();
    await page.locator('#tile-motion').uncheck();
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('#tile-title').innerText(), 'Input tile 0 · all 9 threads load together');
    assert.equal(await page.locator('#tile-shared-a td[data-loaded="true"]').count(), 9);
    assert.equal(await page.locator('#tile-shared-b td[data-loaded="true"]').count(), 9);
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('[data-tile-stage="2"]').getAttribute('aria-current'), 'step');
    await page.locator('[data-tile-stage="3"]').click();
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '3');
    await page.locator('#tile-next').click();
    assert.match(await page.locator('#tile-sum-equation').innerText(), /running acc: 18 \+ 0 \+ 0 = 18/);
    await page.locator('#tile-next').click();
    assert.match(await page.locator('#tile-selected-math').innerText(), /0×0 \+ 1×18 \+ 2×36 = 90/);
    assert.match(await page.locator('#tile-sum-equation').innerText(), /running acc: 90 \+ 0 \+ 0 = 90/);
    await page.locator('[data-tile-stage="4"]').click();
    assert.match(await page.locator('#tile-barrier').innerText(), /SECOND barrier/);
    await page.locator('#tile-next').click();
    assert.match(await page.locator('#tile-selected-math').innerText(), /90 carried \+ 0 from this tile = acc 90/);
    await seek(page, 11);
    assert.match(await page.locator('#tile-sum-equation').innerText(), /90 \+ 900 \+ 0 = 990/);
    await seek(page, 17);
    assert.match(await page.locator('#tile-sum-equation').innerText(), /90 \+ 900 \+ 2,682 = 3,672.*not been written/);
    await seek(page, 19);
    assert.match(await page.locator('#tile-sum-equation').innerText(), /stored value: 90 \+ 900 \+ 2,682 = 3,672/);
    await page.locator('[data-tile-block="8"]').click();
    assert.equal(await page.locator('#tile-block').inputValue(), '8');
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '0');
    assert.match(await page.locator('#tile-written').innerText(), /1 \/ 9 blocks stored/);
    await page.selectOption('#tile-input', '1');
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '7');
    assert((await page.locator('#tile-selected-math').innerText()).includes(`${pretty(reference(6,6,3))} carried`));
    await page.locator('[data-tile-thread="4"]').click();
    assert.match(await page.locator('#tile-selected-math').innerText(), /Thread 4 \(1,1\) → C\[7,7\]/);
    await page.locator('[data-tile-thread="4"]').focus();
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.locator('[data-tile-thread="5"]').getAttribute('aria-pressed'), 'true');
    // Play one block and the whole matrix using the real UI timers.
    await page.selectOption('#tile-block', '0');
    await page.selectOption('#tile-speed', '350');
    await page.locator('#tile-play').click();
    await page.clock.runFor(350*20);
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '19');
    assert.equal(await page.locator('#tile-play').getAttribute('aria-pressed'), 'false');
    await page.locator('#tile-play-all').click();
    await page.clock.runFor(350*180);
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-block'), '8');
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '19');
    assert.match(await page.locator('#tile-written').innerText(), /9 \/ 9 blocks stored · 81 \/ 81.*full C is complete/);
    assert.deepEqual((await page.locator('#tile-output td').allTextContents()).map(Number), M.C.flat());
    await page.locator('#tile-restart').click();
    assert.match(await page.locator('#tile-written').innerText(), /8 \/ 9 blocks stored/);
    await page.locator('#tile-play').click();
    await page.clock.runFor(350);
    await page.locator('#tile-play').click();
    const paused = await page.locator('#tile-wise-animation').getAttribute('data-step');
    await page.clock.runFor(3500);
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), paused);
    await page.clock.resume();
    console.log('PASS: block/tile selectors, partial 18, completed tile 90, carried 990, stored 3672, both barriers, keyboard, pause, one-block and full-matrix playback.');
    // Check actual motion: all 18 values are launched together when on screen.
    await page.selectOption('#tile-block', '0');
    await page.locator('#tile-motion').check();
    await page.locator('.tile-load-paths').evaluate(n => n.scrollIntoView({block:'center'}));
    await page.locator('#tile-next').evaluate(n => n.click());
    assert.equal(await page.locator('.flying-value').count(), 18);
    await page.locator('#tile-motion').uncheck();
    assert.equal(await page.locator('.flying-value').count(), 0);
    const screenshots = process.env.PUZZLE16_SCREENSHOTS;
    if (screenshots) fs.mkdirSync(screenshots, {recursive:true});
    for (const theme of ['dark', 'light', 'codex']) {
      await page.selectOption('#theme-select', theme);
      await page.setViewportSize({width:1440, height:1200});
      await seek(page, 5);
      await page.locator('.tile-load-paths').evaluate(n => n.scrollIntoView({block:'start'}));
      if (screenshots) await page.screenshot({path:path.join(screenshots, `tile-wise-${theme}.png`)});
      for (const width of [1440, 768, 390, 320]) {
        await page.setViewportSize({width, height:1000});
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${theme}: page overflow at ${width}`);
        assert(await page.evaluate(() => [...document.querySelectorAll('#tile-wise-animation .tile-thread')].every(n => n.scrollWidth <= n.clientWidth)), `${theme}: thread-card overflow at ${width}`);
      }
    }
    await page.setViewportSize({width:390, height:900});
    await page.locator('#tile-threads').evaluate(n => n.scrollIntoView({block:'start'}));
    if (screenshots) await page.screenshot({path:path.join(screenshots, 'tile-wise-mobile.png')});
    await page.waitForFunction(() => !document.getElementById('tile-floating').hidden);
    await page.locator('#tile-floating-next').click();
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '6');
    await page.locator('#tile-floating-play').click();
    await page.locator('#why-tiling').evaluate(n => n.scrollIntoView({block:'start'}));
    await page.waitForFunction(() => document.getElementById('tile-play').getAttribute('aria-pressed') === 'false');
    const reduced = await browser.newPage({reducedMotion:'reduce'});
    await reduced.goto(url);
    assert.equal(await reduced.locator('#tile-motion').isChecked(), false);
    const plain = await browser.newPage({javaScriptEnabled:false}); await plain.goto(url);
    assert(await plain.locator('#tile-view-title').isVisible());
    assert.equal(await plain.locator('#tile-source-a td').count(), 9);
    const ids = await page.locator('[id]').evaluateAll(nodes => nodes.map(n => n.id));
    assert.equal(new Set(ids).size, ids.length, 'duplicate HTML IDs');
    assert.deepEqual(errors, []);
    console.log(`PASS: Chromium ${browser.version()}; 18 cooperative load animations, 3 themes, desktop/mobile layouts, reduced motion, no-JS, floating controls and offscreen pause. No browser errors.`);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exit(1); });
