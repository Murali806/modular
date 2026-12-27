/* Check the cooperative view against independent dot-product arithmetic. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL, fileURLToPath} = require('node:url');
const M = require('./puzzle_16_manual_tiling_model.js');
const plan = path.resolve(__dirname, '../../..');
const output = path.join(plan, 'link_htmls/driver_hardware/nvidia');
const url = pathToFileURL(path.join(output, 'puzzle_16_manual_tiling.html')).href;
const source = fs.readFileSync(path.join(__dirname, 'puzzle_16_sources/p16.mojo.txt'), 'utf8');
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
    assert.equal((await page.locator('#tile-thread-code .source-line').allTextContents()).join(''), source.split('\n').slice(133,161).join('\n')+'\n');
    assert.equal(await page.locator('#tile-thread-code .active-code').getAttribute('data-line'), '134');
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
          globalA: [...document.querySelectorAll('#tile-source-a td')].map(n => Number(n.textContent)),
          globalB: [...document.querySelectorAll('#tile-source-b td')].map(n => Number(n.textContent)),
          acc: [...document.querySelectorAll('#tile-path-acc td')].map(n => Number(n.textContent)),
          c: [...document.querySelectorAll('#tile-path-output td')].map(n => n.textContent),
          codeLines: [...document.querySelectorAll('#tile-thread-code .active-code')].map(n => Number(n.dataset.line)),
          watches: Object.fromEntries([...document.querySelectorAll('[data-watch]')].map(n=>[n.dataset.watch,n.textContent])),
          note: document.getElementById('tile-code-comment').textContent,
          noteLine: document.getElementById('tile-code-comment').nextElementSibling.dataset.line,
          threads: [...document.querySelectorAll('[data-tile-thread]')].map(n => ({
            owner: n.querySelector('.tile-thread-owner').textContent,
            action: n.querySelector('.tile-thread-action').textContent,
            sum: n.querySelector('.tile-thread-acc').textContent
          }))
        }));
        const tile = step === 0 ? 0 : Math.min(2, Math.floor((step - 1) / 6));
        assert.deepEqual(displayed.globalA, Array.from({length:81}, (_, i) => i));
        assert.deepEqual(displayed.globalB, Array.from({length:81}, (_, i) => i*2));
        assert.deepEqual(displayed.watches, {
          tile:['init','store'].includes(displayed.phase)?'—':String(tile),
          k:displayed.phase==='compute'?String(counts[step]-1-tile*3):'—',
          local_row:'0',local_col:'0',tiled_row:String(row0),tiled_col:String(col0),
          acc:pretty(reference(row0,col0,counts[step]))
        });
        assert.equal(displayed.noteLine, String({init:134,load:137,ready:150,compute:154,combine:157,store:161}[displayed.phase]));
        assert(displayed.note.includes('block '+block+' · thread 0 → C['+row0+','+col0+']'));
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
    // The selected row/column must agree in both global and shared tiles.
    // Exercise every block, input tile, k and selected thread (729 cases).
    for (let block = 0; block < 9; block++) {
      await page.selectOption('#tile-block', String(block));
      const row0 = Math.floor(block / 3)*3, col0 = block%3*3;
      for (let tile = 0; tile < 3; tile++) for (let k = 0; k < 3; k++) {
        await seek(page, tile*6+3+k);
        for (let thread = 0; thread < 9; thread++) {
          const shown = await page.evaluate(worker => {
            document.querySelector(`[data-tile-thread="${worker}"]`).click();
            const inspect = id => {
              const table = document.getElementById(id);
              const cells = cls => [...table.querySelectorAll(`td.${cls}`)].map(n => [Number(n.dataset.row), Number(n.dataset.col), Number(n.textContent)]);
              return {hot: cells('hot'), route: cells('thread-route-cell').map(n => n.slice(0,2)),
                tile: cells('in-tile').map(n => n.slice(0,2)),
                rows: [...table.querySelectorAll('tbody th')].map(n => Number(n.textContent)),
                cols: [...table.querySelectorAll('thead th')].slice(1).map(n => Number(n.textContent))};
            };
            return {a: inspect('tile-source-a'), b: inspect('tile-source-b'),
              sharedA: inspect('tile-shared-a'), sharedB: inspect('tile-shared-b'),
              aRead: document.getElementById('tile-a-read').textContent,
              bRead: document.getElementById('tile-b-read').textContent,
              codeOwner: document.getElementById('tile-thread-code-owner').textContent,
              codeExample: document.getElementById('tile-thread-code-example').textContent,
              watches: Object.fromEntries([...document.querySelectorAll('[data-watch]')].map(n=>[n.dataset.watch,n.textContent])),
              note: document.getElementById('tile-code-comment').textContent,
              pairs: [...document.querySelectorAll('.tile-comment-pair')].map(n=>n.textContent),
              progress: [...document.querySelectorAll('[data-comment-tile]')].map(n=>Number(n.dataset.terms)),
              activePair: document.querySelector('[data-comment-tile][aria-current]').dataset.commentTile,
              lines: [...document.querySelectorAll('#tile-thread-code .active-code')].map(n => Number(n.dataset.line))};
          }, thread);
          const r = Math.floor(thread/3), c = thread%3, gk = tile*3+k;
          const a = 9*(row0+r)+gk, b = 18*gk+2*(col0+c);
          assert.deepEqual(shown.sharedA.hot, [[r,k,a]]);
          assert.deepEqual(shown.sharedA.route, [[r,0],[r,1],[r,2]]);
          assert.deepEqual(shown.sharedB.hot, [[k,c,b]]);
          assert.deepEqual(shown.sharedB.route, [[0,c],[1,c],[2,c]]);
          assert.deepEqual(shown.a.hot, [[row0+r,gk,a]]);
          assert.deepEqual(shown.a.route, [0,1,2].map(i => [row0+r,tile*3+i]));
          assert.deepEqual(shown.b.hot, [[gk,col0+c,b]]);
          assert.deepEqual(shown.b.route, [0,1,2].map(i => [tile*3+i,col0+c]));
          assert.deepEqual(shown.a.tile, Array.from({length:9}, (_, i) => [row0+Math.floor(i/3),tile*3+i%3]));
          assert.deepEqual(shown.b.tile, Array.from({length:9}, (_, i) => [tile*3+Math.floor(i/3),col0+i%3]));
          for (const board of [shown.a, shown.b]) {
            assert.deepEqual(board.rows, [0,1,2,3,4,5,6,7,8]);
            assert.deepEqual(board.cols, [0,1,2,3,4,5,6,7,8]);
          }
          for (const board of [shown.sharedA, shown.sharedB]) {
            assert.deepEqual(board.rows, [0,1,2]); assert.deepEqual(board.cols, [0,1,2]);
          }
          assert.equal(shown.aRead, `a_shared[${r},${k}] = A[${row0+r},${gk}] = ${a}`);
          assert.equal(shown.bRead, `b_shared[${k},${c}] = B[${gk},${col0+c}] = ${b}`);
          assert.equal(shown.codeOwner, `Thread ${thread} · local_row=${r}, local_col=${c} → C[${row0+r},${col0+c}]`);
          assert.equal(shown.codeExample, `k=${k}: a_shared[${r},${k}] × b_shared[${k},${c}]\nacc: ${pretty(reference(row0+r,col0+c,gk))} + ${a} × ${b} = ${pretty(reference(row0+r,col0+c,gk+1))}`);
          assert.deepEqual(shown.lines, [154,155]);
          assert.deepEqual(shown.watches, {tile:String(tile),k:String(k),local_row:String(r),local_col:String(c),tiled_row:String(row0+r),tiled_col:String(col0+c),acc:pretty(reference(row0+r,col0+c,gk+1))});
          assert.deepEqual(shown.pairs, [0,1,2].map(t=>'Atile('+Math.floor(block/3)+','+t+') × Btile('+t+','+(block%3)+')'));
          assert.deepEqual(shown.progress,[0,1,2].map(t=>Math.max(0,Math.min(3,gk+1-t*3))));
          assert.equal(shown.activePair,String(tile));
          assert(shown.note.includes('a_shared['+r+','+k+'] = '+a));
          assert(shown.note.includes('b_shared['+k+','+c+'] = '+b));
          assert(shown.note.includes('acc: '+pretty(reference(row0+r,col0+c,gk))+' + '+a+'×'+b+' = '+pretty(reference(row0+r,col0+c,gk+1))));
        }
      }
    }
    console.log('PASS: 729 selected-thread routes, live watches, moving-comment operands, three tile pairs, partial sums, fixed axes and source-line highlighting.');
    // Restart into a single fresh block to check navigation and the reported sums.
    await page.reload();
    await page.locator('#tile-motion').uncheck();
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('#tile-title').innerText(), 'Input tile 0 · all 9 threads load together');
    assert.equal(await page.locator('#tile-shared-a td[data-loaded="true"]').count(), 9);
    assert.equal(await page.locator('#tile-shared-b td[data-loaded="true"]').count(), 9);
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('[data-tile-stage="2"]').getAttribute('aria-current'), 'step');
    assert.equal(await page.locator('#tile-thread-code .active-code').getAttribute('data-line'), '150');
    assert.equal(await page.locator('.tile-load-paths td.hot').count(), 0);
    await page.locator('[data-tile-stage="3"]').click();
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '3');
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('#tile-path-acc td').first().innerText(), '18');
    assert.match(await page.locator('#tile-thread-code-example').innerText(), /acc: 0 \+ 1 × 18 = 18/);
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('#tile-path-acc td').first().innerText(), '90');
    assert.match(await page.locator('#tile-thread-code-example').innerText(), /acc: 18 \+ 2 × 36 = 90/);
    await page.locator('[data-tile-stage="4"]').click();
    assert.match(await page.locator('#tile-thread-code-explain').innerText(), /barrier performs no addition/);
    assert.equal(await page.locator('#tile-thread-code .active-code').getAttribute('data-line'), '157');
    assert.match(await page.locator('#tile-thread-code-example').innerText(), /0 carried \+ 90 from tile 0 = 90/);
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('#tile-path-acc td').first().innerText(), '90');
    assert.match(await page.locator('#tile-thread-code-example').innerText(), /acc stays 90/);
    await seek(page, 11);
    assert.equal(await page.locator('#tile-path-acc td').first().innerText(), '990');
    await seek(page, 17);
    assert.equal(await page.locator('#tile-path-acc td').first().innerText(), '3672');
    assert.equal(await page.locator('#tile-path-output td').first().innerText(), '·');
    await seek(page, 19);
    assert.equal(await page.locator('#tile-path-output td').first().innerText(), '3672');
    assert.match(await page.locator('[data-tile-thread="0"] .tile-thread-terms').innerText(), /90 \+ 900 \+ 2,682/);
    assert.match(await page.locator('#tile-thread-code-example').innerText(), /C\[0,0\] ← acc 3,672/);
    await page.selectOption('#tile-block', '8');
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '0');
    assert.match(await page.locator('#tile-path-status').innerText(), /9\/81 C cells filled/);
    await page.selectOption('#tile-input', '1');
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '7');
    assert((await page.locator('#tile-thread-code-example').innerText()).includes('acc stays ' + pretty(reference(6,6,3))));
    await page.locator('[data-tile-thread="4"]').click();
    assert.match(await page.locator('#tile-thread-code-owner').innerText(), /Thread 4 · local_row=1, local_col=1 → C\[7,7\]/);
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
    assert.match(await page.locator('#tile-path-status').innerText(), /81\/81 C cells filled/);
    assert.deepEqual((await page.locator('#tile-path-output td').allTextContents()).map(Number), M.C.flat());
    await page.locator('#tile-restart').click();
    assert.match(await page.locator('#tile-path-status').innerText(), /72\/81 C cells filled/);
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
    // Every input-tile pair flies from the full global coordinates to local shared slots.
    for (let block = 0; block < 9; block++) {
      await page.selectOption('#tile-block', String(block));
      const row0 = Math.floor(block/3)*3, col0 = block%3*3;
      await page.locator('#tile-motion').check();
      await page.locator('.tile-load-paths').evaluate(n => n.scrollIntoView({block:'center'}));
      for (let tile = 0; tile < 3; tile++) {
        const loaded = await page.evaluate(value => {
          const input = document.getElementById('tile-input');
          input.value = value; input.dispatchEvent(new Event('change', {bubbles:true}));
          const copies = [...document.querySelectorAll('.flying-value')];
          for (const n of copies) for (const a of n.getAnimations()) { a.pause(); a.currentTime = 0; }
          return {
            paths: copies.map(n => ({from:n.dataset.from, to:n.dataset.to, value:Number(n.textContent)})),
            fitsSourceCells: copies.every(n => {
              const [id, coords] = n.dataset.from.split(':'), [r,c] = coords.split(',');
              const origin = document.querySelector(`#${id} td[data-row="${r}"][data-col="${c}"]`).getBoundingClientRect();
              const value = n.getBoundingClientRect();
              return value.width <= origin.width && value.height <= origin.height &&
                Math.abs(value.x + value.width/2 - origin.x - origin.width/2) < 1 &&
                Math.abs(value.y + value.height/2 - origin.y - origin.height/2) < 1;
            })
          };
        }, String(tile));
        const expected = [];
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
          expected.push(
            {from:`tile-source-a:${row0+r},${tile*3+c}`, to:`tile-shared-a:${r},${c}`, value:9*(row0+r)+tile*3+c},
            {from:`tile-source-b:${tile*3+r},${col0+c}`, to:`tile-shared-b:${r},${c}`, value:18*(tile*3+r)+2*(col0+c)}
          );
        }
        assert.deepEqual(loaded.paths, expected, `load paths: block ${block}, input tile ${tile}`);
        assert(loaded.fitsSourceCells, `moving labels overlap or miss their source cells: block ${block}, input tile ${tile}`);
        assert.equal(await page.locator('#tile-source-a td.in-tile.hot').count(), 9);
        assert.equal(await page.locator('#tile-source-b td.in-tile.hot').count(), 9);
      }
      await page.locator('#tile-motion').uncheck();
    }
    console.log('PASS: all 486 load flights (27 tile pairs × 18 copies) start at the correct global cells and finish in the correct local shared slots.');
    // Final stores travel from the compact private-acc view to the matching C cells.
    // Arrival reveals one C result and changes only that thread's status.
    await page.reload();
    await page.locator('#tile-motion').check();
    for (let block = 0; block < 9; block++) {
      await page.selectOption('#tile-block', String(block));
      await seek(page, 18);
      await page.locator('.tile-store-path').evaluate(n => n.scrollIntoView({block:'center'}));
      const row0 = Math.floor(block/3)*3, col0 = block%3*3;
      const paths = await page.evaluate(() => {
        document.getElementById('tile-next').click();
        return [...document.querySelectorAll('.flying-value.role-c')].map(n => {
          for (const animation of n.getAnimations()) { animation.pause(); animation.currentTime = 0; }
          return {from:n.dataset.from, to:n.dataset.to, value:Number(n.textContent)};
        });
      });
      assert.deepEqual(paths, Array.from({length:9}, (_, i) => ({
        from:`tile-path-acc:${Math.floor(i/3)},${i%3}`,
        to:`tile-path-output:${row0+Math.floor(i/3)},${col0+i%3}`,
        value:reference(row0+Math.floor(i/3),col0+i%3)
      })));
      for (const id of ['tile-path-output']) {
        assert.equal(await page.locator(`#${id} td.store-pending`).count(), 9);
        assert.deepEqual(await page.locator(`#${id} td.in-tile`).allTextContents(), Array(9).fill('·'));
      }
      assert.equal(await page.locator('.tile-thread-action').filter({hasText:'✓ final answer stored'}).count(), 0);
      assert.match(await page.locator('#tile-path-status').innerText(), /0\/9 answers arrived/);
      await page.evaluate(async () => {
        const node = document.querySelector('.flying-value[data-from="tile-path-acc:0,0"]');
        const animation = node.getAnimations()[0], done = animation.finished;
        animation.finish(); await done;
      });
      assert.equal(await page.locator('#tile-path-output td.in-tile.stored').count(), 1);
      assert.equal(await page.locator('[data-tile-thread="0"] .tile-thread-action').innerText(), '✓ final answer stored');
      assert.equal(await page.locator('.tile-thread-action').filter({hasText:'✓ final answer stored'}).count(), 1);
      assert.match(await page.locator('#tile-thread-code-example').innerText(), /✓ final answer stored/);
      assert.match(await page.locator('#tile-path-status').innerText(), /1\/9 answers arrived/);
      await page.evaluate(async () => {
        const animations = [...document.querySelectorAll('.flying-value.role-c')].flatMap(n => n.getAnimations());
        const done = animations.map(a => a.finished);
        for (const animation of animations) animation.finish();
        await Promise.all(done);
      });
      assert.equal(await page.locator('#tile-path-output td.store-pending').count(), 0);
      assert.equal(await page.locator('.tile-thread-action').filter({hasText:'✓ final answer stored'}).count(), 9);
      assert.match(await page.locator('#tile-path-status').innerText(), /✓ 9 final answers stored/);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
        assert.equal(await page.locator(`#tile-path-output td[data-row="${row0+r}"][data-col="${col0+c}"]`).innerText(), String(reference(row0+r,col0+c)));
      }
    }
    assert.deepEqual((await page.locator('#tile-path-output td').allTextContents()).map(Number), M.C.flat());
    // Replay and interruption must settle pending stores without stale callbacks.
    await page.locator('#tile-replay-store').evaluate(n => n.click());
    assert.equal(await page.locator('#tile-path-output td.store-pending').count(), 9);
    await page.locator('#tile-motion').uncheck();
    assert.equal(await page.locator('#tile-path-output td.store-pending').count(), 0);
    assert.deepEqual((await page.locator('#tile-path-output td').allTextContents()).map(Number), M.C.flat());
    await page.locator('#tile-motion').check();
    await page.locator('.tile-store-path').evaluate(n => n.scrollIntoView({block:'center'}));
    await page.locator('#tile-replay-store').evaluate(n => n.click());
    await seek(page, 18);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(resolve)));
    assert.deepEqual(await page.locator('#tile-path-output td.in-tile').allTextContents(), Array(9).fill('·'));
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '18');
    assert.equal(await page.locator('.flying-value.role-c').count(), 0);
    await page.locator('#tile-motion').uncheck();
    console.log('PASS: 81 final store paths, per-thread arrival marks, correct C values, replay and interrupted-store cleanup; code explanations follow the selected thread.');
    // Reproduce the reported route mismatch at a nonzero block and tile.
    await page.selectOption('#tile-block', '4');
    await page.locator('[data-tile-thread="0"]').evaluate(n => n.click());
    await seek(page, 9);
    await page.locator('#tile-motion').check();
    await page.locator('.tile-load-paths').evaluate(n => n.scrollIntoView({block:'start'}));
    await page.locator('#tile-next').evaluate(n => n.click());
    const moving = await page.locator('.flying-value').evaluateAll(nodes => nodes.map(n => ({from:n.dataset.from, to:n.dataset.toThread, value:n.textContent})));
    assert.deepEqual(moving, [
      {from:'tile-shared-a:0,1', to:'0', value:'31'},
      {from:'tile-shared-b:1,0', to:'0', value:'78'}
    ]);
    await page.locator('#tile-motion').uncheck();
    // Teaching comments move to the executing line; the pair marker and watch values animate.
    await page.selectOption('#tile-block','0');
    await page.locator('[data-tile-thread="0"]').evaluate(n=>n.click());
    await seek(page,2);
    await page.locator('#tile-motion').check();
    const codeMotion=await page.evaluate(()=>{
      document.getElementById('tile-next').click();
      const note=document.getElementById('tile-code-comment');
      const result={
        line:note.nextElementSibling.dataset.line,
        noteAnimations:note.getAnimations().length,
        watchAnimations:[...document.querySelectorAll('[data-watch]')].flatMap(n=>n.getAnimations()).length,
        k:document.querySelector('[data-watch="k"]').textContent
      };
      for(const node of document.querySelectorAll('#tile-code-comment, [data-watch]')) {
        for(const animation of node.getAnimations()) animation.pause();
      }
      return result;
    });
    assert.equal(codeMotion.line,'154');
    assert.equal(codeMotion.noteAnimations,1);
    assert(codeMotion.watchAnimations>0);
    assert.equal(codeMotion.k,'0');
    await seek(page,6);
    const pairMotion=await page.evaluate(()=>{
      document.getElementById('tile-next').click();
      const marker=document.getElementById('tile-comment-marker');
      const animation=marker.getAnimations()[0];
      const transforms=animation.effect.getKeyframes().map(k=>k.transform);
      animation.pause();
      return {
        transforms,
        pair:document.querySelector('[data-comment-tile][aria-current]').dataset.commentTile,
        line:document.getElementById('tile-code-comment').nextElementSibling.dataset.line,
        tile:document.querySelector('[data-watch="tile"]').textContent,
        acc:document.querySelector('[data-watch="acc"]').textContent,
        note:document.getElementById('tile-code-comment').textContent
      };
    });
    assert.notEqual(pairMotion.transforms[0],pairMotion.transforms[1]);
    assert.equal(pairMotion.pair,'1'); assert.equal(pairMotion.tile,'1');
    assert.equal(pairMotion.line,'137'); assert.equal(pairMotion.acc,'90');
    assert(pairMotion.note.includes('Atile(0,1) × Btile(1,0)'));
    await page.locator('#tile-motion').uncheck();
    assert.equal(await page.locator('#tile-code-comment, #tile-comment-marker, [data-watch]').evaluateAll(nodes=>nodes.flatMap(n=>n.getAnimations()).length),0);
    console.log('PASS: real moving code comments, three-pair marker motion, watch-value changes and motion cancellation; tile 1 carries acc=90 into the next load.');
    const screenshots = process.env.PUZZLE16_SCREENSHOTS;
    if (screenshots) fs.mkdirSync(screenshots, {recursive:true});
    const panelIds = ['tile-controls', 'tile-banner', 'tile-load-paths', 'tile-thread-workspace'];
    assert.deepEqual(await page.locator('#tile-wise-animation > *').evaluateAll(nodes => nodes.map(n => n.id)), panelIds);
    assert.equal(await page.locator('table.matrix').count(), 6);
    assert.equal(await page.locator('#tiling-animation, #why-tiling, #complete-result, #manual-solution, #tile-sum-view, #tile-full-output, #tile-floating, #floating-player').count(), 0);
    assert.equal(await page.locator('script[src="puzzle_16_manual_tiling.js"]').count(), 0);
    const referenceData = JSON.parse(await page.locator('#puzzle-reference').textContent());
    assert.deepEqual(referenceData, {A:M.A, B:M.B, C:M.C});
    for (const theme of ['dark', 'light', 'codex']) {
      await page.selectOption('#theme-select', theme);
      assert.equal(await page.locator('html').getAttribute('data-theme'), theme);
      for (const [width, height] of [[1440,900], [1366,768], [1280,720]]) {
        await page.setViewportSize({width, height});
        await page.evaluate(() => scrollTo(0, 0));
        for (const block of [0,8]) {
          await page.selectOption('#tile-block', String(block));
          await page.locator('[data-tile-thread="8"]').evaluate(n => n.click());
          const bad = await page.evaluate(() => {
            const results = [];
            const range = document.getElementById('tile-range');
            for (let step=0;step<20;step++) {
              range.value = step; range.dispatchEvent(new Event('input'));
              const panels = [...document.querySelector('#tile-wise-animation').children];
              const outside = panels.filter(n => {
                const r=n.getBoundingClientRect();
                return r.top < -1 || r.bottom > innerHeight+1 || r.left < -1 || r.right > innerWidth+1;
              }).map(n => n.id);
              const clipped = [...document.querySelectorAll('.tile-thread, .tile-global-card td, #tile-path-output td, #tile-path-acc td, #tile-thread-code-panel')].filter(n =>
                n.scrollWidth>n.clientWidth+1 || n.matches('.tile-thread') && n.scrollHeight>n.clientHeight+1
              ).map(n=>n.id || n.className);
              if (outside.length || clipped.length || document.documentElement.scrollWidth>innerWidth || document.documentElement.scrollHeight>innerHeight) {
                results.push({step,outside,clipped,pageHeight:document.documentElement.scrollHeight});
              }
            }
            return results;
          });
          assert.deepEqual(bad, [], theme + ': desktop fit at ' + width + '×' + height + ', block ' + block);
        }
        const controls = await page.locator('#tile-controls').boundingBox();
        const banner = await page.locator('#tile-banner').boundingBox();
        assert(controls.height <= 80, 'compact desktop toolbar');
        assert(banner.height <= 90, 'compact desktop banner');
      }
      await page.setViewportSize({width:1366, height:768});
      await seek(page, 17);
      await page.evaluate(() => scrollTo(0, 0));
      if (screenshots) await page.screenshot({path:path.join(screenshots, 'tile-compact-' + theme + '.png')});
      await seek(page, 19);
      if (screenshots) await page.screenshot({path:path.join(screenshots, 'tile-stored-' + theme + '.png')});
      for (const width of [1101,768,390,320]) {
        await page.setViewportSize({width,height:900});
        for (const step of [1,3,18,19]) {
          await seek(page, step);
          const overflow = await page.evaluate(() => ({
            page:document.documentElement.scrollWidth>innerWidth,
            items:[...document.querySelectorAll('.tile-thread, .tile-global-card td, #tile-path-output td, #tile-path-acc td, #tile-thread-code-panel')].filter(n =>
              n.scrollWidth>n.clientWidth+1 || n.matches('.tile-thread') && n.scrollHeight>n.clientHeight+1
            ).map(n=>n.id || n.className)
          }));
          assert.deepEqual(overflow, {page:false,items:[]}, theme + ': responsive layout at ' + width + ', step ' + step);
        }
      }
    }
    const captions = await page.locator('.tile-global-card figcaption').evaluateAll(nodes => nodes.map(n => ({
      heading:parseFloat(getComputedStyle(n.querySelector('strong')).fontSize),
      region:parseFloat(getComputedStyle(n.querySelector('span')).fontSize)
    })));
    assert(captions.every(n=>n.heading<=10 && n.region<=9), 'full-matrix captions stay small');

    // The same compact controls remain usable while the mobile page scrolls.
    await page.setViewportSize({width:390,height:844});
    await seek(page, 10);
    await page.locator('#tile-thread-workspace').evaluate(n=>n.scrollIntoView({block:'start'}));
    const toolbar = await page.locator('#tile-controls').boundingBox();
    assert(toolbar.y>=0 && toolbar.y<=7 && toolbar.height<180, 'sticky compact toolbar');
    assert(await page.evaluate(()=>scrollY>500), 'page actually scrolled');
    await page.locator('#tile-next').click();
    assert.equal(await page.locator('#tile-wise-animation').getAttribute('data-step'), '11');
    if (screenshots) await page.screenshot({path:path.join(screenshots,'tile-sticky-mobile.png')});
    await page.selectOption('#tile-speed','2200');
    await page.locator('#tile-play').click();
    await page.evaluate(()=>dispatchEvent(new Event('beforeprint')));
    assert.equal(await page.locator('#tile-play').getAttribute('aria-pressed'),'false');
    await page.locator('#tile-range').focus(); await page.keyboard.press('End');
    assert.equal(await page.locator('#tile-range').inputValue(),'19');
    await page.evaluate(()=>scrollTo(0,0));
    if (screenshots) await page.screenshot({path:path.join(screenshots,'tile-compact-mobile.png'),fullPage:true});
    await page.reload();
    assert.equal(await page.locator('#theme-select').inputValue(),'codex', 'theme choice persists');
    const reduced = await browser.newPage({reducedMotion:'reduce'});
    await reduced.goto(url);
    assert.equal(await reduced.locator('#tile-motion').isChecked(),false);
    await reduced.locator('#tile-next').click();
    assert.equal(await reduced.locator('.flying-value').count(),0);
    assert.equal(await reduced.locator('#tile-code-comment, #tile-comment-marker, [data-watch]').evaluateAll(nodes=>nodes.flatMap(n=>n.getAnimations()).length),0);
    const plain = await browser.newPage({javaScriptEnabled:false}); await plain.goto(url);
    assert(await plain.locator('#tile-title').isVisible());
    assert.equal(await plain.locator('#tile-source-a td').count(),81);
    assert.equal(await plain.locator('#tile-source-b td').count(),81);
    assert.equal(await plain.locator('#tile-path-output td').count(),81);
    assert.equal(await plain.locator('#tile-path-acc td').count(),9);
    assert.equal((await plain.locator('#tile-thread-code .source-line').allTextContents()).join(''),source.split('\n').slice(133,161).join('\n')+'\n');
    assert(await plain.locator('noscript').isVisible());
    const ids=await page.locator('[id]').evaluateAll(nodes=>nodes.map(n=>n.id));
    assert.equal(new Set(ids).size,ids.length,'duplicate HTML IDs');
    const links=await page.locator('a[href],script[src],link[href]').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('href')||n.getAttribute('src')));
    for (const href of links) {
      const target=new URL(href,url);
      if (target.protocol==='file:') assert(fs.existsSync(fileURLToPath(target)), 'missing local target '+href);
      if (href.startsWith('#')) assert(ids.includes(decodeURIComponent(href.slice(1))), 'missing fragment '+href);
    }
    assert.deepEqual(errors,[]);
    console.log('PASS: Chromium '+browser.version()+'; only four panels, desktop fit at 1440×900 / 1366×768 / 1280×720 through every phase, small matrix captions, sticky mobile controls, 3 themes, keyboard, reduced motion, no-JS, source/links and no browser errors.');
  } finally { await browser.close(); }
})().catch(error=>{ console.error(error); process.exit(1); });
