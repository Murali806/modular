/* CPU browser checks: offline search must preserve lesson content and navigation. */
'use strict';
const assert = require('node:assert/strict'), path = require('node:path'), fs = require('node:fs');
const {pathToFileURL} = require('node:url'), {chromium} = require('playwright');
const out = path.resolve(__dirname, '../../link_htmls/llama_2_7b');
const url = name => pathToFileURL(path.join(out, name)).href;
const errors = [], network = [], results = [];
const artifacts = process.env.LLAMA_KERNEL_ARTIFACT_DIR || '/tmp';
async function openPanel(page) {
  if (await page.locator('#multi-find-panel').isHidden()) await page.locator('#multi-find-toggle').click();
}
async function search(page, value) {
  await openPanel(page);
  await page.locator('#multi-find-input').fill(value);
  // Wait for the throttle and subsequent mutation delivery; assertions inspect ranges.
  await page.waitForTimeout(400);
}
async function ranges(page, term = '0') {
  return page.evaluate(term => [...(CSS.highlights.get('llama-find-' + term) || [])].map(r => r.toString()), term);
}
async function fit(page) {
  const box = await page.locator('#multi-find-panel').boundingBox();
  const width = page.viewportSize().width;
  assert.ok(box.x >= 0 && box.x + box.width <= width + 1, JSON.stringify(box));
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
}
(async () => {
  const browser = await chromium.launch({headless: true});
  try {
    const context = await browser.newContext({offline: true, viewport: {width: 1440, height: 1000}});
    const page = await context.newPage();
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', r => { if (/^https?:/.test(r.url())) network.push(r.url()); });
    await page.goto(url('kernels/embedding.html'));
    const tree = page.locator('#embedding-call-stack-body pre');
    const original = await tree.innerHTML();
    await search(page, 'Graph.add_weight\nembedding\nInferenceSession');
    assert.ok((await ranges(page)).length > 1);
    assert.ok((await ranges(page, '1')).length > 50);
    assert.ok((await ranges(page, '2')).length > 1);
    assert.equal(await tree.innerHTML(), original, 'search rewrote ASCII/code/link markup');
    assert.ok(await page.evaluate(() => [...CSS.highlights.get('llama-find-0')].some(r => r.startContainer.parentElement.closest('#embedding-call-stack-body'))));
    await page.locator('#multi-find-terms button').first().click();
    assert.deepEqual(await ranges(page, 'current'), ['Graph.add_weight']);
    await page.locator('#multi-find-close').click();
    assert.ok((await ranges(page)).length > 1, 'closing removed colors');
    await openPanel(page);
    await page.locator('#multi-find-clear').click();
    assert.deepEqual(await ranges(page), []);
    assert.deepEqual(await ranges(page, 'current'), []);
    assert.equal(await tree.innerHTML(), original);
    results.push('Three colored terms cover the complete embedding tree; close/clear preserve original markup.');

    // Fixtures isolate regressions otherwise hidden among thousands of real words.
    await page.evaluate(() => {
      const fixture = document.createElement('section');
      fixture.id = 'find-fixture';
      fixture.innerHTML = `<details id="find-outer"><summary>Closed outer</summary>
        <details id="find-inner"><summary>Closed inner</summary>
          <pre style="max-width:300px;max-height:100px"><code>${'line\n'.repeat(30)}${' '.repeat(110)}<span>SplitNeedle</span><a href="#find-fixture">.call</a>([42])</code></pre>
        </details></details>
        <p id="find-cases">FindCaseProbe findcaseprobe</p>
        <p>FoldedNeedle <b>two</b>\n words</p>
        <p>İ🙂 UnicodeProbe</p>
        <p>BoundaryStart</p><p>BoundaryEnd</p>
        <p hidden>HiddenProbe</p><p style="display:none">HiddenProbe</p>
        <textarea>HiddenProbe</textarea><script type="application/json">"HiddenProbe"</script>
        <p id="find-live"></p>`;
      document.querySelector('main').append(fixture);
      const r = document.createRange();
      r.selectNodeContents(document.getElementById('find-cases'));
      CSS.highlights.set('unrelated-extension', new Highlight(r));
    });
    await search(page, 'SplitNeedle.call([42])\nFoldedNeedle two words\nHiddenProbe\nBoundaryStartBoundaryEnd\nUnicodeProbe');
    assert.deepEqual(await ranges(page), ['SplitNeedle.call([42])']);
    assert.deepEqual(await ranges(page, '1'), ['FoldedNeedle two\n words']);
    assert.deepEqual(await ranges(page, '2'), []);
    assert.deepEqual(await ranges(page, '3'), []);
    assert.deepEqual(await ranges(page, '4'), ['UnicodeProbe']);
    assert.equal(await page.locator('#find-inner').evaluate(e => e.open), false);
    await page.locator('#multi-find-next').click();
    assert.equal(await page.locator('#find-outer').evaluate(e => e.open), true);
    assert.equal(await page.locator('#find-inner').evaluate(e => e.open), true);
    const geometry = await page.evaluate(() => {
      const r = [...CSS.highlights.get('llama-find-current')][0].getBoundingClientRect();
      const pre = document.querySelector('#find-inner pre');
      const box = pre.getBoundingClientRect();
      return {left: r.left, right: r.right, top: r.top, bottom: r.bottom,
        preLeft: box.left, preRight: box.right, preTop: box.top, preBottom: box.bottom,
        scrollX: pre.scrollLeft, scrollY: pre.scrollTop, height: innerHeight};
    });
    assert.ok(geometry.scrollX > 0 && geometry.scrollY > 0, JSON.stringify(geometry));
    assert.ok(geometry.left >= geometry.preLeft && geometry.right <= geometry.preRight);
    assert.ok(geometry.top >= geometry.preTop && geometry.bottom <= geometry.preBottom);
    assert.ok(geometry.top >= 0 && geometry.bottom <= geometry.height);
    await page.locator('#multi-find-prev').click();
    assert.deepEqual(await ranges(page, 'current'), ['UnicodeProbe'], 'previous should wrap to the last match');
    await page.locator('#multi-find-next').click();
    assert.deepEqual(await ranges(page, 'current'), ['SplitNeedle.call([42])']);
    await page.locator('#multi-find-terms button').first().focus();
    await page.locator('#find-live').evaluate(e => { e.textContent = 'Force an unrelated text refresh'; });
    await page.waitForTimeout(400);
    assert.ok(await page.locator('#multi-find-terms button').first().evaluate(e => e === document.activeElement));
    await search(page, 'FindCaseProbe\nfindcaseprobe');
    assert.equal(await page.locator('#multi-find-terms button').count(), 1, 'deduplicate insensitive terms');
    assert.equal((await ranges(page)).length, 2);
    await page.locator('#multi-find-case').check();
    assert.deepEqual(await ranges(page), ['FindCaseProbe']);
    assert.deepEqual(await ranges(page, '1'), ['findcaseprobe']);
    await page.locator('#multi-find-case').uncheck();
    assert.ok(await page.evaluate(() => CSS.highlights.has('unrelated-extension')));
    results.push('Nested details, horizontal/vertical code scrolling, split syntax spans, literal punctuation, whitespace, Unicode, case, wrapping navigation and unrelated highlights pass.');

    await search(page, 'DynamicNeedle');
    assert.deepEqual(await ranges(page), []);
    await page.locator('#find-live').evaluate(e => { e.innerHTML = '<b>Dynamic</b>Needle'; });
    await page.waitForFunction(() => CSS.highlights.get('llama-find-0')?.size === 1);
    await page.locator('#find-live').evaluate(e => { e.hidden = true; });
    await page.waitForFunction(() => CSS.highlights.get('llama-find-0')?.size === 0);
    await page.locator('#find-live').evaluate(e => { e.hidden = false; e.textContent = 'DynamicNeedle DynamicNeedle'; });
    await page.waitForFunction(() => CSS.highlights.get('llama-find-0')?.size === 2);
    await page.locator('#multi-find-clear').click();
    await page.locator('#find-live').evaluate(e => { e.textContent = 'DynamicNeedle'; });
    await page.waitForTimeout(400);
    assert.deepEqual(await ranges(page), [], 'clear must stop automatic repaint');
    await search(page, Array.from({length: 9}, (_, i) => 'UniqueTerm' + i).join('\n'));
    assert.equal(await page.locator('#multi-find-terms button').count(), 8);
    assert.match(await page.locator('#multi-find-note').innerText(), /first 8/);
    await page.locator('#find-live').evaluate(e => { e.textContent = 'CapProbe '.repeat(10010); });
    await search(page, 'CapProbe');
    assert.equal((await ranges(page)).length, 10000);
    assert.match(await page.locator('#multi-find-note').innerText(), /10,000/);
    await page.locator('#find-fixture').evaluate(e => e.remove());
    await page.locator('#multi-find-clear').click();
    results.push('Live content additions/removals, hidden content, clear, eight-term notice and 10,000-match bound pass.');

    // Source loading is asynchronous and replaces the source DOM on navigation.
    await search(page, 'add_weight');
    await page.locator('#multi-find-close').click();
    await page.locator('a[data-source="graph"]').first().click();
    await page.waitForSelector('#source-body .source-line');
    await page.waitForFunction(() => [...(CSS.highlights.get('llama-find-0') || [])]
      .some(r => r.startContainer.parentElement.closest('#source-body')));
    const sourceBefore = await page.locator('#source-body .source-code').innerHTML();
    await openPanel(page);
    await search(page, 'add_weight\nWeight');
    assert.equal(await page.locator('#source-body .source-code').innerHTML(), sourceBefore);
    // Escape in the search panel must leave a source popup open.
    await page.locator('#multi-find-input').press('Escape');
    assert.ok(await page.locator('#multi-find-panel').isHidden());
    assert.ok(await page.locator('#source-card').isVisible());
    await page.locator('#source-card [data-window-close]').click();
    await page.waitForFunction(() => [...(CSS.highlights.get('llama-find-0') || [])]
      .every(r => !r.startContainer.parentElement.closest('#source-body')));
    results.push('Loaded source windows receive highlights without markup changes; hiding them removes their matches. Escape keeps source navigation separate.');

    await search(page, 'Graph.add_weight\nembedding');
    await page.locator('#multi-find-terms button').first().click();
    await page.screenshot({path: path.join(artifacts, 'llama-multi-find-desktop.png')});
    await page.setViewportSize({width: 390, height: 844});
    await fit(page);
    await page.screenshot({path: path.join(artifacts, 'llama-multi-find-mobile.png')});
    await page.setViewportSize({width: 320, height: 640});
    await fit(page);
    await page.emulateMedia({media: 'print'});
    assert.ok(await page.locator('#multi-find-widget').isHidden());
    await page.emulateMedia({media: 'screen'});
    await page.setViewportSize({width: 1440, height: 1000});
    for (const name of ['architecture.html', 'architecture_01_prefill.html', 'architecture_02_decode.html',
      'architecture_math.html', 'qna_kv_cache.html', 'build_startup.html', 'startup_kernels_gather_scatter.html',
      'kernels/tokenizer.html', 'kernels/embedding_call_stack.html', 'kernels/gather_pipeline.html', 'sources.html']) {
      await page.goto(url(name));
      await search(page, 'Llama');
      assert.ok((await ranges(page)).length > 0, name);
      await page.locator('#multi-find-next').click();
      assert.ok((await ranges(page, 'current')).length > 0, name);
      if (name === 'architecture_math.html') {
        await search(page, 'RMSNorm');
        assert.ok(await page.evaluate(() => [...CSS.highlights.get('llama-find-0')]
          .some(r => r.startContainer.parentElement.closest('svg text'))), 'SVG block labels missing');
      }
    }
    const fallback = await context.newPage();
    await fallback.addInitScript(() => { window.Highlight = undefined; });
    await fallback.goto(url('kernels/embedding.html'));
    await openPanel(fallback);
    assert.match(await fallback.locator('#multi-find-status').innerText(), /cannot paint/);
    assert.ok(await fallback.locator('#multi-find-input').isDisabled());
    await fallback.close();
    results.push('Eleven other page types, 390px/320px layouts, print and unavailable-API guidance pass.');
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    const report = {result: 'PASS', chromium: browser.version(), scope: 'offline file://; no installed browser extension', results, errors, network};
    fs.writeFileSync(path.join(artifacts, 'llama-multi-find-browser.json'), JSON.stringify(report, null, 2) + '\n');
    console.log(JSON.stringify(report, null, 2));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
