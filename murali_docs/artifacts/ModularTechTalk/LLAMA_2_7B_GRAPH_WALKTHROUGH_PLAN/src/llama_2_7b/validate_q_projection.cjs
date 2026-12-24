/* Offline documentation checks. Run with Playwright available in NODE_PATH. */
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {fileURLToPath, pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

const out = path.resolve(__dirname, '../../link_htmls/llama_2_7b');
const repo = path.resolve(__dirname, '../../../../../..');
const url = name => pathToFileURL(path.join(out, name)).href;
const sandbox = {window: {}};
vm.runInNewContext(fs.readFileSync(path.join(out, 'sources/manifest.js'), 'utf8'), sandbox);
const manifest = sandbox.window.LLAMA_SOURCES;
const checkedSources = new Set();
let excerpts = 0, links = 0;

function checkSource(alias) {
  assert(manifest[alias], `Source alias missing: ${alias}`);
  if (checkedSources.has(alias)) return;
  const info = manifest[alias];
  for (const chunk of info.chunks) {
    vm.runInNewContext(fs.readFileSync(path.join(out, chunk), 'utf8'), sandbox);
  }
  const offline = info.chunks.map((_, i) => sandbox.window.LLAMA_CHUNKS[`${alias}:${i}`]).join('');
  assert.equal(crypto.createHash('sha256').update(offline).digest('hex'), info.sha256);
  const local = path.join(repo, info.path);
  if (fs.existsSync(local)) assert.equal(offline, fs.readFileSync(local, 'utf8'), alias);
  checkedSources.add(alias);
}

function sourceText(alias) {
  checkSource(alias);
  return manifest[alias].chunks.map((_, i) => sandbox.window.LLAMA_CHUNKS[`${alias}:${i}`]).join('');
}

async function checkLinks(page) {
  const refs = await page.locator('a[href],link[href],script[src]').evaluateAll(nodes =>
    nodes.map(n => n.getAttribute('href') || n.getAttribute('src')));
  for (const ref of refs) {
    const target = new URL(ref, page.url());
    if (target.protocol !== 'file:') continue;
    const file = fileURLToPath(target);
    assert(fs.existsSync(file), `Missing local destination: ${ref}`);
    if (target.hash && file.endsWith('.html')) {
      const id = decodeURIComponent(target.hash.slice(1));
      const document = fs.readFileSync(file, 'utf8');
      assert(document.includes(`id="${id}"`) || document.includes(`id='${id}'`), `Missing fragment: ${ref}`);
    }
    if (target.searchParams.has('file')) {
      const alias = target.searchParams.get('file');
      assert(manifest[alias], `Missing source link: ${ref}`);
      const line = Number(target.searchParams.get('line') || 1);
      assert(line >= 1 && line <= manifest[alias].lines, `Invalid source line: ${ref}`);
    }
    links++;
  }
}

(async () => {
  const browser = await chromium.launch({headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url('architecture.html'));
    await checkLinks(page);
    for (const stage of ['norm1', 'norm2', 'finalnorm', 'q']) {
      const row = page.locator(`tr:has(th a[href$="#cost-${stage}"])`);
      const expected = stage === 'q' ? 'q_projection_algo_py_mojo' : 'rmsnorm_algo_py_mojo';
      assert.equal(await row.locator('td').nth(4).locator('a').getAttribute('href'), `kernels/${expected}.html`);
    }
    const qrow = page.locator('tr:has(th a[href$="#cost-q"])');
    await qrow.getByRole('link', {name: 'Call stack tree', exact: true}).click();
    assert(page.url().endsWith('/kernels/q_projection.html'));
    await page.goto(url('architecture.html'));
    await page.locator('tr:has(th a[href$="#cost-q"])').getByRole('link', {name: 'Kernel implementation for this block'}).click();
    assert(page.url().endsWith('/kernels/q_projection_algo_py_mojo.html'));

    for (const name of ['q_projection', 'q_projection_algo_py_mojo']) {
      const relative = `kernels/${name}.html`;
      const limit = relative === 'kernels/q_projection.html' ? 144 * 1024 : 100 * 1024;
      assert(fs.statSync(path.join(out, relative)).size <= limit);
      await page.goto(url(relative));
      await checkLinks(page);
      const ids = await page.locator('[id]').evaluateAll(nodes => nodes.map(n => n.id));
      assert.equal(new Set(ids).size, ids.length, 'Duplicate HTML IDs');
      const text = await page.locator('.qp-guide').innerText();
      assert(!text.includes('QPROJECTIONTOKEN') && !text.includes('[['));
      for (const value of [512 * 4096 ** 2, 4096 ** 2, 512 * 12288 * 4096, 12288 * 4096]) {
        assert(text.includes(value.toLocaleString('en-US')), `Missing or incorrect MAC count: ${value}`);
      }
      const aliases = await page.locator('[data-source]').evaluateAll(nodes => [...new Set(nodes.map(n => n.dataset.source))]);
      aliases.forEach(checkSource);
      const snippets = await page.locator('pre[data-excerpt]').evaluateAll(nodes => nodes.map(n => ({
        alias: n.dataset.file, first: Number(n.dataset.first), last: Number(n.dataset.last), text: n.textContent,
      })));
      for (const snippet of snippets) {
        const expected = sourceText(snippet.alias).split('\n').slice(snippet.first - 1, snippet.last).join('\n');
        assert.equal(snippet.text, expected, `${snippet.alias}:${snippet.first}`);
        excerpts++;
      }
      await page.getByRole('button', {name: 'Collapse all sections'}).click();
      assert.equal(await page.locator('.qp-section[open]').count(), 0);
      const firstSummary = page.locator('.qp-section > summary').first();
      await firstSummary.focus();
      await page.keyboard.press('Enter');
      assert.equal(await page.locator('.qp-section[open]').count(), 1);
      await page.keyboard.press('Space');
      assert.equal(await page.locator('.qp-section[open]').count(), 0);
      await page.getByRole('button', {name: 'Expand all sections'}).click();
      assert.equal(await page.locator('.qp-section[open]').count(), await page.locator('.qp-section').count());
      await page.locator('[data-source]').first().click();
      await page.locator('#source-body .source-line.target').waitFor();
      assert(await page.locator('#source-card').isVisible());
      await page.locator('#source-card [data-window-close]').click();
      for (const width of [390, 1440]) {
        await page.setViewportSize({width, height: 1000});
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `Page overflow at ${width}px`);
      }
    }
    assert.equal(excerpts, 9);
    await page.getByRole('button', {name: 'Collapse all sections'}).click();
    await page.locator('a[href="#q-dot-product"]').click();
    await page.locator('#q-dot-product[open]').waitFor();
    assert(await page.locator('#q-dot-product').evaluate(n => n.open));
    assert((await page.locator('#q-dot-product').innerText()).includes('Q[5,130] = 0.5 + 2 - 3 + 8 + 0 = 7.5'));
    assert.equal([1, 2, 3, 4].reduce((sum, x, i) => sum + x * [0.5, 1, -1, 2][i], 0), 7.5);
    await page.getByRole('button', {name: 'Collapse all sections'}).click();
    await page.locator('a[href="#q-dot-product"]').click();
    await page.locator('#q-dot-product[open]').waitFor();
    await page.reload();
    assert(await page.locator('#q-dot-product').evaluate(n => n.open));

    const noJS = await browser.newContext({javaScriptEnabled: false, viewport: {width: 390, height: 844}});
    const plain = await noJS.newPage();
    for (const name of ['q_projection', 'q_projection_algo_py_mojo']) {
      await plain.goto(url(`kernels/${name}.html`));
      assert(await plain.locator('.qp-section-body').first().isVisible());
      assert.equal(await plain.locator('.qp-controls').isVisible(), false);
    }
    await noJS.close();
    for (const retired of ['reductions', 'gpu', 'math', 'rowwise', 'normalization']) {
      assert(!fs.existsSync(path.join(out, `kernels/rmsnorm_mojo_${retired}.html`)));
      assert(!fs.existsSync(path.join(__dirname, `rmsnorm_mojo_${retired}.md`)));
    }
    assert.deepEqual(errors, []);
    console.log(`PASS: ${links} local links/assets/fragments; ${excerpts} exact excerpts; ${checkedSources.size} offline source files.`);
    console.log('PASS: architecture links, arithmetic, disclosures, keyboard, hash navigation, source popup, mobile, no-JS, no page errors.');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
