/* CPU/offline validation of the static combined reader. No MAX/GPU execution. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const vm = require('node:vm');
const os = require('node:os');
const {pathToFileURL, fileURLToPath} = require('node:url');
const {chromium} = require('playwright');
const out = path.resolve(__dirname, '../../link_htmls/llama_2_7b');
const repo = path.resolve(__dirname, '../../../../../..');
const book = path.join(out, 'full_call_stack.html');
const bookURL = pathToFileURL(book).href;
const inventory = JSON.parse(fs.readFileSync(path.join(out, 'full_call_stack_inventory.json')));
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'full-call-stack-'));
const sandbox = {window: {}};
vm.runInNewContext(fs.readFileSync(path.join(out, 'sources/manifest.js'), 'utf8'), sandbox);
const manifest = sandbox.window.LLAMA_SOURCES;
const loaded = new Map();
let linkCount = 0, excerptCount = 0;

function source(alias) {
  if (loaded.has(alias)) return loaded.get(alias);
  const info = manifest[alias];
  assert(info, `Unlisted source: ${alias}`);
  for (const chunk of info.chunks)
    vm.runInNewContext(fs.readFileSync(path.join(out, chunk), 'utf8'), sandbox);
  const text = info.chunks.map((_, i) => sandbox.window.LLAMA_CHUNKS[`${alias}:${i}`]).join('');
  assert.equal(crypto.createHash('sha256').update(text).digest('hex'), info.sha256, alias);
  const original = path.join(repo, info.path);
  if (fs.existsSync(original)) assert.equal(text, fs.readFileSync(original, 'utf8'), alias);
  loaded.set(alias, text);
  return text;
}

function arithmetic() {
  const mib = 1024 ** 2, near = (a, b) => assert(Math.abs(a-b) < 1e-10, `${a} != ${b}`);
  assert.equal(4096*4096*2/mib, 32);
  assert.equal(12288*4096*2/mib, 96);
  assert.equal(512*12288*2/mib, 12);
  assert.equal(32000*4096*2/mib, 250);
  assert.equal(11008*4096*2/mib, 86);
  assert.equal(22016*4096*2/mib, 172);
  assert.equal(4*(128*32+128*32)*2, 65536);
  assert.equal(Math.ceil(512/128)*Math.ceil(22016/128), 688);
  assert.equal(11008/128, 86);
  assert.equal(11008/32, 344);
  assert.equal(Math.floor((301%128)/64)*2+Math.floor((500%128)/64), 1);
  assert.equal(11008+500, 11508);
  assert.equal(Math.ceil(512*12288/8/256), 3072);
  assert.equal(Math.floor(301/128), 2); assert.equal(301%128, 45);
  assert.equal([3,1,5,2][Math.floor(301/128)], 5);
  const offsets = [0,3,5], lengths = [7,11], row = 4;
  const bi = offsets.findIndex((start, i) => i < lengths.length && start <= row && row < offsets[i+1]);
  assert.equal(bi, 1); assert.equal(row-offsets[bi], 1);
  assert.equal(lengths[bi]+row-offsets[bi], 12);
  assert.equal(4096+2*128, 4352); assert.equal(4352+64, 4416);

  // Full 512-key teaching example: compare tiled correction with dense causal softmax.
  const scores = Array.from({length:512}, (_, k) => k<128?0:k<256?Math.log(2):Math.log(4));
  const values = Array.from({length:512}, (_, k) => k<128?10:k<256?20:40);
  const visible = scores.slice(0,302), max = Math.max(...visible);
  const weights = visible.map(s => Math.exp(s-max));
  const dense = weights.reduce((sum,w,k) => sum+w*values[k],0)/weights.reduce((a,b)=>a+b,0);
  let m = -Infinity, l = 0, u = 0;
  for (let start = 0; start < 512; start += 128) {
    const keys = Array.from({length:128},(_,k)=>start+k).filter(k=>k<=301);
    if (!keys.length) continue;
    const nm = Math.max(m,...keys.map(k=>scores[k])), alpha = Math.exp(m-nm);
    l = alpha*l + keys.reduce((sum,k)=>sum+Math.exp(scores[k]-nm),0);
    u = alpha*u + keys.reduce((sum,k)=>sum+Math.exp(scores[k]-nm)*values[k],0);
    m = nm;
  }
  near(l,142); near(u,3440); near(u/l,dense); near(dense,24.225352112676056);
  console.log('PASS: full-shape byte counts, FFN block/warp coordinates, RoPE/KV indices and online-softmax correction.');
}

function luminance(rgb) {
  const c = rgb.match(/[\d.]+/g).slice(0,3).map(Number).map(x => {
    x /= 255; return x <= .04045 ? x/12.92 : ((x+.055)/1.055)**2.4;
  });
  return c[0]*.2126+c[1]*.7152+c[2]*.0722;
}

(async () => {
  arithmetic();
  assert.equal(inventory.length,23);
  assert(fs.statSync(book).size < 2*1024*1024);
  const browser = await chromium.launch({headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1600,height:1000}});
    const originalPage = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('requestfailed', r => errors.push(r.url()));
    await page.goto(bookURL);
    assert.equal(await page.locator('.chapter.stage').count(),23);
    assert.equal(await page.locator('.chapter[open]').count(),0);
    for (const id of ['objects','setup','compiler','runtime','host-result','references'])
      assert.equal(await page.locator('#'+id).count(),1,id);
    const ids = await page.locator('[id]').evaluateAll(nodes=>nodes.map(n=>n.id));
    assert.equal(ids.length,new Set(ids).size,'Duplicate HTML IDs');
    const mainText = await page.locator('main').textContent();
    assert(!mainText.includes('FULLSTACKREFERENCE'));
    assert(!mainText.includes('[[module|'));

    // Compare DOM text against the original independently loaded stage pages.
    const originals = new Map();
    for (const item of inventory) {
      if (!originals.has(item.page)) {
        const originalFile = path.join(out,'kernels',item.page);
        await originalPage.goto(pathToFileURL(originalFile).href);
        const id = item.page === 'tokenizer.html' ? 'tokenizer-full-stack-body'
          : item.page === 'embedding.html' ? 'embedding-call-stack-body' : item.section;
        if (item.snapshot && !fs.readFileSync(originalFile,'utf8').includes(`id="${id}"`))
          await originalPage.setContent(fs.readFileSync(path.join(__dirname,item.snapshot),'utf8'));
        await originalPage.locator('#'+id).waitFor({state:'attached'});
        const raw = await originalPage.locator('#'+id).evaluate(node=>({
          text:node.textContent,
          highlights:[...node.querySelectorAll('mark,.qp-sky-highlight,.qp-dialect-prefix')]
            .map(n=>({text:n.textContent,cls:n.className})),
        }));
        originals.set(item.page,raw);
      }
      const original = originals.get(item.page);
      const prefix = '#stage-'+String(item.stage).padStart(2,'0')+' .preserved';
      assert.equal(await page.locator(prefix).textContent(),original.text,item.page);
      for (const mark of original.highlights) {
        if (!mark.cls) continue;
        const selector = prefix+' .'+mark.cls.trim().split(/\s+/).join('.');
        const kept = await page.locator(selector).allTextContents();
        assert(kept.includes(mark.text),`Missing original highlight: ${mark.cls} ${item.page}`);
      }
    }
    console.log('PASS: all 23 copied sections match their original pages in browser text; original highlights retained.');

    const refs = await page.locator('a[href],link[href],script[src]').evaluateAll(nodes=>nodes.map(n=>({
      url:n.getAttribute('href')||n.getAttribute('src'),target:n.getAttribute('target'),
    })));
    const idCache = new Map();
    for (const ref of refs) {
      const target = new URL(ref.url,bookURL);
      if (target.protocol!=='file:') continue;
      const file = fileURLToPath(target);
      assert(fs.existsSync(file),`Missing linked file: ${ref.url}`);
      if (target.hash && file.endsWith('.html')) {
        let available = idCache.get(file);
        if (!available) {
          available = await page.evaluate(raw=>[...new DOMParser().parseFromString(raw,'text/html')
            .querySelectorAll('[id]')].map(n=>n.id),fs.readFileSync(file,'utf8'));
          idCache.set(file,available);
        }
        const fragment = decodeURIComponent(target.hash.slice(1));
        // Original tokenizer/embedding pages inject their complete tree on load.
        if (!available.includes(fragment)) {
          await originalPage.goto(pathToFileURL(file).href);
          assert.equal(await originalPage.locator('[id='+JSON.stringify(fragment)+']').count(),1,ref.url);
        }
      }
      if (target.searchParams.has('file')) {
        const alias = target.searchParams.get('file'), text=source(alias);
        const line = +target.searchParams.get('line');
        assert(line>0 && line<=text.split('\n').length,ref.url);
        assert.equal(ref.target,'_blank',`Source link should open a new tab: ${ref.url}`);
      }
      linkCount++;
    }
    for (const e of await page.locator('pre[data-file]').evaluateAll(nodes=>nodes.map(n=>({
      alias:n.dataset.file,first:+n.dataset.first,last:+n.dataset.last,text:n.textContent,
    })))) {
      assert.equal(e.text,source(e.alias).split('\n').slice(e.first-1,e.last).join('\n'));
      excerptCount++;
    }
    await originalPage.goto(pathToFileURL(path.join(out,'architecture.html')).href);
    const header=originalPage.locator('th[scope="col"]:has-text("Explore this stage")');
    assert.equal(await header.locator('a[href="full_call_stack.html"]').count(),1);

    for (const id of ['objects','compiler','runtime','stage-06','stage-14','host-result','s03-q-compile-mgp']) {
      await page.goto(bookURL+'#'+id);
      assert(await page.locator('#'+id).evaluate(node=>{
        for (let p=node;p;p=p.parentElement) if (p.tagName==='DETAILS'&&!p.open) return false;
        return true;
      }),id);
    }
    await page.goto(bookURL+'#compiler');
    for (const theme of ['dark','light','codex']) {
      await page.selectOption('#theme-select',theme);
      assert.equal(await page.locator('html').getAttribute('data-theme'),theme);
      const colours = await page.locator('.legend mark').evaluateAll(nodes=>nodes.map(n=>({
        cls:n.className, fg:getComputedStyle(n).color,bg:getComputedStyle(n).backgroundColor,
      })));
      for (const c of colours) {
        const x=luminance(c.fg),y=luminance(c.bg),ratio=(Math.max(x,y)+.05)/(Math.min(x,y)+.05);
        assert(ratio>=4.5,`${theme} ${c.cls} contrast ${ratio}`);
      }
      await page.screenshot({path:path.join(scratch,'compiler-'+theme+'.png')});
    }
    await page.selectOption('#theme-select','dark');
    await page.getByRole('button',{name:'Expand all',exact:true}).click();
    assert.equal(await page.locator('main details:not([open])').count(),0);
    for (const width of [1600,1000,390]) {
      await page.setViewportSize({width,height:1000});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`Overflow at ${width}px`);
    }
    await page.goto(bookURL+'#objects');
    await page.screenshot({path:path.join(scratch,'objects-mobile.png')});
    await page.setViewportSize({width:1600,height:1000});
    for (const id of ['objects','stage-03','stage-06','stage-08','stage-14','host-result']) {
      await page.goto(bookURL+'#'+id);
      await page.screenshot({path:path.join(scratch,id+'.png')});
    }
    await page.getByRole('button',{name:'Collapse all',exact:true}).click();
    assert.equal(await page.locator('main details[open]').count(),0);
    await page.reload();
    assert.equal(await page.locator('html').getAttribute('data-theme'),'dark');

    const nojs = await browser.newContext({javaScriptEnabled:false});
    const plain = await nojs.newPage();
    await plain.goto(bookURL);
    await plain.locator('#objects>summary').click();
    assert(await plain.locator('#objects>.content').isVisible());
    assert((await plain.locator('#objects').textContent()).includes('Graph(name="llama3"'));
    await nojs.close();
    assert.deepEqual(errors,[]);
    console.log(`PASS: ${linkCount} links/assets/fragments; ${loaded.size} checked source files; ${excerptCount} exact excerpts.`);
    console.log('PASS: header link, nested deep links, theme persistence/contrast, desktop/mobile containment and no-JavaScript reading.');
    console.log('Screenshots: '+scratch);
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
