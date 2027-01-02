/* Browser checks for the teaching UI; no accelerator code is executed. */
const assert = require('node:assert/strict');
const {resolve} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

(async () => {
  const path = resolve(process.argv[2] || resolve(__dirname, '../link_htmls/minimax_m2_7/kernel_math_py_mojo.html'));
  const browser = await chromium.launch({args:['--no-sandbox', '--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    await page.goto(pathToFileURL(path).href);
    const section = page.locator('#norm-math');
    assert.equal(await section.getAttribute('open'), null);
    assert.equal(await section.locator('details[open]').count(), 0);
    const ids = await section.locator('[id]').evaluateAll(nodes=>nodes.map(n=>n.id));
    assert.equal(new Set(ids).size,ids.length);
    await section.locator(':scope > summary').click();
    for (const id of ['questions','sites','equation','call-path','launch','thread','sync','memory','fusion']) {
      await section.locator('#norm-'+id+' > summary').click();
    }
    assert.match(await section.locator('#norm-questions').textContent(), /Where do grid.*Where do the private sums.*What lives in registers/s);
    const tree = (await section.locator('#norm-call-path > div > pre').allTextContents()).join('\n');
    assert.match(tree, /mo\.ReduceRmsNormOp.*MO → MAP.*MAP → MOGG.*MOGG → MGP.*createOutputStorage.*ctx\.enqueue_function.*_BlockKernel\.__call__.*row\.elementwise.*output_fn/s);
    const order = await section.locator('#norm-launch > div').evaluate(el=>Array.from(el.children).map(n=>n.id || n.textContent));
    const cap = order.findIndex(str=>/Grid cap = 148 SMs/.test(str));
    assert.deepEqual(order.slice(cap+1,cap+4),['norm-grid-cap','norm-overprovision','norm-warp-cap']);
    for (const id of ['grid-cap','overprovision','warp-cap','accessors','destination','thread-map','gpu-body','private-sum','warp-sum','block-sum']) {
      const cell = section.locator('#norm-'+id);
      assert.equal(await cell.getAttribute('open'), null);
      await cell.locator(':scope > summary').click();
    }
    const captures = section.locator('#norm-accessors details').first();
    await captures.locator('summary').click();
    for (const [name, color] of [['{var input}','shape'], ['{var output}','output'], ['gamma','shape'], ['output_fn','output']]) {
      assert(await captures.locator('mark.hl-'+color).getByText(name,{exact:true}).count(),name);
    }
    const watch = section.locator('[data-rms-watch]');
    async function stage(n) {
      await watch.locator('[data-rms-step]').evaluate((node,value)=>{node.value=String(value);node.dispatchEvent(new Event('input',{bubbles:true}));},n);
      assert.equal(await watch.getAttribute('data-stage'),String(n));
    }
    for (let i=0;i<12;i++) {
      await stage(i);
      assert.match(await watch.locator('[data-rms-stage]').textContent(),new RegExp('^'+(i+1)+'/12'));
      assert.doesNotMatch(await watch.locator('[data-rms-vars]').textContent(),/\{(?:SHAPE|OUTPUT|GPU|SYNC):/);
      assert((await watch.locator('[data-rms-code]').textContent()).length>30);
      if (i === 3) assert.match(await watch.locator('[data-rms-vars]').textContent(),/input\[5,2144:2152\]/);
      if (i === 6) assert.match(await watch.locator('[data-rms-vars]').textContent(),/6656, 6656, 10240, 10240, 2304, 2304, 4096, 4096/);
      if (i === 8) {
        assert.match(await watch.locator('[data-rms-code]').textContent(),/barrier\(\).*barrier\(\)/s);
        assert.match(await watch.locator('[data-rms-vars]').textContent(),/barrier 3/);
        assert.match(await watch.locator('[data-rms-vector-title]').textContent(),/whole-row sum/);
        for (const text of await watch.locator('[data-rms-vector] .rms-slot').allTextContents()) assert.match(text,/46592$/);
      }
      if (i === 10) {
        const text = await watch.locator('[data-rms-vars]').textContent();
        assert.match(text,/output\[5,96:104\] = 0\.255859375/);
        assert.match(text,/output\[5,2144:2152\] = 1\.28125/);
        assert.match(text,/30912/);
        assert.match(text,/35008/);
      }
    }

    // Read rendered results for every thread, then check against a direct full row.
    await stage(10);
    const samples = await watch.evaluate(el=>{
      const node=el.querySelector('[data-rms-thread]');
      return Array.from({length:256},(_,tid)=>{
        node.value=String(tid);node.dispatchEvent(new Event('change',{bubbles:true}));
        return {tid,text:el.querySelector('[data-rms-vars]').textContent};
      });
    });
    const x = Array.from({length:3072},(_,d)=>Math.floor(d/512)+1);
    const ssq = x.reduce((s,v)=>s+v*v,0);
    assert.equal(ssq,46592);
    const inv = 1/Math.sqrt(ssq/x.length+1e-6);
    function bf16(value) {
      const buf=new ArrayBuffer(4), floats=new Float32Array(buf), bits=new Uint32Array(buf);
      floats[0]=value; bits[0]=(bits[0]+32767+((bits[0]>>>16)&1))&0xffff0000;
      return floats[0];
    }
    const reference=x.map(v=>bf16(v*inv));
    const covered=new Set();
    for (const sample of samples) {
      const groups=[...sample.text.matchAll(/output\[5,(\d+):(\d+)\] = ([\d.]+)/g)];
      assert.equal(groups.length,sample.tid<128?2:1,sample.tid);
      for (const [,start,end,value] of groups) {
        assert.equal(+end-(+start),8);
        for (let d=+start;d<+end;d++) {
          assert(d>=0 && d<3072);
          assert(!covered.has(d),`duplicate channel ${d}`);
          covered.add(d); assert.equal(+value,reference[d],`thread ${sample.tid}, channel ${d}`);
        }
      }
    }
    assert.equal(covered.size,3072);

    await watch.locator('[data-rms-thread]').fill('128');
    await watch.locator('[data-rms-thread]').dispatchEvent('change');
    await stage(3);
    assert.match(await watch.locator('[data-rms-vars]').textContent(),/3072 < 3072 is false/);
    assert.match(await watch.locator('[data-rms-vector-title]').textContent(),/out of range/);
    await stage(8);
    assert.match(await watch.locator('[data-rms-vars]').textContent(),/Every thread reads/);

    await watch.locator('[data-rms-block]').fill('63');
    await watch.locator('[data-rms-block]').dispatchEvent('change');
    await watch.locator('[data-rms-site]').selectOption('final');
    assert.equal(await watch.getAttribute('data-row'),'7');
    assert.match(await watch.locator('[data-rms-context]').textContent(),/grid=\(8,1,1\)/);
    await stage(11);
    assert.match(await watch.locator('[data-rms-vars]').textContent(),/7\+8=15 ≥ num_rows\(8\)/);
    assert(await watch.locator('[data-rms-next]').isDisabled());
    await watch.locator('[data-rms-prev]').click();
    assert.equal(await watch.getAttribute('data-stage'),'10');
    await watch.locator('[data-rms-first]').click();
    assert.equal(await watch.getAttribute('data-stage'),'0');
    assert(await watch.locator('[data-rms-prev]').isDisabled());
    await watch.locator('[data-rms-play]').click();
    await page.waitForTimeout(2150);
    assert.equal(await watch.getAttribute('data-stage'),'1');
    await section.locator('#norm-thread > summary').click();
    await page.waitForFunction(()=>document.querySelector('[data-rms-play]').textContent==='Play');
    assert.equal(await watch.locator('[data-rms-play]').textContent(),'Play');
    await section.locator('#norm-thread > summary').click();

    // Every watch scene must open the exact source line in the offline viewer.
    for (const index of [0,7,8,10]) {
      await stage(index);
      const [popup] = await Promise.all([page.waitForEvent('popup'),watch.locator('[data-rms-source] a').click()]);
      await popup.waitForFunction(()=>window.DEEP_SOURCE_TEXT);
      const anchor=new URL(popup.url()).hash.substring(1);
      assert((await popup.locator('#'+anchor).textContent()).length>4);
      await popup.close();
    }
    for (const width of [1440,820,390]) {
      await page.setViewportSize({width,height:1000});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2),width);
    }
    await page.setViewportSize({width:1440,height:1000});
    await watch.locator('[data-rms-site]').selectOption('pre');
    await watch.locator('[data-rms-block]').fill('5');
    await watch.locator('[data-rms-block]').dispatchEvent('change');
    await watch.locator('[data-rms-thread]').fill('12');
    await watch.locator('[data-rms-thread]').dispatchEvent('change');
    await stage(8);
    await watch.screenshot({path:resolve(process.env.TMPDIR || '/tmp','minimax-stage02-watch.png')});
    assert.deepEqual(errors,[]);
    console.log('Stage 02 passed: collapsed cells, capture colours, tuning Q&A placement, 12 watch steps, all 256 threads / 3072 channels, barriers, site switches, playback, source tabs and responsive layout.');
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
