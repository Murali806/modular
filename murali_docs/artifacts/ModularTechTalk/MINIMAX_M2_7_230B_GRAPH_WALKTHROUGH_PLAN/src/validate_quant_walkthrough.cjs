/* Browser checks for the FP8 teaching UI; no accelerator code is executed. */
const assert = require('node:assert/strict');
const {resolve} = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

(async () => {
  const file = resolve(process.argv[2] || resolve(__dirname,'../link_htmls/minimax_m2_7/kernel_math_py_mojo.html'));
  const browser = await chromium.launch({args:['--no-sandbox','--disable-dev-shm-usage']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1100}});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    await page.goto(pathToFileURL(file).href);
    const section=page.locator('#quant-math');
    assert.equal(await section.getAttribute('open'),null);
    assert.equal(await section.locator('details[open]').count(),0);
    const ids=await section.locator('[id]').evaluateAll(nodes=>nodes.map(n=>n.id));
    assert.equal(ids.length,new Set(ids).size);
    await section.locator(':scope > summary').click();
    for(const name of ['questions','shapes','equation','call-path','launch','thread','sync','memory','dot-product','fusion']) {
      await section.locator('#quant-'+name+' > summary').click();
    }
    const questions=await section.locator('#quant-questions').textContent();
    for(const text of ['Why eight GPUs','private values','Registers','cap']) assert(questions.includes(text),text);
    const tree=await section.locator('#quant-call-path pre').first().textContent();
    assert.match(tree,/mo\.custom.*MO custom op → MAP.*MAP → MOGG.*MOGG → MGP.*createOutputStorage.*QuantizeDynamicScaledFloat8.execute.*ctx.enqueue_function.*_QuantizeFp8Kernel.__call__.*lane_group_max\[8\].*scales.store.*output.store/s);
    assert.match(await section.locator('#quant-fusion').textContent(),/group_size.*full row width.*multiply_before_cast=True/s);
    // Repeated helper names also occur in the per-tensor quantizer; show the selected groupwise source.
    const geometry=section.locator('#quant-launch > div > details').filter({hasText:'Source excerpt · derive SIMD width'});
    assert.match(await geometry.locator('pre').textContent(),/_SUBWARP_BLOCK_WARPS.*rows_per_block/s);
    const launch=section.locator('#quant-launch > div > details').filter({hasText:'Source excerpt · kernel state, coverage grid'});
    assert.match(await launch.locator('pre').textContent(),/row_bounded=row_bounded.*grid_dim=\(grid_rows, num_groups, 1\)/s);
    for(const name of ['objects','numbers','edge-cases','accessors','destinations','cap','tuning','thread-map','body-order']) {
      const cell=section.locator('#quant-'+name);
      assert.equal(await cell.getAttribute('open'),null);
      await cell.locator(':scope > summary').click();
    }
    const adapter=section.locator('#quant-accessors details').first();
    await adapter.locator('summary').click();
    for(const name of ['{var input}','input_fn','input','_lambda_load']) {
      assert(await adapter.locator('mark.hl-shape').getByText(name,{exact:true}).count(),name);
    }
    for(const name of ['output','scales','OutputTensor']) {
      assert(await adapter.locator('mark.hl-output').getByText(name,{exact:true}).count(),name);
    }

    const watch=section.locator('[data-fp8-watch]');
    async function phase(n) {
      await watch.locator('[data-fp8-step]').evaluate((node,n)=>{node.value=String(n);node.dispatchEvent(new Event('input',{bubbles:true}));},n);
      assert.equal(await watch.getAttribute('data-stage'),String(n));
    }
    async function control(name,value) {
      await watch.locator('[data-fp8-'+name+']').fill(String(value));
      await watch.locator('[data-fp8-'+name+']').dispatchEvent('change');
    }
    async function audit(){return JSON.parse(await watch.getAttribute('data-audit'));}
    for(let step=0;step<14;step++) {
      await phase(step);
      assert.match(await watch.locator('[data-fp8-stage]').textContent(),new RegExp('^'+(step+1)+'/14'));
      assert((await watch.locator('[data-fp8-code]').textContent()).length>30);
      assert.doesNotMatch(await watch.locator('[data-fp8-vars]').textContent(),/\{(?:SHAPE|OUTPUT|GPU|SYNC|MEM):/);
      if(step===3) assert.match(await watch.locator('[data-fp8-vars]').textContent(),/input\[5,320:336\]/);
      if(step===5) assert.match(await watch.locator('[data-fp8-vars]').textContent(),/After this round=\[5, 6, 7, 7, 5, 6, 7, 7\]/);
      if(step===9) {
        assert.match(await watch.locator('[data-fp8-vars]').textContent(),/Leader thread 40/);
        assert.match(await watch.locator('[data-fp8-vars]').textContent(),/scales\[2,5\]=0.015625/);
        assert.match(await watch.locator('[data-fp8-vars]').textContent(),/532/);
      }
      if(step===11) {
        assert.match(await watch.locator('[data-fp8-vars]').textContent(),/output\[5,320:336\] = \[320,/);
        assert.match(await watch.locator('[data-fp8-vars]').textContent(),/15680/);
      }
    }

    // All 128 displayed thread results in this block, compared with a direct row formula.
    await phase(11);
    const samples=await watch.evaluate(el=>{
      const node=el.querySelector('[data-fp8-thread]');
      return Array.from({length:128},(_,tid)=>{
        node.value=String(tid);node.dispatchEvent(new Event('change',{bubbles:true}));
        return {state:JSON.parse(el.dataset.audit),text:el.querySelector('[data-fp8-vars]').textContent};
      });
    });
    const written=new Set(), scaleWriters=new Set();
    const fp8Base=[64,-128,192,-256,320,-384,448,-448];
    for(const {state:s,text} of samples) {
      assert(s.live);
      const logicalRow=Math.floor(s.tid/8);
      const col=256+(s.tid%8)*16;
      assert.equal(s.row,logicalRow);assert.equal(s.col,col);
      const factor=2**((logicalRow+2)%3-1);
      assert.equal(s.scale,factor/64);
      assert.deepEqual(s.rounds[3],Array(8).fill(7*factor));
      const expected=Array(16).fill(fp8Base[s.tid%8]);
      if(s.tid%8===0){expected[0]=64;expected[1]=72;scaleWriters.add(`2,${logicalRow}`);}
      assert.deepEqual(s.quantized,expected);
      assert.match(text,new RegExp('output\\['+logicalRow+','+col+':'+(col+16)+'\\] = \\['));
      for(let d=col;d<col+16;d++) {
        const key=logicalRow*3072+d;
        assert(!written.has(key));written.add(key);
      }
    }
    assert.equal(written.size,16*128);assert.equal(scaleWriters.size,16);

    await control('thread',40);
    await phase(10);
    let state=await audit();
    assert.deepEqual(state.vector.slice(0,2),[1.0625,1.09375]);
    assert.deepEqual(state.quantized.slice(0,2),[64,72]);
    assert.deepEqual(state.reconstructed.slice(0,2),[1,1.125]);
    await watch.locator('[data-fp8-values]').selectOption('zero');
    state=await audit();
    assert.equal(state.scale,0);assert.equal(state.reciprocal,0);assert.deepEqual(state.quantized,Array(16).fill(0));
    await watch.locator('[data-fp8-values]').selectOption('tiny');
    state=await audit();
    assert(state.scale>0);assert.equal(state.reciprocal,0);assert(state.quantized.every(v=>v===0));
    await watch.locator('[data-fp8-values]').selectOption('clip');
    await control('thread',46);
    state=await audit();
    assert.equal(state.amax,1792);assert.equal(state.quantized[0],448);
    assert(Math.abs(state.reconstructed[0]-1200)<0.001);

    await watch.locator('[data-fp8-values]').selectOption('normal');
    await control('rows',61);await control('bx',3);await control('thread',127);
    state=await audit();
    assert.equal(state.row,63);assert.equal(state.live,false);assert.equal(state.paddedRows,64);
    await phase(11);
    assert.match(await watch.locator('[data-fp8-vars]').textContent(),/skip output.store/);
    assert.match(await watch.locator('[data-fp8-stores]').textContent(),/scales\[2,63\]: skip/);
    await control('rows',1);
    state=await audit();
    assert.equal(state.gx,1);assert.equal(state.bx,0);assert.equal(state.paddedRows,4);
    await control('thread',0);await control('group',23);
    state=await audit();
    assert.equal(state.row,0);assert.equal(state.col,2944);assert.equal(state.scaleOffset,23*4*4);

    // Source links open complete offline files at their exact highlighted line.
    for(const step of [0,3,5,8,9,11,13]) {
      await phase(step);
      const [popup]=await Promise.all([page.waitForEvent('popup'),watch.locator('[data-fp8-source] a').click()]);
      await popup.waitForFunction(()=>window.DEEP_SOURCE_TEXT);
      const anchor=new URL(popup.url()).hash.substring(1);
      assert((await popup.locator('#'+anchor).textContent()).length>4);
      await popup.close();
    }
    await phase(13);assert(await watch.locator('[data-fp8-next]').isDisabled());
    await watch.locator('[data-fp8-prev]').click();assert.equal(await watch.getAttribute('data-stage'),'12');
    await watch.locator('[data-fp8-first]').click();assert(await watch.locator('[data-fp8-prev]').isDisabled());
    await watch.locator('[data-fp8-play]').click();
    await page.waitForTimeout(1950);assert.equal(await watch.getAttribute('data-stage'),'1');
    await section.locator('#quant-thread > summary').click();
    await page.waitForFunction(()=>document.querySelector('[data-fp8-play]').textContent==='Play');
    await section.locator('#quant-thread > summary').click();

    for(const width of [1440,820,390]) {
      await page.setViewportSize({width,height:1100});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2),width);
    }
    await page.setViewportSize({width:1440,height:1100});
    await control('rows',64);await control('bx',0);await control('group',2);await control('thread',44);
    await phase(9);
    await watch.screenshot({path:resolve(process.env.TMPDIR || '/tmp','minimax-stage03-watch.png')});
    assert.deepEqual(errors,[]);
    console.log('Stage 03 passed: collapsed cells, call tree, input/output highlights, 14 source-linked steps, '
      + 'all 128 block threads, rounding/zero/tiny/clipping, inactive rows/padding, playback, source tabs and responsive layout.');
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
