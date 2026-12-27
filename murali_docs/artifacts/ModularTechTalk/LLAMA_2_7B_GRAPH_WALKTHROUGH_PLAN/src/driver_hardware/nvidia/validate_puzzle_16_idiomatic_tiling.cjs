/* Independent arithmetic, copy ownership and real browser animation checks. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const {pathToFileURL,fileURLToPath}=require('node:url');
const M=require('./puzzle_16_idiomatic_tiling_model.js');
const plan=path.resolve(__dirname,'../../..'),out=path.join(plan,'link_htmls/driver_hardware/nvidia');
const url=pathToFileURL(path.join(out,'puzzle_16_idiomatic_tiling.html')).href;
const source=fs.readFileSync(path.join(__dirname,'puzzle_16_sources/p16.mojo.txt'),'utf8');
const provenance=JSON.parse(fs.readFileSync(path.join(__dirname,'puzzle_16_sources/provenance.json'),'utf8'));
const reference=(r,c,n=9)=>18*r*c*n+(162*r+2*c)*n*(n-1)/2+18*n*(n-1)*(2*n-1)/6;
assert.equal(crypto.createHash('sha256').update(source).digest('hex'),provenance.source_sha256);
assert.equal(M.events.length,38);
let copyCount=0;
for(let block=0;block<9;block++)for(let step=0;step<38;step++) {
  const s=M.snapshot(block,step);
  const offset=step?((step-1)%12):-1;
  const tile=step===37?2:step===0?0:Math.floor((step-1)/12);
  const n=step===37?9:step===0?0:tile*3+(offset>=8?Math.min(3,offset-7):0);
  assert.equal(s.completedK,n);
  for(let r=0;r<3;r++)for(let c=0;c<3;c++) {
    const gr=Math.floor(block/3)*3+r,gc=block%3*3+c;
    assert.equal(s.accumulators[r][c],reference(gr,gc,n));
    assert.equal(s.output[gr][gc],step===37?reference(gr,gc):null);
    for(const role of ['a','b']) {
      const v=(role==='a'?s.sharedA:s.sharedB)[r][c];
      if(v.value!==null)assert.equal(v.value,role==='a'?v.row*9+v.col:2*(v.row*9+v.col));
      assert.equal(v.loader,c);
      if(s.phase==='load'&&v.state==='pending')assert.equal(role==='a'?v.col-c:v.row-r,tile*3);
      if(s.phase==='wait'||s.phase==='ready'||s.phase==='compute')assert.equal(v.state,'ready');
    }
  }
  if(s.phase==='load') {
    assert.deepEqual(s.copies.map(v=>v.loader),[0,1,2]);
    assert.equal(s.copies[1].byteOffset-s.copies[0].byteOffset,4);
    assert.equal(s.copies[2].byteOffset-s.copies[1].byteOffset,4);
    for(const v of s.copies) {
      assert.equal(v.row,s.copyRow);assert.equal(v.col,v.loader);
      assert.equal(v.globalRow,s.which==='a'?s.row0+v.row:tile*3+v.row);
      assert.equal(v.globalCol,s.which==='a'?tile*3+v.col:s.col0+v.col);
      copyCount++;
    }
  }
  for(let worker=0;worker<9;worker++)assert.equal(M.snapshot(block,step,[],worker).isLoader,worker<3);
}
assert.equal(copyCount,486);
assert.deepEqual([12,24,36].map(step=>M.snapshot(0,step).selectedAcc),[90,990,3672]);
assert.equal(M.snapshot(8,37,[],8).selectedAcc,61272);
for(const file of ['puzzle_16_idiomatic_tiling.js','puzzle_16_idiomatic_tiling.css','puzzle_16_idiomatic_tiling_model.js'])
  assert.equal(fs.readFileSync(path.join(__dirname,file),'utf8'),fs.readFileSync(path.join(out,file),'utf8'));
const helper=fs.readFileSync(path.join(out,'puzzle_16_sources/idiomatic_copy_helper.txt'),'utf8');
for(const text of ['num_busy_threads = Self.thread_layout.size()','worker_idx >= num_busy_threads','src.distribute[Self.thread_layout]'])assert(helper.includes(text));
console.log('PASS: 342 states, 486 copies, all 81 answers, loader ownership, pending/ready slots and pinned source.');
if(process.argv.includes('--math-only'))process.exit(0);

const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const seek=(page,step)=>page.locator('#tile-range').evaluate((n,value)=>{n.value=value;n.dispatchEvent(new Event('input',{bubbles:true}));},String(step));
(async()=>{
  const browser=await chromium.launch({headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    await page.goto(url);await page.clock.install();
    assert(await page.locator('#tile-controls').isVisible());
    assert.equal((await page.locator('#tile-thread-code .source-line').allTextContents()).join(''),source.split('\n').slice(201,236).join('\n')+'\n');
    await page.locator('#tile-motion').uncheck();
    // One browser pass checks every block/state/selected thread against an
    // independent closed-form dot product and source-indexing formulas.
    const checked=await page.evaluate(()=>{
      const errors=[],q=id=>document.getElementById(id),pretty=n=>n.toLocaleString('en-US');
      const ref=(r,c,n)=>18*r*c*n+(162*r+2*c)*n*(n-1)/2+18*n*(n-1)*(2*n-1)/6;
      const change=(id,value,type)=>{q(id).value=value;q(id).dispatchEvent(new Event(type,{bubbles:true}));};
      const eq=(a,b,label)=>{if(JSON.stringify(a)!==JSON.stringify(b))errors.push({label,a,b});};
      for(let block=0;block<9;block++) {
        change('tile-block',block,'change');
        for(let step=0;step<38;step++) {
          change('tile-range',step,'input');
          const phase=q('tile-wise-animation').dataset.phase;
          const local=(step-1)%12,tile=step===37?2:step===0?0:Math.floor((step-1)/12);
          const n=step===37?9:step===0?0:tile*3+(local>=8?Math.min(3,local-7):0);
          const row0=Math.floor(block/3)*3,col0=block%3*3;
          const acc=[...q('tile-path-acc').querySelectorAll('td')].map(x=>Number(x.textContent));
          eq(acc,Array.from({length:9},(_,i)=>ref(row0+Math.floor(i/3),col0+i%3,n)),`acc ${block}:${step}`);
          eq(q('tile-path-output').querySelector(`td[data-row="${row0}"][data-col="${col0}"]`).textContent,step===37?String(ref(row0,col0,9)):'·','output');
          for(let thread=0;thread<9;thread++) {
            document.querySelector(`[data-tile-thread="${thread}"]`).click();
            const r=Math.floor(thread/3),c=thread%3,watch=Object.fromEntries([...document.querySelectorAll('[data-watch]')].map(x=>[x.dataset.watch,x.textContent]));
            eq(watch.worker_idx,String(thread),'worker');eq(watch.num_busy_threads,'3 / 9','busy threads');
            eq(watch.acc,pretty(ref(row0+r,col0+c,n)),'watch acc');eq(watch.idx,['init','store'].includes(phase)?'—':String(tile),'idx');
            eq(watch.k,phase==='compute'?String(local-8):'—','k');eq(watch.copy_row,phase==='load'?String(local%3):'—','copy row');
            const note=q('tile-code-comment').textContent;
            if(phase==='load') {
              if(thread<3) {
                const role=local<3?'a':'b',lr=local%3,gr=role==='a'?row0+lr:tile*3+lr,gc=role==='a'?tile*3+thread:col0+thread;
                const v=(gr*9+gc)*(role==='a'?1:2);
                if(!note.includes(`${role}_shared[${lr},${thread}] ← ${role.toUpperCase()}[${gr},${gc}] = ${v}`))errors.push({label:'loader note',block,step,thread,note});
              } else if(!note.includes(`worker_idx=${thread} >= 3`))errors.push({label:'skip note',note});
              eq(document.querySelectorAll('[data-copy-active="true"]').length,3,'three active loader cards');
              const active=local<3?'a':'b',inactive=local<3?'b':'a';
              eq(q('tile-source-'+active).querySelectorAll('.hot').length,3,'3 adjacent source cells');
              eq(q('tile-source-'+inactive).querySelectorAll('.hot').length,0,'other matrix idle');
            }
            if(phase==='compute') {
              const k=local-8,gk=tile*3+k,a=(row0+r)*9+gk,b=2*(gk*9+col0+c);
              if(!note.includes(`a_shared[${r},${k}] = ${a} (loaded by T${k})`)||!note.includes(`b_shared[${k},${c}] = ${b} (loaded by T${c})`))errors.push({label:'operand provenance',block,step,thread,note});
              const hot=which=>[...q('tile-shared-'+which).querySelectorAll('.hot')].map(x=>[+x.dataset.row,+x.dataset.col,+x.textContent]);
              eq(hot('a'),[[r,k,a]],'A operand');eq(hot('b'),[[k,c,b]],'B operand');
            }
          }
          if(errors.length>15)return errors;
        }
      }
      return errors;
    });
    assert.deepEqual(checked,[]);
    console.log('PASS: all 3,078 block/state/thread selections, watches, copy routes and math operands.');
    // Real motion: validate all 486 transfer origins, destinations and owners.
    await page.locator('#tile-motion').check();
    const flights=await page.evaluate(()=>{
      const results=[];const q=id=>document.getElementById(id);
      for(let block=0;block<9;block++) {
        q('tile-block').value=block;q('tile-block').dispatchEvent(new Event('change'));
        for(let tile=0;tile<3;tile++)for(let offset=0;offset<6;offset++) {
          q('tile-range').value=tile*12+offset;q('tile-range').dispatchEvent(new Event('input'));
          q('tile-next').click();
          results.push({block,tile,offset,copies:[...document.querySelectorAll('.flying-value')].map(x=>({from:x.dataset.from,to:x.dataset.to,loader:+x.dataset.loader,value:+x.textContent}))});
        }
      }
      return results;
    });
    for(const entry of flights) {
      const which=entry.offset<3?'a':'b',r=entry.offset%3,row0=Math.floor(entry.block/3)*3,col0=entry.block%3*3;
      assert.deepEqual(entry.copies,[0,1,2].map(c=>{
        const gr=which==='a'?row0+r:entry.tile*3+r,gc=which==='a'?entry.tile*3+c:col0+c;
        return {from:`tile-source-${which}:${gr},${gc}`,to:`tile-shared-${which}:${r},${c}`,loader:c,value:(gr*9+gc)*(which==='a'?1:2)};
      }));
    }
    await page.selectOption('#tile-block','0');await seek(page,8);await page.locator('#tile-next').click();
    assert(await page.locator('#tile-code-comment').evaluate(n=>n.getAnimations().length>0));
    await page.locator('#tile-motion').uncheck();
    assert.equal(await page.locator('.flying-value').count(),0);
    await seek(page,36);await page.locator('#tile-motion').check();await page.locator('#tile-next').click();
    assert.equal(await page.locator('.flying-value.role-c').count(),9);
    assert.equal(await page.locator('#tile-path-output .store-pending').count(),9);
    // Playwright's JS clock does not advance the browser's animation timeline.
    await page.locator('.flying-value.role-c').evaluateAll(nodes=>
      Promise.all(nodes.flatMap(n=>n.getAnimations()).map(a=>a.finished)));
    assert.equal(await page.locator('#tile-path-output .store-pending').count(),0);
    assert.equal(await page.locator('#tile-path-output td.stored').count(),9);
    assert((await page.locator('#tile-path-status').innerText()).includes('✓ 9 final answers stored'));
    await page.locator('#tile-replay-store').click();await page.selectOption('#tile-block','8');
    assert.equal(await page.locator('.flying-value').count(),0);
    assert.equal(await page.locator('#tile-path-output .store-pending').count(),0);
    console.log('PASS: all copy flights, moving comments, store arrivals, replay and cancellation.');
    await page.locator('#tile-motion').uncheck();
    await page.selectOption('#tile-speed','350');await page.locator('#tile-play-all').click();
    await page.clock.runFor(350*(38*9+2));
    assert.equal(await page.locator('#tile-block').inputValue(),'8');
    assert.equal(await page.locator('#tile-range').inputValue(),'37');
    assert.equal(await page.locator('#tile-path-output td.stored').count(),81);
    assert.equal(await page.locator('#tile-play-all').getAttribute('aria-pressed'),'false');
    await page.locator('[data-tile-thread="0"]').focus();await page.keyboard.press('ArrowRight');
    assert.equal(await page.locator('[data-tile-thread="1"]').getAttribute('aria-pressed'),'true');
    const screenshots=process.env.PUZZLE16_SCREENSHOTS;if(screenshots)fs.mkdirSync(screenshots,{recursive:true});
    for(const theme of ['dark','light','codex']) {
      await page.selectOption('#theme-select',theme);
      for(const [width,height] of [[1440,900],[1366,768],[1280,720]]) {
        await page.setViewportSize({width,height});
        const overflow=await page.evaluate(()=>{
          const errors=[],q=id=>document.getElementById(id);
          for(const block of [0,8])for(let step=0;step<38;step++) {
            q('tile-block').value=block;q('tile-block').dispatchEvent(new Event('change'));
            q('tile-range').value=step;q('tile-range').dispatchEvent(new Event('input'));
            if(document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1)errors.push({block,step,width:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight});
            for(const e of document.querySelectorAll('.tile-thread,.matrix td,.copy-plan,.loader-chip')) {
              if(e.scrollWidth>e.clientWidth+2||e.scrollHeight>e.clientHeight+2)errors.push({block,step,element:e.className,text:e.textContent});
            }
            if(errors.length>8)return errors;
          }
          return errors;
        });
        assert.deepEqual(overflow,[],`${theme} ${width}×${height}`);
      }
      await page.setViewportSize({width:1440,height:900});await page.selectOption('#tile-block','0');await seek(page,2);
      if(screenshots)await page.screenshot({path:path.join(screenshots,`idiomatic-copy-${theme}.png`)});
      await seek(page,11);if(screenshots)await page.screenshot({path:path.join(screenshots,`idiomatic-math-${theme}.png`)});
      for(const width of [1101,768,390,320]) {
        await page.setViewportSize({width,height:850});
        for(const step of [0,2,5,7,8,11,24,37]) {
          await seek(page,step);
          assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,`mobile overflow ${theme} ${width}`);
        }
      }
    }
    await page.setViewportSize({width:390,height:844});
    await page.evaluate(()=>window.scrollTo(0,650));
    const bar=await page.locator('#tile-controls').boundingBox();assert(bar.y>=0&&bar.y<8);
    if(screenshots)await page.screenshot({path:path.join(screenshots,'idiomatic-mobile.png'),fullPage:true});
    await page.reload();assert.equal(await page.locator('#theme-select').inputValue(),'codex');
    await page.emulateMedia({reducedMotion:'reduce'});await page.locator('#tile-next').click();
    assert.equal(await page.locator('.flying-value').count(),0);
    assert.equal(await page.locator('#tile-motion').isChecked(),false);
    const ids=await page.locator('[id]').evaluateAll(ns=>ns.map(n=>n.id));assert.equal(new Set(ids).size,ids.length);
    const refs=await page.locator('a[href],script[src],link[href]').evaluateAll(ns=>ns.map(n=>n.getAttribute('href')||n.getAttribute('src')));
    for(const ref of refs)if(!ref.startsWith('http')) {
      const target=new URL(ref,url);assert(fs.existsSync(fileURLToPath(target)),ref);
    }
    const plain=await browser.newPage({javaScriptEnabled:false});await plain.goto(url);
    assert.equal(await plain.locator('#tile-source-a td').count(),81);
    assert((await plain.locator('noscript').innerText()).includes('JavaScript'));
    assert.equal((await plain.locator('#tile-thread-code .source-line').allTextContents()).join(''),source.split('\n').slice(201,236).join('\n')+'\n');
    await plain.close();
    await page.emulateMedia({reducedMotion:'no-preference'});await page.setViewportSize({width:1280,height:720});
    await page.goto(pathToFileURL(path.join(out,'puzzle_16_manual_tiling.html')).href);
    assert(await page.locator('a[href="puzzle_16_idiomatic_tiling.html"]').isVisible());
    assert.equal(await page.evaluate(()=>document.documentElement.scrollHeight>innerHeight+1),false,'manual link preserves compact layout');
    assert.deepEqual(errors,[]);
    console.log(`PASS: Chromium ${browser.version()}, desktop fit, 3 themes, mobile, all-block playback, keyboard, reduced motion, no-JS, links and source equality.`);
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
