/* Independent dot products, pipeline lifetime checks and real browser interactions. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {execFileSync}=require('node:child_process');
const {pathToFileURL,fileURLToPath}=require('node:url');
const M=require('./qkv_projection_model.js');
const plan=path.resolve(__dirname,'../..');
const output=path.join(plan,'link_htmls/llama_2_7b/kernels');
const filename=path.join(output,'q_projection_algo_py_mojo.html');
const repo=path.resolve(plan,'../../../..');
const relative=path.relative(repo,filename);
const url=pathToFileURL(filename).href;
const baseline=execFileSync('git',['show','HEAD:'+relative],{cwd:repo,encoding:'utf8',maxBuffer:1024*1024});
const oracleInputs=(m,n,k,fixture)=>fixture==='sparse'?
  [k<4?k+1:0,k<4?[0.5,1,-1,2][k]:0]:
  [(m%4+1)*(k%4+1),(n%4+1)*(Math.floor(n/4096)+1)*(Math.floor(k/32)%3+1)/8];
const roundReference=value=>{
  if (!value) return value;
  const quantum=2**(Math.floor(Math.log2(Math.abs(value)))-7);
  const scaled=value/quantum, low=Math.floor(scaled), fraction=scaled-low;
  return (fraction<.5?low:fraction>.5?low+1:low%2===0?low:low+1)*quantum;
};
let prefixChecks=0;
for (const fixture of ['dense','sparse']) {
  for (let row=0;row<4;row++) for(let col=0;col<4;col++) for(let projection=0;projection<3;projection++) {
    const m=row+4,n=projection*4096+128+col;
    let expected=0;
    assert.equal(M.prefix(m,n,0,fixture),expected);
    for (let k=0;k<4096;k++) {
      const [a,w]=oracleInputs(m,n,k,fixture);
      expected=Math.fround(expected+Math.fround(a*w));
      assert.equal(M.prefix(m,n,k+1,fixture),expected);
      assert.deepEqual(M.operands(m,n,k,fixture),{a,w});
      assert.equal(M.bf16(a),a);assert.equal(M.bf16(w),w);
      prefixChecks++;
    }
    assert.equal(M.bf16(expected),roundReference(expected));
  }
}
assert.equal(M.prefix(5,130,32),60);
assert.equal(M.prefix(5,130,64),180);
assert.equal(M.prefix(5,130,96),360);
assert.equal(M.prefix(5,130,4096),15300);
assert.equal(M.bf16(15300),15296);
assert.equal(M.bf16(7.5),7.5);
for (const value of [1.00390625,1.01171875,256.5,257,259,-257,-259]) {
  assert.equal(M.bf16(value),roundReference(value));
}
assert.deepEqual(M.config.grid,[96,4,1]);
assert.deepEqual(M.config.block,[128,1,1]);
assert.equal(M.config.sharedBytes,4*(128*32+128*32)*2);
assert.equal(384*128*128,512*12288);
assert.equal(4*32*128,128*128);
assert.equal(M.events.length,904);
assert.equal(M.castStep,900);
let completed=0;
const live=Array(4).fill(null);
for (let step=0;step<M.events.length;step++) {
  const e=M.events[step];
  if (e.phase==='prefetch') {
    const slot=e.copyChunk%4;
    assert(live[slot]===null||live[slot].consumed,'Copy must not overwrite an unconsumed chunk');
    live[slot]={chunk:e.copyChunk,consumed:false,ready:false};
  }
  if (e.phase==='wait') {
    assert.equal(live[e.chunk%4].chunk,e.chunk);
    live[e.chunk%4].ready=true;
  }
  if (e.phase==='fragments'||e.phase==='mma') {
    assert.equal(live[e.chunk%4].chunk,e.chunk);
    assert.equal(live[e.chunk%4].ready,true);
  }
  if (e.phase==='mma') completed+=16;
  assert.equal(e.completedK,completed);
  if (e.phase==='keep') live[e.chunk%4].consumed=true;
  const s=M.snapshot({step});
  assert.equal(s.acc,M.prefix(5,130,completed));
  if (e.phase==='mma') assert.equal(s.products.reduce((sum,p)=>sum+p.product,0),s.acc-s.previous);
  const expectedSample=e.phase==='prefetch'?e.copyChunk*32:
    e.chunk*32+((e.half===1||(e.half===undefined&&e.completedK>e.chunk*32+16))?16:0);
  assert.equal(s.sampleStart,expectedSample);
  for(const fixture of ['dense','sparse']) {
    const sample=M.snapshot({step,fixture}).sample;
    for(let i=0;i<4;i++) {
      const [a,w]=oracleInputs(5,130,expectedSample+i,fixture);
      assert.deepEqual(sample[i],{k:expectedSample+i,a,w});
    }
  }
  assert.equal(s.stored,step>=902);
}
for (const fixture of ['dense','sparse']) for(let rowTile=0;rowTile<4;rowTile++) {
  for(let columnTile=0;columnTile<96;columnTile++) for(let warp=0;warp<4;warp++) {
    const s=M.snapshot({rowTile,columnTile,warp,fixture,step:903});
    assert(s.row>=rowTile*128&&s.row<(rowTile+1)*128);
    assert(s.column>=columnTile*128&&s.column<(columnTile+1)*128);
    assert.equal(s.row,s.warpRow+5);assert.equal(s.column,s.warpColumn+2);
    assert.equal(s.ownerThread,warp*32+21);assert.equal(s.storeThread,warp*32+8);
    assert.equal(s.rounded,roundReference(s.final));
    assert.equal(s.feature,s.column%4096);
    assert.equal(s.projection,['Q','K','V'][Math.floor(columnTile/32)]);
    assert(s.peers.every(p=>p.row>=s.warpRow&&p.row<s.warpRow+64&&p.column>=s.warpColumn&&p.column<s.warpColumn+64));
  }
}
for (const name of ['qkv_projection_model.js','qkv_projection_animation.js','qkv_projection_animation.css','q_projection_algo_py_mojo.js']) {
  assert.equal(fs.readFileSync(path.join(__dirname,name),'utf8'),fs.readFileSync(path.join(output,name),'utf8'));
}
console.log('Math PASS: '+prefixChecks+' independent prefix checks; 904 pipeline states; all 384 blocks × four warps × two fixtures.');
if (process.argv.includes('--math-only')) process.exit(0);
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const shotDir=process.env.QKV_SCREENSHOTS;
if (shotDir) fs.mkdirSync(shotDir,{recursive:true});
const seek=async(page,step)=>page.locator('#qkv-step').evaluate((node,value)=>{
  node.value=String(value);node.dispatchEvent(new Event('input',{bubbles:true}));
},step);
const select=async(page,id,value)=>page.selectOption('#qkv-'+id,String(value));
(async()=>{
  const browser=await chromium.launch({headless:true});
  const errors=[];
  const page=await browser.newPage({viewport:{width:1440,height:900}});
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(url+'#q-math-overview');
  await page.locator('#qkv-controls').waitFor({state:'visible'});
  assert(await page.locator('#q-4a').evaluate(n=>n.open));
  assert(await page.locator('#q-math-overview').evaluate(n=>n.open));
  assert.equal(await page.locator('#qkv-animation').getAttribute('data-phase'),'plan');
  assert.match(await page.locator('#qkv-map-w').getAttribute('aria-label'),/4096 input-feature rows, 12288 output-feature columns/);
  assert.match(await page.locator('#qkv-w-storage').textContent(),/Wstack\[128:256,0:32\]ᵀ/);
  const weightBands=await page.locator('#qkv-map-w > .qkv-q-band, #qkv-map-w > .qkv-k-band, #qkv-map-w > .qkv-v-band').evaluateAll(nodes=>
    nodes.map(n=>['x','y','width','height'].map(attr=>Number(n.getAttribute(attr)))));
  assert.deepEqual(weightBands,[[0,0,128,96],[128,0,128,96],[256,0,128,96]],'WQᵀ, WKᵀ and WVᵀ must run across columns');
  const content=await page.evaluate(old=>{
    const before=new DOMParser().parseFromString(old,'text/html');
    const changed=[];
    for (const node of before.querySelectorAll('.q-topic')) {
      if (node.id!=='q-math-overview'&&document.getElementById(node.id)?.innerHTML!==node.innerHTML) changed.push(node.id);
    }
    const ids=[...document.querySelectorAll('[id]')].map(n=>n.id);
    const links=[...document.querySelectorAll('#qkv-animation a[href]')].map(n=>n.href);
    return {changed,ids,links,unresolved:document.body.textContent.includes('QIMPLREF')};
  },baseline);
  assert.deepEqual(content.changed,[],'Existing detailed topics must be preserved');
  assert.equal(new Set(content.ids).size,content.ids.length,'Unique IDs');
  assert.equal(content.unresolved,false);
  for (const link of content.links) {
    const parsed=new URL(link);
    if (parsed.protocol==='file:') assert(fs.existsSync(fileURLToPath(parsed)));
    if (parsed.pathname===new URL(url).pathname&&parsed.hash) assert.equal(await page.locator(parsed.hash).count(),1);
  }
  await page.locator('#qkv-animation').evaluate(n=>n.scrollIntoView());
  const domChecks=await page.evaluate(()=>{
    const errors=[];
    const q=id=>document.getElementById('qkv-'+id);
    const set=(id,value,type)=>{q(id).value=String(value);q(id).dispatchEvent(new Event(type,{bubbles:true}));};
    const val=id=>Number(q(id).textContent.replaceAll(',',''));
    const rect=id=>Object.fromEntries(['x','y','width','height'].map(attr=>[attr,Number(q(id).getAttribute(attr))]));
    const independent=(m,n,count,fixture)=>{
      let result=0;
      for(let k=0;k<count;k++) {
        const a=fixture==='sparse'?(k<4?k+1:0):(m%4+1)*(k%4+1);
        const w=fixture==='sparse'?(k<4?[.5,1,-1,2][k]:0):(n%4+1)*(Math.floor(n/4096)+1)*(Math.floor(k/32)%3+1)/8;
        result=Math.fround(result+a*w);
      }
      return result;
    };
    let checks=0;
    for (const fixture of ['dense','sparse']) {
      set('fixture',fixture,'change');
      for(let step=0;step<904;step++) {
        set('step',step,'input');
        const root=q('animation'),m=val('watch-m'),n=val('watch-n'),count=Number(root.dataset.completedK);
        const expected=independent(m,n,count,fixture);
        if (val('watch-acc')!==expected||val('acc')!==expected) errors.push({step,fixture,expected});
        const products=[...q('products').children];
        if(products.length!==16||q('lanes').children.length!==32) errors.push({step,reason:'cell count'});
        const globalStored=q('c-stored').getAttribute('visibility')==='visible';
        if (globalStored!==(step>=902)) errors.push({step,reason:'premature store'});
        const a=rect('a-select'),w=rect('w-select'),c=rect('c-select'),column=rect('w-column');
        // The displayed B operand is [K,N]: its columns match C; its rows match X's K columns.
        if(w.x!==c.x||w.width!==c.width||w.y/96!==a.x/384||w.height/96!==a.width/384)
          errors.push({step,fixture,reason:'transposed weight tile does not match X and C'});
        if(w.width/384*12288!==128||w.height/96*4096!==32||column.x!==c.x||column.y!==0||column.height!==96)
          errors.push({step,fixture,reason:'weight operand must highlight 32 K rows × 128 output columns'});
        const k0=w.y/96*4096,n0=w.x/384*12288;
        if(q('w-region').textContent!==`k rows ${k0}–${k0+31} · output columns ${n0}–${n0+127}`||
           q('w-storage').textContent!==`Selected 32 × 128 view = stored Wstack[${n0}:${n0+128},${k0}:${k0+32}]ᵀ`)
          errors.push({step,fixture,reason:'displayed selection and stored slice disagree'});
        checks++;
      }
    }
    set('fixture','dense','change');
    for(const row of [0,3]) for(const projection of [0,1,2]) for(const col of [0,31]) for(let warp=0;warp<4;warp++) {
      set('row',row,'change');set('projection',projection,'change');set('column',col,'change');
      q('warps').querySelector('[data-qkv-warp="'+warp+'"]').click();
      set('chunk',127,'change');set('step',903,'input');
      const m=val('watch-m'),n=val('watch-n');
      if(m!==row*128+Math.floor(warp/2)*64+5||n!==(projection*32+col)*128+warp%2*64+2) errors.push({row,projection,col,warp,reason:'coordinates'});
      if(val('acc')!==independent(m,n,4096,'dense')) errors.push({row,projection,col,warp,reason:'final arithmetic'});
      if(Number(q('w-select').getAttribute('x'))!==(projection*32+col)*4||Number(q('w-select').getAttribute('y'))!==127*.75)
        errors.push({row,projection,col,reason:'Wstack.T selection'});
      if(Number(q('a-select').getAttribute('x'))!==127*3) errors.push({row,projection,col,reason:'A chunk selection'});
      checks++;
    }
    return {errors,checks};
  });
  assert.deepEqual(domChecks.errors,[]);
  await select(page,'row',0);await select(page,'projection',0);await select(page,'column',1);
  await page.locator('[data-qkv-warp="0"]').click();
  await page.locator('#qkv-reset').click();
  await page.locator('#qkv-next').click();
  await page.waitForFunction(()=>document.querySelectorAll('.qkv-flight').length===2);
  const flightStart=await page.locator('.qkv-flight').first().evaluate(n=>n.getBoundingClientRect().left);
  await page.waitForTimeout(120);
  const flightLater=await page.locator('.qkv-flight').first().evaluate(n=>n.getBoundingClientRect().left);
  assert.notEqual(flightStart,flightLater,'Copy packets must move');
  await page.locator('#qkv-reset').click();
  assert.equal(await page.locator('.qkv-flight').count(),0);
  assert.equal(await page.locator('#qkv-animation').getAttribute('data-completed-k'),'0');
  await page.locator('#qkv-finish').click();
  assert.match(await page.locator('#qkv-description').textContent(),/Remaining chunks were evaluated/);
  assert.equal(await page.locator('#qkv-watch-acc').textContent(),'15,300');
  assert.equal(await page.locator('#qkv-c-stored').getAttribute('visibility'),'hidden');
  await page.locator('#qkv-next').click(); // regroup
  await page.locator('#qkv-next').click(); // store
  await page.waitForFunction(()=>document.getElementById('qkv-store-status').textContent.includes('✓'));
  assert.match(await page.locator('#qkv-store-status').textContent(),/15,296/);
  await page.locator('#qkv-whole-grid').click();
  assert.equal(await page.locator('#qkv-all-stored').getAttribute('visibility'),'visible');
  assert.match(await page.locator('#qkv-grid-note').textContent(),/6,291,456/);
  await page.locator('#qkv-reset').click();
  assert.equal(await page.locator('#qkv-all-stored').getAttribute('visibility'),'hidden');
  await seek(page,901);
  await page.locator('#qkv-next').click();
  await page.locator('#qkv-reset').click();
  await page.waitForTimeout(750);
  assert.equal(await page.locator('#qkv-c-stored').getAttribute('visibility'),'hidden','Canceled store must not write after reset');
  assert.equal(await page.locator('.qkv-flight').count(),0);
  await seek(page,901);
  await page.locator('#qkv-next').click();
  await page.locator('#q-math-overview').evaluate(n=>{n.open=false;});
  await page.waitForTimeout(100);
  await page.locator('#q-math-overview').evaluate(n=>{n.open=true;});
  assert.match(await page.locator('#qkv-store-status').textContent(),/✓/,'Hiding a store settles the current state');
  await select(page,'speed',100);
  await seek(page,899);
  await page.locator('#qkv-play').click();
  await page.waitForFunction(()=>document.getElementById('qkv-animation').dataset.phase==='consumer');
  assert.equal(await page.locator('#qkv-play').getAttribute('aria-pressed'),'false');
  await page.locator('#qkv-play').click();
  await page.waitForFunction(()=>Number(document.getElementById('qkv-animation').dataset.step)>0);
  await page.locator('#q-math-overview').evaluate(n=>{n.open=false;});
  await page.waitForFunction(()=>document.getElementById('qkv-play').getAttribute('aria-pressed')==='false');
  await page.locator('#q-math-overview').evaluate(n=>{n.open=true;});
  await select(page,'speed',950);
  const metrics=[];
  for(const theme of ['dark','light','codex']) {
    await page.selectOption('#theme-select',theme);
    for (const [width,height] of [[1440,900],[1366,768],[1280,720],[768,900],[390,844],[320,720]]) {
      await page.setViewportSize({width,height});
      await seek(page,6);
      await page.locator('#qkv-animation').evaluate(n=>n.scrollIntoView());
      const measurement=await page.evaluate(()=>{
        const root=document.getElementById('qkv-animation'),workspace=root.querySelector('.qkv-workspace');
        return {width:innerWidth,height:innerHeight,rootHeight:root.getBoundingClientRect().height,
          workspaceBottom:workspace.getBoundingClientRect().bottom,overflow:document.documentElement.scrollWidth-innerWidth,
          clipped:[...root.querySelectorAll('.qkv-products>div,.qkv-peers>span,.qkv-work,.qkv-map,.qkv-slots>div,.qkv-sample-values>span')].filter(n=>n.scrollWidth>n.clientWidth+2).map(n=>n.className||n.tagName)};
      });
      metrics.push({theme,...measurement});
      assert(measurement.overflow<=1,JSON.stringify(measurement));
      assert.deepEqual(measurement.clipped,[],JSON.stringify(measurement));
      if(shotDir&&((width===1440)||(width===390&&theme==='light'))) await page.screenshot({path:path.join(shotDir,'qkv-'+theme+'-'+width+'.png'),fullPage:width===390});
    }
  }
  await page.setViewportSize({width:1440,height:900});
  await page.emulateMedia({reducedMotion:'reduce'});
  await seek(page,0);
  await page.locator('#qkv-next').click();
  assert.equal(await page.locator('.qkv-flight').count(),0);
  await seek(page,901);await page.locator('#qkv-next').click();
  assert.match(await page.locator('#qkv-store-status').textContent(),/✓/);
  await seek(page,0);
  await page.locator('#qkv-step').focus();
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.locator('#qkv-animation').getAttribute('data-step'),'1');
  await page.locator('#qkv-detail').click();
  assert(await page.locator('#q-input-staging').evaluate(n=>n.open));
  await page.goto(url);
  assert.equal(await page.locator('#q-math-overview').evaluate(n=>n.open),false);
  const nojs=await browser.newPage({javaScriptEnabled:false,viewport:{width:390,height:844}});
  await nojs.goto(url);
  await nojs.locator('#q-4a>summary').click();
  await nojs.locator('#q-math-overview>summary').click();
  assert(await nojs.locator('#qkv-animation noscript').isVisible());
  assert.equal(await nojs.locator('#qkv-map-a').count(),1);
  assert((await nojs.locator('#q-math-overview').textContent()).includes('One connected')===false);
  await nojs.close();
  for(const guide of ['a100_execution_hardware.html','a100_matmul_config_selection.html']) {
    await page.goto(pathToFileURL(path.resolve(output,'../../driver_hardware/nvidia',guide)).href);
  }
  assert.deepEqual(errors,[]);
  if(shotDir)fs.writeFileSync(path.join(shotDir,'results.json'),JSON.stringify({prefixChecks,domChecks:domChecks.checks,metrics,errors},null,2));
  console.log('Browser PASS: '+domChecks.checks+' numeric/coordinate states; transposed W maps, transfers, BF16 store, cancellation, playback, themes, responsive layouts, keyboard, links, no-JS and existing topics.');
  console.log(JSON.stringify(metrics));
  await browser.close();
})().catch(error=>{console.error(error);process.exit(1);});
