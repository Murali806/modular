/* CPU/offline checks for the combined 08–10 guides; no MAX or GPU execution. */
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const vm=require('node:vm'), crypto=require('node:crypto'), os=require('node:os');
const {pathToFileURL,fileURLToPath}=require('node:url');
const {chromium}=require('playwright');
const out=path.resolve(__dirname,'../../link_htmls/llama_2_7b');
const repo=path.resolve(__dirname,'../../../../../..');
const sandbox={window:{}};
vm.runInNewContext(fs.readFileSync(path.join(out,'sources/manifest.js'),'utf8'),sandbox);
const manifest=sandbox.window.LLAMA_SOURCES, loaded=new Map();
const screenshots=fs.mkdtempSync(path.join(os.tmpdir(),'fused-attention-'));
let links=0,excerpts=0;
function source(alias){
  if(loaded.has(alias))return loaded.get(alias);
  const info=manifest[alias];assert(info,alias);
  for(const chunk of info.chunks)vm.runInNewContext(fs.readFileSync(path.join(out,chunk),'utf8'),sandbox);
  const text=info.chunks.map((_,i)=>sandbox.window.LLAMA_CHUNKS[`${alias}:${i}`]).join('');
  assert.equal(crypto.createHash('sha256').update(text).digest('hex'),info.sha256);
  if(fs.existsSync(path.join(repo,info.path)))assert.equal(text,fs.readFileSync(path.join(repo,info.path),'utf8'));
  loaded.set(alias,text);return text;
}
function arithmetic(){
  const near=(a,b)=>assert(Math.abs(a-b)<1e-9,`${a} != ${b}`);
  const scores=Array.from({length:512},(_,j)=>j<128?0:j<256?Math.log(2):j<302?Math.log(4):Math.log(1024));
  const values=Array.from({length:512},(_,j)=>Array.from({length:128},(_,d)=>{
    const v=j<128?10:j<256?20:j<302?40:1000;
    return d===0?v:v+d/8+(j%7)/32;
  }));
  // Use actual 128-channel dot products for the synthetic operand definition.
  const q=[Math.sqrt(128),...Array(127).fill(0)];
  const scaled=scores.map(s=>q.reduce((sum,x,d)=>sum+x*(d===0?s:0),0)/Math.sqrt(128));
  for(const query of [0,63,127,128,301,511]){
    const visible=scaled.slice(0,query+1), max=Math.max(...visible);
    const weights=visible.map(s=>Math.exp(s-max)), denominator=weights.reduce((a,b)=>a+b,0);
    const dense=Array.from({length:128},(_,d)=>weights.reduce((a,w,j)=>a+w*values[j][d],0)/denominator);
    near(weights.reduce((a,w)=>a+w/denominator,0),1);
    for(const bn of [32,64,128,256]){
      let m=-Infinity,l=0,u=Array(128).fill(0),states=[];
      for(let first=0;first<512;first+=bn){
        const ids=Array.from({length:bn},(_,i)=>first+i).filter(j=>j<512&&j<=query);
        if(!ids.length)continue;
        const nm=Math.max(m,...ids.map(j=>scaled[j])),alpha=Math.exp(m-nm);
        const e=ids.map(j=>Math.exp(scaled[j]-nm));
        l=l*alpha+e.reduce((a,b)=>a+b,0);
        u=u.map((v,d)=>v*alpha+e.reduce((a,w,i)=>a+w*values[ids[i]][d],0));
        m=nm;states.push([m,l,u[0]]);
      }
      u.forEach((v,d)=>near(v/l,dense[d]));
      if(query===301&&bn===128){
        assert.equal(states.length,3);
        for(const [i,l0,u0] of [[0,128,1280],[1,192,3200],[2,142,3440]]){
          near(states[i][1],l0);near(states[i][2],u0);
          near(states[i][0]*Math.LOG2E,i);
        }
        near(u[0]/l,13760/568);near(u[0]/l,3440/142);
      }
    }
  }
  assert.equal(2*128,256);assert.equal(32*128,4096);
  console.log('PASS: full 512-key / 128-channel dense versus online attention, six query rows and four tile sizes.');
}
(async()=>{
  arithmetic();
  const browser=await chromium.launch({headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1600,height:1000}}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));page.on('requestfailed',r=>errors.push(r.url()));
    for(const name of ['qk','qk_algo_py_mojo']){
      const file=path.join(out,'kernels',name+'.html'),url=pathToFileURL(file).href;
      await page.goto(url);assert(fs.statSync(file).size<100*1024);
      assert.equal(await page.locator('.q-section[open]').count(),0);
      const ids=await page.locator('[id]').evaluateAll(ns=>ns.map(n=>n.id));assert.equal(ids.length,new Set(ids).size);
      for(const ref of await page.locator('a[href],link[href],script[src]').evaluateAll(ns=>ns.map(n=>n.getAttribute('href')||n.getAttribute('src')))){
        const target=new URL(ref,url);if(target.protocol!=='file:')continue;
        const targetFile=fileURLToPath(target);assert(fs.existsSync(targetFile),ref);
        if(target.hash){const raw=fs.readFileSync(targetFile,'utf8'),id=decodeURIComponent(target.hash.slice(1));assert(raw.includes(`id="${id}"`)||raw.includes(`id='${id}'`),ref);}
        if(target.searchParams.has('file')){const text=source(target.searchParams.get('file')),line=+target.searchParams.get('line');assert(line>0&&line<=text.split('\n').length,ref);}
        links++;
      }
      await page.getByRole('button',{name:'Expand all sections',exact:true}).click();
      const body=await page.locator('main').textContent();assert(!body.includes('[[')&&!body.includes('ATTENTIONFFNTOKEN'));
      for(const e of await page.locator('pre[data-file]').evaluateAll(ns=>ns.map(n=>({alias:n.dataset.file,first:+n.dataset.first,last:+n.dataset.last,text:n.textContent})))){
        assert.equal(e.text,source(e.alias).split('\n').slice(e.first-1,e.last).join('\n'));excerpts++;
      }
      if(name==='qk'){
        const tree=await page.locator('.study-tree').textContent();
        for(const label of ['08 · SCORE TILE','09 · SCALE + CAUSAL MASK','09 · ONLINE SOFTMAX','10 · WEIGHTED VALUES','E · HEAD MERGE'])assert(tree.includes(label));
      }else{
        for(const id of ['mask','online','weighted-values','worked-row','head-merge'])assert.equal(await page.locator('#'+id).count(),1);
        const worked=await page.locator('#worked-row').textContent();assert(worked.includes('13760 / 568'));assert(worked.includes('3440 / 142'));assert(worked.includes('24.225352112676'));
        assert(await page.locator('.q-source .mk,.q-source .mn').count()>0);
      }
      for(const id of await page.locator('.q-section').evaluateAll(ns=>ns.map(n=>n.id))){
        await page.goto(url+'#'+id);assert(await page.locator('#'+id).evaluate(n=>n.open));await page.reload();assert(await page.locator('#'+id).evaluate(n=>n.open));
      }
      await page.goto(url+'#'+(name==='qk'?'call-stack':'worked-row'));
      for(const theme of ['dark','light','codex']){
        await page.selectOption('#theme-select',theme);assert.equal(await page.locator('html').getAttribute('data-theme'),theme);
        assert.notEqual(...await page.locator('.q-section').first().evaluate(n=>[getComputedStyle(n).color,getComputedStyle(n).backgroundColor]));
      }
      await page.getByRole('button',{name:'Expand all sections',exact:true}).click();
      for(const width of [1600,900,390]){
        await page.setViewportSize({width,height:1000});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      }
      await page.setViewportSize({width:1600,height:1000});
      await page.goto(url+'#'+(name==='qk'?'combined':'worked-row'));
      await page.screenshot({path:path.join(screenshots,name+'.png')});
      const nojs=await browser.newContext({javaScriptEnabled:false});const plain=await nojs.newPage();await plain.goto(url);
      await plain.locator('.q-section>summary').first().click();assert(await plain.locator('.q-content').first().isVisible());await nojs.close();
    }
    await page.goto(pathToFileURL(path.join(out,'architecture.html')).href);
    const row=page.locator('tr:has(th a[href$="#cost-qk"])');
    assert.equal(await row.getByRole('link',{name:'Call stack tree',exact:true}).getAttribute('href'),'kernels/qk.html');
    assert.equal(await row.getByRole('link',{name:'Kernel implementation for this block',exact:true}).getAttribute('href'),'kernels/qk_algo_py_mojo.html');
    assert.deepEqual(errors,[]);
    console.log(`PASS: ${links} links/assets/fragments, ${loaded.size} source files, ${excerpts} exact excerpts; themes, mobile, deep links and no-JavaScript reading.`);
    console.log('Screenshots: '+screenshots);
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
