/* Verify complete source fidelity, numerical examples and the actual readers. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const http=require('node:http');
const {createHash}=require('node:crypto');
const {pathToFileURL,fileURLToPath}=require('node:url');
const base=path.resolve(__dirname,'../..'),repo=path.resolve(base,'../../../..');
const folder=path.join(base,'link_htmls/llama_2_7b/kernels');
const entry=path.join(folder,'q_projection_algo_py_mojo.html');
const url=pathToFileURL(entry).href;
const sandbox={window:{}};
vm.runInNewContext(fs.readFileSync(path.join(folder,'qkv_source_catalog.js'),'utf8'),sandbox);
vm.runInNewContext(fs.readFileSync(path.join(folder,'../sources/manifest.js'),'utf8'),sandbox);
const catalog=JSON.parse(JSON.stringify(sandbox.window.QKVSourceCatalog));
const files=new Map(catalog.files.map(f=>[f.id,f]));
const nodes=new Map(catalog.nodes.map(n=>[n.id,n]));
const stops=catalog.nodes.filter(n=>n.file),texts=new Map();
const lines=text=>text.replace(/\n$/,'').split('\n');
assert.equal(nodes.size,catalog.nodes.length,'Unique stop IDs');
assert.equal(files.size,catalog.files.length,'Unique files');
let totalLines=0;
for(const file of files.values()) {
  const original=fs.readFileSync(path.join(repo,file.path),'utf8');
  const raw=fs.readFileSync(path.join(folder,file.raw),'utf8');
  assert.equal(raw,original,`Entire file, byte for byte: ${file.path}`);
  vm.runInNewContext(fs.readFileSync(path.join(folder,file.script),'utf8'),sandbox);
  const payload=sandbox.window.QKVCodeFiles[file.id];
  assert.equal(payload.text,original,`Complete script payload: ${file.path}`);
  assert.equal(createHash('sha256').update(original).digest('hex'),file.sha256);
  assert.equal(payload.sha256,file.sha256);
  assert.equal(Buffer.byteLength(original),file.bytes);
  assert.equal(lines(original).length,file.lines);
  const link=new URL(file.sourcePrefix+'1',url);
  if(link.protocol==='file:') {
    assert(fs.existsSync(fileURLToPath(link)),link.href);
    const originalView=sandbox.window.LLAMA_SOURCES[link.searchParams.get('file')];
    assert(originalView,`Source explorer alias for ${file.id}`);
    assert.equal(originalView.sha256,file.sha256,`Source explorer shows the same complete file: ${file.id}`);
    assert.equal(originalView.lines,file.lines);
  }
  texts.set(file.id,original);totalLines+=file.lines;
}
assert.equal(totalLines,catalog.totalLines);
for(const node of catalog.nodes) {
  let parent=node.parent;const seen=new Set([node.id]);
  while(parent) {
    assert(nodes.has(parent),`Parent of ${node.id}`);
    assert(!seen.has(parent),`No cycle at ${node.id}`);
    seen.add(parent);parent=nodes.get(parent).parent;
  }
  if(!node.file)continue;
  assert(node.first>=1&&node.first<=node.line&&node.line<=node.last&&node.last<=files.get(node.file).lines);
  const note=catalog.notes[node.note];
  assert(note.title&&note.diagram&&note.explanation&&note.watches.length);
}
for(const name of ['qkv_source_walkthrough.js','qkv_source_walkthrough.css']) {
  assert.equal(fs.readFileSync(path.join(folder,name),'utf8'),fs.readFileSync(path.join(__dirname,name),'utf8'));
}
new vm.Script(fs.readFileSync(path.join(folder,'qkv_source_walkthrough.js'),'utf8'));
assert(Buffer.byteLength(fs.readFileSync(entry))<=200*1024,'Keep the HTML lightweight');
console.log(`Source PASS: ${files.size} complete files, ${totalLines} lines, ${stops.length} complete source stops, exact hashes and payloads.`);
if(process.argv.includes('--static-only'))process.exit(0);

// Independent scalar sums for the two documented Q[5,130] fixtures.
const dense=[0],sparse=[0];
for(let k=0;k<4096;k++) {
  dense.push(Math.fround(dense.at(-1)+[2,4,6,8][k%4]*[.375,.75,1.125][Math.floor(k/32)%3]));
  sparse.push(Math.fround(sparse.at(-1)+([.5,2,-3,8][k]||0)));
}
assert.equal(dense[4096],15300);assert.equal(sparse[4096],7.5);
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const shots=process.env.QKV_SCREENSHOTS;
if(shots)fs.mkdirSync(shots,{recursive:true});
const wait=(page,number,id)=>page.waitForFunction(({number,id})=>{
  const root=document.getElementById('q-source-'+number);
  return root.dataset.loading==='false'&&(!id||root.dataset.current===id);
},{number,id});
const choose=async(page,number,id)=>{
  await page.locator('#q-source-'+number+' [data-action=stop]').selectOption(id);await wait(page,number,id);
};
async function checkRendered(page,number,file,first,last) {
  const actual=await page.locator('#q-source-'+number).evaluate(root=>({
    first:Number(root.dataset.first),last:Number(root.dataset.last),file:root.dataset.file,
    rows:[...root.querySelectorAll('.qfs-code-line')].map(row=>({n:Number(row.dataset.line),code:row.querySelector('code').textContent})),
    links:[...root.querySelectorAll('.qfs-gutter a')].filter((_,i,all)=>i===0||i===all.length-1).map(a=>a.getAttribute('href')),
  }));
  assert.equal(actual.file,file.id);assert.equal(actual.first,first);assert.equal(actual.last,last);
  assert.deepEqual(actual.rows.map(row=>row.n),Array.from({length:last-first+1},(_,i)=>first+i));
  assert.deepEqual(actual.rows.map(row=>row.code),lines(texts.get(file.id)).slice(first-1,last),`Rendered verbatim: ${file.path}:${first}-${last}`);
  assert.deepEqual(actual.links,[file.sourcePrefix+first,...(first===last?[]:[file.sourcePrefix+last])]);
}

(async()=>{
  const browser=await chromium.launch({headless:true});let server;
  try {
    const context=await browser.newContext({viewport:{width:1440,height:1000}});
    const page=await context.newPage(),errors=[],network=[],assets=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url()))network.push(r.url());if(r.url().includes('/qkv_full_sources/'))assets.push(r.url());});
    await page.goto(url);
    assert.equal(await page.locator('.q-source-reader[data-ready=true]').count(),0,'Readers load only when opened');
    assert.equal(assets.length,0,'No full files loaded while collapsed');
    await page.locator('.q-nav a[href="#q-full-source"]').click();await wait(page,5);
    assert.equal(await page.locator('#q-source-5 [data-action=scope]').inputValue(),'file');
    assert.equal(await page.locator('#q-source-5 .qfs-watch').isVisible(),false);
    for(const [i,file] of catalog.files.entries()) {
      await page.locator('#q-source-5 button[data-file="'+file.id+'"]').click();
      await wait(page,5,stops.find(n=>n.file===file.id).id);
      await checkRendered(page,5,file,1,file.lines);
      if((i+1)%11===0)console.log(`Browser: ${i+1}/${files.size} complete files verified.`);
    }
    assert.equal(new Set(assets).size,files.size);
    assert.equal(assets.length,files.size,'Shared loader downloads each file once');
    await page.locator('.q-nav a[href="#q-source-call-tree"]').click();await wait(page,6);
    assert.equal(await page.locator('#q-source-6 [data-action=scope]').inputValue(),'definition');
    assert.equal(await page.locator('#q-source-6 [data-stop]').count(),stops.length);
    await page.locator('#q-source-6 [data-action=watch]').click();
    for(const [i,node] of stops.entries()) {
      await choose(page,6,node.id);
      await checkRendered(page,6,files.get(node.file),node.first,node.last);
      const note=await page.locator('#q-source-6 .qfs-watch').textContent();
      assert(note.includes(catalog.notes[node.note].title));assert(!note.includes('{{'));
      assert.equal(await page.locator('#q-source-6 .qfs-current').getAttribute('data-line'),String(node.line));
      assert.equal(await page.locator('#q-source-6 button[data-stop="'+node.id+'"]').getAttribute('aria-current'),'step');
      if((i+1)%20===0)console.log(`Browser: ${i+1}/${stops.length} complete definitions and watch panels verified.`);
    }
    assert.equal(assets.length,files.size,'Both sections share source payloads');
    assert(await page.locator('#q-source-6 [data-action=next]').isDisabled());
    await page.locator('#q-source-6 [data-action=previous]').click();await wait(page,6,stops.at(-2).id);
    await page.locator('#q-source-6 [data-action=next]').click();await wait(page,6,stops.at(-1).id);
    await choose(page,6,stops[0].id);assert(await page.locator('#q-source-6 [data-action=previous]').isDisabled());
    await page.locator('#q-source-6 [data-action=collapse-tree]').click();
    assert.equal(await page.locator('#q-source-6 [data-branch]:not([hidden])').count(),0);
    await page.locator('#q-source-6 [data-action=expand-tree]').click();
    assert.equal(await page.locator('#q-source-6 [data-branch][hidden]').count(),0);
    await page.locator('#q-source-6 [data-toggle=trace]').click();
    assert(await page.locator('#q-source-6 [data-branch=trace]').getAttribute('hidden')!==null);
    await choose(page,6,'concat');
    assert.equal(await page.locator('#q-source-6 [data-branch=trace]').getAttribute('hidden'),null);
    assert.equal(await page.locator('#q-source-6 .qfs-example-controls').isVisible(),false,'No unrelated K controls on Python notes');

    // The same barrier definition is called for input readiness and output staging.
    for(const id of ['output-barrier','input-barrier']) {
      await choose(page,6,id);
      await page.locator('#q-source-6 .qfs-current [data-comment]').click();await wait(page,6,id);
      assert.equal(await page.locator('#q-source-6 [data-view=watch-title]').textContent(),catalog.notes[nodes.get(id).note].title);
    }

    await choose(page,6,'tensor-mma');
    await page.locator('#q-source-6 [data-action=watch]').click();
    assert.equal(await page.locator('#q-source-6 .qfs-watch').isVisible(),false);
    await page.locator('#q-source-6 [data-comment=tensor-mma]').click();await wait(page,6,'tensor-mma');
    assert.equal(await page.locator('#q-source-6 .qfs-watch').isVisible(),true);
    assert.equal(await page.locator('#q-source-6 [data-action=scope]').inputValue(),'definition','Watch button preserves scope');
    const numeric=await page.locator('#q-source-6').evaluate(root=>{
      const input=name=>root.querySelector('[data-action='+name+']');
      const set=(name,value)=>{input(name).value=String(value);input(name).dispatchEvent(new Event('change',{bubbles:true}));};
      const result=[];
      for(const fixture of ['dense','sparse'])for(let j=0;j<128;j++)for(let half=0;half<2;half++) {
        set('fixture',fixture);set('chunk',j);set('half',half);
        result.push({fixture,j,half,acc:Number(root.dataset.exampleAcc),final:Number(root.dataset.exampleFinal),rounded:Number(root.dataset.exampleRounded)});
      }
      return result;
    });
    for(const r of numeric) {
      const ref=r.fixture==='dense'?dense:sparse;
      assert.equal(r.acc,ref[r.j*32+(r.half+1)*16]);assert.equal(r.final,ref[4096]);
      assert.equal(r.rounded,r.fixture==='dense'?15296:7.5);
    }
    await page.locator('#q-source-6 [data-action=fixture]').selectOption('dense');
    assert((await page.locator('#q-source-6 [data-view=diagram]').textContent()).includes('k=4080…4095'),'Coordinate indices remain ungrouped');
    await page.locator('#q-source-6 [data-action=find]').fill('num_m_mmas');
    await page.locator('#q-source-6 [data-action=find]').press('Enter');
    assert((await page.locator('#q-source-6 .qfs-current code').textContent()).includes('num_m_mmas'));
    const found=await page.locator('#q-source-6 .qfs-current').getAttribute('data-line');
    await page.locator('#q-source-6 [data-action=find-next]').click();
    assert.notEqual(await page.locator('#q-source-6 .qfs-current').getAttribute('data-line'),found);
    await page.locator('#q-source-6 [data-action=find]').fill('no_such_identifier_12345');
    await page.locator('#q-source-6 [data-action=find-next]').click();
    assert.equal(await page.locator('#q-source-6 [data-view=find-status]').textContent(),'No match in this view.');

    // Check the exact text handed to the browser's clipboard API.
    await page.evaluate(()=>Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async text=>{window.copiedSource=text;}}}));
    await page.locator('#q-source-6 [data-action=copy]').click();
    const mma=nodes.get('tensor-mma'),tensor=files.get(mma.file);
    assert.equal(await page.evaluate(()=>window.copiedSource),lines(texts.get(mma.file)).slice(mma.first-1,mma.last).join('\n')+'\n');
    await page.locator('#q-source-6 [data-action=scope]').selectOption('file');await wait(page,6,'tensor-mma');
    await checkRendered(page,6,tensor,1,tensor.lines);
    await page.locator('#q-source-6 [data-action=copy]').click();
    assert.equal(await page.evaluate(()=>window.copiedSource),texts.get(mma.file));
    await page.locator('#q-source-6 [data-action=scope]').selectOption('definition');await wait(page,6,'tensor-mma');
    await page.locator('#q-source-6 [data-action=line]').fill('1');
    await page.locator('#q-source-6 [data-action=line]').press('Enter');await wait(page,6,'tensor-mma');
    assert.equal(await page.locator('#q-source-6 [data-action=scope]').inputValue(),'file');
    assert.equal(await page.locator('#q-source-6 .qfs-current').getAttribute('data-line'),'1');
    assert(page.url().endsWith('#q-source-6-file-'+tensor.id+'-L1'));
    await page.reload();await wait(page,6);
    assert.equal(await page.locator('#q-source-6 .qfs-current').getAttribute('data-line'),'1','File/line deep links survive reload');
    await choose(page,6,'tensor-mma');
    await page.locator('#q-source-6 .qfs-fallback a[href^="#"]').click();await wait(page,5,'tensor-mma');
    assert(await page.locator('#q-full-source').evaluate(el=>el.open),'Cross-view link opens section 5');

    for(const number of [5,6]) {
      await page.goto(url+'#q-source-'+number+'-node-'+(number===5?'concat':'tensor-mma'));await wait(page,number);
      await page.locator('#q-source-'+number+' [data-action=watch]').click();
      for(const theme of ['dark','light','codex']) {
        await page.selectOption('#theme-select',theme);
        for(const width of [1440,1280,768,390,320]) {
          await page.setViewportSize({width,height:1000});
          const bounds=await page.locator('#q-source-'+number).evaluate(root=>({
            root:root.scrollWidth-root.clientWidth,
            page:document.documentElement.scrollWidth-document.documentElement.clientWidth,
            table:root.querySelector('.qfs-watch table').getBoundingClientRect().width,
            watch:root.querySelector('.qfs-watch').clientWidth,
            control:root.querySelector('.qfs-controls').scrollWidth-root.querySelector('.qfs-controls').clientWidth,
          }));
          assert(bounds.root<=1&&bounds.page<=1&&bounds.control<=1,JSON.stringify({number,theme,width,bounds}));
          assert(bounds.table<=bounds.watch,JSON.stringify({number,theme,width,bounds}));
          if(shots&&[1440,390].includes(width)) {
            await page.locator('#q-source-'+number).scrollIntoViewIfNeeded();
            await page.screenshot({path:path.join(shots,`qkv-source-${number}-${theme}-${width}.png`)});
          }
        }
      }
    }
    assert.deepEqual(network,[],'Full reader works under file:// without HTTP requests');
    assert.deepEqual(errors,[]);
    const ids=await page.locator('[id]').evaluateAll(els=>els.map(el=>el.id));
    assert.equal(ids.length,new Set(ids).size,'Unique HTML IDs');

    const nojs=await browser.newContext({javaScriptEnabled:false});
    const nojsPage=await nojs.newPage();await nojsPage.goto(url+'#q-full-source');
    await nojsPage.locator('#q-full-source > summary').click();
    await nojsPage.locator('#q-source-5 .qfs-fallback a').first().click();
    assert.equal(await nojsPage.locator('li a').count(),files.size);
    await nojs.close();

    // A local server makes failures and overlapping loads deterministic.
    server=http.createServer((req,res)=>{
      const relative=decodeURIComponent(new URL(req.url,'http://localhost').pathname).slice(1);
      const file=path.resolve(base,relative);
      if(!file.startsWith(base+path.sep)||!fs.existsSync(file)||!fs.statSync(file).isFile()){res.writeHead(404);res.end();return;}
      const type=file.endsWith('.js')?'text/javascript':file.endsWith('.css')?'text/css':file.endsWith('.html')?'text/html':'text/plain';
      res.writeHead(200,{'Content-Type':type+'; charset=utf-8'});res.end(fs.readFileSync(file));
    });
    await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
    const httpURL=`http://127.0.0.1:${server.address().port}/link_htmls/llama_2_7b/kernels/q_projection_algo_py_mojo.html`;
    const fault=await context.newPage();
    await fault.route('**/qkv_full_sources/config.js',r=>r.abort());
    await fault.goto(httpURL+'#q-full-source');
    await fault.waitForSelector('#q-source-5[data-loading=error]');
    assert(await fault.locator('#q-source-5 [data-view=raw-link]').isVisible());
    await fault.unroute('**/qkv_full_sources/config.js');
    await fault.locator('#q-source-5 [data-action=retry]').click();await wait(fault,5,'config');
    await checkRendered(fault,5,files.get('config'),1,files.get('config').lines);
    await fault.close();
    const race=await context.newPage();let release,seen;
    const held=new Promise(resolve=>{release=resolve;}),requested=new Promise(resolve=>{seen=resolve;});
    await race.route('**/qkv_full_sources/config.js',async route=>{seen();await held;await route.fulfill({contentType:'text/javascript',body:fs.readFileSync(path.join(folder,files.get('config').script),'utf8')});});
    await race.goto(httpURL+'#q-full-source',{waitUntil:'domcontentloaded'});await requested;
    await choose(race,5,'attention-call');release();
    await race.waitForFunction(()=>Boolean(window.QKVCodeFiles?.config));
    assert.equal(await race.locator('#q-source-5').getAttribute('data-current'),'attention-call');
    await checkRendered(race,5,files.get('attention'),1,files.get('attention').lines);
    await race.close();
    console.log(`Browser PASS: ${files.size} full files, ${stops.length} full definitions, 512 watch states, comments, navigation, clipboard, search, deep links, offline/no-JS fallback, retry/race and 30 theme/viewport combinations.`);
  } finally {
    if(server)await new Promise(resolve=>server.close(resolve));
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
