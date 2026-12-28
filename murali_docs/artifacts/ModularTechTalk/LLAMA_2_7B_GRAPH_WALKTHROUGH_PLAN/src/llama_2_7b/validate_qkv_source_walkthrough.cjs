/* Verify source fidelity, the inline algorithm tree and the full-file reader. */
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
const algorithmNodes=new Map(catalog.algorithmNodes.map(n=>[n.id,n]));
const algorithmStops=catalog.algorithmNodes.filter(n=>n.file);
const algorithmFiles=new Set(algorithmStops.map(n=>n.file));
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
assert.equal(algorithmNodes.size,catalog.algorithmNodes.length);
for(const node of catalog.algorithmNodes) {
  if(node.parent)assert(algorithmNodes.has(node.parent));
  if(!node.file)continue;
  assert(files.get(node.file).path.endsWith('.py')||files.get(node.file).path.endsWith('.mojo'));
  for(const key of ['file','first','last','line'])assert.equal(node[key],nodes.get(node.id)[key]);
  for(const note of node.notes||[node.note])assert(catalog.notes[note]);
}
for(const id of ['stack-call','concat','matmul-op','adapter','device-kernel','tensor-mma','output-copy'])assert(algorithmNodes.has(id));
for(const id of ['llama-init','block-call','compiler-run','weight-init','consumer','rope-call'])assert(!algorithmNodes.has(id),'Keep section 6 focused on the QKV algorithm');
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

async function openNote(page,id) {
  const cell=page.locator('#q-source-6 [data-note="'+id+'"]');
  if(!await cell.evaluate(el=>el.open))await cell.locator('summary').click();
  await page.waitForSelector('#q-source-6 [data-watch="'+id+'"][data-ready="true"]');
  return page.locator('#q-source-6 [data-watch="'+id+'"]');
}

async function checkInlineTree(page) {
  const actual=await page.locator('#q-source-6').evaluate(root=>({
    splitPanes:root.querySelectorAll('.qfs-navigator,.qfs-main,.qfs-shell,.qfs-code-pane').length,
    nodes:[...root.querySelectorAll('.qct-node')].map(node=>({
      id:node.dataset.treeNode,parent:node.parentElement.closest('.qct-node')?.dataset.treeNode||null,
      prefix:node.querySelector(':scope > .qct-call > .qct-prefix').textContent,
    })),
    definitions:[...root.querySelectorAll('.qct-source')].map(cell=>({
      id:cell.dataset.source,file:cell.dataset.file,first:Number(cell.dataset.first),last:Number(cell.dataset.last),
      rows:[...cell.querySelectorAll('.qct-code-line')].map(row=>({n:Number(row.dataset.line),code:row.querySelector('code').textContent})),
      links:[...cell.querySelectorAll('.qct-line-number')].filter((_,i,all)=>i===0||i===all.length-1).map(a=>a.getAttribute('href')),
    })),
  }));
  assert.equal(actual.splitPanes,0,'Section 6 is one inline tree');
  assert.deepEqual(actual.nodes.map(n=>n.id),catalog.algorithmNodes.map(n=>n.id));
  for(const node of actual.nodes) {
    assert.equal(node.parent,algorithmNodes.get(node.id).parent,'Preserve the call hierarchy');
    assert(/[├└]─ $/.test(node.prefix),'Connected monospace branch at '+node.id);
  }
  assert.equal(actual.definitions.length,algorithmStops.length);
  for(const def of actual.definitions) {
    const node=algorithmNodes.get(def.id),file=files.get(node.file);
    assert.equal(def.file,node.file);assert.equal(def.first,node.first);assert.equal(def.last,node.last);
    assert.deepEqual(def.rows.map(row=>row.n),Array.from({length:node.last-node.first+1},(_,i)=>node.first+i));
    assert.deepEqual(def.rows.map(row=>row.code),lines(texts.get(node.file)).slice(node.first-1,node.last),'Complete inline source: '+node.id);
    assert.deepEqual(def.links,[file.sourcePrefix+node.first,...(node.first===node.last?[]:[file.sourcePrefix+node.last])]);
  }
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
    await page.locator('.q-nav a[href="#q-source-call-tree"]').click();await wait(page,6);
    assert.equal(await page.locator('#q-source-6 .qct-source[open]').count(),algorithmStops.length);
    assert.equal(await page.locator('#q-source-6 .qct-notes[open]').count(),0,'Watch notes start collapsed');
    assert.equal(assets.length,algorithmFiles.size,'Only algorithm files load for section 6');
    assert.deepEqual(new Set(assets.map(asset=>path.basename(asset,'.js'))),algorithmFiles);
    await checkInlineTree(page);
    const noteCells=await page.locator('#q-source-6 .qct-notes').evaluateAll(cells=>cells.map(cell=>({id:cell.dataset.note,key:cell.dataset.noteKey})));
    assert.equal(noteCells.length,algorithmStops.reduce((n,node)=>n+(node.notes||[node.note]).length,0));
    for(const cell of noteCells) {
      const panel=await openNote(page,cell.id),note=await panel.textContent();
      assert(note.includes(catalog.notes[cell.key].title));assert(!note.includes('{{'));
      await page.locator('#q-source-6 [data-note="'+cell.id+'"] > summary').click();
    }
    console.log('Browser: '+algorithmStops.length+' complete inline definitions and '+noteCells.length+' call-site notes verified.');
    await page.locator('#q-source-6 [data-tree-action=collapse-code]').click();
    assert.equal(await page.locator('#q-source-6 .qct-source[open]').count(),0);
    assert.equal(await page.locator('#q-source-6 .qct-call:visible').count(),algorithmNodes.size,'Folding source retains the whole call tree');
    await page.locator('#q-source-6 [data-tree-action=expand-code]').click();
    assert.equal(await page.locator('#q-source-6 .qct-source[open]').count(),algorithmStops.length);

    // Keep the complete-file reader and confirm both sections share the payload cache.
    await page.locator('.q-nav a[href="#q-full-source"]').click();await wait(page,5);
    assert.equal(await page.locator('#q-source-5 [data-action=scope]').inputValue(),'file');
    assert.equal(await page.locator('#q-source-5 .qfs-watch').isVisible(),false);
    for(const [i,file] of catalog.files.entries()) {
      await page.locator('#q-source-5 button[data-file="'+file.id+'"]').click();
      await wait(page,5,stops.find(n=>n.file===file.id).id);
      await checkRendered(page,5,file,1,file.lines);
      if((i+1)%11===0)console.log('Browser: '+(i+1)+'/'+files.size+' complete files verified.');
    }
    assert.equal(new Set(assets).size,files.size);
    assert.equal(assets.length,files.size,'Each full file loads once across the two sections');
    await choose(page,5,stops.at(-1).id);
    assert(await page.locator('#q-source-5 [data-action=next]').isDisabled());
    await page.locator('#q-source-5 [data-action=previous]').click();await wait(page,5,stops.at(-2).id);
    await page.locator('#q-source-5 [data-action=next]').click();await wait(page,5,stops.at(-1).id);
    await choose(page,5,stops[0].id);assert(await page.locator('#q-source-5 [data-action=previous]').isDisabled());
    await page.locator('#q-source-5 [data-action=watch]').click();
    for(const id of ['output-barrier','input-barrier']) {
      await choose(page,5,id);
      await page.locator('#q-source-5 .qfs-current [data-comment]').click();await wait(page,5,id);
      assert.equal(await page.locator('#q-source-5 [data-view=watch-title]').textContent(),catalog.notes[nodes.get(id).note].title);
    }

    // The same barrier source has distinct, independently controlled notes in the tree.
    const outputWatch=await openNote(page,'output-barrier'),inputWatch=await openNote(page,'input-barrier');
    assert.notEqual(await outputWatch.locator('[data-view=watch-title]').textContent(),await inputWatch.locator('[data-view=watch-title]').textContent());
    await outputWatch.locator('[data-action=fixture]').selectOption('sparse');
    const mmaWatch=await openNote(page,'tensor-mma');
    const numeric=await mmaWatch.evaluate(root=>{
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
    await mmaWatch.locator('[data-action=fixture]').selectOption('dense');
    assert((await mmaWatch.locator('[data-view=diagram]').textContent()).includes('k=4080…4095'));
    assert.equal(await outputWatch.getAttribute('data-example-rounded'),'7.5','Each call retains its own watch state');
    await page.locator('#q-source-6 [data-tree-action=hide-notes]').click();
    assert.equal(await page.locator('#q-source-6 .qct-notes[open]').count(),0);
    const firstNote=page.locator('#q-source-6 [data-note=stack-call] > summary');
    await firstNote.focus();await firstNote.press('Enter');
    assert(await page.locator('#q-source-6 [data-note=stack-call]').evaluate(el=>el.open),'Native notes work from the keyboard');
    assert.equal(await page.locator('#q-source-6 [data-watch=stack-call] .qfs-example-controls').isVisible(),false);

    // Copy the unmodified definition directly from its inline position.
    await page.evaluate(()=>Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async text=>{window.copiedSource=text;}}}));
    await page.locator('#q-source-6 [data-tree-copy=tensor-mma]').click();
    const mma=nodes.get('tensor-mma'),tensor=files.get(mma.file);
    assert.equal(await page.evaluate(()=>window.copiedSource),lines(texts.get(mma.file)).slice(mma.first-1,mma.last).join('\n')+'\n');
    await page.locator('#q-source-6 [data-source=tensor-mma] a[href="#q-source-5-node-tensor-mma"]').click();
    await wait(page,5,'tensor-mma');
    assert.equal(await page.locator('#q-source-5 [data-action=scope]').inputValue(),'file');
    await page.locator('#q-source-5 [data-action=copy]').click();
    assert.equal(await page.evaluate(()=>window.copiedSource),texts.get(mma.file));

    // File-reader search, scope and line navigation remain available in section 5.
    await page.locator('#q-source-5 [data-action=scope]').selectOption('definition');await wait(page,5,'tensor-mma');
    await checkRendered(page,5,tensor,mma.first,mma.last);
    await page.locator('#q-source-5 [data-action=find]').fill('num_m_mmas');
    await page.locator('#q-source-5 [data-action=find]').press('Enter');
    assert((await page.locator('#q-source-5 .qfs-current code').textContent()).includes('num_m_mmas'));
    const found=await page.locator('#q-source-5 .qfs-current').getAttribute('data-line');
    await page.locator('#q-source-5 [data-action=find-next]').click();
    assert.notEqual(await page.locator('#q-source-5 .qfs-current').getAttribute('data-line'),found);
    await page.locator('#q-source-5 [data-action=find]').fill('no_such_identifier_12345');
    await page.locator('#q-source-5 [data-action=find-next]').click();
    assert.equal(await page.locator('#q-source-5 [data-view=find-status]').textContent(),'No match in this view.');
    await page.locator('#q-source-5 [data-action=line]').fill('1');
    await page.locator('#q-source-5 [data-action=line]').press('Enter');await wait(page,5,'tensor-mma');
    assert.equal(await page.locator('#q-source-5 [data-action=scope]').inputValue(),'file');
    assert(page.url().endsWith('#q-source-5-file-'+tensor.id+'-L1'));
    await page.reload();await wait(page,5);
    assert.equal(await page.locator('#q-source-5 .qfs-current').getAttribute('data-line'),'1');
    await choose(page,5,'tensor-mma');
    await page.locator('#q-source-5 .qfs-fallback a[href^="#"]').click();await wait(page,6,'tensor-mma');
    assert(await page.locator('#q-source-6 [data-source=tensor-mma]').evaluate(el=>el.open),'A node link reveals its inline definition');
    await page.reload();await wait(page,6,'tensor-mma');
    await page.locator('#q-source-6 .qct-phases a[href$="algorithm-gpu"]').click();await wait(page,6,'algorithm-gpu');
    assert(await page.locator('#q-source-6-phase-algorithm-gpu').evaluate(el=>el.getBoundingClientRect().top>=48),'Phase anchors clear the toolbar');
    await page.goto(url+'#q-source-6-node-add-weight');await wait(page,5,'add-weight');
    assert(page.url().endsWith('#q-source-5-node-add-weight'),'Older lifecycle links resolve to the full-file reader');
    await page.goto(url+'#q-source-6-file-'+tensor.id+'-L1');await wait(page,5);
    assert.equal(await page.locator('#q-source-5 .qfs-current').getAttribute('data-line'),'1');

    for(const number of [5,6]) {
      await page.goto(url+'#q-source-'+number+'-node-'+(number===5?'concat':'stack-call'));await wait(page,number);
      if(number===5)await page.locator('#q-source-5 [data-action=watch]').click();
      else await openNote(page,'stack-call');
      for(const theme of ['dark','light','codex']) {
        await page.selectOption('#theme-select',theme);
        for(const width of [1440,1280,768,390,320]) {
          await page.setViewportSize({width,height:1000});
          const bounds=await page.locator('#q-source-'+number).evaluate((root,number)=>{
            const watch=root.querySelector(number===5?'.qfs-watch':'[data-watch=stack-call]');
            const controls=root.querySelector(number===5?'.qfs-controls':'.qct-controls');
            const tree=root.querySelector('.qct-tree');
            return {
              root:root.scrollWidth-root.clientWidth,
              page:document.documentElement.scrollWidth-document.documentElement.clientWidth,
              table:watch.querySelector('table').getBoundingClientRect().width,watch:watch.clientWidth,
              control:controls.scrollWidth-controls.clientWidth,
              tree:tree?tree.scrollHeight-tree.clientHeight:0,
            };
          },number);
          assert(bounds.root<=1&&bounds.page<=1&&bounds.control<=1,JSON.stringify({number,theme,width,bounds}));
          assert(bounds.table<=bounds.watch,JSON.stringify({number,theme,width,bounds}));
          assert(bounds.tree<=1,'Source flows with the page instead of a separate vertical pane');
          if(shots&&[1440,390].includes(width)) {
            await page.locator(number===5?'#q-source-5':'#q-source-6-node-stack-call').scrollIntoViewIfNeeded();
            await page.screenshot({path:path.join(shots,'qkv-source-'+number+'-'+theme+'-'+width+'.png')});
          }
        }
      }
    }
    assert.deepEqual(network,[],'The file reader and algorithm tree work offline under file://');
    assert.deepEqual(errors,[]);
    const ids=await page.locator('[id]').evaluateAll(els=>els.map(el=>el.id));
    assert.equal(ids.length,new Set(ids).size);
    const nojs=await browser.newContext({javaScriptEnabled:false});
    const nojsPage=await nojs.newPage();await nojsPage.goto(url+'#q-source-call-tree');
    await nojsPage.locator('#q-source-call-tree > summary').click();
    await nojsPage.locator('#q-source-6 .qfs-fallback a').first().click();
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
    const treeFault=await context.newPage();
    await treeFault.route('**/qkv_full_sources/llama_stacked.js',r=>r.abort());
    await treeFault.goto(httpURL+'#q-source-call-tree');
    await treeFault.waitForSelector('#q-source-6 [data-source=stack-call][data-loaded=error]');
    assert(await treeFault.locator('#q-source-6 [data-source=stack-call] a[href$="llama_stacked.txt"]').isVisible());
    await treeFault.unroute('**/qkv_full_sources/llama_stacked.js');
    await treeFault.locator('#q-source-6 [data-tree-retry=stack-call]').click();await wait(treeFault,6);
    await checkInlineTree(treeFault);
    await treeFault.close();
    const race=await context.newPage();let release,seen;
    const held=new Promise(resolve=>{release=resolve;}),requested=new Promise(resolve=>{seen=resolve;});
    await race.route('**/qkv_full_sources/config.js',async route=>{seen();await held;await route.fulfill({contentType:'text/javascript',body:fs.readFileSync(path.join(folder,files.get('config').script),'utf8')});});
    await race.goto(httpURL+'#q-full-source',{waitUntil:'domcontentloaded'});await requested;
    await choose(race,5,'attention-call');release();
    await race.waitForFunction(()=>Boolean(window.QKVCodeFiles?.config));
    assert.equal(await race.locator('#q-source-5').getAttribute('data-current'),'attention-call');
    await checkRendered(race,5,files.get('attention'),1,files.get('attention').lines);
    await race.close();
    console.log(`Browser PASS: ${files.size} full files, ${algorithmStops.length} inline algorithm definitions, 512 watch states, folding, call-site notes, clipboard, search, deep links, offline/no-JS fallback, retry/race and 30 theme/viewport combinations.`);
  } finally {
    if(server)await new Promise(resolve=>server.close(resolve));
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
