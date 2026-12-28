/* Verify source fidelity, the linked algorithm call tree and the full-file reader. */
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
const sourceTabLink=(file,line)=>file.sourcePrefix.startsWith('../')?file.sourcePrefix+line:
  'q_projection_algo_py_mojo.html#q-source-5-file-'+file.id+'-L'+line;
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
  assert(node.first>=1&&node.first<=node.line&&node.line<=node.last&&node.last<=files.get(node.file).lines);
  const original=nodes.get(node.ref||node.id);
  if(original)for(const key of ['file','first','last'])assert.equal(node[key],original[key]);
  if(node.focus||node.declaration)assert(lines(texts.get(node.file))[node.line-1].includes(node.focus||node.declaration),'Exact source anchor: '+node.id);
  else assert.equal(node.line,original.line);
  for(const note of node.notes||[node.note])assert(catalog.notes[note]);
}
for(const id of ['stack-call','concat','matmul-op','adapter','device-kernel','tensor-mma','output-copy'])assert(algorithmNodes.has(id));
for(const id of ['llama-init','block-call','compiler-run','weight-init','consumer','rope-call'])assert(!algorithmNodes.has(id),'Keep section 6 focused on the QKV algorithm');
for(const [id,parent] of [
  ['dispatch-a100-lookup','gpu-dispatch'],['a100-config','dispatch-a100-lookup'],['a100-table','a100-config'],
  ['fallback-config','gpu-dispatch'],['selection-shared','fallback-config'],['selection-score','fallback-config'],
  ['dispatch-runtime','gpu-dispatch'],['multistage','dispatch-runtime'],['runtime-launch','multistage'],
  ['config-type','runtime-launch'],['launch-block','config-type'],['launch-threads','launch-block'],['enqueue','runtime-launch'],
])assert.equal(algorithmNodes.get(id).parent,parent,'Expanded dispatch/selection/launch hierarchy');

// Independent arithmetic for the documented candidates and launch, without GPU execution.
const evaluated=[];
for(const [name,bm,bn,bk,stages] of [['A',128,128,32,4],['B',64,256,32,4],['C',128,256,64,3]]) {
  const blocks=Math.ceil(512/bm)*Math.ceil(12288/bn),baseWaves=Math.ceil(blocks/108);
  const shared=stages*(bm*bk+bn*bk)*2;
  const candidates=[];
  for(let p=1;p<=(baseWaves>3?1:8);p++) {
    const kPart=Math.floor(4096/p);
    if(kPart<1024||4096<p*bk)break;
    if(p===1&&stages!==4)continue;
    const waves=Math.ceil(p*blocks/108),score=bm*bn*kPart*waves;
    candidates.push({name,p,waves,score,eligible:waves<=2*baseWaves});
  }
  evaluated.push({name,blocks,baseWaves,shared,candidates});
}
assert.deepEqual(evaluated.map(({blocks,baseWaves,shared})=>[blocks,baseWaves,shared]),[[384,4,65536],[384,4,81920],[192,2,147456]]);
let selected;
for(const candidate of evaluated.flatMap(c=>c.candidates))if(candidate.eligible&&(!selected||candidate.score<selected.score||
  (candidate.score===selected.score&&candidate.waves<selected.waves)))selected=candidate;
assert.deepEqual(selected,{name:'A',p:1,waves:4,score:268435456,eligible:true});
assert.equal(algorithmNodes.get('selection-score').lines.filter(line=>line.includes('268,435,456')).length,3);
assert(algorithmNodes.get('selection-score').lines.some(line=>line.includes('819 < 1024')));
assert(algorithmNodes.get('launch-grid').lines.some(line=>line.includes('grid_dim=(96,4,1)')));
assert(algorithmNodes.get('launch-block').lines.some(line=>line.includes('block_dim=(128,1,1)')));
assert(algorithmNodes.get('launch-shared-helper').lines.some(line=>line.includes('65,536 bytes = 64 KiB')));
for(const name of ['qkv_source_walkthrough.js','qkv_source_walkthrough.css']) {
  assert.equal(fs.readFileSync(path.join(folder,name),'utf8'),fs.readFileSync(path.join(__dirname,name),'utf8'));
}
new vm.Script(fs.readFileSync(path.join(folder,'qkv_source_walkthrough.js'),'utf8'));
assert(Buffer.byteLength(fs.readFileSync(entry))<=256*1024,'Keep the HTML lightweight, including the section 07/08 Q&As');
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

async function checkCallTree(page) {
  const actual=await page.locator('#q-source-6').evaluate(root=>({
    splitPanes:root.querySelectorAll('.qfs-navigator,.qfs-main,.qfs-shell,.qfs-code-pane').length,
    toolbars:root.querySelectorAll('.qct-controls,[data-tree-action="hide-notes"],[data-tree-view="count"]').length,
    nodes:[...root.querySelectorAll('.qct-node')].map(node=>({
      id:node.dataset.treeNode,parent:node.parentElement.closest('.qct-node')?.dataset.treeNode||null,
      prefix:node.querySelector(':scope > .qct-call > .qct-prefix').textContent,
      lines:[...node.querySelectorAll(':scope > .qct-explanation')].map(row=>[...row.childNodes].filter(child=>child.nodeType===Node.TEXT_NODE).map(child=>child.textContent).join('')),
    })),
    code:root.querySelectorAll('.qct-source,.qct-code-line,.qct-source-body,[data-tree-copy],[data-tree-action$="code"]').length,
    sourceLinks:[...root.querySelectorAll('.qct-call a')].map(link=>({
      id:link.closest('.qct-node').dataset.treeNode,href:link.getAttribute('href'),target:link.target,rel:link.rel,
    })),
    text:root.querySelector('.qct-tree').textContent,
  }));
  assert.equal(actual.splitPanes,0,'Section 6 is one connected call tree');
  assert.equal(actual.toolbars,0,'Section 6 has no floating watch/count toolbar');
  assert.equal(actual.code,0,'Source bodies and code controls do not belong in section 6');
  assert(!actual.text.includes('Source · complete definition'));
  assert.deepEqual(actual.nodes.map(n=>n.id),catalog.algorithmNodes.map(n=>n.id));
  for(const node of actual.nodes) {
    assert.equal(node.parent,algorithmNodes.get(node.id).parent,'Preserve the call hierarchy');
    assert(/[├└]─ $/.test(node.prefix),'Connected monospace branch at '+node.id);
    assert.deepEqual(node.lines,algorithmNodes.get(node.id).lines||[],'Inline explanation at '+node.id);
  }
  assert.equal(actual.sourceLinks.length,algorithmStops.length);
  for(const link of actual.sourceLinks) {
    const node=algorithmNodes.get(link.id),file=files.get(node.file);
    assert.equal(link.href,sourceTabLink(file,node.line));
    assert.equal(link.target,'_blank','Open source separately');assert(link.rel.includes('noopener'));
    assert(fs.existsSync(fileURLToPath(new URL(link.href,url))),'Offline source target exists');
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
    assert.equal(await page.locator('#q-source-6 .qct-notes[open]').count(),0,'Watch notes start collapsed');
    assert.equal(assets.length,0,'The call tree loads no complete source payloads');
    await checkCallTree(page);
    const noteCells=await page.locator('#q-source-6 .qct-notes').evaluateAll(cells=>cells.map(cell=>({id:cell.dataset.note,key:cell.dataset.noteKey})));
    assert.equal(noteCells.length,algorithmStops.reduce((n,node)=>n+(node.notes||[node.note]).length,0));
    for(const cell of noteCells) {
      const panel=await openNote(page,cell.id),note=await panel.textContent();
      assert(note.includes(catalog.notes[cell.key].title));assert(!note.includes('{{'));
      await page.locator('#q-source-6 [data-note="'+cell.id+'"] > summary').click();
    }
    console.log('Browser: '+algorithmStops.length+' linked calls/checks and '+noteCells.length+' call-site notes verified.');

    // Both kinds of local source link open a new tab at the exact line, leaving the tree in place.
    for(const id of ['gpu-dispatch','selection-score','enqueue']) {
      const node=algorithmNodes.get(id),file=files.get(node.file),before=page.url();
      const popupPromise=page.waitForEvent('popup');
      await page.locator('#q-source-6-node-'+id+' > a').click();
      const popup=await popupPromise;popup.on('pageerror',e=>errors.push(e.message));
      await popup.waitForLoadState('load');
      assert.equal(popup.url(),new URL(sourceTabLink(file,node.line),url).href);
      if(file.sourcePrefix.startsWith('../')) {
        const target=popup.locator('#source-view .source-line.target');
        await target.waitFor();assert.equal(await target.getAttribute('data-line'),String(node.line));
        assert((await target.textContent()).endsWith(lines(texts.get(node.file))[node.line-1]));
      } else {
        await wait(popup,5);
        assert.equal(await popup.locator('#q-source-5 .qfs-current').getAttribute('data-line'),String(node.line));
        await checkRendered(popup,5,file,1,file.lines);
      }
      assert.equal(page.url(),before,'Opening source preserves the original call tree');
      await popup.close();
    }
    assert.equal(assets.length,0,'Source payloads stay in the separate source tabs');

    // Keep section 5's complete-file reader and its source cache.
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
    assert.equal(assets.length,files.size,'Each full file loads once in section 5');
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
    while(await page.locator('#q-source-6 .qct-notes[open]').count())await page.locator('#q-source-6 .qct-notes[open] > summary').first().click();
    assert.equal(await page.locator('#q-source-6 .qct-notes[open]').count(),0);
    const firstNote=page.locator('#q-source-6 [data-note=stack-call] > summary');
    await firstNote.focus();await firstNote.press('Enter');
    assert(await page.locator('#q-source-6 [data-note=stack-call]').evaluate(el=>el.open),'Native notes work from the keyboard');
    assert.equal(await page.locator('#q-source-6 [data-watch=stack-call] .qfs-example-controls').isVisible(),false);

    // Full-file and definition copying remain in section 5.
    await page.evaluate(()=>Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:async text=>{window.copiedSource=text;}}}));
    const mma=nodes.get('tensor-mma'),tensor=files.get(mma.file);
    await choose(page,5,'tensor-mma');
    assert.equal(await page.locator('#q-source-5 [data-action=scope]').inputValue(),'file');
    await page.locator('#q-source-5 [data-action=copy]').click();
    assert.equal(await page.evaluate(()=>window.copiedSource),texts.get(mma.file));

    // File-reader search, scope and line navigation remain available in section 5.
    await page.locator('#q-source-5 [data-action=scope]').selectOption('definition');await wait(page,5,'tensor-mma');
    await checkRendered(page,5,tensor,mma.first,mma.last);
    await page.locator('#q-source-5 [data-action=copy]').click();
    assert.equal(await page.evaluate(()=>window.copiedSource),lines(texts.get(mma.file)).slice(mma.first-1,mma.last).join('\n')+'\n');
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
    assert(await page.locator('#q-source-6-node-tensor-mma').evaluate(el=>el.classList.contains('qct-selected')),'A node link selects its call-tree line');
    await page.reload();await wait(page,6,'tensor-mma');
    await page.locator('#q-source-6 .qct-phases a[href$="algorithm-gpu"]').click();await wait(page,6,'algorithm-gpu');
    assert(await page.locator('#q-source-6-phase-algorithm-gpu').evaluate(el=>el.getBoundingClientRect().top>=48),'Phase anchors clear the theme chooser');
    await page.goto(url+'#q-source-6-node-add-weight');await wait(page,5,'add-weight');
    assert(page.url().endsWith('#q-source-5-node-add-weight'),'Older lifecycle links resolve to the full-file reader');
    await page.goto(url+'#q-source-6-file-'+tensor.id+'-L1');await wait(page,5);
    await page.locator('#q-source-5[data-file="'+tensor.id+'"] .qfs-current[data-line="1"]').waitFor();
    assert.equal(await page.locator('#q-source-5 .qfs-current').getAttribute('data-line'),'1');

    for(const id of ['selection-score','dispatch-runtime','launch-shared-helper']) {
      await page.goto(url+'#q-source-6-node-'+id);await wait(page,6,id);
      await page.reload();await wait(page,6,id);
      assert(await page.locator('#q-source-6-node-'+id).isVisible(),'Expanded steps retain reloadable deep links');
    }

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
            const controls=number===5?root.querySelector('.qfs-controls'):null;
            const tree=root.querySelector('.qct-tree');
            return {
              root:root.scrollWidth-root.clientWidth,
              page:document.documentElement.scrollWidth-document.documentElement.clientWidth,
              table:watch.querySelector('table').getBoundingClientRect().width,watch:watch.clientWidth,
              control:controls?controls.scrollWidth-controls.clientWidth:0,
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
    if(shots) {
      await page.setViewportSize({width:1440,height:1000});
      for(const [id,theme] of [['gpu-dispatch','dark'],['fallback-config','light'],['dispatch-runtime','codex']]) {
        await page.goto(url+'#q-source-6-node-'+id);await wait(page,6,id);
        await page.selectOption('#theme-select',theme);
        await page.screenshot({path:path.join(shots,'qkv-call-tree-'+id+'-'+theme+'.png')});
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
    let treeSourceRequests=0;
    await treeFault.route('**/qkv_full_sources/*',r=>{treeSourceRequests++;return r.abort();});
    await treeFault.goto(httpURL+'#q-source-call-tree');
    await wait(treeFault,6);await checkCallTree(treeFault);
    await openNote(treeFault,'selection-score');
    assert.equal(treeSourceRequests,0,'The tree and watch notes work even with every full-source payload blocked');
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
    console.log(`Browser PASS: ${files.size} full files, ${algorithmStops.length} linked algorithm calls/checks, source popups, A100 selection arithmetic, 512 watch states, call-site notes, clipboard, search, deep links, offline/no-JS fallback, retry/race and 30 theme/viewport combinations.`);
  } finally {
    if(server)await new Promise(resolve=>server.close(resolve));
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
