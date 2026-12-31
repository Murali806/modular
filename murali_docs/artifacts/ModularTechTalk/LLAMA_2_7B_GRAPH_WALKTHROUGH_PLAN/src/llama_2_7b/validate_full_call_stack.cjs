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
  assert.equal(32*2+1, 65); // Two block gammas, plus the final model gamma.
  assert.equal(32*(4+3+2)+3, 291); // Attention/FFN/norms, then embedding/norm/head.
  assert.equal(4096*2, 8192);
  assert.equal(512*4096*2/mib, 4);
  assert.equal(512*22016*2/mib, 21.5);
  assert.equal(512*11008*2/mib, 10.75);
  assert.equal(32000*2/1024, 62.5);
  assert.equal(32000*4/1024, 125);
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
  assert.equal(inventory.layout,'one-connected-tree');
  assert.equal(inventory.stages.length,23);
  assert(fs.statSync(book).size < 2*1024*1024);
  const browser = await chromium.launch({headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1600,height:1000}});
    const originalPage = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('requestfailed', r => errors.push(r.url()));
    await page.goto(bookURL);
    assert.equal(await page.locator('.giant-tree').count(),1);
    assert.equal(await page.locator('.chapter,.stage-map,.preserved').count(),0);
    assert.equal(await page.locator('.stack-row.call').count(),inventory.calls.length);
    assert.equal(await page.locator('.stack-comment[open]').count(),0);
    assert(inventory.calls.length > 900,'The connected tree lost source depth');
    for (const id of ['objects','setup','graph-prepare','compiler','model-init','runtime','host-result','references'])
      assert.equal(await page.locator('#'+id).count(),1,id);
    const ids = await page.locator('[id]').evaluateAll(nodes=>nodes.map(n=>n.id));
    assert.equal(ids.length,new Set(ids).size,'Duplicate HTML IDs');
    const mainText = await page.locator('main').textContent();
    assert(!mainText.includes('FULLSTACKREFERENCE'));
    assert(!/\[\[[a-z_]+\|/.test(mainText));

    // Reading aids must keep the original connected tree and all its content.
    // For a preservation-sensitive edit, supply the pre-edit HTML snapshot.
    if (process.env.FULL_STACK_BASELINE) {
      const baseline=fs.readFileSync(process.env.FULL_STACK_BASELINE,'utf8');
      const preservation=await page.evaluate(raw=>{
        const before=new DOMParser().parseFromString(raw,'text/html');
        const problems=[];
        const oldCalls=[...before.querySelectorAll('.stack-row.call')];
        const newCalls=[...document.querySelectorAll('.stack-row.call')];
        const retainedHeadings=[...document.querySelectorAll('[id^="original-heading-"] pre')]
          .map(n=>n.textContent);
        oldCalls.forEach((old,i)=>{
          const current=newCalls[i];
          if(!current||current.id!==old.id||current.dataset.parent!==old.dataset.parent)
            problems.push('Changed call position/parent: '+old.id);
          const text=old.querySelector('.stack-text').textContent;
          if(current&&current.querySelector('.stack-text').textContent!==text&&!retainedHeadings.includes(text))
            problems.push('Lost original heading: '+old.id);
        });
        for(const old of before.querySelectorAll('.stack-comment')) {
          const current=document.getElementById(old.id);
          if(!current||current.querySelector(':scope > .comment-body').innerHTML!==
              old.querySelector(':scope > .comment-body').innerHTML)
            problems.push('Changed original comment: '+old.id);
        }
        const tally=(nodes,key)=>{const counts=new Map();for(const n of nodes){
          const k=key(n);counts.set(k,(counts.get(k)||0)+1);}return counts;};
        for(const [selector,key] of [
          ['.stack-row.annotation > .stack-text', n=>n.innerHTML],
          ['a[href*="sources.html"]',n=>n.getAttribute('href')+'\n'+n.textContent],
        ]) {
          const old=tally(before.querySelectorAll(selector),key);
          const current=tally(document.querySelectorAll(selector),key);
          for(const [text,count] of old)if((current.get(text)||0)<count)
            problems.push('Lost original content: '+text.slice(0,100));
        }
        for(const old of before.querySelectorAll('[id]'))
          if(!document.getElementById(old.id))problems.push('Lost anchor: '+old.id);
        return {problems,calls:oldCalls.length,comments:before.querySelectorAll('.stack-comment').length};
      },baseline);
      assert.deepEqual(preservation.problems,[]);
      console.log(`PASS: preserved all ${preservation.calls} original calls, ${preservation.comments} comments, annotations, source links and anchors.`);
    }

    assert.equal(await page.locator('.lifecycle-links a').count(),9);
    assert.equal(await page.locator('.stage-links a[href^="#stage-"]').count(),23);
    for(const [id,prefix] of [['packages','00 ·'],['setup','01.1 ·'],['graph-prepare','02 ·'],
      ['compiler','03 ·'],['model-init','04 ·'],['stage-00','05 ·'],['runtime','06.1 ·'],['host-result','07 ·']])
      assert((await page.locator('#'+id+' > .stack-text').textContent()).startsWith(prefix),id);
    assert.equal(await page.locator('.example-path').count(),6);
    assert.equal(await page.locator('.alternative-path').count(),5);
    assert.equal(await page.locator('.stack-row.call').last().getAttribute('id'),'enhancement-decode-cycle');
    const watch=page.locator('#enhancement-decode-watch');
    const watchRows=await watch.locator('table').first().locator('tbody tr').evaluateAll(rows=>rows.map(r=>
      [...r.cells].map(c=>c.textContent.trim())));
    assert.deepEqual(watchRows.find(r=>r[0]==='Prefix length before execution'),
      ['Prefix length before execution','0','512','513']);
    assert.deepEqual(watchRows.find(r=>r[0]==='Valid KV length after execution'),
      ['Valid KV length after execution','512','513','514']);
    console.log('PASS: consistent lifecycle labels, 23 stage jumps, example-path notes and bottom decode watch table.');

    // A single parent graph, rooted at one lifecycle; every displayed call is
    // present even when every comment is closed.
    const calls = await page.locator('.stack-row.call').evaluateAll(nodes=>nodes.map(n=>({
      id:n.id,parent:n.dataset.parent,text:n.querySelector('.stack-text').textContent,
    })));
    const byID=new Map(calls.map(n=>[n.id,n]));
    assert.equal(calls.filter(n=>!n.parent).length,1);
    assert.equal(calls[0].id,'giant-stack-root');
    for(let i=0;i<calls.length;i++) {
      assert.equal(calls[i].id,inventory.calls[i].id);
      assert.equal(calls[i].parent,inventory.calls[i].parent);
      assert.equal(calls[i].text,inventory.calls[i].label);
      let node=calls[i],seen=new Set();
      while(node.parent) {
        assert(!seen.has(node.id),'Cycle in call relationships');seen.add(node.id);
        assert(byID.has(node.parent),'Missing parent '+node.parent);
        node=byID.get(node.parent);
      }
      assert.equal(node.id,'giant-stack-root');
    }
    const ordered=['setup','graph-prepare','compiler','model-init','stage-00','runtime',
      ...Array.from({length:22},(_,i)=>'stage-'+String(i+1).padStart(2,'0')),'host-result','reuse'];
    let previous=-1;
    for(const id of ordered) {
      const index=calls.findIndex(n=>n.id===id);assert(index>previous,`Call order: ${id}`);previous=index;
    }
    function descendant(id,ancestor) {
      for(let n=byID.get(id);n;n=byID.get(n.parent))if(n.id===ancestor)return true;
      return false;
    }
    assert(descendant('compiler','setup'));
    assert(descendant('runtime','stage-00'));
    for(let i=2;i<=18;i++)assert(descendant('stage-'+String(i).padStart(2,'0'),'decoder-layer-7'));
    for(let i=19;i<=21;i++)assert(descendant('stage-'+i,'runtime'));
    assert(!descendant('stage-22','runtime'),'Sampler is a separate execution after decoder output');
    assert(descendant('qgpu-device-kernel','stage-03'));
    assert.equal(await page.locator('.stack-comment[data-call]').count(),await page.locator('.stack-comment').count());
    const originCounts={};for(const call of inventory.calls)originCounts[call.origin]=(originCounts[call.origin]||0)+1;
    assert(originCounts.embedding>250);assert(originCounts.q_projection>200);assert(originCounts.rmsnorm>75);
    assert(originCounts.heads_rope>25);assert(originCounts.qk>45);assert(originCounts['qkv-source-path']>25);
    for(const cls of ['qp-sky-highlight','qp-dialect-prefix','hl-memory','hl-launch','hl-sync','hl-compiler'])
      assert(await page.locator('.'+cls).count()>0,`Lost highlight ${cls}`);
    assert(mainText.includes('symbolic tensors are prepared for compilation'));
    assert(mainText.includes('mo.constant_external'));
    assert(mainText.includes('generated_tokens_host.inplace_copy_from'));
    console.log('PASS: one connected tree; parent relationships, shared lifecycle, all 23 stages in order, inline comments and retained highlights.');

    // The missing operations must be present at each lifecycle boundary,
    // rather than only in an independent runtime appendix or diagram.
    for (const [ancestor, keys] of [
      ['setup', ['mapped-weights','rope-construction','startup-o-proj','mlp-construction',
        'block-norm-construction','block-attributes','head-construction','final-norm-construction',
        'registry-complete','graph-spec-complete','mlp-config','sampler-lifecycle']],
      ['graph-prepare', ['trace-frequencies','trace-output-projection','trace-post-norm','trace-ffn','trace-tail']],
      ['compiler', ['compile-mo','compile-map','compile-map-fusion','compile-mogg',
        'compile-mogg-legalize','compile-mgp','compile-mgp-plan','compile-emission','compile-code','compile-mef']],
      ['model-init', ['init-all-weights']],
      ['runtime', ['execute-fused-norm','execute-logits-cast']],
    ]) {
      for (const key of keys) assert(descendant('lifecycle-'+key,ancestor),`${key} belongs under ${ancestor}`);
    }
    for (const [key, owner] of [
      ['compile-map','MOToMAP: lowerOp'], ['compile-map-fusion','buildMapPipeline'],
      ['compile-mogg','MAPToMOGG →'], ['compile-mogg-legalize','buildMoggPipeline'],
      ['compile-mgp','MOGGToMGP'], ['compile-mgp-plan','buildMgpPipeline'],
    ]) {
      const node=byID.get('lifecycle-'+key);
      assert(byID.get(node.parent).text.startsWith(owner),`${key}: wrong compiler pass owner`);
    }
    const rows = await page.locator('.stack-row.call,.stack-row.annotation').evaluateAll(nodes=>nodes.map(n=>({
      owner:n.id||n.dataset.parent, text:n.querySelector('.stack-text').textContent,
    })));
    const branchText = id=>rows.filter(r=>descendant(r.owner,id)).map(r=>r.text).join('\n');
    for (const name of ['layers.7.input_layernorm.weight','layers.7.post_attention_layernorm.weight',
      'layers.7.self_attn.o_proj.weight','layers.7.mlp.gate_proj.weight',
      'layers.7.mlp.up_proj.weight','layers.7.mlp.down_proj.weight','norm.weight','lm_head.weight']) {
      assert(branchText('lifecycle-registry-complete').includes(name),`Missing registered weight: ${name}`);
    }
    for (const [id, words] of [
      ['lifecycle-trace-ffn',['Graph.add_weight','mo.constant_external','ops.concat','ops.matmul',
        'ops.split','ops.silu','self.down_proj','retained h']],
      ['lifecycle-trace-tail',['norm.weight','lm_head.weight','ops.cast','Graph.output']],
      ['lifecycle-init-all-weights',['enqueue_create_buffer','enqueue_copy','mapped payload','retain']],
      ['stage-13',['gamma_ffn','_lambda_load','_lambda_store','enqueue_function','inv_rms']],
      ['stage-14',['grid(172,4,1)','688','enqueue_function','external_memory','async_copy_wait_group','TensorCore.mma']],
      ['stage-17',['grid(32,4,1)','344 chunks','Wdown']],
      ['stage-18',['earlier attention residual','next layer']],
      ['stage-19',['row 511','device-side gather']],
      ['stage-20',['norm.weight','one normalized row']],
      ['stage-21',['M=1,N=32000,K=4096','_gemv_gpu_dispatch_impl','gemv_split_k','enqueue_function']],
    ]) {
      for (const word of words) assert(branchText(id).includes(word),`${id}: missing ${word}`);
    }
    const memoryMarks = new Set(await page.locator('.hl-memory').allTextContents());
    for (const name of ['gamma_ffn','gamma_final','Wgate','Wup','Wdown','Wgu','Whead',
      'layers.7.post_attention_layernorm.weight','norm.weight','lm_head.weight'])
      assert(memoryMarks.has(name),`Unhighlighted weight: ${name}`);
    const scopedLinks = await page.locator('a.source').evaluateAll(nodes=>nodes.map(n=>({
      text:n.textContent, url:n.getAttribute('href'),
    })));
    for (const [label, alias, scope, needle] of [
      ['input_fn(coords) → input._lambda_load(coords)', 'reg_reductions','struct ReduceRMSNorm:', 'def input_fn['],
      ['output_fn(coords,val) → output._lambda_store(coords,val)', 'reg_reductions','struct ReduceRMSNorm:', 'def output_fn['],
      ['norm=create_norm() → construct the FINAL RMSNorm', 'llama','super().__init__(', 'norm=create_norm(),'],
      ['_gemv_split_k_dispatch chooses', 'llama_gemv','def _gemv_gpu_dispatch_impl[','def _gemv_split_k_dispatch['],
    ]) {
      const link=scopedLinks.find(l=>l.text.startsWith(label)); assert(link,label);
      const lines=source(alias).split('\n'), first=lines.findIndex(l=>l.includes(scope));
      const line=lines.findIndex((l,i)=>i>=first&&l.includes(needle))+1;
      assert.equal(+new URL(link.url,bookURL).searchParams.get('line'),line,label);
    }
    console.log('PASS: complete weight ownership, per-phase FFN/RoPE/norm/head coverage, launch/sync highlights and scoped callback links.');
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
          const qfile=fragment.match(/^q-source-5-file-([a-z0-9_]+)-L(\d+)$/);
          if(qfile) {
            const rawFile=path.join(out,'kernels/qkv_full_sources',qfile[1]+'.txt');
            assert(fs.existsSync(rawFile),ref.url);
            assert(+qfile[2]<=fs.readFileSync(rawFile,'utf8').split('\n').length,ref.url);
            assert.equal(ref.target,'_blank');
          } else {
            await originalPage.goto(pathToFileURL(file).href);
            assert.equal(await originalPage.locator('[id='+JSON.stringify(fragment)+']').count(),1,ref.url);
          }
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

    for (const id of ['objects','compiler','runtime','stage-06','stage-14','host-result','qgpu-gpu-external-memory']) {
      await page.goto(bookURL+'#'+id);
      assert(await page.locator('#'+id).evaluate(node=>{
        for (let p=node;p;p=p.parentElement) if (p.tagName==='DETAILS'&&!p.open) return false;
        return true;
      }),id);
    }
    for(const id of ['stage-06','stage-14','stage-21','enhancement-decode-watch']) {
      await page.locator('.stage-jumps > summary').click();
      await page.locator('.stage-links a[href="#'+id+'"]').click();
      assert.equal(new URL(page.url()).hash,'#'+id);
      assert.equal(await page.locator('.stage-jumps[open]').count(),0);
      await page.waitForTimeout(50);
      const position=await page.locator('#'+id).evaluate(n=>({
        top:n.getBoundingClientRect().top,
        toolbar:document.querySelector('.toolbar').getBoundingClientRect().bottom,
      }));
      assert(position.top>=position.toolbar-1,`Jump covered by toolbar: ${id}`);
    }
    await page.locator('.stage-jumps > summary').click();
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('.stage-jumps[open]').count(),0);
    await page.locator('.stage-jumps > summary').click();
    await page.goto(bookURL+'#example-path-qkv');
    assert.equal(await page.locator('.stage-jumps[open]').count(),0);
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
      const rails=await page.locator('.rails path,.joint').evaluateAll(nodes=>nodes.map(n=>({
        level:n.style.getPropertyValue('--level'),
        colour:n.matches('path')?getComputedStyle(n).stroke:getComputedStyle(n,'::before').borderLeftColor,
      })));
      const byLevel=new Map();
      for (const rail of rails) {
        if (byLevel.has(rail.level)) assert.equal(byLevel.get(rail.level),rail.colour,`${theme} level ${rail.level}`);
        else byLevel.set(rail.level,rail.colour);
      }
      assert.equal(new Set(byLevel.values()).size,byLevel.size,`${theme}: connector levels need distinct colours`);
      await page.screenshot({path:path.join(scratch,'compiler-'+theme+'.png')});
    }
    await page.selectOption('#theme-select','dark');
    await page.getByRole('button',{name:'Open comments',exact:true}).click();
    assert.equal(await page.locator('main details:not([open])').count(),0);
    for (const width of [1600,1000,390]) {
      await page.setViewportSize({width,height:1000});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`Overflow at ${width}px`);
    }
    await page.goto(bookURL+'#objects');
    await page.screenshot({path:path.join(scratch,'objects-mobile.png')});
    await page.setViewportSize({width:1600,height:1000});
    for (const id of ['objects','lifecycle-mlp-construction','lifecycle-block-norm-construction',
      'lifecycle-trace-ffn','lifecycle-compile-map','lifecycle-compile-map-fusion',
      'lifecycle-compile-mogg-legalize','lifecycle-compile-mgp-plan','lifecycle-init-all-weights',
      'stage-03','stage-06','stage-08','stage-13','stage-14','stage-21','host-result']) {
      await page.goto(bookURL+'#'+id);
      await page.screenshot({path:path.join(scratch,id+'.png')});
    }
    await page.getByRole('button',{name:'Close comments',exact:true}).click();
    assert.equal(await page.locator('main details[open]').count(),0);
    await page.reload();
    assert.equal(await page.locator('html').getAttribute('data-theme'),'dark');

    const nojs = await browser.newContext({javaScriptEnabled:false});
    const plain = await nojs.newPage();
    await plain.goto(bookURL);
    assert.equal(await plain.locator('.stack-row.call').count(),inventory.calls.length);
    assert(await plain.locator('#stage-18').isVisible());
    await plain.locator('#objects>summary').click();
    assert(await plain.locator('#objects>.comment-body').isVisible());
    assert((await plain.locator('#objects').textContent()).includes('TextGenerationPipeline'));
    const graphComment=plain.locator('.stack-comment').filter({has:plain.locator('summary').filter({hasText:'Inside Graph'})});
    await graphComment.locator('summary').first().click();
    assert((await graphComment.textContent()).includes('_graph_body'));
    assert.equal(await plain.locator('.stack-row.call').count(),inventory.calls.length);
    await nojs.close();
    assert.deepEqual(errors,[]);
    console.log(`PASS: ${linkCount} links/assets/fragments; ${loaded.size} checked source files; ${excerptCount} exact excerpts.`);
    console.log('PASS: header link, comment deep links, theme persistence/contrast, desktop/mobile containment and no-JavaScript reading.');
    console.log('Screenshots: '+scratch);
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
