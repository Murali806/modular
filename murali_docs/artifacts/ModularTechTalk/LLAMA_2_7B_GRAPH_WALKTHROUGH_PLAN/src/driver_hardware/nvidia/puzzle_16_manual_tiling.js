/* Browser controller. Numbers are reconstructed by the pure teaching model. */
(() => {
  'use strict';
  const M = window.Puzzle16Math;
  const $ = id => document.getElementById(id);
  const set = (id, text) => { $(id).textContent = text; };
  const theme = $('theme-select');
  theme.value = document.documentElement.dataset.theme || 'dark';
  theme.addEventListener('change', () => {
    document.documentElement.dataset.theme = theme.value;
    try { localStorage.setItem('llama-gather-theme-vscode-2026', theme.value); } catch (_) {}
  });
  $('theme-picker').hidden = false;
  const tables = {};
  document.querySelectorAll('table.matrix').forEach(table => {
    tables[table.id] = [...table.querySelectorAll('td[data-row]')];
  });
  const cell = (name, r, c) => tables[name][r * (tables[name].length === 81 ? 9 : 3) + c];
  const empty = value => value === null ? '·' : String(value);
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  $('motion').checked = !motion.matches;
  let frame = 0, localRow = 0, localCol = 0, timer = null, mode = 'block';
  let snapshot = M.snapshot(0);
  const flights = new Set();
  const pretty = value => value.toLocaleString('en-US');
  const sourceRanges = {init:[122,134],load:[137,148],ready:[150,150],read:[153,155],multiply:[153,155],add:[153,155],reuse:[157,157],store:[160,161]};

  function clearFlights() {
    for (const item of flights) { item.animation.cancel(); item.node.remove(); }
    flights.clear();
  }
  function fly(from, to, value, role) {
    if (!$('motion').checked || motion.matches || !from || !to) return;
    const a = from.getBoundingClientRect(), b = to.getBoundingClientRect();
    if (b.bottom <= 0 || b.top >= innerHeight) return;
    if (a.bottom <= 0 || a.top >= innerHeight) {
      to.classList.remove('value-flash');
      void to.offsetWidth;
      to.classList.add('value-flash');
      return;
    }
    const node = document.createElement('span');
    node.className = `flying-value role-${role}`;
    node.setAttribute('aria-hidden', 'true');
    node.textContent = value;
    node.style.left = `${a.left + a.width / 2 - 15}px`;
    node.style.top = `${a.top + a.height / 2 - 15}px`;
    document.body.append(node);
    const dx = b.left + b.width / 2 - a.left - a.width / 2;
    const dy = b.top + b.height / 2 - a.top - a.height / 2;
    const animation = node.animate([
      {transform:'translate(0,0) scale(1)',opacity:1},
      {transform:`translate(${dx}px,${dy}px) scale(1.1)`,opacity:1},
      {transform:`translate(${dx}px,${dy}px) scale(.8)`,opacity:0}
    ], {duration:Math.min(850, Number($('play-speed').value) * .8),easing:'ease-in-out'});
    const item = {node, animation};
    flights.add(item);
    const remove = () => { node.remove(); flights.delete(item); };
    animation.finished.then(remove, remove);
  }
  function stop(cancelMotion = true) {
    clearInterval(timer); timer = null;
    set('play-block', 'Play one block'); set('play-all', 'Play all 9 blocks');
    $('play-block').setAttribute('aria-pressed','false');
    $('play-all').setAttribute('aria-pressed','false');
    set('floating-play','Play');$('floating-play').setAttribute('aria-pressed','false');
    if (cancelMotion) clearFlights();
  }
  function phaseText(s) {
    const r = Math.floor(s.worker / 3), c = s.worker % 3;
    const globalK = s.tile * 3 + s.k;
    const owner = `C[${s.row},${s.col}]`;
    const title = {
      init:'Each thread starts with acc = 0',
      load:`Thread (${r},${c}) loads its two shared-memory slots`,
      ready:`First barrier · input tile ${s.tile} is ready`,
      read:`Read operands · local k = ${s.k}, global k = ${globalK}`,
      multiply:`Multiply · nine threads form nine products`,
      add:`Add · each thread updates its own acc`,
      reuse:`Second barrier · finish using input tile ${s.tile}`,
      store:`Thread (${r},${c}) writes its completed C value`
    }[s.phase];
    const desc = {
      init:`Block (row ${s.blockRow}, column ${s.blockCol}) owns C rows ${s.row0}–${s.row0+2} and columns ${s.col0}–${s.col0+2}. Its nine threads each keep one private running sum.`,
      load:s.phase === 'load' ? `Copy A[${s.row0+r},${s.tile*3+c}]=${M.A[s.row0+r][s.tile*3+c]} into A_shared[${r},${c}], and B[${s.tile*3+r},${s.col0+c}]=${M.B[s.tile*3+r][s.col0+c]} into B_shared[${r},${c}]. ${s.worker+1} of 9 thread load-pairs are shown.` : '',
      ready:'All nine threads must finish their loads before any thread reads other threads’ shared values. Both 3 × 3 shared tiles are now complete.',
      read:`Each of the block’s 9 threads keeps its own row, column and acc. Only k changes. Here k = ${s.k}: thread (${s.localRow},${s.localCol}) reads A[${s.localRow},${s.k}] and B[${s.k},${s.localCol}] for ${owner}. See all nine pairs below. Next: multiply the pair, then add the product to that thread’s acc.`,
      multiply:`At k = ${s.k}, each thread multiplies its own pair of numbers. The nine thread boxes show nine products. Their running sums stay unchanged until the next ADD step.`,
      add:`Add each product to that thread’s previous sum. ${s.completedK} of 9 input positions have now contributed. C in global memory is still waiting for the final stores.`,
      reuse:s.tile < 2 ? 'Wait until all threads finish reading the current shared tiles. The same shared slots can then be overwritten with the next input-tile pair; private acc values stay live.' : 'The source performs its second barrier for the last tile too. All nine input positions have contributed; each thread can now store its answer.',
      store:s.phase === 'store' ? `Write C[${s.row0+r},${s.col0+c}]=${M.C[s.row0+r][s.col0+c]} from thread (${r},${c})’s acc. ${s.worker+1} of this block’s 9 stores are shown. Other blocks own other output regions.` : ''
    }[s.phase];
    return {title,desc,formula:s.phase === 'read' ? 'acc += a_shared[local_row, k] * b_shared[k, local_col]' : null};
  }

  function renderThreadWorkbench(s) {
    const math = ['read','multiply','add'].includes(s.phase);
    const ready = !['init','load'].includes(s.phase);
    const k0 = s.tile * 3, globalK = k0 + s.k;
    const activeK = math ? s.k : 'k';
    for (let r=0;r<3;r++) for (let c=0;c<3;c++) {
      const td = cell('products',r,c), button = td.querySelector('button');
      const acc = s.accumulators[r][c], selected = r===s.localRow && c===s.localCol;
      button.querySelector('.thread-output').textContent = `C[${s.row0+r},${s.col0+c}] · ${s.output[s.row0+r][s.col0+c]===null?'pending':'stored'}`;
      button.querySelector('.math-a').textContent = `A[${r},${activeK}]`;
      button.querySelector('.math-b').textContent = `B[${activeK},${c}]`;
      let factors = 'Wait for the tiles', sum = `acc = ${pretty(acc)}`;
      if (math) {
        const a = M.A[s.row0+r][globalK], b = M.B[globalK][s.col0+c], product = s.products[r][c];
        factors = `${a} × ${b}${s.phase==='read'?'':` = ${pretty(product)}`}`;
        sum = s.phase==='add' ? `acc: ${pretty(s.previous[r][c])} + ${pretty(product)} = ${pretty(acc)}` : `acc stays ${pretty(acc)}`;
      } else if (s.phase==='ready') factors = 'Start with k = 0';
      else if (s.phase==='reuse') factors = `Tile adds ${pretty(s.partials[s.tile][r][c])}`;
      else if (s.phase==='store') factors = s.output[s.row0+r][s.col0+c]===null?'Ready to store':'Stored in C';
      button.querySelector('.thread-factors').textContent = factors;
      button.querySelector('.thread-sum').textContent = sum;
      button.setAttribute('aria-pressed',String(selected));
      button.setAttribute('aria-label',`Follow thread (${r},${c}), C[${s.row0+r},${s.col0+c}]. ${factors}. ${sum}.`);
      td.classList.toggle('selected',selected);
      td.classList.toggle('updated',s.phase==='add');
    }
    set('selected-a-row',`A row ${s.localRow} → [${[0,1,2].map(k=>ready?s.sharedA[s.localRow][k].value:'·').join(', ')}]`);
    set('selected-b-col',`B column ${s.localCol} ↓ [${[0,1,2].map(k=>ready?s.sharedB[k][s.localCol].value:'·').join(', ')}]`);
    document.querySelectorAll('#thread-loop [data-loop-k]').forEach(tr=>{
      const k=Number(tr.dataset.loopK), term=s.terms[k0+k];
      const active=math && k===s.k, done=term.done;
      const multiplied=done || (active && s.phase==='multiply');
      tr.querySelector('.loop-pair').textContent=ready?`${term.a} × ${term.b}${multiplied?` = ${pretty(term.product)}`:''}`:'· × ·';
      tr.querySelector('.loop-sum').textContent=done?pretty(term.running):active?`${s.phase==='read'?'read':'multiply'} · ${pretty(s.selectedAcc)}`:ready?'next':'waiting';
      tr.classList.toggle('current',active);tr.classList.toggle('done',done);
      if(active)tr.setAttribute('aria-current','step');else tr.removeAttribute('aria-current');
    });
    document.querySelectorAll('[data-inner-k]').forEach(button=>{
      button.setAttribute('aria-pressed',String(math && Number(button.dataset.innerK)===s.k));
    });
    const added=Math.max(0,Math.min(3,s.completedK-k0));
    const carried=s.partials.slice(0,s.tile).reduce((sum,p)=>sum+p[s.localRow][s.localCol],0);
    const contribution=s.partials[s.tile][s.localRow][s.localCol];
    const dot=$('tile-dot-product');
    dot.textContent=ready?`Tile ${s.tile} only · ${added===3?'complete contribution (3/3 terms)':'preview after all 3 terms'}: `:'Each input tile contributes 3 of the full dot product’s 9 terms.';
    if(ready) {
      const formula=document.createElement('span');formula.className='tile-dot-formula';
      for(let k=0;k<3;k++) {
        if(k)formula.append(' + ');
        const term=document.createElement('span'), values=s.terms[k0+k];
        term.textContent=`${values.a}×${values.b}`;
        term.classList.toggle('current-term',math && k===s.k);formula.append(term);
      }
      formula.append(` = ${pretty(s.finalPartials[s.tile][s.localRow][s.localCol])}`);dot.append(formula);
    }
    set('thread-route',`Tile ${s.tile}: ${added}/3 products added. Carried in ${pretty(carried)} + this tile’s ${pretty(contribution)} = acc ${pretty(s.selectedAcc)}.`);
    const reference=document.createElement('span');reference.className='answer-reference';
    reference.textContent=`Final C[${s.row},${s.col}] after all 3 tiles (reference): ${s.finalPartials.map(p=>pretty(p[s.localRow][s.localCol])).join(' + ')} = ${pretty(s.answer)}.`;
    $('thread-route').append(reference);
    const next = s.phase==='read'?`k = ${s.k}: read the pair → next multiply → then add.`:
      s.phase==='multiply'?`k = ${s.k}: product ready → next add it to each thread’s acc.`:
      s.phase==='add'?(s.k<2?`k = ${s.k} finished. Next: k = ${s.k+1}; keep each thread’s running sum.`:s.tile<2?'k = 2 finished. Keep acc for the next input tile.':'k = 2 finished in the last tile. After the barrier, store each thread’s acc.'):
      s.phase==='reuse'?(s.tile<2?'Next: load the next tiles, reset k to 0, keep acc.':'All three input tiles are complete. Next: store each thread’s acc in C.'):
      s.phase==='store'?'All 9 products per thread have been added. Store the final sums in C.':
      s.phase==='ready'?'Both tiles are ready. Begin the loop with k = 0.':'First load both shared tiles. Wait at the barrier before the k loop.';
    set('loop-position',`Input tile ${s.tile} · ${next}`);
  }

  function render(next, animate = true) {
    clearFlights();
    frame = Math.max(0, Math.min(M.TOTAL - 1, Math.trunc(next)));
    const s = snapshot = M.snapshot(frame, localRow, localCol);
    $('tiling-animation').dataset.frame = frame;
    $('tiling-animation').dataset.phase = s.phase;
    $('stage-banner').dataset.phase = s.phase;
    const labels = {init:'START',load:'LOAD',ready:'WAIT 1',read:'READ',multiply:'MULTIPLY',add:'ADD',reuse:'WAIT 2',store:'STORE'};
    set('stage-label', labels[s.phase]);
    const message = phaseText(s);
    set('stage-title', message.title); set('stage-description', message.desc);
    if (message.formula) {
      const formula = document.createElement('code');
      formula.className = 'stage-formula';
      formula.textContent = message.formula;
      $('stage-description').prepend(formula);
    }
    set('floating-status',`Block ${s.block+1} / 9 · step ${s.step+1} / 70 · ${message.title}`);
    set('block-label', `Output block (row ${s.blockRow}, column ${s.blockCol}) · ${s.block+1} / 9`);
    set('thread-label', `Thread (local row ${s.localRow}, local column ${s.localCol}) · destination C[${s.row},${s.col}]`);
    set('operation-count', `${s.totalLoads} / 486 global reads · ${s.totalStores} / 81 C stores`);
    $('output-row').value = s.row; $('output-col').value = s.col;
    $('step-range').value = s.step;
    set('step-number', `${s.step+1} / ${M.PER_BLOCK}`);
    $('step-back').disabled = frame === 0;
    $('step-next').disabled = frame === M.TOTAL - 1;
    $('floating-back').disabled = frame === 0;
    $('floating-next').disabled = frame === M.TOTAL - 1;
    const k0 = s.tile * 3, globalK = k0 + s.k;
    const mathPhase = ['read','multiply','add'].includes(s.phase);
    const wr = Math.floor(s.worker / 3), wc = s.worker % 3;
    set('a-region', `A rows ${s.row0}–${s.row0+2} stay fixed · input columns ${k0}–${k0+2}`);
    set('b-region', `B input rows ${k0}–${k0+2} · columns ${s.col0}–${s.col0+2} stay fixed`);
    set('c-region', `${s.stored} / 9 values stored in this block. Blue/pink input tiles move; this output region stays fixed.`);
    for (let r = 0; r < 9; r++) for (let c = 0; c < 9; c++) {
      const a = cell('global-a',r,c), b = cell('global-b',r,c), out = cell('global-c',r,c);
      a.classList.toggle('in-tile',r>=s.row0 && r<s.row0+3 && c>=k0 && c<k0+3);
      b.classList.toggle('in-tile',r>=k0 && r<k0+3 && c>=s.col0 && c<s.col0+3);
      a.classList.toggle('in-line',r===s.row);
      b.classList.toggle('in-line',c===s.col);
      a.classList.toggle('hot',(s.phase==='load' && r===s.row0+wr && c===k0+wc) || (mathPhase && r===s.row && c===globalK));
      b.classList.toggle('hot',(s.phase==='load' && r===k0+wr && c===s.col0+wc) || (mathPhase && r===globalK && c===s.col));
      const value = s.output[r][c];
      out.querySelector('button').textContent = empty(value);
      out.querySelector('button').setAttribute('aria-label',`Follow C[${r},${c}], ${value===null?'not stored yet':value}`);
      out.querySelector('button').setAttribute('aria-pressed',String(r===s.row && c===s.col));
      out.classList.toggle('in-tile',r>=s.row0 && r<s.row0+3 && c>=s.col0 && c<s.col0+3);
      out.classList.toggle('stored',value!==null); out.classList.toggle('pending',value===null);
      out.classList.toggle('selected',r===s.row && c===s.col);
      out.classList.toggle('hot',s.phase==='store' && r===s.row0+wr && c===s.col0+wc);
    }
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      for (const [name,data] of [['shared-a',s.sharedA],['shared-b',s.sharedB]]) {
        const node = cell(name,r,c), value = data[r][c];
        node.textContent = empty(value.value);
        if (value.state === 'old') {
          const tag = document.createElement('small'); tag.className='old-tag'; tag.textContent='OLD'; node.append(tag);
        }
        node.dataset.state = value.state;
        node.classList.toggle('stale',value.state==='old');
        node.classList.toggle('in-tile',value.state==='current');
        node.classList.toggle('in-line',mathPhase && (name==='shared-a'?c===s.k:r===s.k));
        node.classList.toggle('thread-route-cell',!['init','load'].includes(s.phase) && (name==='shared-a'?r===s.localRow:c===s.localCol));
        node.classList.toggle('hot',(s.phase==='load' && r===wr && c===wc) ||
          (mathPhase && (name==='shared-a'?r===s.localRow && c===s.k:r===s.k && c===s.localCol)));
        node.title = value.value===null?'Uninitialised slot':`${name==='shared-a'?'A':'B'}[${value.row},${value.col}] = ${value.value}${value.state==='old'?' · previous tile, do not use for the new tile':''}`;
      }
      const acc = cell('accumulators',r,c);
      acc.textContent=s.accumulators[r][c];
      acc.classList.toggle('selected',r===s.localRow && c===s.localCol);
      acc.classList.toggle('updated',s.phase==='add');
      acc.title=`Thread (${r},${c}) acc for C[${s.row0+r},${s.col0+c}] = ${s.accumulators[r][c]}`;
      for (let part = 0; part < 3; part++) {
        const done = Math.max(0, Math.min(3, s.completedK - part * 3));
        const node = cell(`partial-${part}`,r,c);
        node.textContent = done ? s.partials[part][r][c] : '·';
        node.classList.toggle('selected',r===s.localRow && c===s.localCol);
      }
    }
    if (s.phase==='load') {
      set('shared-a-address',`A[${s.row0+wr},${k0+wc}] → A_shared[${wr},${wc}]`);
      set('shared-b-address',`B[${k0+wr},${s.col0+wc}] → B_shared[${wr},${wc}]`);
    } else if (mathPhase) {
      set('shared-a-address',`Read A_shared[${s.localRow},${s.k}] = A[${s.row},${globalK}]`);
      set('shared-b-address',`Read B_shared[${s.k},${s.localCol}] = B[${globalK},${s.col}]`);
    } else {
      set('shared-a-address',s.phase==='init'?'No A values loaded yet.':`Holds A[${s.row0}:${s.row0+3}, ${k0}:${k0+3}]`);
      set('shared-b-address',s.phase==='init'?'No B values loaded yet.':`Holds B[${k0}:${k0+3}, ${s.col0}:${s.col0+3}]`);
    }
    set('acc-caption',`${s.completedK}/9 products added per thread. Keep these sums when tiles change.`);
    const barrier = s.phase==='ready'?'First barrier reached: all 18 shared values are ready. Every thread may now read values loaded by its neighbours.':
      s.phase==='reuse'?'Second barrier reached: every thread has finished reading this tile. Keep acc; shared slots may now be reused.':
      s.phase==='load' && s.tile>0?'Slots marked OLD still contain the previous tile. New loads replace them one by one in this animation. Wait at the first barrier before computing.':
      'One shared A buffer + one shared B buffer per block. The nine private acc values keep their running sums across tile changes.';
    set('barrier-note',barrier);
    set('cell-title',`Thread (${s.localRow},${s.localCol}) · private running sum`);
    set('cell-owner',`Fixed row = ${s.localRow}, fixed column = ${s.localCol}. Only k changes.`);
    const written=s.output[s.row][s.col]!==null;
    set('output-status',written?`Stored C[${s.row},${s.col}] = ${pretty(s.selectedAcc)} · all 9 products added.`:
      `C[${s.row},${s.col}] has not been written · ${s.completedK}/9 products added${s.completedK===9?'; final acc is ready to store':''}.`);
    $('output-status').classList.toggle('stored',written);
    set('operand-a',mathPhase?`A · ${M.A[s.row][globalK]}`:'A · —');
    set('operand-b',mathPhase?`B · ${M.B[globalK][s.col]}`:'B · —');
    const selectedProduct = mathPhase?s.products[s.localRow][s.localCol]:null;
    set('product-value',['multiply','add'].includes(s.phase)?`product · ${selectedProduct}`:'product · —');
    const before = s.previous[s.localRow][s.localCol];
    const expression = s.phase==='add'?`Running acc: ${pretty(before)} + ${pretty(selectedProduct)} = ${pretty(s.selectedAcc)}`:
      s.phase==='multiply'?`Product: ${pretty(M.A[s.row][globalK])} × ${pretty(M.B[globalK][s.col])} = ${pretty(selectedProduct)}; acc still ${pretty(s.selectedAcc)}`:
      s.phase==='store'?(written?`Stored C[${s.row},${s.col}] = ${pretty(s.selectedAcc)}`:`Final acc = ${pretty(s.selectedAcc)} · waiting to store`):
      `Running acc = ${pretty(s.selectedAcc)} · ${s.completedK} / 9 products added`;
    set('acc-equation',expression);
    set('cell-detail',mathPhase?`k moves right across A’s row and down B’s column. The highlighted table row is ${s.phase==='add'?'now added':s.phase==='read'?'being read':'being multiplied'}.`:
      s.phase==='load'?'Wait for both shared tiles. This thread will use one A row and one B column.':
      s.phase==='store'?'All three tiles are complete. Store this thread’s final acc in its C cell.':
      'Read a pair → multiply → add. Repeat for k = 0, 1, 2, then load the next tiles.');
    set('products-title',mathPhase?`All 9 threads · k = ${s.k} · ${labels[s.phase].toLowerCase()}`:'All 9 threads · click one to follow it');
    set('outer-product-note',mathPhase?`Each box is one thread, with its own numbers and acc. Click a box to trace its A row and B column. All threads repeat for k = 0, 1, 2.`:'A and B here mean the shared tiles above. Each box has its own fixed row, column and running sum.');
    renderThreadWorkbench(s);
    set('contribution-formula',`C block (${s.blockRow},${s.blockCol}) = A(${s.blockRow},0)×B(0,${s.blockCol}) + A(${s.blockRow},1)×B(1,${s.blockCol}) + A(${s.blockRow},2)×B(2,${s.blockCol})`);
    for (let part=0;part<3;part++) {
      const done=Math.max(0,Math.min(3,s.completedK-part*3));
      set(`partial-state-${part}`,`${done} / 3 inner products per thread${done===3?' · contribution complete':''}`);
      $(`partial-${part}`).closest('figure').classList.toggle('active-part',part===s.tile);
    }
    set('selected-contributions',`${written?'Stored C':s.completedK===9?'Final acc for C':'Running acc for C'}[${s.row},${s.col}]: ${s.partials.map(p=>pretty(p[s.localRow][s.localCol])).join(' + ')} = ${pretty(s.selectedAcc)} · ${s.completedK}/9 products added${s.completedK===9&&!written?' · waiting to store':''}`);
    set('term-heading',`C[${s.row},${s.col}] = A row ${s.row} · B column ${s.col}. A running sum appears after its addition step.`);
    document.querySelectorAll('#term-table tbody tr').forEach((tr,k)=>{
      const term=s.terms[k], fields=tr.querySelectorAll('td');
      fields[2].textContent=term.a;fields[3].textContent=term.b;fields[4].textContent=term.product;
      fields[5].textContent=term.done?term.running:'·';
      tr.className=term.done?'done':'future';tr.classList.toggle('current',term.active);
    });
    const range=sourceRanges[s.phase];
    document.querySelectorAll('#manual-code .source-line').forEach(line=>{
      const number=Number(line.dataset.line);line.classList.toggle('active-code',number>=range[0]&&number<=range[1]);
    });
    if (animate) {
      if (s.phase==='load') {
        fly(cell('global-a',s.row0+wr,k0+wc),cell('shared-a',wr,wc),M.A[s.row0+wr][k0+wc],'a');
        fly(cell('global-b',k0+wr,s.col0+wc),cell('shared-b',wr,wc),M.B[k0+wr][s.col0+wc],'b');
      } else if (s.phase==='read') {
        fly(cell('shared-a',s.localRow,s.k),$('operand-a'),M.A[s.row][globalK],'a');
        fly(cell('shared-b',s.k,s.localCol),$('operand-b'),M.B[globalK][s.col],'b');
      } else if (s.phase==='add') {
        fly($('product-value'),cell('accumulators',s.localRow,s.localCol),selectedProduct,'acc');
      } else if (s.phase==='store') {
        fly(cell('accumulators',wr,wc),cell('global-c',s.row0+wr,s.col0+wc),M.C[s.row0+wr][s.col0+wc],'c');
      }
    }
  }

  function chooseCell(row,col) {
    stop(); mode='block';
    const nextBlock=Math.floor(row/3)*3+Math.floor(col/3);
    localRow=row%3; localCol=col%3;
    render(nextBlock*M.PER_BLOCK+(nextBlock===snapshot.block?snapshot.step:0),false);
  }
  function play(kind) {
    if (timer!==null && mode===kind) {stop();return;}
    stop();
    if (kind==='all' && (mode!=='all'||frame===M.TOTAL-1)) render(0,false);
    if (kind==='block' && snapshot.step===M.PER_BLOCK-1) render(snapshot.block*M.PER_BLOCK,false);
    mode=kind;
    const button=$(kind==='all'?'play-all':'play-block');
    button.textContent='Pause';button.setAttribute('aria-pressed','true');
    set('floating-play','Pause');$('floating-play').setAttribute('aria-pressed','true');
    timer=setInterval(()=>{
      render(frame+1);
      if (frame===M.TOTAL-1 || (mode==='block'&&snapshot.step===M.PER_BLOCK-1)) stop(false);
    },Number($('play-speed').value));
  }
  $('play-block').addEventListener('click',()=>play('block'));
  $('play-all').addEventListener('click',()=>play('all'));
  $('step-back').addEventListener('click',()=>{stop();render(frame-1);});
  $('step-next').addEventListener('click',()=>{stop();render(frame+1);});
  $('floating-back').addEventListener('click',()=>{stop();render(frame-1);});
  $('floating-next').addEventListener('click',()=>{stop();render(frame+1);});
  $('floating-play').addEventListener('click',()=>{if(timer!==null)stop();else play(mode);});
  $('restart').addEventListener('click',()=>{stop();mode='block';localRow=0;localCol=0;render(0,false);});
  $('finish').addEventListener('click',()=>{stop();render(M.TOTAL-1,false);});
  $('step-range').addEventListener('input',event=>{stop();render(snapshot.block*M.PER_BLOCK+Number(event.target.value),false);});
  $('output-row').addEventListener('change',()=>chooseCell(Number($('output-row').value),Number($('output-col').value)));
  $('output-col').addEventListener('change',()=>chooseCell(Number($('output-row').value),Number($('output-col').value)));
  $('play-speed').addEventListener('change',()=>{if(timer!==null){const old=mode;stop();play(old);}});
  $('motion').addEventListener('change',clearFlights);
  $('start-multiplying').addEventListener('click',()=>{
    stop();render(snapshot.block*M.PER_BLOCK+11,false);
    $('shared-workbench').scrollIntoView({block:'start'});
  });
  document.querySelectorAll('[data-inner-k]').forEach(button=>button.addEventListener('click',()=>{
    stop();render(snapshot.block*M.PER_BLOCK+snapshot.tile*20+11+Number(button.dataset.innerK)*3,false);
  }));
  document.querySelectorAll('[data-thread-row]').forEach(button=>{
    button.addEventListener('click',()=>chooseCell(snapshot.row0+Number(button.dataset.threadRow),snapshot.col0+Number(button.dataset.threadCol)));
    button.addEventListener('keydown',event=>{
      const moves={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]};
      if(!moves[event.key])return;
      event.preventDefault();
      const [dr,dc]=moves[event.key];
      const r=Math.max(0,Math.min(2,Number(button.dataset.threadRow)+dr));
      const c=Math.max(0,Math.min(2,Number(button.dataset.threadCol)+dc));
      chooseCell(snapshot.row0+r,snapshot.col0+c);cell('products',r,c).querySelector('button').focus();
    });
  });
  document.querySelectorAll('[data-jump]').forEach(button=>button.addEventListener('click',()=>{stop();render(snapshot.block*M.PER_BLOCK+Number(button.dataset.jump),false);}));
  document.querySelectorAll('[data-output-row]').forEach(button=>{
    button.addEventListener('click',()=>chooseCell(Number(button.dataset.outputRow),Number(button.dataset.outputCol)));
    button.addEventListener('keydown',event=>{
      const moves={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]};
      if(!moves[event.key])return;
      event.preventDefault();
      const [dr,dc]=moves[event.key];
      const r=Math.max(0,Math.min(8,Number(button.dataset.outputRow)+dr));
      const c=Math.max(0,Math.min(8,Number(button.dataset.outputCol)+dc));
      chooseCell(r,c);cell('global-c',r,c).querySelector('button').focus();
    });
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  addEventListener('beforeprint',()=>stop());
  addEventListener('pagehide',()=>stop());
  motion.addEventListener('change',()=>{stop();$('motion').checked=!motion.matches;});
  let animationVisible=true,controlsVisible=true;
  const updateFloating=()=>{$('floating-player').hidden=!animationVisible||controlsVisible;};
  new IntersectionObserver(entries=>{animationVisible=entries[0].isIntersecting;if(!animationVisible)stop();updateFloating();}).observe($('tiling-animation'));
  new IntersectionObserver(entries=>{controlsVisible=entries[0].isIntersecting;updateFloating();}).observe($('player-controls'));
  function reveal() {
    let id;try{id=decodeURIComponent(location.hash.slice(1));}catch(_){return;}
    const target=$(id);if(!target)return;
    for(let node=target;node;node=node.parentElement)if(node.tagName==='DETAILS')node.open=true;
    target.scrollIntoView({block:'start'});
  }
  addEventListener('hashchange',reveal);
  $('player-controls').hidden=false;
  $('start-multiplying').hidden=false;$('k-controls').hidden=false;
  render(0,false);
  if(location.hash)reveal();
})();
