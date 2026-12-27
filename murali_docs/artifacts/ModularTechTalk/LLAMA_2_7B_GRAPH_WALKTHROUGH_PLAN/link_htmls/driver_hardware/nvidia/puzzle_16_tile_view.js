/* Cooperative tile view of the same pinned kernel. Playback is a maths model. */
(() => {
  'use strict';
  const M = window.Puzzle16Math;
  const $ = id => document.getElementById(id);
  const set = (id, text) => { $(id).textContent = text; };
  const pretty = n => n.toLocaleString('en-US');
  const theme = $('theme-select');
  theme.value = document.documentElement.dataset.theme || 'dark';
  theme.addEventListener('change', () => {
    document.documentElement.dataset.theme = theme.value;
    try { localStorage.setItem('llama-gather-theme-vscode-2026', theme.value); } catch (_) {}
  });
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const count = M.tileEvents.length;
  const tables = {}, tableWidths = {};
  document.querySelectorAll('#tile-wise-animation table.matrix').forEach(table => {
    tables[table.id] = [...table.querySelectorAll('td[data-row]')];
    tableWidths[table.id] = table.tHead.rows[0].cells.length - 1;
  });
  const cell = (id, r, c) => tables[id][r * tableWidths[id] + c];
  for (const which of ['a', 'b']) {
    for (const td of tables[`tile-source-${which}`]) {
      const r = Number(td.dataset.row), c = Number(td.dataset.col);
      td.title = `${which.toUpperCase()}[${r},${c}] = ${(which === 'a' ? M.A : M.B)[r][c]}`;
    }
  }
  const threads = [...document.querySelectorAll('[data-tile-thread]')];
  let block = 0, step = 0, selected = 0, completed = new Set();
  let timer = null, playMode = 'block';
  const flights = new Set();

  function finishFlight(item) {
    if (!flights.delete(item)) return;
    item.node.remove();
    item.onFinish?.();
  }
  function clearFlights() {
    for (const item of [...flights]) { item.animation.cancel(); finishFlight(item); }
    for (const node of document.querySelectorAll('#tile-code-comment, #tile-comment-marker, [data-watch]')) {
      for (const animation of node.getAnimations()) animation.cancel();
    }
  }
  function fly(from, to, value, role, onFinish) {
    if (!$('tile-motion').checked || motion.matches) { onFinish?.(); return; }
    const a = from.getBoundingClientRect(), b = to.getBoundingClientRect();
    if (b.bottom <= 0 || b.top >= innerHeight) { onFinish?.(); return; }
    if (a.bottom <= 0 || a.top >= innerHeight) {
      to.classList.remove('value-flash');
      void to.offsetWidth;
      to.classList.add('value-flash');
      onFinish?.();
      return;
    }
    const node = document.createElement('span');
    node.className = `flying-value role-${role}`;
    if (from.closest('.tile-global-card')) {
      node.classList.add('tile-load-value');
      node.style.width = `${Math.min(a.width - 2, 30)}px`;
      node.style.height = `${Math.min(a.height - 2, 24)}px`;
    } else if (role === 'c') {
      node.classList.add('tile-store-value');
      node.style.width = `${Math.min(b.width - 2, 36)}px`;
      node.style.height = `${Math.min(b.height - 2, 22)}px`;
    }
    node.dataset.from = `${from.closest('table')?.id || ''}:${from.dataset.row},${from.dataset.col}`;
    if (to.closest('table')) node.dataset.to = `${to.closest('table').id}:${to.dataset.row},${to.dataset.col}`;
    if (to.dataset.tileThread !== undefined) node.dataset.toThread = to.dataset.tileThread;
    node.setAttribute('aria-hidden', 'true');
    node.textContent = value;
    document.body.append(node);
    node.style.left = `${a.left + a.width / 2 - node.offsetWidth / 2}px`;
    node.style.top = `${a.top + a.height / 2 - node.offsetHeight / 2}px`;
    const dx = b.left + b.width / 2 - a.left - a.width / 2;
    const dy = b.top + b.height / 2 - a.top - a.height / 2;
    const animation = node.animate([
      {transform: 'translate(0,0)', opacity: 1},
      {transform: `translate(${dx}px,${dy}px)`, opacity: 1},
      {transform: `translate(${dx}px,${dy}px)`, opacity: 0}
    ], {duration: Math.min(1000, Number($('tile-speed').value) * .8), easing: 'ease-in-out'});
    const item = {node, animation, onFinish}; flights.add(item);
    animation.finished.then(() => finishFlight(item), () => finishFlight(item));
  }
  function stop(cancelMotion = true) {
    clearInterval(timer); timer = null;
    for (const [id, label] of [['tile-play', 'Play block'], ['tile-play-all', 'Play all 9']]) {
      set(id, label); $(id).setAttribute('aria-pressed', 'false');
    }
    if (cancelMotion) clearFlights();
  }

  function explain(s) {
    const owner = `Block ${block} · C rows ${s.row0}–${s.row0 + 2}, columns ${s.col0}–${s.col0 + 2}`;
    const messages = {
      init: ['START', `Block ${block} · nine threads, nine private sums`,
        `${owner}. Each thread owns one C cell and starts with acc = 0. Press → to load.`, 'acc = 0'],
      load: ['STEP 1', `Input tile ${s.tile} · all 9 threads load together`,
        'Each thread copies one A value and one B value into its shared (r,c) slots. The nine threads load all 18 values together.',
        'a_shared[r,c] = A[block_row*3+r, tile*3+c];  b_shared[r,c] = B[tile*3+r, block_col*3+c]'],
      ready: ['STEP 2', 'barrier() · all 18 shared values are ready',
        'All nine threads wait for the loads. Then each thread can read values loaded by its neighbours.', 'barrier()'],
      compute: ['STEP 3', `All 9 threads calculate · k = ${s.k} of 0,1,2`,
        `All nine threads run this loop. Keep each thread’s row r and column c fixed; multiply the k=${s.k} pair and add to its private acc. ${s.k === 2 ? 'All 3 terms from this tile are complete.' : 'Press → for the next k.'}`,
        'for k in [0,1,2]: acc += a_shared[r,k] * b_shared[k,c]'],
      combine: ['STEP 4', `Keep the sums from input tile ${s.tile} · second barrier`,
        `All nine threads finish reading before shared slots can be reused. The barrier adds nothing; each acc keeps its sum. ${s.tile < 2 ? 'Next: load the next tile.' : 'All 3 tiles are complete. Next: store the answers.'}`,
        'barrier()  # finish reading this tile before reusing shared slots'],
      store: ['STEP 4', `Write all 9 final answers from block ${block} into C`,
        'Each thread stores its private acc into one C cell. Watch nine separate answers arrive. Play all 9 blocks to fill C.',
        'C[block_row*3+r, block_col*3+c] = acc']
    };
    return messages[s.phase];
  }

  function explainThreadCode(s, storing = false) {
    const r = s.localRow, c = s.localCol, worker = r * 3 + c, k0 = s.tile * 3;
    const held = pretty(s.selectedAcc), carried = pretty(s.carried[r][c]);
    set('tile-thread-code-owner', `Thread ${worker} · local_row=${r}, local_col=${c} → C[${s.row},${s.col}]`);
    const notes = {
      init: ['Line 134: initialise this thread’s acc once, before the three-tile loop.',
        `Thread ${worker}: acc = 0. The other eight threads have their own acc.`],
      load: ['Lines 139–148: copy this thread’s A/B values to shared slots. Keep acc.',
        `a_shared[${r},${c}] ← A[${s.row},${k0+c}] = ${M.A[s.row][k0+c]}\nb_shared[${r},${c}] ← B[${k0+r},${s.col}] = ${M.B[k0+r][s.col]}\nacc stays ${held}`],
      ready: ['Line 150: wait until all nine threads finish loading both tiles.',
        `Both shared tiles are ready. Next: k=0. acc stays ${held}.`],
      compute: ['Lines 154–155: row and column stay fixed. Add all three k products to the same acc.',
        s.phase === 'compute' ? `k=${s.k}: a_shared[${r},${s.k}] × b_shared[${s.k},${c}]\nacc: ${pretty(s.previous[r][c])} + ${M.A[s.row][k0+s.k]} × ${M.B[k0+s.k][s.col]} = ${held}` : ''],
      combine: ['Line 157: wait before reusing shared slots. The barrier performs no addition; acc stays.',
        `${carried} carried + ${pretty(s.partials[s.tile][r][c])} from tile ${s.tile} = ${held}\n${s.tile < 2 ? 'Next tile: reuse shared slots; keep acc.' : 'All three tiles are complete. Store this acc next.'}`],
      store: ['Line 161: store this thread’s final acc into one C cell. Other threads store their own answers.',
        `C[${s.row},${s.col}] ← acc ${held}\n${storing ? 'Final store in progress…' : '✓ final answer stored'}`]
    };
    const [note, example] = notes[s.phase];
    set('tile-thread-code-explain', note);
    set('tile-thread-code-example', example);
  }

  function renderCodeComments(s, storing, animate) {
    const r=s.localRow, c=s.localCol, worker=r*3+c, k0=s.tile*3;
    const held=pretty(s.selectedAcc), carried=pretty(s.carried[r][c]);
    const pair = tile => 'Atile(' + s.blockRow + ',' + tile + ') × Btile(' + tile + ',' + s.blockCol + ')';
    const marker=$('tile-comment-marker'), priorTransform=marker.style.transform || 'translateY(0px)';
    let through=0;
    set('tile-thread-tile-rule', 'Thread ' + worker + ': row ' + r + ' × column ' + c + ' inside each pair.');
    document.querySelectorAll('[data-comment-tile]').forEach((row,tile) => {
      const terms=Math.max(0,Math.min(3,s.completedK-tile*3));
      const part=s.partials[tile][r][c];
      through+=part;
      row.querySelector('.tile-comment-pair').textContent=pair(tile);
      row.querySelector('.tile-comment-sum').textContent=terms ?
        terms + '/3: +' + pretty(part) + ' → acc ' + pretty(through) :
        tile===s.tile ? '0/3 products · acc stays ' + held : 'Waiting · 0/3 products';
      row.dataset.terms=terms;
      row.classList.toggle('complete',terms===3);
      if (tile===s.tile) row.setAttribute('aria-current','step');
      else row.removeAttribute('aria-current');
    });
    const activePair=document.querySelector('[data-comment-tile="' + s.tile + '"]');
    const nextTransform='translateY(' + (activePair.offsetTop+4) + 'px)';
    marker.style.transform=nextTransform;
    const moving=animate && $('tile-motion').checked && !motion.matches;
    const watchValues={
      tile:['init','store'].includes(s.phase)?'—':s.tile,
      k:s.phase==='compute'?s.k:'—',
      local_row:r,local_col:c,tiled_row:s.row,tiled_col:s.col,acc:held
    };
    for (const [name,value] of Object.entries(watchValues)) {
      const watch=document.querySelector('[data-watch="' + name + '"]');
      const changed=watch.textContent!==String(value);
      watch.textContent=value;
      if (moving && changed) watch.animate(
        [{transform:'translateY(3px)',opacity:.35},{transform:'translateY(0)',opacity:1}],
        {duration:Math.min(400,Number($('tile-speed').value)*.7),easing:'ease-out'});
    }
    if (moving && priorTransform!==nextTransform) {
      marker.animate([{transform:priorTransform},{transform:nextTransform}],
        {duration:Math.min(450,Number($('tile-speed').value)*.7),easing:'ease-in-out'});
    }
    const fullTile=[0,1,2].map(k=>M.A[s.row][k0+k]+'×'+M.B[k0+k][s.col]).join(' + ');
    const comments={
      init:['acc = 0 once, before all 3 input tiles.', 'Same thread: row ' + r + ' × column ' + c + ' in each pair.'],
      load:[pair(s.tile),
        'a_shared['+r+','+c+'] ← A['+s.row+','+(k0+c)+'] = '+M.A[s.row][k0+c],
        'b_shared['+r+','+c+'] ← B['+(k0+r)+','+s.col+'] = '+M.B[k0+r][s.col],
        'acc stays '+held+'; k starts after barrier().'],
      ready:[pair(s.tile),'barrier(): shared values ready; acc = ' + held + '.'],
      compute:s.phase==='compute' ? [pair(s.tile),
        'a_shared['+r+','+s.k+'] = '+M.A[s.row][k0+s.k],
        'b_shared['+s.k+','+c+'] = '+M.B[k0+s.k][s.col],
        'acc: '+pretty(s.previous[r][c])+' + '+M.A[s.row][k0+s.k]+'×'+M.B[k0+s.k][s.col]+' = '+held] : [],
      combine:[pair(s.tile),fullTile+' = '+pretty(s.partials[s.tile][r][c]),
        'acc: '+carried+' + '+pretty(s.partials[s.tile][r][c])+' = '+held+'; keep it.'],
      store:[s.finalPartials.map(p=>pretty(p[r][c])).join(' + ')+' = '+held,
        'C['+s.row+','+s.col+'] ← acc · '+(storing?'storing…':'stored ✓')]
    };
    const note=$('tile-code-comment'), priorTop=note.getBoundingClientRect().top;
    const line={init:134,load:137,ready:150,compute:154,combine:157,store:161}[s.phase];
    note.textContent='# WATCH · block '+block+' · thread '+worker+' → C['+s.row+','+s.col+']\n'+
      comments[s.phase].map(text=>'# '+text).join('\n');
    note.dataset.line=line; note.dataset.tile=s.tile;
    note.hidden=false;
    $('tile-thread-line-'+line).before(note);
    const pane=$('tile-thread-code').parentElement;
    const active=[...$('tile-thread-code').querySelectorAll('.active-code')];
    const last=active[active.length-1];
    if (note.offsetTop < pane.scrollTop || last.offsetTop+last.offsetHeight > pane.scrollTop+pane.clientHeight) {
      pane.scrollTop=Math.max(0,note.offsetTop-5);
    }
    if (moving) {
      const shift=Math.max(-55,Math.min(55,priorTop-note.getBoundingClientRect().top)) || 7;
      note.animate([{transform:'translateY('+shift+'px)',opacity:.4},{transform:'translateY(0)',opacity:1}],
        {duration:Math.min(450,Number($('tile-speed').value)*.7),easing:'ease-out'});
    }
  }

  function render(next = step, animate = true) {
    clearFlights();
    step = Math.max(0, Math.min(count - 1, Number(next)));
    const s = M.tileSnapshot(block, step, completed, Math.floor(selected / 3), selected % 3);
    completed = new Set(s.finishedBlocks);
    const k0 = s.tile * 3, isMath = s.phase === 'compute';
    const storeMotion = s.phase === 'store' && animate && $('tile-motion').checked && !motion.matches;
    const pendingStores = new Set(storeMotion ? [0,1,2,3,4,5,6,7,8] : []);
    const [badge, title, description, code] = explain(s);
    $('tile-wise-animation').dataset.phase = s.phase;
    $('tile-wise-animation').dataset.step = step;
    $('tile-wise-animation').dataset.block = block;
    $('tile-banner').dataset.phase = s.phase;
    set('tile-store-label', s.phase === 'store' ? '9 stores' : 'after 3 tiles');
    $('tile-replay-store').hidden = s.phase !== 'store';
    set('tile-path-acc-caption', `Block ${block} · ${s.completedK}/9 terms`);
    set('tile-path-output-region', `Block ${block}: rows ${s.row0}–${s.row0+2}, cols ${s.col0}–${s.col0+2}`);
    set('tile-badge', badge); set('tile-title', title);
    set('tile-description', description); set('tile-code', code);
    $('tile-block').value = block; $('tile-input').value = s.tile;
    $('tile-range').value = step; set('tile-position', `${step + 1} / ${count}`);
    $('tile-back').disabled = step === 0;
    $('tile-next').disabled = step === count - 1;
    document.querySelectorAll('[data-tile-stage]').forEach(button => {
      if (Number(button.dataset.tileStage) === s.stage) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    });
    set('tile-a-region', `A rows ${s.row0}–${s.row0 + 2} · columns ${k0}–${k0 + 2}`);
    set('tile-b-region', `B rows ${k0}–${k0 + 2} · columns ${s.col0}–${s.col0 + 2}`);
    for (const which of ['a', 'b']) {
      for (const td of tables[`tile-source-${which}`]) td.classList.remove('in-tile', 'hot', 'thread-route-cell');
    }
    const showRoute = !['init', 'load'].includes(s.phase);
    set('tile-shared-a-caption', showRoute ? `Row ${s.localRow} · indices 0–2` : 'Local indices · 0–2');
    set('tile-shared-b-caption', showRoute ? `Col ${s.localCol} · indices 0–2` : 'Local indices · 0–2');
    set('tile-a-read', isMath ? `a_shared[${s.localRow},${s.k}] = A[${s.row},${k0 + s.k}] = ${M.A[s.row][k0 + s.k]}` :
      showRoute ? `Row ${s.localRow} holds A[${s.row}, ${k0}–${k0 + 2}]` : 'No shared operands read yet.');
    set('tile-b-read', isMath ? `b_shared[${s.k},${s.localCol}] = B[${k0 + s.k},${s.col}] = ${M.B[k0 + s.k][s.col]}` :
      showRoute ? `Column ${s.localCol} holds B[${k0}–${k0 + 2}, ${s.col}]` : 'No shared operands read yet.');
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      for (const which of ['a', 'b']) {
        const gr = which === 'a' ? s.row0 + r : k0 + r;
        const gc = which === 'a' ? k0 + c : s.col0 + c;
        const value = (which === 'a' ? M.A : M.B)[gr][gc];
        const source = cell(`tile-source-${which}`, gr, gc);
        const shared = cell(`tile-shared-${which}`, r, c);
        source.classList.add('in-tile');
        shared.textContent = s.phase === 'init' ? '·' : value;
        shared.title = s.phase === 'init' ? 'Not loaded' : `${which}_shared[${r},${c}] ← ${source.title}`;
        shared.dataset.loaded = String(s.phase !== 'init');
        const inRoute = showRoute && (which === 'a' ? r === s.localRow : c === s.localCol);
        const activeOperand = isMath && (which === 'a' ? r === s.localRow && c === s.k : r === s.k && c === s.localCol);
        for (const node of [source, shared]) {
          node.classList.toggle('hot', s.phase === 'load' || activeOperand);
          node.classList.toggle('thread-route-cell', inRoute);
        }
      }
      const i = r * 3 + c, thread = threads[i], acc = s.accumulators[r][c];
      const gr = s.row0 + r, gc = s.col0 + c;
      thread.setAttribute('aria-pressed', String(i === selected));
      thread.dataset.phase = s.phase;
      thread.classList.remove('store-arrived');
      thread.querySelector('.tile-thread-owner').textContent = `C[${gr},${gc}] · ${storeMotion ? 'storing' : s.phase === 'store' ? 'stored' : 'pending'}`;
      const action = thread.querySelector('.tile-thread-action');
      const terms = thread.querySelector('.tile-thread-terms');
      const sum = thread.querySelector('.tile-thread-acc');
      action.replaceChildren(); terms.replaceChildren();
      if (s.phase === 'load') {
        const a = document.createElement('span'), b = document.createElement('span');
        a.className = 'math-a'; b.className = 'math-b';
        a.textContent = `A[${gr},${k0 + c}]=${M.A[gr][k0 + c]} → a[${r},${c}]`;
        b.textContent = `B[${k0 + r},${gc}]=${M.B[k0 + r][gc]} → b[${r},${c}]`;
        action.append(a, b);
      } else if (s.phase === 'ready') action.textContent = '✓ barrier reached';
      else if (isMath) action.textContent = `A shared row ${r} × B shared column ${c}`;
      else if (s.phase === 'combine') action.textContent = `Tile ${s.tile} done · barrier()`;
      else if (s.phase === 'store') action.textContent = storeMotion ? 'Storing final answer…' : '✓ final answer stored';
      else action.textContent = 'Waiting to load both tiles';
      if (['compute', 'combine'].includes(s.phase)) {
        for (let k = 0; k < 3; k++) {
          const a = M.A[gr][k0 + k], b = M.B[k0 + k][gc];
          const done = k0 + k < s.completedK;
          const term = document.createElement('span');
          term.className = done ? 'done-term' : 'future-term';
          term.classList.toggle('current-term', isMath && k === s.k);
          term.textContent = `k=${k}: ${a}×${b}${done ? ` = ${pretty(a * b)}` : ' · next'}`;
          terms.append(term);
        }
      } else if (s.phase === 'store') terms.textContent = s.finalPartials.map(p => pretty(p[r][c])).join(' + ');
      else if (s.phase === 'ready') terms.textContent = 'All loads complete · start k=0 next';
      sum.textContent = isMath ? `acc: ${pretty(s.previous[r][c])} + ${pretty(s.products[r][c])} = ${pretty(acc)}` :
        s.phase === 'combine' ? `acc: ${pretty(s.carried[r][c])} + ${pretty(s.partials[s.tile][r][c])} = ${pretty(acc)}` : `acc = ${pretty(acc)}`;
      thread.setAttribute('aria-label', `Thread ${i} (${r},${c}), C[${gr},${gc}]. ${action.textContent}. ${sum.textContent}.`);
      {
        const accCell = cell('tile-path-acc', r, c);
        accCell.textContent = acc;
        accCell.classList.toggle('selected', i === selected);
        accCell.classList.toggle('updated', isMath || s.phase === 'combine');
        accCell.classList.remove('store-arrived');
        accCell.title = `Thread ${i} (${r},${c}) · private acc = ${acc} → C[${gr},${gc}]`;
      }
    }
    set('tile-k-status', isMath ? `k=${s.k} · ${s.k + 1}/3 terms from tile ${s.tile}` :
      s.phase === 'combine' ? `Tile ${s.tile} complete · keep acc` :
      s.phase === 'store' ? '9 final values written into C' : 'Select a thread to follow its code.');
    const sourceLines = {init:[134], load:[137,139,140,141,142,145,146,147,148], ready:[150], compute:[154,155], combine:[157], store:[160,161]};
    document.querySelectorAll('#tile-thread-code .source-line').forEach(line => {
      line.classList.toggle('active-code', sourceLines[s.phase].includes(Number(line.dataset.line)));
    });
    explainThreadCode(s, storeMotion);
    renderCodeComments(s, storeMotion, animate);
    for (let r = 0; r < 9; r++) for (let c = 0; c < 9; c++) {
      const owned = Math.floor(r / 3) === s.blockRow && Math.floor(c / 3) === s.blockCol;
      const waiting = storeMotion && owned;
      const value = waiting ? null : s.output[r][c];
      {
        const td = cell('tile-path-output', r, c);
        td.textContent = value === null ? '·' : value;
        td.classList.toggle('in-tile', owned);
        td.classList.toggle('stored', value !== null);
        td.classList.toggle('store-pending', waiting);
        td.classList.remove('store-arrived');
        td.classList.toggle('selected', r === s.row && c === s.col);
        td.title = `C[${r},${c}] ${waiting ? 'store in progress' : value === null ? 'has not been written' : `= ${value}`}`;
      }
    }
    function updateStoreStatus() {
      const written = s.totalStores - pendingStores.size;
      set('tile-path-status', s.phase === 'store' ?
        (pendingStores.size ? `Storing this block: ${9-pendingStores.size}/9 answers arrived.` : `✓ 9 final answers stored · ${written}/81 C cells filled`) :
        `${written}/81 C cells filled · “·” = unwritten`);
      if (s.phase === 'store') {
        set('tile-k-status', pendingStores.size ? `Final stores: ${9-pendingStores.size}/9 arrived` : '✓ 9 final values written into C');
      }
    }
    function finishStore(r, c) {
      const i = r * 3 + c;
      if (!pendingStores.delete(i)) return;
      const gr = s.row0 + r, gc = s.col0 + c, value = s.accumulators[r][c];
      {
        const td = cell('tile-path-output', gr, gc);
        td.textContent = value; td.title = `C[${gr},${gc}] = ${value}`;
        td.classList.remove('store-pending');
        td.classList.add('stored', 'store-arrived');
      }
      cell('tile-path-acc', r, c).classList.add('store-arrived');
      const thread = threads[i];
      thread.classList.add('store-arrived');
      thread.querySelector('.tile-thread-owner').textContent = `C[${gr},${gc}] · stored`;
      thread.querySelector('.tile-thread-action').textContent = '✓ final answer stored';
      thread.setAttribute('aria-label', `Thread ${i} (${r},${c}), C[${gr},${gc}]. Final answer stored: ${value}.`);
      if (i === s.localRow * 3 + s.localCol) {
        explainThreadCode(s);
        renderCodeComments(s, false, false);
      }
      updateStoreStatus();
    }
    updateStoreStatus();
    if (animate) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      if (s.phase === 'load') {
        fly(cell('tile-source-a', s.row0 + r, k0 + c), cell('tile-shared-a', r, c), s.sharedA[r][c].value, 'a');
        fly(cell('tile-source-b', k0 + r, s.col0 + c), cell('tile-shared-b', r, c), s.sharedB[r][c].value, 'b');
      } else if (isMath && r * 3 + c === selected) {
        fly(cell('tile-shared-a', r, s.k), threads[r * 3 + c], M.A[s.row0 + r][k0 + s.k], 'a');
        fly(cell('tile-shared-b', s.k, c), threads[r * 3 + c], M.B[k0 + s.k][s.col0 + c], 'b');
      } else if (s.phase === 'store') {
        fly(cell('tile-path-acc', r, c), cell('tile-path-output', s.row0 + r, s.col0 + c), s.accumulators[r][c], 'c', () => finishStore(r, c));
      }
    }
  }

  function chooseBlock(value) {
    stop(); playMode = 'block'; block = Number(value);
    completed.delete(block); render(0, false);
  }
  function startTimer() {
    const id = playMode === 'all' ? 'tile-play-all' : 'tile-play';
    set(id, 'Pause'); $(id).setAttribute('aria-pressed', 'true');
    timer = setInterval(() => {
      if (step < count - 1) render(step + 1);
      else if (playMode === 'all' && block < 8) { block++; render(0); }
      else { stop(false); return; }
      if (step === count - 1 && (playMode === 'block' || block === 8)) stop(false);
    }, Number($('tile-speed').value));
  }
  function play(kind) {
    if (timer !== null && playMode === kind) { stop(); return; }
    stop();
    if (kind === 'all' && (playMode !== 'all' || (block === 8 && step === count - 1))) {
      block = 0; completed.clear(); render(0, false);
    } else if (kind === 'block' && step === count - 1) render(0, false);
    playMode = kind; startTimer();
  }
  $('tile-play').addEventListener('click', () => play('block'));
  $('tile-play-all').addEventListener('click', () => play('all'));
  $('tile-next').addEventListener('click', () => { stop(); render(step + 1); });
  $('tile-back').addEventListener('click', () => { stop(); render(step - 1); });
  $('tile-restart').addEventListener('click', () => chooseBlock(block));
  $('tile-replay-store').addEventListener('click', () => { stop(); render(count - 1); });
  $('tile-block').addEventListener('change', event => chooseBlock(event.target.value));
  $('tile-input').addEventListener('change', event => { stop(); render(1 + Number(event.target.value) * 6); });
  $('tile-range').addEventListener('input', event => { stop(); render(event.target.value, false); });
  $('tile-speed').addEventListener('change', () => { if (timer !== null) { stop(); startTimer(); } });
  $('tile-motion').addEventListener('change', clearFlights);
  document.querySelectorAll('[data-tile-stage]').forEach(button => button.addEventListener('click', () => {
    stop(); render(M.tileEvents[step].tile * 6 + [0, 1, 2, 3, 6][Number(button.dataset.tileStage)]);
  }));
  threads.forEach((button, i) => {
    button.addEventListener('click', () => { stop(); selected = i; render(step, false); });
    button.addEventListener('keydown', event => {
      const moves = {ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0]};
      if (!moves[event.key]) return;
      event.preventDefault(); stop();
      const [dr, dc] = moves[event.key];
      selected = Math.max(0, Math.min(2, Math.floor(i / 3) + dr)) * 3 + Math.max(0, Math.min(2, i % 3 + dc));
      render(step, false); threads[selected].focus();
    });
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
  addEventListener('pagehide', () => stop()); addEventListener('beforeprint', () => stop());
  motion.addEventListener('change', () => { stop(); $('tile-motion').checked = !motion.matches; });
  new IntersectionObserver(entries => {
    if (!entries[0].isIntersecting) stop();
  }).observe($('tile-wise-animation'));
  $('tile-motion').checked = !motion.matches;
  $('tile-controls').hidden = false;
  render(0, false);
})();
