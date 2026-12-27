/* Cooperative tile view of the same pinned kernel. Playback is a maths model. */
(() => {
  'use strict';
  const M = window.Puzzle16Math;
  const $ = id => document.getElementById(id);
  const set = (id, text) => { $(id).textContent = text; };
  const pretty = n => n.toLocaleString('en-US');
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

  function clearFlights() {
    for (const item of flights) { item.animation.cancel(); item.node.remove(); }
    flights.clear();
  }
  function fly(from, to, value, role) {
    if (!$('tile-motion').checked || motion.matches) return;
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
    if (from.closest('.tile-global-card')) {
      node.classList.add('tile-load-value');
      node.style.width = `${Math.min(a.width - 2, 30)}px`;
      node.style.height = `${Math.min(a.height - 2, 24)}px`;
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
    const item = {node, animation}; flights.add(item);
    const remove = () => { node.remove(); flights.delete(item); };
    animation.finished.then(remove, remove);
  }
  function stop(cancelMotion = true) {
    clearInterval(timer); timer = null;
    for (const [id, label] of [['tile-play', 'Play this block'], ['tile-play-all', 'Play all 9 blocks'], ['tile-floating-play', 'Play']]) {
      set(id, label); $(id).setAttribute('aria-pressed', 'false');
    }
    if (cancelMotion) clearFlights();
  }

  function explain(s) {
    const owner = `Block ${block} · C rows ${s.row0}–${s.row0 + 2}, columns ${s.col0}–${s.col0 + 2}`;
    const messages = {
      init: ['START', `Block ${block} · nine threads, nine private sums`,
        `${owner}. Each thread owns one output cell and starts with acc = 0. Press Next to load both shared tiles.`, 'acc = 0'],
      load: ['STEP 1', `Input tile ${s.tile} · all 9 threads load together`,
        'The outlined 3 × 3 tiles are inside the full A and B matrices. Each thread copies one value from each tile into its own (row,column) shared slots: 9 + 9 = 18 values moving together. A and B keep their original values.',
        'a_shared[r,c] = A[block_row*3+r, tile*3+c];  b_shared[r,c] = B[tile*3+r, block_col*3+c]'],
      ready: ['STEP 2', 'barrier() · all 18 shared values are ready',
        'All nine threads wait here. After the barrier, each thread can read shared values loaded by any other thread in this block.', 'barrier()'],
      compute: ['STEP 3', `All 9 threads calculate · k = ${s.k} of 0,1,2`,
        `Each thread keeps its row r and column c fixed. At k = ${s.k}, all nine threads multiply their own A_shared[r,k] and B_shared[k,c], then add to their private acc. ${s.k === 2 ? 'This input tile’s three terms are now complete.' : 'Next advances k for all nine threads.'}`,
        'for k in [0,1,2]: acc += a_shared[r,k] * b_shared[k,c]'],
      combine: ['STEP 4', `Keep the sums from input tile ${s.tile} · second barrier`,
        `The additions in Step 3 already updated each acc. The boards below separate the contributions so you can see them add. All threads now wait at the second barrier. ${s.tile < 2 ? 'Next: overwrite the shared slots with the next input tile; keep acc.' : 'All three input tiles are complete. Next: store the nine final answers.'}`,
        'barrier()  # finish reading this tile before reusing shared slots'],
      store: ['STEP 4', `Write all 9 final answers from block ${block} into C`,
        'Each thread writes its acc into its own output cell. This completes one 3 × 3 output tile. Other blocks fill the other regions of C; their output tiles are placed beside this one.',
        'C[block_row*3+r, block_col*3+c] = acc']
    };
    return messages[s.phase];
  }

  function render(next = step, animate = true) {
    clearFlights();
    step = Math.max(0, Math.min(count - 1, Number(next)));
    const s = M.tileSnapshot(block, step, completed, Math.floor(selected / 3), selected % 3);
    completed = new Set(s.finishedBlocks);
    const k0 = s.tile * 3, isMath = s.phase === 'compute';
    const [badge, title, description, code] = explain(s);
    $('tile-wise-animation').dataset.phase = s.phase;
    $('tile-wise-animation').dataset.step = step;
    $('tile-wise-animation').dataset.block = block;
    $('tile-banner').dataset.phase = s.phase;
    set('tile-badge', badge); set('tile-title', title);
    set('tile-description', description); set('tile-code', code);
    set('tile-floating-status', `Block ${block} · ${step + 1}/${count} · ${title}`);
    set('tile-ownership', `Block ${block} · row ${s.blockRow}, column ${s.blockCol} · block_idx.x=${s.blockCol}, block_idx.y=${s.blockRow} → C rows ${s.row0}–${s.row0 + 2}, columns ${s.col0}–${s.col0 + 2}.`);
    $('tile-block').value = block; $('tile-input').value = s.tile;
    $('tile-range').value = step; set('tile-position', `${step + 1} / ${count}`);
    for (const id of ['tile-back', 'tile-floating-back']) $(id).disabled = step === 0;
    for (const id of ['tile-next', 'tile-floating-next']) $(id).disabled = step === count - 1;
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
    set('tile-focus-note', s.phase === 'load' ?
      'LOAD: follow the outlined 3 × 3 tiles inside A[9,9] and B[9,9]. All nine threads copy their slots together into shared indices 0–2; the full matrices stay in place.' :
      `Following thread ${selected} (${s.localRow},${s.localCol}) → C[${s.row},${s.col}]: A shared row ${s.localRow} × B shared column ${s.localCol}. ` +
      (isMath ? `The bright pair is k=${s.k}; the two moving values go to this thread. All nine thread cards calculate together below.` : 'Select a thread card below to change this row and column.'));
    set('tile-shared-a-caption', showRoute ? `Selected row ${s.localRow} · local indices 0–2` : 'Local row and column indices · 0–2');
    set('tile-shared-b-caption', showRoute ? `Selected column ${s.localCol} · local indices 0–2` : 'Local row and column indices · 0–2');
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
      thread.querySelector('.tile-thread-owner').textContent = `C[${gr},${gc}] · ${s.phase === 'store' ? 'stored' : 'pending'}`;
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
      else if (s.phase === 'combine') action.textContent = `Tile ${s.tile} adds ${pretty(s.partials[s.tile][r][c])} · barrier reached`;
      else if (s.phase === 'store') action.textContent = '✓ final answer stored';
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
        s.phase === 'combine' ? `${pretty(s.carried[r][c])} carried + ${pretty(s.partials[s.tile][r][c])} from tile = ${pretty(acc)}` : `acc = ${pretty(acc)}`;
      thread.setAttribute('aria-label', `Thread ${i} (${r},${c}), C[${gr},${gc}]. ${action.textContent}. ${sum.textContent}.`);
      const accCell = cell('tile-sums', r, c);
      accCell.textContent = acc;
      accCell.classList.toggle('selected', i === selected);
      accCell.classList.toggle('updated', isMath || s.phase === 'combine');
      for (let tile = 0; tile < 3; tile++) {
        const n = Math.max(0, Math.min(3, s.completedK - tile * 3));
        const td = cell(`tile-partial-${tile}`, r, c);
        td.textContent = n ? s.partials[tile][r][c] : '·';
        td.classList.toggle('selected', i === selected);
        td.closest('figure').classList.toggle('active-part', tile === s.tile);
      }
    }
    const wait = s.phase === 'ready' ? 'FIRST barrier(): all 9 threads have loaded their slots. Every thread may now read both shared tiles.' :
      s.phase === 'combine' ? 'SECOND barrier(): all 9 threads have finished reading this input tile. Keep every private acc; only the shared slots will be overwritten.' :
      s.phase === 'load' ? '18 loads shown together. Next: the first barrier, before any thread reads its neighbours’ shared slots.' :
      'Shared a and b belong to this block. acc belongs to one thread and keeps its value across all three input tiles.';
    set('tile-barrier', wait);
    set('tile-k-status', isMath ? `k = ${s.k} · ${s.k + 1}/3 terms added from this input tile in every thread` :
      s.phase === 'combine' ? `Input tile ${s.tile} finished · keep all nine sums` :
      s.phase === 'store' ? '9 final values written into C' : 'Select a thread to highlight its shared row and column.');
    const added = Math.max(0, Math.min(3, s.completedK - k0));
    const part = s.partials[s.tile][s.localRow][s.localCol];
    const selectedFormula = [0, 1, 2].map(k => `${M.A[s.row][k0 + k]}×${M.B[k0 + k][s.col]}`).join(' + ');
    set('tile-selected-math', `Thread ${selected} (${s.localRow},${s.localCol}) → C[${s.row},${s.col}]. ` +
      (['compute', 'combine'].includes(s.phase) ? `Tile ${s.tile}: ${selectedFormula}${added === 3 ? ` = ${pretty(part)}` : ` (${added}/3 terms added so far)`}. ` : '') +
      `${pretty(s.carried[s.localRow][s.localCol])} carried + ${pretty(part)} from this tile = acc ${pretty(s.selectedAcc)}. ` +
      (s.phase === 'store' ? 'C has now been written.' : 'C is still unwritten.'));
    for (let tile = 0; tile < 3; tile++) {
      const terms = Math.max(0, Math.min(3, s.completedK - tile * 3));
      set(`tile-part-status-${tile}`, `${terms} / 3 terms added${terms === 3 ? ' · complete' : ''}`);
    }
    set('tile-acc-status', `${s.completedK} / 9 terms per thread${s.phase === 'store' ? ' · stored' : ''}`);
    set('tile-sum-equation', `C[${s.row},${s.col}] ${s.phase === 'store' ? 'stored value' : 'running acc'}: ` +
      s.partials.map(p => pretty(p[s.localRow][s.localCol])).join(' + ') + ` = ${pretty(s.selectedAcc)}. ` +
      (s.phase === 'store' ? 'All three input tiles contributed.' : 'C has not been written.'));
    const sourceLines = {init:[134], load:[137,139,140,141,142,145,146,147,148], ready:[150], compute:[154,155], combine:[157], store:[160,161]};
    $('tile-acc-code').querySelectorAll('.source-line').forEach(line => {
      line.classList.toggle('active-code', sourceLines[s.phase].includes(Number(line.dataset.line)));
    });
    const held = pretty(s.selectedAcc);
    const carried = pretty(s.carried[s.localRow][s.localCol]);
    set('tile-acc-code-state', `Thread ${selected} → C[${s.row},${s.col}]. ` +
      (s.phase === 'init' ? 'Line 134 initialises acc = 0 once, before entering the tile loop.' :
       isMath ? `Tile ${s.tile}, k=${s.k}: line 155 adds ${M.A[s.row][k0 + s.k]} × ${M.B[k0 + s.k][s.col]} to ${pretty(s.previous[s.localRow][s.localCol])}, giving acc = ${held}. The same += combines contributions from all tiles.` :
       s.phase === 'combine' ? `Tile ${s.tile} completed: ${carried} carried + ${pretty(part)} from this tile = ${held}. Line 157 waits; acc stays ${held}${s.tile < 2 ? ` when the loop starts tile ${s.tile + 1}` : ' until the final store'}.` :
       s.phase === 'store' ? `Line 161 writes acc = ${held} into C[${s.row},${s.col}] after the outer loop finishes all three tiles.` :
       `Tile ${s.tile} starts with acc = ${carried} from earlier tiles. ${s.phase === 'load' ? 'Loading a_shared and b_shared' : 'The first barrier'} keeps acc = ${held}. Line 134 is outside this loop, so it does not reset the sum.`));
    for (let r = 0; r < 9; r++) for (let c = 0; c < 9; c++) {
      const td = cell('tile-output', r, c), value = s.output[r][c];
      const owned = Math.floor(r / 3) === s.blockRow && Math.floor(c / 3) === s.blockCol;
      td.textContent = value === null ? '·' : value;
      td.classList.toggle('in-tile', owned);
      td.classList.toggle('stored', value !== null);
      td.classList.toggle('selected', r === s.row && c === s.col);
      td.title = `C[${r},${c}] ${value === null ? 'has not been written' : `= ${value}`}`;
    }
    document.querySelectorAll('[data-tile-block]').forEach(button => {
      const b = Number(button.dataset.tileBlock);
      button.setAttribute('aria-pressed', String(b === block));
      button.classList.toggle('complete-block', completed.has(b));
      button.setAttribute('aria-label', `Block ${b}, row ${Math.floor(b / 3)}, column ${b % 3}${completed.has(b) ? ', stored' : ', unfinished'}`);
    });
    set('tile-written', `${completed.size} / 9 blocks stored · ${s.totalStores} / 81 output values${completed.size === 9 ? ' · full C is complete' : ''}`);
    if (animate) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      if (s.phase === 'load') {
        fly(cell('tile-source-a', s.row0 + r, k0 + c), cell('tile-shared-a', r, c), s.sharedA[r][c].value, 'a');
        fly(cell('tile-source-b', k0 + r, s.col0 + c), cell('tile-shared-b', r, c), s.sharedB[r][c].value, 'b');
      } else if (isMath && r * 3 + c === selected) {
        fly(cell('tile-shared-a', r, s.k), threads[r * 3 + c], M.A[s.row0 + r][k0 + s.k], 'a');
        fly(cell('tile-shared-b', s.k, c), threads[r * 3 + c], M.B[k0 + s.k][s.col0 + c], 'b');
      } else if (s.phase === 'combine') {
        fly(cell(`tile-partial-${s.tile}`, r, c), cell('tile-sums', r, c), s.partials[s.tile][r][c], 'acc');
      } else if (s.phase === 'store') {
        fly(cell('tile-sums', r, c), cell('tile-output', s.row0 + r, s.col0 + c), s.accumulators[r][c], 'c');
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
    set('tile-floating-play', 'Pause'); $('tile-floating-play').setAttribute('aria-pressed', 'true');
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
  $('tile-floating-play').addEventListener('click', () => { if (timer !== null) stop(); else play(playMode); });
  for (const id of ['tile-next', 'tile-floating-next']) $(id).addEventListener('click', () => { stop(); render(step + 1); });
  for (const id of ['tile-back', 'tile-floating-back']) $(id).addEventListener('click', () => { stop(); render(step - 1); });
  $('tile-restart').addEventListener('click', () => chooseBlock(block));
  $('tile-block').addEventListener('change', event => chooseBlock(event.target.value));
  $('tile-input').addEventListener('change', event => { stop(); render(1 + Number(event.target.value) * 6); });
  $('tile-range').addEventListener('input', event => { stop(); render(event.target.value, false); });
  $('tile-speed').addEventListener('change', () => { if (timer !== null) { stop(); startTimer(); } });
  $('tile-motion').addEventListener('change', clearFlights);
  document.querySelectorAll('[data-tile-stage]').forEach(button => button.addEventListener('click', () => {
    stop(); render(M.tileEvents[step].tile * 6 + [0, 1, 2, 3, 6][Number(button.dataset.tileStage)]);
  }));
  document.querySelectorAll('[data-tile-block]').forEach(button => button.addEventListener('click', () => chooseBlock(button.dataset.tileBlock)));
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
  let visible = false, controlsVisible = true;
  const floating = () => { $('tile-floating').hidden = !visible || controlsVisible; };
  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting; if (!visible) stop(); floating();
  }).observe($('tile-wise-animation'));
  new IntersectionObserver(entries => { controlsVisible = entries[0].isIntersecting; floating(); }).observe($('tile-controls'));
  $('tile-motion').checked = !motion.matches;
  for (const id of ['tile-controls', 'tile-stages', 'tile-block-map']) $(id).hidden = false;
  render(0, false);
})();
