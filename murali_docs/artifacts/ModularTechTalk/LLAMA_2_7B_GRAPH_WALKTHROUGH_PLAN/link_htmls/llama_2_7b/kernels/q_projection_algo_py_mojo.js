/* Shared by the Q projection and A100 hardware readers. */
(() => {
  const select = document.getElementById('theme-select');
  select.value = document.documentElement.dataset.theme;
  select.addEventListener('change', () => {
    document.documentElement.dataset.theme = select.value;
    try { localStorage.setItem('llama-gather-theme-vscode-2026', select.value); } catch (_) {}
  });
  document.getElementById('theme-picker').hidden = false;
  const controls = document.querySelector('.q-controls');
  if (controls) {
    controls.hidden = false;
    controls.querySelectorAll('button').forEach(button => {
      button.addEventListener('click', () => {
        document.querySelectorAll('main details').forEach(cell => {
          cell.open = button.dataset.open === 'true';
        });
      });
    });
  }
  function reveal(hash = location.hash) {
    let id;
    try { id = decodeURIComponent(hash.slice(1)); } catch (_) { return; }
    const target = document.getElementById(id);
    if (!target) return;
    for (let node = target; node; node = node.parentElement) {
      if (node.tagName === 'DETAILS') node.open = true;
    }
    target.scrollIntoView({block:'start'});
  }
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href^="#"]');
    if (link && !event.ctrlKey && !event.metaKey && !event.shiftKey) reveal(link.hash);
  });
  addEventListener('hashchange', () => reveal());
  reveal();
})();

/* Teaching steps use logical output coordinates and user-controlled playback. */
(() => {
  function createPlayer(root, kind, frameCount, delay, render) {
    let frame = 0;
    let timer = null;
    const buttons = root.querySelectorAll(`[data-${kind}-action]`);
    const play = root.querySelector(`[data-${kind}-action="play"]`);
    const playLabel = play.textContent;

    function stop() {
      clearInterval(timer);
      timer = null;
      play.textContent = playLabel;
      play.setAttribute('aria-pressed', 'false');
    }

    function show(nextFrame) {
      frame = Math.max(0, Math.min(frameCount - 1, nextFrame));
      root.dataset.frame = String(frame);
      render(frame);
      buttons.forEach(button => {
        const action = button.getAttribute(`data-${kind}-action`);
        if (action === 'back') button.disabled = frame === 0;
        if (action === 'next') button.disabled = frame === frameCount - 1;
      });
    }

    buttons.forEach(button => {
      button.addEventListener('click', () => {
        const action = button.getAttribute(`data-${kind}-action`);
        if (action === 'play') {
          if (timer !== null) {
            stop();
            return;
          }
          if (frame === frameCount - 1) show(0);
          play.textContent = 'Pause';
          play.setAttribute('aria-pressed', 'true');
          timer = setInterval(() => {
            show(frame + 1);
            if (frame === frameCount - 1) stop();
          }, delay);
          return;
        }
        stop();
        if (action === 'next') show(frame + 1);
        if (action === 'back') show(frame - 1);
        if (action === 'reset') show(0);
      });
    });

    for (let ancestor = root.parentElement; ancestor; ancestor = ancestor.parentElement) {
      if (ancestor.tagName === 'DETAILS') {
        const disclosure = ancestor;
        disclosure.addEventListener('toggle', () => {
          if (!disclosure.open) stop();
        });
      }
    }
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stop();
    });
    window.addEventListener('beforeprint', stop);
    new IntersectionObserver(entries => {
      if (!entries[0].isIntersecting) stop();
    }).observe(root);
    matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change', stop);
    root.querySelector('.q-animation-controls').hidden = false;
    show(0);
    return {
      setFrame(value) {
        stop();
        show(value);
      }
    };
  }

  const scheduler = document.querySelector('#q-scheduler-explorer.q-visual');
  if (scheduler) {
    const schedulerEvents = scheduler.querySelectorAll('.q-scheduler-events > li');
    const stateLabels = {
      queued: 'Queued · block not yet admitted',
      eligible: 'Eligible · instruction ready',
      issued: 'Issued · instruction sent to a pipeline',
      waiting: 'Waiting · next instruction depends on unfinished work',
      finished: 'Finished · block A has completed',
      resident: 'Resident · block B continues'
    };
    createPlayer(scheduler, 'scheduler', schedulerEvents.length, 3200, frame => {
      const current = schedulerEvents[frame];
      schedulerEvents.forEach((event, index) => { event.hidden = index !== frame; });
      for (const warp of ['a', 'b']) {
        const card = scheduler.querySelector(`[data-scheduler-warp="${warp}"]`);
        const state = current.dataset[warp];
        card.dataset.state = state;
        card.querySelector('span').textContent = stateLabels[state];
      }
      document.getElementById('q-scheduler-issued').textContent = current.dataset.issue;
      document.getElementById('q-scheduler-progress').textContent = `${frame + 1} / ${schedulerEvents.length}`;
    });
    scheduler.querySelector('.q-scheduler-state').hidden = false;
  }

  const grid = document.getElementById('q-grid-explorer');
  if (!grid) return;
  const rowInput = document.getElementById('q-tile-row');
  const columnInput = document.getElementById('q-tile-column');
  const warpInput = document.getElementById('q-warp-choice');
  const selectedTile = grid.querySelector('.q-selected-tile');
  const steps = grid.querySelectorAll('.q-derivation > li');
  const lanes = grid.querySelector('.q-lanes');
  for (let lane = 0; lane < 32; lane++) {
    const chip = document.createElement('span');
    lanes.append(chip);
  }

  function renderSelection() {
    const tileRow = Number(rowInput.value);
    const tileColumn = Number(columnInput.value);
    const selectedWarp = Number(warpInput.value);
    const rowStart = tileRow * 128;
    const columnStart = tileColumn * 128;
    const projection = ['Q', 'K', 'V'][Math.floor(tileColumn / 32)];
    selectedTile.style.setProperty('--tile-row', tileRow);
    selectedTile.style.setProperty('--tile-column', tileColumn);
    document.getElementById('q-tile-row-value').textContent = tileRow;
    document.getElementById('q-tile-column-value').textContent = tileColumn;
    document.getElementById('q-selected-description').textContent =
      `Selected ${projection} tile (row ${tileRow}, column ${tileColumn}) covers output rows ${rowStart}–${rowStart + 127} and columns ${columnStart}–${columnStart + 127}.`;
    grid.querySelectorAll('[data-warp]').forEach(cell => {
      const warp = Number(cell.dataset.warp);
      const warpRow = rowStart + Math.floor(warp / 2) * 64;
      const warpColumn = columnStart + (warp % 2) * 64;
      cell.classList.toggle('q-active-warp', warp === selectedWarp);
      cell.querySelector('span').textContent =
        `rows ${warpRow}–${warpRow + 63} · columns ${warpColumn}–${warpColumn + 63}`;
    });
    document.getElementById('q-thread-description').textContent =
      `Warp ${selectedWarp} contains block-local threads ${selectedWarp * 32}–${selectedWarp * 32 + 31}.`;
    [...lanes.children].forEach((chip, lane) => {
      chip.textContent = selectedWarp * 32 + lane;
    });
  }

  const gridPlayer = createPlayer(grid, 'grid', steps.length, 2600, frame => {
    grid.dataset.stage = String(frame);
    steps.forEach((step, index) => { step.hidden = index !== frame; });
    document.getElementById('q-grid-progress').textContent = `${frame + 1} / ${steps.length}`;
  });
  grid.querySelector('.q-inspect-controls').hidden = false;
  grid.querySelector('.q-thread-panel').hidden = false;
  [rowInput, columnInput].forEach(input => {
    input.addEventListener('input', () => {
      gridPlayer.setFrame(2);
      renderSelection();
    });
  });
  warpInput.addEventListener('change', () => {
    gridPlayer.setFrame(4);
    renderSelection();
  });
  grid.querySelectorAll('[data-projection-column]').forEach(button => {
    button.addEventListener('click', () => {
      columnInput.value = button.dataset.projectionColumn;
      gridPlayer.setFrame(5);
      renderSelection();
    });
  });
  renderSelection();

  const chunk = document.getElementById('q-chunk-explorer');
  const chunkInput = document.getElementById('q-chunk-count');
  const chunkPlayer = createPlayer(chunk, 'chunk', 129, 180, completed => {
    chunkInput.value = completed;
    document.getElementById('q-chunk-progress').textContent =
      `${completed} / 128 chunks · ${completed * 32} / 4096 input features accumulated`;
    document.getElementById('q-chunk-progress-bar').value = completed;
    const shownChunk = Math.max(0, completed - 1);
    const start = shownChunk * 32;
    const label = completed === 0 ? 'Next' : 'Just accumulated';
    document.getElementById('q-chunk-a').textContent =
      `${label} · A rows 0–127, features ${start}–${start + 31}`;
    document.getElementById('q-chunk-b').textContent =
      `${label} · Wstack rows 128–255, features ${start}–${start + 31}`;
    document.getElementById('q-chunk-sum').textContent =
      `Q[5,130] ${completed === 128 ? 'complete sum' : 'partial sum'} = ${completed === 0 ? 0 : 7.5}`;
    let state = 'All accumulators start at zero. Advance one chunk to add products from features 0–31.';
    if (completed > 0) {
      state = `Chunk ${shownChunk} used shared slot ${shownChunk % 4}. The accumulated value remains in FP32 while the next chunk contributes its products.`;
    }
    if (completed === 128) {
      state = 'All 4096 features have contributed. Round the complete FP32 result to BF16 and store C[5,130] = 7.5.';
    }
    document.getElementById('q-chunk-state').textContent = state;
  });
  chunkInput.addEventListener('input', () => chunkPlayer.setFrame(Number(chunkInput.value)));
})();
