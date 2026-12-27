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
})();
