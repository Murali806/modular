/* Theme preference is shared with the gather and RMSNorm readers. */
(() => {
  const select = document.getElementById('theme-select');
  select.value = document.documentElement.dataset.theme;
  select.addEventListener('change', () => {
    document.documentElement.dataset.theme = select.value;
    try { localStorage.setItem('llama-gather-theme-vscode-2026', select.value); } catch (_) {}
  });
  document.getElementById('theme-picker').hidden = false;
  const controls = document.querySelector('.q-controls');
  controls.hidden = false;
  controls.querySelectorAll('button').forEach(button => {
    button.addEventListener('click', () => {
      document.querySelectorAll('main details').forEach(cell => {
        cell.open = button.dataset.open === 'true';
      });
    });
  });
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
