/* Native details contain the complete text; JavaScript adds reading controls. */
(() => {
  'use strict';
  const select = document.getElementById('theme-select');
  const themeKey = 'llama-full-call-stack-theme';
  function setTheme(theme) {
    if (!['dark', 'light', 'codex'].includes(theme)) theme = 'dark';
    document.documentElement.dataset.theme = theme;
    select.value = theme;
    try { localStorage.setItem(themeKey, theme); } catch (_) { /* file:// mode */ }
  }
  try { setTheme(localStorage.getItem(themeKey)); } catch (_) { setTheme('dark'); }
  select.addEventListener('change', () => setTheme(select.value));
  document.getElementById('open-all').addEventListener('click', () => {
    document.querySelectorAll('main details').forEach(node => { node.open = true; });
  });
  document.getElementById('close-all').addEventListener('click', () => {
    document.querySelectorAll('main details').forEach(node => { node.open = false; });
  });
  function reveal() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
    const node = document.getElementById(id);
    if (!node) return;
    for (let parent = node; parent; parent = parent.parentElement) {
      if (parent.tagName === 'DETAILS') parent.open = true;
    }
    requestAnimationFrame(() => node.scrollIntoView({block: 'start'}));
  }
  addEventListener('hashchange', reveal);
  reveal();
  addEventListener('beforeprint', () => {
    document.querySelectorAll('main details').forEach(node => {
      node.dataset.printWasOpen = String(node.open);
      node.open = true;
    });
  });
  addEventListener('afterprint', () => {
    document.querySelectorAll('main details').forEach(node => {
      node.open = node.dataset.printWasOpen === 'true';
      delete node.dataset.printWasOpen;
    });
  });
})();
