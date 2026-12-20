/* Only theme selection needs JavaScript; all explanations are static HTML. */
(function () {
  'use strict';
  const select = document.getElementById('theme-select');
  if (!select) return;
  select.value = document.documentElement.dataset.theme || 'dark';
  select.addEventListener('change', function () {
    document.documentElement.dataset.theme = select.value;
    try { localStorage.setItem('llama-gather-theme-vscode-2026', select.value); }
    catch (_) {}
  });
})();
