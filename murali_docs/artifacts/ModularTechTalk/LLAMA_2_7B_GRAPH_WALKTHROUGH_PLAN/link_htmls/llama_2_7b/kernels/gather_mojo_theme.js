(function () {
  document.documentElement.classList.add('js');
  let theme = 'dark';
  try {
    const saved = localStorage.getItem('llama-gather-theme-vscode-2026');
    if (saved === 'light' || saved === 'dark' || saved === 'codex') theme = saved;
  } catch (_) {}
  document.documentElement.dataset.theme = theme;
})();
