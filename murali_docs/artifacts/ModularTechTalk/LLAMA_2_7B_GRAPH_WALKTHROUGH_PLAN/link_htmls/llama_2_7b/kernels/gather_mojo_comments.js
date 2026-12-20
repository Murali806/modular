(function () {
  const root = document.documentElement;
  const picker = document.getElementById('theme-picker');
  const select = document.getElementById('theme-select');
  select.value = root.dataset.theme;
  select.addEventListener('change', function () {
    root.dataset.theme = select.value;
    try { localStorage.setItem('llama-gather-theme-vscode-2026', select.value); } catch (_) {}
  });
  picker.hidden = false;
})();
(function () {
  const toggles = Array.from(document.querySelectorAll('.comment-toggle'));
  // Keep inter-cell line breaks inside the cell so collapsing hides them too.
  document.querySelectorAll('.comment-body').forEach(function (body) {
    const gap = body.nextSibling;
    if (gap && gap.nodeType === Node.TEXT_NODE && /^[\r\n]+$/.test(gap.data)) {
      body.appendChild(gap);
    }
  });
  function setExpanded(toggle, expanded) {
    const body = document.getElementById(toggle.getAttribute('aria-controls'));
    body.hidden = !expanded;
    body.dataset.expanded = String(expanded);
    toggle.setAttribute('aria-expanded', String(expanded));
    toggle.textContent = expanded ? '▼' : '▶';
    const number = body.id.replace('comment-body-', '');
    const label = (expanded ? 'Collapse' : 'Expand') + ' explanation ' + number;
    toggle.setAttribute('aria-label', label);
    toggle.title = label;
  }
  toggles.forEach(function (toggle) {
    if (!toggle.hasAttribute('aria-expanded')) toggle.setAttribute('aria-expanded', 'false');
    toggle.hidden = false;
    toggle.addEventListener('click', function () {
      setExpanded(toggle, toggle.getAttribute('aria-expanded') !== 'true');
    });
  });
  document.getElementById('collapse-comments').addEventListener('click', function () {
    toggles.forEach(function (toggle) { setExpanded(toggle, false); });
  });
  document.getElementById('expand-comments').addEventListener('click', function () {
    toggles.forEach(function (toggle) { setExpanded(toggle, true); });
  });
  document.querySelector('.comments-toolbar').hidden = false;
  function revealFragment() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
    const target = document.getElementById(id);
    if (!target) return;
    const listing = target.closest('pre');
    const body = target.closest('.comment-body') || (listing &&
      Array.from(listing.querySelectorAll('.comment-body')).find(function (item) {
        return target.compareDocumentPosition(item) & Node.DOCUMENT_POSITION_FOLLOWING;
      }));
    if (body) {
      const toggle = toggles.find(function (item) {
        return item.getAttribute('aria-controls') === body.id;
      });
      if (toggle) setExpanded(toggle, true);
    }
    target.scrollIntoView({block: 'start'});
  }
  window.addEventListener('hashchange', revealFragment);
  revealFragment();
})();
