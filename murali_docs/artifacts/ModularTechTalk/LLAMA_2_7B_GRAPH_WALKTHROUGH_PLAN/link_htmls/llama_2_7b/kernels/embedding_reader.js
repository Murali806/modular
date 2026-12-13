/* Section navigation for the embedding reader, including nested details. */
(function () {
  'use strict';
  function reveal(hash) {
    let id;
    try { id = decodeURIComponent(hash.slice(1)); } catch { return; }
    const target = document.getElementById(id);
    if (!target) return;
    for (let node = target; node; node = node.parentElement) {
      if (node.tagName === 'DETAILS') node.open = true;
    }
    requestAnimationFrame(() => target.scrollIntoView({block: 'start'}));
  }
  document.addEventListener('click', event => {
    if (event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest('a[href]');
    if (!link || link.hasAttribute('download') || (link.target && link.target !== '_self')) return;
    const target = new URL(link.href);
    if (target.protocol === location.protocol && target.host === location.host &&
        target.pathname === location.pathname && target.search === location.search && target.hash) {
      reveal(target.hash);
    }
  });
  reveal(location.hash);
  window.addEventListener('hashchange', () => reveal(location.hash));
})();
