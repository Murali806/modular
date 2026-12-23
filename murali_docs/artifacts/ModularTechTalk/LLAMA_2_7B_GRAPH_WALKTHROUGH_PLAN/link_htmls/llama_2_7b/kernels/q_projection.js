/* Optional navigation: native disclosures and source links work without JS. */
(() => {
  const guide = document.querySelector('.qp-guide');
  if (!guide) return;
  guide.querySelector('.qp-controls').hidden = false;
  guide.querySelectorAll('[data-qp-open]').forEach(button => {
    button.addEventListener('click', () => {
      guide.querySelectorAll('.qp-section').forEach(section => {
        section.open = button.dataset.qpOpen === 'true';
      });
    });
  });
  function revealHash(hash = location.hash) {
    let id;
    try { id = decodeURIComponent(hash.slice(1)); }
    catch { return; }
    const target = document.getElementById(id);
    if (!target || !guide.contains(target)) return;
    for (let node = target; node && node !== guide; node = node.parentElement) {
      if (node.tagName === 'DETAILS') node.open = true;
    }
    target.scrollIntoView({block: 'start'});
  }
  // A click on the current hash must reopen a section collapsed since that visit.
  guide.addEventListener('click', event => {
    const link = event.target.closest('a[href^="#"]');
    if (link && !event.ctrlKey && !event.metaKey && !event.shiftKey) revealHash(link.hash);
  });
  addEventListener('hashchange', () => revealHash());
  revealHash();
})();
