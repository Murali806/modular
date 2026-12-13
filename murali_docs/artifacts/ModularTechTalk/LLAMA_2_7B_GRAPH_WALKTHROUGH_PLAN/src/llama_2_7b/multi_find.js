/* Offline multi-term search shared by all Llama readers. No DOM text wrappers. */
(() => {
  'use strict';
  if (document.getElementById('multi-find-widget')) return;
  const colors = ['#ffe18c', '#b7eccb', '#bfddff', '#f8c7e2', '#ddceff', '#afe9e9', '#ffcfad', '#dde99f'];
  const limit = 10000, prefix = 'llama-find-';
  const widget = document.createElement('div');
  widget.id = 'multi-find-widget';
  widget.className = 'multi-find-widget';
  widget.innerHTML = `
    <section id="multi-find-panel" class="multi-find-panel" hidden aria-labelledby="multi-find-title">
      <header><h2 id="multi-find-title">Find words on this page</h2><button id="multi-find-close" type="button">Close</button></header>
      <label for="multi-find-input">One word or phrase per line · up to 8</label>
      <textarea id="multi-find-input" rows="3" maxlength="2000" spellcheck="false" placeholder="Graph.add_weight\nembedding\nKV cache" aria-describedby="multi-find-help"></textarea>
      <label><input id="multi-find-case" type="checkbox"> Match case</label>
      <div class="multi-find-actions"><button id="multi-find-prev" type="button" disabled>← Previous</button><button id="multi-find-next" type="button" disabled>Next →</button><button id="multi-find-clear" type="button">Clear</button></div>
      <output id="multi-find-status" aria-live="polite">Enter words to highlight.</output>
      <div id="multi-find-terms" class="multi-find-terms" aria-label="Terms and match counts"></div>
      <p id="multi-find-note" role="status"></p>
      <p id="multi-find-help">Next opens matching sections. Closing keeps colors; Clear removes them.</p>
      <details><summary>Search scope &amp; extension setup</summary>
        <p>Searches this page, including collapsed sections, diagram labels and currently loaded source code.</p>
        <p>For a browser extension on a local file: open its Details in Chrome or Edge, enable “Allow access to file URLs”, then reload this page.</p>
      </details>
    </section>
    <button id="multi-find-toggle" type="button" aria-expanded="false" aria-controls="multi-find-panel">Find words</button>`;
  document.body.append(widget);
  const get = name => document.getElementById('multi-find-' + name);
  const panel = get('panel'), input = get('input'), toggle = get('toggle');
  const caseBox = get('case'), status = get('status'), note = get('note');
  const supported = !!(window.CSS?.highlights && window.Highlight);
  let terms = [], matches = [], current = -1, timer, capped = false, renderedTerms = '';

  function showPanel(show) {
    panel.hidden = !show;
    toggle.setAttribute('aria-expanded', String(show));
    (show ? (supported ? input : get('close')) : toggle).focus({preventScroll: true});
  }
  toggle.addEventListener('click', () => showPanel(panel.hidden));
  get('close').addEventListener('click', () => showPanel(false));
  // Leave browser Ctrl+F and source-window shortcuts alone.
  panel.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      showPanel(false);
    }
  });
  if (!supported) {
    input.disabled = caseBox.disabled = get('clear').disabled = true;
    status.textContent = 'This browser cannot paint search highlights. Update Chrome or Edge, or use browser Find.';
    return;
  }

  // Skip UI fields and non-readable content, but include unopened <details>.
  const excluded = 'script,style,noscript,template,input,textarea,select,svg title,svg desc,[hidden],[aria-hidden="true"],[inert],.source-line em';
  function textGroups() {
    const groups = [];
    let text = '', nodes = [];
    function flush() {
      if (text.trim()) groups.push({text, nodes});
      text = ''; nodes = [];
    }
    function walk(node) {
      if (node.nodeType === Node.TEXT_NODE) {
        nodes.push({node, start: text.length, end: text.length + node.length});
        text += node.data;
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      if (node === widget || node.matches(excluded)) { flush(); return; }
      const style = getComputedStyle(node);
      if (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse') { flush(); return; }
      const boundary = node.tagName === 'BR' || node.localName === 'text' ||
        !['inline', 'inline-block', 'contents'].includes(style.display);
      if (boundary) flush();
      for (const child of node.childNodes) walk(child);
      if (boundary) flush();
    }
    walk(document.body);
    flush();
    return groups;
  }

  function point(nodes, offset, atEnd = false) {
    // UTF-16 offsets agree with both RegExp indices and DOM Range offsets.
    let lo = 0, hi = nodes.length - 1;
    const target = atEnd ? offset - 1 : offset;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (nodes[mid].end <= target) lo = mid + 1;
      else hi = mid;
    }
    return [nodes[lo].node, offset - nodes[lo].start];
  }

  function paintCurrent() {
    CSS.highlights.delete(prefix + 'current');
    if (current >= 0) {
      const active = new Highlight(matches[current].range);
      active.priority = colors.length + 1;
      CSS.highlights.set(prefix + 'current', active);
    }
    const count = matches.length.toLocaleString();
    status.textContent = !terms.length ? 'Enter words to highlight.' : !matches.length ? 'No matches on this page.' :
      current < 0 ? `${count}${capped ? '+' : ''} matches · Next goes to the first.` : `${current + 1} of ${count}${capped ? '+' : ''} matches`;
    toggle.textContent = terms.length ? `Find words · ${count}${capped ? '+' : ''}` : 'Find words';
    get('prev').disabled = get('next').disabled = !matches.length;
  }

  function refresh() {
    clearTimeout(timer); timer = undefined;
    const previous = matches[current];
    const anchor = previous && {node: previous.range.startContainer, offset: previous.range.startOffset, term: terms[previous.term]};
    const unique = [...new Map(input.value.split(/\r?\n/).map(t => t.trim()).filter(Boolean)
      .map(t => [caseBox.checked ? t : t.toLowerCase(), t])).values()];
    terms = unique.slice(0, colors.length);
    for (let i = 0; i < colors.length; i++) CSS.highlights.delete(prefix + i);
    matches = []; current = -1; capped = false;
    const counts = terms.map(() => 0);
    const patterns = terms.map(term => new RegExp(term.split(/\s+/u)
      .map(word => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\s+'), caseBox.checked ? 'gu' : 'giu'));
    if (terms.length) {
      scan: for (const group of textGroups()) {
        const found = [];
        for (let term = 0; term < patterns.length; term++) {
          for (const match of group.text.matchAll(patterns[term])) {
            const range = new Range();
            range.setStart(...point(group.nodes, match.index));
            range.setEnd(...point(group.nodes, match.index + match[0].length, true));
            found.push({range, term, offset: match.index});
            if (matches.length + found.length >= limit) { capped = true; break; }
          }
          if (capped) break;
        }
        found.sort((a, b) => a.offset - b.offset || a.term - b.term);
        matches.push(...found);
        if (capped) break scan;
      }
      const paints = terms.map(() => new Highlight());
      for (const match of matches) { paints[match.term].add(match.range); counts[match.term]++; }
      paints.forEach((paint, i) => { paint.priority = i; CSS.highlights.set(prefix + i, paint); });
      if (anchor) current = matches.findIndex(m => m.range.startContainer === anchor.node &&
        m.range.startOffset === anchor.offset && terms[m.term] === anchor.term);
      observer.observe(document.body, {subtree: true, childList: true, characterData: true,
        attributes: true, attributeFilter: ['hidden', 'open', 'class', 'style', 'aria-hidden']});
    } else observer.disconnect();
    // Keep focused term buttons alive when animation/source text updates.
    const signature = JSON.stringify(terms);
    if (signature !== renderedTerms) {
      get('terms').replaceChildren(...terms.map((term, i) => {
        const chip = document.createElement('button');
        chip.type = 'button'; chip.style.setProperty('--find-color', colors[i]);
        chip.addEventListener('click', () => navigate(1, i));
        return chip;
      }));
      renderedTerms = signature;
    }
    terms.forEach((term, i) => {
      const chip = get('terms').children[i];
      const label = `${term} · ${counts[i].toLocaleString()}`;
      if (chip.textContent !== label) chip.textContent = label;
      chip.setAttribute('aria-label', `Next match for ${term}: ${counts[i]} matches`);
      chip.disabled = !counts[i];
    });
    note.textContent = [unique.length > colors.length ? 'Only the first 8 distinct terms are highlighted.' : '',
      capped ? 'Search stopped at 10,000 matches. Use more specific terms to find the rest.' : ''].filter(Boolean).join(' ');
    paintCurrent();
  }

  function schedule() {
    // Throttle animation/source mutations; never scan when no search is active.
    if (!timer) timer = setTimeout(refresh, 250);
  }
  const observer = new MutationObserver(records => {
    if (records.some(r => !widget.contains(r.target) &&
      !(r.target.parentElement?.closest('script,style')))) schedule();
  });

  function reveal(range) {
    for (let el = range.startContainer.parentElement; el; el = el.parentElement) {
      if (el.tagName === 'DETAILS') el.open = true;
    }
    // Scroll to the actual word, including deep lines in wide ASCII/code blocks.
    for (let el = range.startContainer.parentElement; el && el !== document.body; el = el.parentElement) {
      const style = getComputedStyle(el), box = el.getBoundingClientRect();
      const rect = range.getBoundingClientRect();
      if (/(auto|scroll)/.test(style.overflowX) && el.scrollWidth > el.clientWidth)
        el.scrollLeft += rect.left - box.left - el.clientLeft + rect.width / 2 - el.clientWidth / 2;
      if (/(auto|scroll)/.test(style.overflowY) && el.scrollHeight > el.clientHeight)
        el.scrollTop += rect.top - box.top - el.clientTop + rect.height / 2 - el.clientHeight / 2;
    }
    const rect = range.getBoundingClientRect();
    const freeHeight = panel.hidden ? innerHeight : Math.max(120, panel.getBoundingClientRect().top);
    window.scrollBy({top: rect.top + rect.height / 2 - freeHeight / 2, behavior: 'instant'});
  }

  function navigate(direction, term) {
    if (timer) refresh();
    if (!matches.length) return;
    for (let n = 0; n < matches.length; n++) {
      current = current < 0 ? (direction > 0 ? 0 : matches.length - 1) : (current + direction + matches.length) % matches.length;
      if (term === undefined || matches[current].term === term) break;
    }
    paintCurrent();
    reveal(matches[current].range);
  }
  get('prev').addEventListener('click', () => navigate(-1));
  get('next').addEventListener('click', () => navigate(1));
  input.addEventListener('input', schedule);
  caseBox.addEventListener('change', refresh);
  get('clear').addEventListener('click', () => { input.value = ''; refresh(); input.focus(); });
})();
