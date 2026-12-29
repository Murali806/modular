'use strict';
(() => {
  const params = new URLSearchParams(location.search);
  const key = params.get('file');
  const root = document.getElementById('source-content');
  if (!key) {
    const list = document.createElement('ul'); list.className = 'source-list';
    for (const [name, entry] of Object.entries(window.SOURCE_MANIFEST)) {
      const li = document.createElement('li'), a = document.createElement('a');
      a.href = `sources.html?file=${name}`; a.textContent = entry.path; li.append(a); list.append(li);
    }
    root.append(list); return;
  }
  const entry = window.SOURCE_MANIFEST[key];
  if (!entry) { root.textContent = 'Unknown source file.'; return; }
  document.getElementById('source-title').textContent = entry.path;
  document.getElementById('source-meta').textContent = `SOURCE · ${entry.revision.slice(0,10)} · ${entry.lines} lines · SHA256 ${entry.sha256}`;
  const script = document.createElement('script'); script.src = `sources/${key}.js`;
  script.onload = () => {
    const block = document.createElement('div'); block.className = 'source-code';
    const fragment = document.createDocumentFragment();
    window.SOURCE_TEXT.split('\n').forEach((line, index) => {
      const row = document.createElement('span'); row.className = 'source-line'; row.id = `L${index+1}`;
      const no = document.createElement('a'); no.className = 'line-no'; no.href = `#L${index+1}`; no.textContent = index+1;
      row.append(no, document.createTextNode(line)); fragment.append(row);
    }); block.append(fragment); root.append(block);
    const number = Number(params.get('line')) || Number(location.hash.slice(2));
    const target = document.getElementById(`L${number}`);
    if (target) { target.classList.add('selected'); target.scrollIntoView({block:'center',behavior:'instant'}); }
  };
  script.onerror = () => { root.textContent = 'Could not load the local source snapshot.'; };
  document.head.append(script);
})();
