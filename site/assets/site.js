// Equations (KaTeX auto-render, vendored) and the current-section mark in the contents column. Nothing else.
document.addEventListener('DOMContentLoaded', () => {
  if (window.renderMathInElement) {
    renderMathInElement(document.querySelector('article'), {
      delimiters: [{left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
      throwOnError: false, errorColor: '#b3261e', trust: false,
      macros: {'\\E': '\\mathbb{E}', '\\R': '\\mathbb{R}', '\\clip': '\\operatorname{clip}', '\\vect': '\\mathbf{#1}'}
    });
  }
  const links = [...document.querySelectorAll('.sidebar ol.sec a[href^="#"]')];
  const byId = new Map(links.map(a => [decodeURIComponent(a.hash.slice(1)), a]));
  const heads = [...document.querySelectorAll('article h2[id]')];
  if (!heads.length) return;
  const mark = () => {
    let cur = heads[0];
    for (const h of heads) { if (h.getBoundingClientRect().top < 120) cur = h; else break; }
    links.forEach(a => a.classList.toggle('active', a === byId.get(cur.id)));
  };
  document.addEventListener('scroll', mark, {passive: true}); mark();
});
