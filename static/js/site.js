/* Tau2Braak project page: top nav, author photo fallback, placeholders, figure lightbox, BibTeX copy. */
(function () {
  'use strict';
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* top nav: shown once the title block scrolls away; the current section's link highlighted */
  var nav = $('#topnav'), hero = $('#top');
  if (nav && hero && 'IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { nav.classList.toggle('is-on', !es[0].isIntersecting); },
      { rootMargin: '-80px 0px 0px 0px' }).observe(hero);
    var links = $$('.topnav__links a');
    var secs = links.map(function (a) { return document.querySelector(a.getAttribute('href')); }).filter(Boolean);
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (!e.isIntersecting) return;
        links.forEach(function (a) { a.classList.toggle('is-here', a.getAttribute('href') === '#' + e.target.id); });
      });
    }, { rootMargin: '-45% 0px -50% 0px' });
    secs.forEach(function (s) { io.observe(s); });
  }
  /* a missing author photo falls back to the initials underneath it */
  $$('.avatar img').forEach(function (im) {
    var drop = function () { im.remove(); };
    if (im.complete && !im.naturalWidth) drop(); else im.addEventListener('error', drop);
  });
  $$('[data-placeholder]').forEach(function (a) {
    if (a.tagName === 'A' && a.getAttribute('href') === '#') a.addEventListener('click', function (e) { e.preventDefault(); });
  });

  /* lightbox for the figures */
  var lb = $('#lightbox'), lbImg = lb && $('img', lb), lbFrom = null;
  function openLB(src, alt, from) { lbImg.src = src; lbImg.alt = alt || ''; lb.hidden = false; lbFrom = from; $('.lightbox__close', lb).focus(); document.documentElement.style.overflow = 'hidden'; }
  function closeLB() { lb.hidden = true; lbImg.removeAttribute('src'); document.documentElement.style.overflow = ''; if (lbFrom) lbFrom.focus(); }
  $$('[data-full]').forEach(function (b) {
    b.addEventListener('click', function () { var i = $('img', b); openLB(b.getAttribute('data-full'), i ? i.alt : '', b); });
  });
  if (lb) {
    lb.addEventListener('click', closeLB);
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && !lb.hidden) closeLB(); });
  }

  /* BibTeX copy button (once the entry is posted) */
  $$('.bib__copy').forEach(function (b) {
    b.addEventListener('click', function () {
      var pre = $('pre', b.parentNode);
      if (pre && navigator.clipboard) navigator.clipboard.writeText(pre.innerText).then(function () { b.textContent = 'Copied'; b.classList.add('is-done'); });
    });
  });

  /* the paper's tables: each [data-tabs] bar shows one of its [data-panel="bar:tab"] panels */
  $$('[data-tabs]').forEach(function (bar) {
    var key = bar.getAttribute('data-tabs'), btns = $$('button', bar);
    var panels = $$('[data-panel^="' + key + ':"]');
    function pick(name) {
      btns.forEach(function (b) { b.setAttribute('aria-selected', b.getAttribute('data-tab') === name ? 'true' : 'false'); });
      panels.forEach(function (p) { p.hidden = p.getAttribute('data-panel') !== key + ':' + name; });
    }
    btns.forEach(function (b) { b.addEventListener('click', function () { pick(b.getAttribute('data-tab')); }); });
    if (btns.length) pick(btns[0].getAttribute('data-tab'));
  });
})();
