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
  function openLB(src, alt, from) {
    lb.classList.remove('is-wide');
    lbImg.onload = function () {                     // on a phone, a wide figure opens wider than the screen and scrolls
      if (window.innerWidth < 760 && lbImg.naturalWidth / lbImg.naturalHeight > 1.4) {
        lb.classList.add('is-wide');
        lb.scrollLeft = (lb.scrollWidth - lb.clientWidth) / 2;
      }
    };
    lbImg.src = src; lbImg.alt = alt || ''; lb.hidden = false; lbFrom = from; $('.lightbox__close', lb).focus(); document.documentElement.style.overflow = 'hidden';
  }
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

  /* range sliders (slices, Fig. 3): a press or a drag anywhere on the track sets the value, on touch screens too, where
     a native slider only follows its thumb; the input keeps focus and the arrow keys */
  $$('.cases__slider, .curves__slider').forEach(function (input) {
    var host = document.createElement('span');
    host.className = 'slider';
    input.parentNode.insertBefore(host, input);
    host.appendChild(input);
    function set(ev) {
      var r = input.getBoundingClientRect(), f = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width));
      var min = +input.min || 0, max = +input.max || 100, step = +input.step || 1;
      var v = Math.round((min + f * (max - min)) / step) * step;
      if (+input.value !== v) { input.value = v; input.dispatchEvent(new Event('input', { bubbles: true })); }
    }
    var dragging = false;
    host.addEventListener('pointerdown', function (ev) {
      if (ev.button) return;
      dragging = true;
      try { host.setPointerCapture(ev.pointerId); } catch (e) { /* no live pointer to capture */ }
      input.focus({ preventScroll: true }); set(ev); ev.preventDefault();
    });
    host.addEventListener('pointermove', function (ev) { if (dragging) set(ev); });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(function (e) { host.addEventListener(e, function () { dragging = false; }); });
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
