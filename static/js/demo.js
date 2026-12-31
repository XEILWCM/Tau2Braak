/* Tau2Braak project page: the rule-rollouts replay. Two held-out scans of Fig. 1 and Fig. 2(e), one certified and one
   flagged: the Tau-PET, the MRI route's Braak regions and each of the eight sampled anatomies, swept through every
   slice, with the hotspots the expert rule counts on that map and its read. Sprites: static/demo/<case>_<row>_<view>.webp. */
(function () {
  'use strict';
  var root = document.getElementById('roll');
  if (!root) return;
  var $ = function (s, r) { return (r || root).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || root).querySelectorAll(s)); };
  var ROMAN = ['0', 'I', 'II', 'III', 'IV', 'V', 'VI'];
  var COL = ['#d9dde3', '#2a78d6', '#1baf7a', '#8fc31f', '#eda100', '#eb6834', '#d62f5a'];
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var S, CASES = {}, st = { c: 'cert', k: 0, view: 'sag', slice: 45 }, playing = !reduce, cycling = false, visible = false;
  var timer = 0, last = 0, lastK = 0, FPS = 14, CYCLE = 1100;
  function col(r) { return COL[ROMAN.indexOf(r)]; }
  function pill(r) { return '<span class="spill' + (r === '0' ? ' spill--zero' : '') + '" style="--c:' + col(r) + '">' + r + '</span>'; }

  fetch(root.getAttribute('data-src')).then(function (r) { return r.json(); }).then(function (d) {
    S = d.sweep; d.cases.forEach(function (c) { CASES[c.id] = c; });
    st.slice = Math.floor(S.n / 2); $('.cases__slider').max = S.n - 1;
    build(); show();
  }).catch(function () { root.classList.add('is-error'); });

  function build() {
    $$('[data-case]').forEach(function (b) { b.addEventListener('click', function () { st.c = b.getAttribute('data-case'); st.k = 0; show(); }); });
    $$('[data-view]').forEach(function (b) { b.addEventListener('click', function () { st.view = b.getAttribute('data-view'); show(); }); });
    var strip = $('.roll__samples');
    for (var k = 0; k < 8; k++) {
      var b = document.createElement('button');
      b.type = 'button'; b.setAttribute('data-k', k);
      (function (kk) { b.addEventListener('click', function () { st.k = kk; setCycling(false); show(); }); })(k);
      strip.appendChild(b);
    }
    var sl = $('.cases__slider');
    sl.addEventListener('input', function () { st.slice = +sl.value; setPlaying(false); paint(); });
    $('.cases__play').addEventListener('click', function () { setPlaying(!playing); });
    $('.roll__cycle').addEventListener('click', function () { setCycling(!cycling); });
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { visible = es[0].isIntersecting; kick(); }, { threshold: 0.2 }).observe($('.cases__grid'));
    } else { visible = true; }
  }

  function show() {
    var c = CASES[st.c], r = c.reads[st.k];
    $$('[data-case]').forEach(function (b) { b.setAttribute('aria-selected', b.getAttribute('data-case') === st.c ? 'true' : 'false'); });
    $$('[data-view]').forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-view') === st.view ? 'true' : 'false'); });
    $$('[data-k]', $('.roll__samples')).forEach(function (b, k) {
      b.style.setProperty('--c', col(c.reads[k]));
      b.classList.toggle('is-zero', c.reads[k] === '0');
      b.innerHTML = '<span class="roll__n">' + (k + 1) + '</span><span class="roll__read">' + c.reads[k] + '</span>';
      b.setAttribute('aria-label', 'Rollout ' + (k + 1) + ', read Braak ' + c.reads[k]);
      b.setAttribute('aria-pressed', k === st.k ? 'true' : 'false');
    });
    $('[data-tag="mri"]').innerHTML = '<i>s</i> = ' + c.label;
    $('[data-tag="read"]').innerHTML = 'Read ' + pill(r);
    $('.roll__which').textContent = st.k + 1;
    var n = {}; c.reads.forEach(function (x) { n[x] = (n[x] || 0) + 1; });
    var parts = Object.keys(n).sort(function (a, b) { return n[b] - n[a]; }).map(function (x) { return n[x] + ' read ' + pill(x); });
    $('.cases__verdict').innerHTML = c.certified
      ? 'All 8 rollouts read ' + pill(c.out) + ': <b>certified</b>, the rule&rsquo;s stage. The expert label is ' + pill(c.label) + ' too.'
      : 'The rollouts split: ' + parts.join(', ') + '. The scan is <b>flagged</b> for the MRI route and keeps the network&rsquo;s stage ' + pill(c.network) +
        '; the expert label is ' + pill(c.label) + ', and the rule on the MRI regions reads ' + pill(c.rule_mri) + '.';
    load();
  }
  function urls() {
    return ['pet', 'mri', 's' + st.k].map(function (row) { return 'static/demo/' + st.c + '_' + row + '_' + st.view + '.webp'; });
  }
  function load() {
    var u = urls(), pending = u.length, token = u.join();
    load.token = token; root.classList.add('is-loading');
    u.forEach(function (x) {
      var im = new Image();
      im.onload = im.onerror = function () { if (--pending === 0 && load.token === token) ready(u); };
      im.src = x;
    });
    for (var k = 0; k < 8; k++) new Image().src = 'static/demo/' + st.c + '_s' + k + '_' + st.view + '.webp';   // the other samples next
  }
  function ready(u) {
    $$('.cases__img').forEach(function (el, i) {
      el.style.backgroundImage = 'url("' + u[i] + '")';
      el.style.backgroundSize = (S.cols * 100) + '% ' + (S.rows * 100) + '%';
    });
    root.classList.remove('is-loading');
    paint(); kick();
  }
  function paint() {
    var i = st.slice, cx = i % S.cols, cy = Math.floor(i / S.cols);
    var pos = (cx / (S.cols - 1) * 100).toFixed(3) + '% ' + (cy / (S.rows - 1) * 100).toFixed(3) + '%';
    $$('.cases__img').forEach(function (el) { el.style.backgroundPosition = pos; });
    $('.cases__slider').value = i;
    $('.cases__count').textContent = 'Slice ' + (i + 1) + ' / ' + S.n;
  }
  function tick(now) {
    timer = 0;
    if (!(playing || cycling) || !visible || !S) return;
    if (playing && now - last >= 1000 / FPS) { last = now; st.slice = (st.slice + 1) % S.n; paint(); }
    if (cycling && now - lastK >= CYCLE) { lastK = now; st.k = (st.k + 1) % 8; show(); return; }
    timer = requestAnimationFrame(tick);
  }
  function kick() { if (!timer && (playing || cycling) && visible && S) timer = requestAnimationFrame(tick); }
  function setPlaying(p) {
    playing = p;
    var b = $('.cases__play');
    b.setAttribute('aria-pressed', p ? 'true' : 'false');
    b.setAttribute('aria-label', p ? 'Pause the sweep' : 'Play the sweep');
    kick();
  }
  function setCycling(p) {
    cycling = p; lastK = performance.now();
    $('.roll__cycle').setAttribute('aria-pressed', p ? 'true' : 'false');
    kick();
  }
  setPlaying(playing);
  function SLICE(v) { if (v !== undefined) st.slice = v; return st.slice; }

  /* a sideways drag on the panels scrubs the slices (a vertical swipe still scrolls the page) */
  (function scrub() {
    var grid = $('.cases__grid'), x0 = 0, y0 = 0, s0 = 0, down = false, drag = false;
    grid.addEventListener('pointerdown', function (ev) {
      if (ev.button || !S) return;
      down = true; drag = false; x0 = ev.clientX; y0 = ev.clientY; s0 = SLICE();
    });
    grid.addEventListener('pointermove', function (ev) {
      if (!down) return;
      var dx = ev.clientX - x0;
      if (!drag) {                                   // a clear sideways move starts a scrub; anything else is left alone
        if (Math.abs(dx) < 8 || Math.abs(dx) < Math.abs(ev.clientY - y0)) return;
        drag = true; setPlaying(false);
        try { grid.setPointerCapture(ev.pointerId); } catch (e) { /* no live pointer to capture */ }
      }
      var w = grid.getBoundingClientRect().width, v = Math.round(s0 + dx / w * S.n * 1.5);
      SLICE(Math.min(S.n - 1, Math.max(0, v))); paint();
    });
    ['pointerup', 'pointercancel'].forEach(function (e) { grid.addEventListener(e, function () { down = drag = false; }); });
  })();
})();
