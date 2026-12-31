/* Tau2Braak project page: the case browser. Held-out scans picked as in the supplement's stage galleries, each swept
   through every slice of one view: the Tau-PET, the MRI route's Braak regions (FreeSurfer on the subject's MRI) and
   Tau2Braak's (sampled from the Tau-PET alone), outlined where the expert rule counts hotspots, with the eight rule
   rollouts' reads and the outcome. Sprites: <data-base><ds>_<stage>_<row>_<view><data-ext>, COLS x ROWS slices each;
   a cohort without cases in the data has no tab. */
(function () {
  'use strict';
  var root = document.getElementById('cases');
  if (!root) return;
  var $ = function (s, r) { return (r || root).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || root).querySelectorAll(s)); };
  var ROMAN = ['0', 'I', 'II', 'III', 'IV', 'V', 'VI'];
  var COL = ['#d9dde3', '#2a78d6', '#1baf7a', '#8fc31f', '#eda100', '#eb6834', '#d62f5a'];   // stage 0, Braak I-VI
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var S, CASES, state = { cohort: 'internal', stage: 4, view: 'cor', slice: 45 }, playing = !reduce, visible = false;
  var timer = 0, last = 0, FPS = 14;
  var BASE = root.getAttribute('data-base') || 'static/cases/', EXT = root.getAttribute('data-ext') || '.webp';

  fetch(root.getAttribute('data-src')).then(function (r) { return r.json(); }).then(function (d) {
    S = d.sweep; CASES = d.cases; state.slice = Math.floor(S.n / 2);
    $('.cases__slider').max = S.n - 1;
    build(); show();
  }).catch(function () { root.classList.add('is-error'); });

  function group(c) { return c.ds === 'internal' ? 'internal' : 'external'; }
  function current() {
    return CASES.filter(function (c) { return group(c) === state.cohort && c.label === state.stage; })[0];
  }
  function pill(stage) {
    return '<span class="spill' + (stage ? '' : ' spill--zero') + '" style="--c:' + COL[stage] + '">' + ROMAN[stage] + '</span>';
  }

  function build() {
    $$('[data-cohort]').forEach(function (b) {
      var k = b.getAttribute('data-cohort');
      if (!CASES.some(function (c) { return group(c) === k; })) { b.remove(); return; }
      b.addEventListener('click', function () { state.cohort = k; show(); });
    });
    if ($$('[data-cohort]').length < 2) $('.cases__cohorts').hidden = true;
    $$('[data-view]').forEach(function (b) {
      b.addEventListener('click', function () { state.view = b.getAttribute('data-view'); show(); });
    });
    var strip = $('.cases__stages');
    for (var s = 0; s < 7; s++) {
      var b = document.createElement('button');
      b.type = 'button'; b.setAttribute('data-stage', s); b.style.setProperty('--c', COL[s]);
      b.innerHTML = '<span class="cases__roman">' + ROMAN[s] + '</span><span class="cases__src"></span>';
      b.setAttribute('aria-label', 'Braak ' + ROMAN[s]);
      (function (st) { b.addEventListener('click', function () { state.stage = st; show(); }); })(s);
      strip.appendChild(b);
    }
    var sl = $('.cases__slider');
    sl.addEventListener('input', function () { state.slice = +sl.value; setPlaying(false); paint(); });
    $('.cases__play').addEventListener('click', function () { setPlaying(!playing); });
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { visible = es[0].isIntersecting; kick(); }, { threshold: 0.2 }).observe($('.cases__grid'));
    } else { visible = true; }
  }

  function show() {
    var c = current();
    if (!c) {                                     // a stage without a case in this cohort: the nearest one that has one
      var have = CASES.filter(function (x) { return group(x) === state.cohort; }).map(function (x) { return x.label; });
      state.stage = have.reduce(function (a, b) { return Math.abs(b - state.stage) < Math.abs(a - state.stage) ? b : a; });
      c = current();
    }
    $$('[data-cohort]').forEach(function (b) { b.setAttribute('aria-selected', b.getAttribute('data-cohort') === state.cohort ? 'true' : 'false'); });
    $$('[data-view]').forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-view') === state.view ? 'true' : 'false'); });
    $$('[data-stage]').forEach(function (b) {
      var s = +b.getAttribute('data-stage');
      var k = CASES.filter(function (x) { return group(x) === state.cohort && x.label === s; })[0];
      b.disabled = !k;
      b.setAttribute('aria-pressed', s === state.stage ? 'true' : 'false');
      $('.cases__src', b).textContent = k && state.cohort === 'external' ? k.cohort : '';
    });
    var right = c.out === c.label;
    $('[data-tag="mri"]').innerHTML = '<i>s</i> = ' + ROMAN[c.label];
    $('[data-tag="ours"]').innerHTML = '<i>&#349;</i> = ' + ROMAN[c.out];
    $('[data-tag="ours"]').classList.toggle('is-wrong', !right);
    var badge = $('.cases__badge');
    badge.textContent = (c.cert ? 'Certified ' : 'Flagged ') + c.agree + '/' + c.reads.length;
    badge.classList.toggle('is-flagged', !c.cert);
    $('.cases__reads-pills').innerHTML = c.reads.map(function (v) { return pill(v); }).join('');
    $('.cases__verdict').innerHTML = (c.cert
      ? 'All ' + c.reads.length + ' rollouts read ' + pill(c.out) + ': <b>certified</b>, the rule&rsquo;s stage.'
      : 'Rollouts split (' + c.agree + ' of ' + c.reads.length + ' read the output): <b>flagged</b>, the network&rsquo;s stage ' + pill(c.out) + '.')
      + ' Expert label ' + pill(c.label) + (right ? '.' : '; <span class="cases__miss">missed</span>.');
    load(c);
  }

  function load(c) {
    var urls = ['pet', 'mri', 'ours'].map(function (row) { return BASE + c.ds + '_' + c.label + '_' + row + '_' + state.view + EXT; });
    root.classList.add('is-loading');
    var pending = urls.length, token = urls.join();
    load.token = token;
    urls.forEach(function (u) {
      var im = new Image();
      im.onload = im.onerror = function () { if (--pending === 0 && load.token === token) ready(urls); };
      im.src = u;
    });
  }
  function ready(urls) {
    $$('.cases__img').forEach(function (el, i) {
      el.style.backgroundImage = 'url("' + urls[i] + '")';
      el.style.backgroundSize = (S.cols * 100) + '% ' + (S.rows * 100) + '%';
    });
    root.classList.remove('is-loading');
    paint(); kick();
  }
  function paint() {
    var i = state.slice, col = i % S.cols, row = Math.floor(i / S.cols);
    var pos = (col / (S.cols - 1) * 100).toFixed(3) + '% ' + (row / (S.rows - 1) * 100).toFixed(3) + '%';
    $$('.cases__img').forEach(function (el) { el.style.backgroundPosition = pos; });
    $('.cases__slider').value = i;
    $('.cases__count').textContent = 'Slice ' + (i + 1) + ' / ' + S.n;
  }
  function tick(now) {
    timer = 0;
    if (!playing || !visible || !S) return;
    if (now - last >= 1000 / FPS) { last = now; state.slice = (state.slice + 1) % S.n; paint(); }
    timer = requestAnimationFrame(tick);
  }
  function kick() { if (!timer && playing && visible && S) timer = requestAnimationFrame(tick); }
  function setPlaying(p) {
    playing = p;
    var b = $('.cases__play');
    b.setAttribute('aria-pressed', p ? 'true' : 'false');
    b.setAttribute('aria-label', p ? 'Pause the sweep' : 'Play the sweep');
    kick();
  }
  setPlaying(playing);
  function SLICE(v) { if (v !== undefined) state.slice = v; return state.slice; }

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
