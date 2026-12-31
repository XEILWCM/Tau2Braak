/* Tau2Braak project page: a guided tour of Fig. 2 (the architecture), as the IntelX page's: a camera frames each
   panel in turn, with its caption, and advances on its own while the figure is on screen. Rectangles are in the
   pixels of static/img/fig2_architecture_hd.webp (the arXiv figure at 600 dpi, 4095 x 1677). */
(function () {
  'use strict';
  var root = document.getElementById('tour');
  if (!root) return;
  var $ = function (s, r) { return (r || root).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || root).querySelectorAll(s)); };
  var W = 4095, H = 1677, DWELL = 7000;
  var TOUR = [
    { t: 'The Whole Pipeline', r: [0, 0, W, H],
      c: '(a) Manual data acquisition and expert labeling. (b) Discrete flow matching samples Braak anatomies from the Tau-PET alone. (c) SynTauGen generates and labels the synthetic scans with the expert rule. (d) TauStageCNN averages its stage prediction over the sampled anatomies. (e) Rule rollouts explain the stage and certify it or flag a split scan.' },
    { t: 'Data and Expert Labels', r: [10, 6, 1347, 782],
      c: 'The Tau-PET (SUV) is coregistered to the subject&rsquo;s T1 MRI, FreeSurfer gives the Braak regions <i>y</i>, and the PET is divided by its cerebellum uptake (SUVR, <i>x</i>). The expert rule reads the hotspots with SUVR &ge; 1.3 in those regions: the label <i>s</i>.' },
    { t: 'Discrete Flow Matching', r: [1382, 6, 1980, 782],
      c: 'Training noises the MRI atlas <i>y</i> along the forward path <i>y</i><sub>&tau;</sub> &sim; <i>p</i><sub>&tau;</sub>(&middot; | <i>y</i>), and a U-Net <i>f</i><sub>&theta;</sub> learns <i>p</i><sub>&theta;</sub>(<i>y</i> | <i>y</i><sub>&tau;</sub>, <i>x</i>) from the brain crop <i>x</i>. Reverse sampling turns noise into a Braak anatomy in <i>N</i> = 6 flow steps, <i>K</i> = 8 times: the predicted Braak ROIs <i>&ycirc;</i><sub><i>i</i></sub>.' },
    { t: 'SynTauGen', r: [10, 813, 1522, 856],
      c: 'From real scans, three modes make new ones: hotspot insertion along the tau graph (46%), hotspot removal (13%) and re-anatomization into another head shape (40%). The expert rule labels each synthetic scan, and only those it labels <i>s</i>&prime;, the stage it was made for, are kept.' },
    { t: 'TauStageCNN', r: [1550, 813, 1814, 856],
      c: 'Eight input channels: the SUVR <i>x</i>, <i>x</i> inside each Braak region <i>R</i><sub>1</sub> to <i>R</i><sub>6</sub> (from the samples <i>&ycirc;</i><sub>1:<i>K</i></sub> or the MRI regions <i>y</i>) and the hotspot mask. A CORN head gives <i>P</i><sub>&phi;</sub>(<i>s</i> &gt; <i>k</i>) and the stage probabilities, averaged over the sampled anatomies.' },
    { t: 'Counted Volume', r: [3382, 6, 703, 850],
      c: 'Hotspots assigned to the predicted regions <i>R&#770;</i><sub><i>k</i></sub>: the expert rule counts the hotspot volume in each region against its limit, which explains the stage, here Braak V.' },
    { t: 'Rule Rollouts', r: [3382, 830, 703, 839],
      c: 'The expert rule reads each of the eight samples. When all 8 agree, the stage is certified (the expert also reads Braak V). When they split, the scan is flagged: in another scan, Tau2Braak&rsquo;s <i>&scirc;</i> = III is wrong, and the MRI route reads IV.' }
  ];
  var stage = $('.tour__stage'), cam = $('.tour__camera'), steps = $('.tour__steps'), cap = $('.tour__cap'), play = $('.tour__play');
  var spot = document.createElement('div');           // fades the figure outside the current panel
  spot.className = 'tour__spot'; cam.appendChild(spot);
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var i = 0, t0 = 0, raf = 0, playing = !reduce, visible = false;
  TOUR.forEach(function (s, k) {
    var b = document.createElement('button');
    b.type = 'button'; b.setAttribute('role', 'tab'); b.innerHTML = s.t + '<i></i>';
    b.addEventListener('click', function () { go(k); setPlaying(false); });
    steps.appendChild(b);
  });
  var pills = $$('button', steps);
  function frame() {
    var r = TOUR[i].r, sw = stage.clientWidth, sh = stage.clientHeight;
    var s = Math.min(sw / r[2], sh / r[3]) * (i === 0 ? 1 : 0.95);
    var tx = sw / 2 - (r[0] + r[2] / 2) * s, ty = sh / 2 - (r[1] + r[3] / 2) * s;
    cam.style.transform = 'translate(' + tx.toFixed(1) + 'px,' + ty.toFixed(1) + 'px) scale(' + s.toFixed(5) + ')';
    spot.style.left = r[0] + 'px'; spot.style.top = r[1] + 'px'; spot.style.width = r[2] + 'px'; spot.style.height = r[3] + 'px';
    spot.classList.toggle('is-off', i === 0);
  }
  function go(k) {
    i = (k + TOUR.length) % TOUR.length; t0 = performance.now();
    pills.forEach(function (p, j) {
      p.setAttribute('aria-selected', j === i ? 'true' : 'false');
      $('i', p).style.width = j < i ? '100%' : '0';
    });
    cap.innerHTML = '<b>' + TOUR[i].t + '.</b>' + TOUR[i].c;
    frame();
  }
  function tick(now) {
    raf = 0;
    if (!playing || !visible) return;
    var u = Math.min(1, (now - t0) / DWELL);
    $('i', pills[i]).style.width = (u * 100).toFixed(1) + '%';
    if (u >= 1) go(i + 1);
    raf = requestAnimationFrame(tick);
  }
  function kick() {
    if (!raf && playing && visible) {
      t0 = performance.now() - (parseFloat($('i', pills[i]).style.width) || 0) / 100 * DWELL;
      raf = requestAnimationFrame(tick);
    }
  }
  function setPlaying(p) {
    playing = p;
    play.setAttribute('aria-pressed', p ? 'true' : 'false');
    play.setAttribute('aria-label', p ? 'Pause the tour' : 'Play the tour');
    kick();
  }
  play.addEventListener('click', function () { setPlaying(!playing); });
  (function swipe() {                                // a sideways swipe on the figure goes to the next or previous stop
    var x0 = null, y0 = 0;
    stage.style.touchAction = 'pan-y';
    stage.addEventListener('pointerdown', function (ev) { x0 = ev.clientX; y0 = ev.clientY; });
    stage.addEventListener('pointerup', function (ev) {
      if (x0 === null) return;
      var dx = ev.clientX - x0, dy = ev.clientY - y0;
      x0 = null;
      if (Math.abs(dx) > 40 && Math.abs(dx) > Math.abs(dy)) { go(i + (dx < 0 ? 1 : -1)); setPlaying(false); }
    });
    stage.addEventListener('pointercancel', function () { x0 = null; });
  })();
  window.addEventListener('resize', frame);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; kick(); }, { threshold: 0.25 }).observe(stage);
  } else { visible = true; }
  go(0); setPlaying(playing);
})();
