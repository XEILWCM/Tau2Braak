/* Tau2Braak project page: Fig. 3 as an interactive chart. Selective 7-stage accuracy against the share of most-trusted
   scans kept, per cohort, for Tau2Braak ranked by its rule rollouts and three alternatives (the paper's data:
   static/data/rollout_curves.json). A slider, or the pointer over a panel, picks the share kept; the table reads every
   method there; the legend shows or hides a method. */
(function () {
  'use strict';
  var root = document.getElementById('curves');
  if (!root) return;
  var $ = function (s, r) { return (r || root).querySelector(s); };
  var NS = 'http://www.w3.org/2000/svg';
  var VW = 320, VH = 232, M = { l: 40, r: 10, t: 28, b: 30 }, PW = VW - M.l - M.r, PH = VH - M.t - M.b, Y0 = 60, Y1 = 100;
  var D, hidden = {}, at = 70, panels = [];

  fetch(root.getAttribute('data-src')).then(function (r) { return r.json(); }).then(function (d) {
    D = d; build(); update();
  }).catch(function () { root.classList.add('is-error'); });

  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function xs(x) { return M.l + (x - D.x[0]) / (D.x[D.x.length - 1] - D.x[0]) * PW; }
  function ys(y) { return M.t + (1 - (y - Y0) / (Y1 - Y0)) * PH; }
  function marker(g, kind, x, y, colour, r) {
    if (kind === 'square') return el('rect', { x: x - r, y: y - r, width: 2 * r, height: 2 * r, fill: colour }, g);
    if (kind === 'triangle') return el('path', { d: 'M' + x + ' ' + (y - 1.2 * r) + 'L' + (x + 1.1 * r) + ' ' + (y + 0.8 * r) + 'L' + (x - 1.1 * r) + ' ' + (y + 0.8 * r) + 'Z', fill: colour }, g);
    if (kind === 'hollow') return el('circle', { cx: x, cy: y, r: r * 0.85, fill: '#FFFFFF', stroke: colour, 'stroke-width': 1.8 }, g);
    return el('circle', { cx: x, cy: y, r: r, fill: colour }, g);
  }

  function build() {
    var legend = $('.curves__legend');
    D.cohorts[0].series.slice().reverse().forEach(function (s) {
      var b = document.createElement('button');
      b.type = 'button'; b.setAttribute('aria-pressed', 'true');
      b.innerHTML = '<svg viewBox="0 0 28 12" aria-hidden="true"><line x1="1" y1="6" x2="27" y2="6" stroke="' + s.colour + '" stroke-width="' +
        (s.line === 'bold' ? 3.2 : 2) + '"' + (s.line === 'dash' ? ' stroke-dasharray="5 3"' : '') + '/></svg>' + s.label;
      var sw = b.querySelector('svg');
      marker(sw, s.marker, 14, 6, s.colour, 3.4);
      b.addEventListener('click', function () {
        hidden[s.label] = !hidden[s.label]; b.setAttribute('aria-pressed', hidden[s.label] ? 'false' : 'true'); update();
      });
      legend.appendChild(b);
    });
    var host = $('.curves__panels');
    D.cohorts.forEach(function (c, ci) {
      var svg = el('svg', { viewBox: '0 0 ' + VW + ' ' + VH, role: 'img',
        'aria-label': c.name + ' (' + c.n + ' scans): accuracy on the kept scans against the share of most trusted scans kept' });
      el('text', { x: M.l + PW / 2, y: 16, 'text-anchor': 'middle', 'class': 'curves__title' }, svg).textContent = c.name + ' (' + c.n + ')';
      for (var y = Y0; y <= Y1; y += 10) {
        el('line', { x1: M.l, x2: M.l + PW, y1: ys(y), y2: ys(y), 'class': 'curves__grid' }, svg);
        el('text', { x: M.l - 6, y: ys(y) + 4, 'text-anchor': 'end', 'class': 'curves__tick' }, svg).textContent = y;
      }
      D.x.forEach(function (x) {
        el('line', { x1: xs(x), x2: xs(x), y1: M.t + PH, y2: M.t + PH + 4, 'class': 'curves__axis' }, svg);
        if (x === 30 || x === 50 || x === 70 || x === 100)
          el('text', { x: xs(x), y: M.t + PH + 17, 'text-anchor': 'middle', 'class': 'curves__tick' }, svg).textContent = x;
      });
      el('line', { x1: M.l, x2: M.l + PW, y1: M.t + PH, y2: M.t + PH, 'class': 'curves__axis' }, svg);
      if (ci === 0) {
        var t = el('text', { x: 11, y: M.t + PH / 2, 'text-anchor': 'middle', 'class': 'curves__label',
          transform: 'rotate(-90 11 ' + (M.t + PH / 2) + ')' }, svg);
        t.textContent = 'Accuracy on kept scans (%)';
      }
      var guide = el('line', { y1: M.t, y2: M.t + PH, 'class': 'curves__guide' }, svg);
      var lines = c.series.map(function (s) {
        var g = el('g', { 'class': 'curves__series' }, svg);
        var d = s.mean.map(function (v, i) { return (i ? 'L' : 'M') + xs(D.x[i]).toFixed(1) + ' ' + ys(v).toFixed(1); }).join('');
        el('path', { d: d, fill: 'none', stroke: s.colour, 'stroke-width': s.line === 'bold' ? 3.2 : 2,
          'stroke-dasharray': s.line === 'dash' ? '6 4' : 'none', 'stroke-linejoin': 'round' }, g);
        var dots = s.mean.map(function (v, i) { return marker(g, s.marker, xs(D.x[i]), ys(v), s.colour, s.line === 'bold' ? 4.2 : 3.4); });
        return { g: g, s: s, dots: dots };
      });
      var hit = el('rect', { x: M.l - 8, y: M.t, width: PW + 16, height: PH, fill: 'transparent' }, svg);
      function pick(ev) {
        var r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * VW;
        var best = D.x.reduce(function (a, b) { return Math.abs(xs(b) - px) < Math.abs(xs(a) - px) ? b : a; });
        if (best !== at) { at = best; update(); }
      }
      hit.addEventListener('pointermove', pick);
      hit.addEventListener('pointerdown', pick);
      host.appendChild(svg);
      panels.push({ guide: guide, lines: lines });
    });
    var sl = $('.curves__slider');
    sl.min = D.x[0]; sl.max = D.x[D.x.length - 1]; sl.step = 10; sl.value = at;
    sl.addEventListener('input', function () { at = +sl.value; update(); });
  }

  function fmt(v, sd) { return v.toFixed(1) + (sd != null ? ' <span class="pm">&plusmn;' + sd.toFixed(1) + '</span>' : ''); }
  function update() {
    var i = D.x.indexOf(at);
    $('.curves__slider').value = at;
    $('.curves__at').textContent = at + '%';
    panels.forEach(function (p) {
      p.guide.setAttribute('x1', xs(at)); p.guide.setAttribute('x2', xs(at));
      p.lines.forEach(function (l) {
        l.g.style.display = hidden[l.s.label] ? 'none' : '';
        l.dots.forEach(function (d, j) { d.classList.toggle('is-at', j === i); });
      });
    });
    var rows = D.cohorts[0].series.map(function (s, k) { return k; }).reverse();
    var best = D.cohorts.map(function (c) {
      return Math.max.apply(null, c.series.filter(function (s) { return !hidden[s.label]; }).map(function (s) { return s.mean[i]; }));
    });
    var h = '<caption>7-stage accuracy (%) on the most trusted ' + at + '% of scans. Internal: the 167 test scans pooled over the folds; ADNI4 and NACC: mean &plusmn; SD of the five fold models.</caption>' +
      '<thead><tr><th scope="col">Method</th>' + D.cohorts.map(function (c) { return '<th scope="col">' + c.name + '</th>'; }).join('') + '</tr></thead><tbody>';
    rows.forEach(function (k) {
      var s0 = D.cohorts[0].series[k];
      if (hidden[s0.label]) return;
      h += '<tr' + (s0.line === 'bold' ? ' class="is-ours"' : '') + '><td><span class="dot" style="background:' + s0.colour + '"></span>' + s0.label + '</td>' +
        D.cohorts.map(function (c, ci) {
          var s = c.series[k];
          return '<td' + (s.mean[i] === best[ci] ? ' class="best"' : '') + '>' + fmt(s.mean[i], s.sd[i]) + '</td>';
        }).join('') + '</tr>';
    });
    $('.curves__read').innerHTML = h + '</tbody>';
  }
})();
