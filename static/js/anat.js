/* Tau2Braak project page: the anatomy explorer. The supplement's Figures S11-S14 cut into one image per held-out
   scan (static/anatomy/case_<id>.webp, under the figures' shared header and legend); a picker shows one at a time. */
(function () {
  'use strict';
  var root = document.getElementById('anat');
  if (!root) return;
  var ROMAN = ['0', 'I', 'II', 'III', 'IV', 'V', 'VI'];
  var COL = ['#d9dde3', '#2a78d6', '#1baf7a', '#8fc31f', '#eda100', '#eb6834', '#d62f5a'];
  var img = root.querySelector('.anat__case img'), zoom = root.querySelector('.anat__case'), picker = root.querySelector('.anat__picker');
  fetch(root.getAttribute('data-src')).then(function (r) { return r.json(); }).then(function (cases) {
    cases.forEach(function (c, i) {
      var b = document.createElement('button');
      b.type = 'button'; b.style.setProperty('--c', COL[c.stage]);
      if (!c.stage) b.classList.add('is-zero');
      b.innerHTML = '<span class="anat__stage">' + ROMAN[c.stage] + '</span><span class="anat__site">Site ' + c.site + '</span>';
      b.setAttribute('aria-label', 'Braak ' + ROMAN[c.stage] + ', site ' + c.site + ' (Fig. ' + c.figure + ', case ' + c.id + ')');
      b.addEventListener('click', function () { show(c, b); });
      picker.appendChild(b);
      new Image().src = 'static/anatomy/case_' + c.id + '.webp';           // small files: preload them all
      if (i === 0) show(c, b);
    });
  }).catch(function () { root.classList.add('is-error'); });
  function show(c, b) {
    Array.prototype.forEach.call(picker.children, function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
    var src = 'static/anatomy/case_' + c.id + '.webp';
    img.src = src; zoom.setAttribute('data-full', src);
    img.alt = 'Braak ' + ROMAN[c.stage] + ', site ' + c.site + ': the input PET, the MRI anatomy and the 12 methods’ Braak regions in three views, with each method’s Dice and IoU';
    root.querySelector('.anat__where').textContent = 'Braak ' + ROMAN[c.stage] + ', site ' + c.site + ' · Fig. ' + c.figure + ' (' + c.id + ')';
  }
})();
