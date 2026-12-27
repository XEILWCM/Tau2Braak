/* Tau2Braak project page: the dataset storyboard's before/after frames (hotspot insertion and removal). Dragging the
   range control moves the divider; the after image shows to its right. */
(function () {
  'use strict';
  Array.prototype.forEach.call(document.querySelectorAll('.story__compare'), function (box) {
    var range = box.querySelector('input[type="range"]');
    var set = function () { box.style.setProperty('--pos', range.value + '%'); };
    range.addEventListener('input', set);
    set();
  });
})();
