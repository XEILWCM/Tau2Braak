/* Tau2Braak project page: the dataset storyboard's before/after frames (hotspot insertion and removal). A press or a
   sideways drag anywhere on the frame moves the divider (touch screens too; a vertical swipe still scrolls the page);
   the hidden range input keeps it reachable from the keyboard. The after image shows to the divider's right. */
(function () {
  'use strict';
  Array.prototype.forEach.call(document.querySelectorAll('.story__compare'), function (box) {
    var range = box.querySelector('input[type="range"]');
    function to(v) { range.value = v; box.style.setProperty('--pos', v + '%'); }
    function at(ev) {
      var r = box.getBoundingClientRect();
      to(Math.round(Math.min(100, Math.max(0, (ev.clientX - r.left) / r.width * 100))));
    }
    var down = false, dragging = false, x0 = 0, y0 = 0;
    box.addEventListener('pointerdown', function (ev) {
      if (ev.button) return;
      down = true; dragging = false; x0 = ev.clientX; y0 = ev.clientY;
      if (ev.pointerType === 'mouse') { dragging = true; at(ev); }        // a mouse drags at once; a finger first shows its way
    });
    box.addEventListener('pointermove', function (ev) {
      if (!down) return;
      if (!dragging) {                               // a sideways finger drags the divider; a vertical one scrolls the page
        var dx = ev.clientX - x0, dy = ev.clientY - y0;
        if (Math.abs(dx) < 6 || Math.abs(dx) < Math.abs(dy)) return;
        dragging = true;
        try { box.setPointerCapture(ev.pointerId); } catch (e) { /* no live pointer to capture */ }
      }
      at(ev);
    });
    box.addEventListener('pointerup', function (ev) {
      if (down && !dragging && Math.abs(ev.clientX - x0) < 6 && Math.abs(ev.clientY - y0) < 6) at(ev);   // a tap
      down = dragging = false;
    });
    box.addEventListener('pointercancel', function () { down = dragging = false; });
    range.addEventListener('input', function () { to(+range.value); });
    to(+range.value);
  });
})();
