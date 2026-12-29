(function () {
  function run() {
    var issues = [];

    // Shrink each .fit box until its text fits inside the box.
    document.querySelectorAll('.fit').forEach(function (el) {
      var fs = parseFloat(getComputedStyle(el).fontSize) || 16;
      var min = parseFloat(el.dataset.min || '9');
      function fits() {
        var tol = 4 + fs * 0.12; // CJK glyph ascent/descent may exceed tight line boxes
        return el.scrollHeight <= el.clientHeight + tol && el.scrollWidth <= el.clientWidth + 1;
      }
      var guard = 0;
      while (!fits() && fs > min && guard++ < 90) {
        fs = Math.max(min, fs * 0.965);
        el.style.fontSize = fs.toFixed(2) + 'px';
      }
      if (!fits()) issues.push('overflow:' + (el.dataset.slot || el.className));
    });

    // Report anything painted outside the canvas.
    var canvas = document.getElementById('canvas');
    var cb = canvas.getBoundingClientRect();
    canvas.querySelectorAll('*').forEach(function (el) {
      var r = el.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      if (r.left < cb.left - 1 || r.top < cb.top - 1 || r.right > cb.right + 1 || r.bottom > cb.bottom + 1) {
        issues.push('outside:' + (el.dataset.slot || el.className || el.tagName));
      }
    });
    document.querySelectorAll('img').forEach(function (img) {
      if (!(img.complete && img.naturalWidth > 0)) issues.push('image:' + (img.getAttribute('src') || '').split('/').pop());
    });

    window.__issues = issues;
    window.__ready = true;
  }

  // Wait for webfont and images before measuring (with a safety timeout).
  var started = false;
  function start() { if (!started) { started = true; run(); } }
  var waits = [document.fonts ? document.fonts.ready : Promise.resolve()];
  Array.prototype.forEach.call(document.images, function (img) {
    if (img.complete) return;
    waits.push(new Promise(function (resolve) { img.onload = img.onerror = resolve; }));
  });
  Promise.all(waits).then(start);
  setTimeout(start, 4500);
})();
