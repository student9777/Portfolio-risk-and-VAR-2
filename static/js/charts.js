/* Driftline chart engine: dependency-free canvas charts with crosshair tooltips.
   spec = { x:[labels], xv?:[numeric positions], layers:[...], vlines?, hlines?, yFmt, xFmt, tip(i) -> html, height } */
(function () {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const nice = (min, max, n = 5) => {
    const span = max - min || Math.abs(max) || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const f = step0 / mag, step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
    const ticks = []; for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(+v.toFixed(10));
    return ticks;
  };
  const compact = (v) => { const a = Math.abs(v); return a >= 1e9 ? (v / 1e9).toFixed(1) + 'B' : a >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : a >= 1e3 ? (v / 1e3).toFixed(a >= 1e4 ? 0 : 1) + 'K' : String(+v.toFixed(2)); };

  class Plot {
    constructor(el) {
      this.el = el; el.classList.add('plot'); el.innerHTML = '';
      this.cv = document.createElement('canvas'); this.tt = document.createElement('div'); this.tt.className = 'tt hidden';
      el.append(this.cv, this.tt); this.ctx = this.cv.getContext('2d'); this.hover = null;
      const mv = (e) => { const r = this.cv.getBoundingClientRect(), t = e.touches ? e.touches[0] : e; this.onMove(t.clientX - r.left, t.clientY - r.top); };
      this.cv.addEventListener('mousemove', mv); this.cv.addEventListener('touchstart', mv, { passive: true }); this.cv.addEventListener('touchmove', mv, { passive: true });
      this.cv.addEventListener('mouseleave', () => { this.hover = null; this.tt.classList.add('hidden'); this.draw(); });
      new ResizeObserver(() => this.draw()).observe(el);
    }
    set(spec) { this.spec = spec; this.hover = null; this.draw(); return this; }
    xpos(i) { return this.spec.xv ? this.spec.xv[i] : i; }
    layout() {
      const s = this.spec, w = this.el.clientWidth, h = s.height || this.el.clientHeight || 320;
      const L = { w, h, l: 8, r: 62, t: 10, b: 24 }; L.pw = w - L.l - L.r; L.ph = h - L.t - L.b;
      const n = s.x.length, xs = s.xv || s.x.map((_, i) => i);
      L.x0 = s.xmin != null ? s.xmin : Math.min(...xs); L.x1 = s.xmax != null ? s.xmax : Math.max(...xs); if (L.x1 === L.x0) L.x1 = L.x0 + 1;
      let lo = Infinity, hi = -Infinity;
      for (const ly of s.layers) {
        if (ly.axis === 'vol') continue;
        const arrs = ly.type === 'candle' ? [ly.h, ly.l] : ly.type === 'band' ? [ly.lo, ly.hi] : ly.type === 'paths' ? ly.rows : ly.type === 'hist' ? [ly.counts, [0]] : [ly.y];
        for (const a of arrs) for (const v of a) if (v != null && isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
      }
      for (const hl of s.hlines || []) { if (hl.y < lo) lo = hl.y; if (hl.y > hi) hi = hl.y; }
      if (!isFinite(lo)) { lo = 0; hi = 1; }
      if (s.yzero) lo = Math.min(lo, 0);
      const pad = (hi - lo) * 0.06 || 1; L.y0 = s.yzero && lo === 0 ? 0 : lo - pad; L.y1 = hi + pad;
      L.vh = s.volume ? 0.78 : 1;
      return L;
    }
    draw() {
      if (!this.spec || !this.el.clientWidth) return;
      const s = this.spec, L = this.L = this.layout(), dpr = window.devicePixelRatio || 1, c = this.ctx;
      this.cv.width = L.w * dpr; this.cv.height = L.h * dpr; this.cv.style.width = L.w + 'px'; this.cv.style.height = L.h + 'px';
      c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, L.w, L.h); c.font = '11px ' + css('--font'); c.textBaseline = 'middle';
      const X = (v) => L.l + (v - L.x0) / (L.x1 - L.x0) * L.pw, Y = (v) => L.t + (1 - (v - L.y0) / (L.y1 - L.y0)) * L.ph * L.vh;
      this.X = X; this.Y = Y;
      const grid = css('--grid'), muted = css('--muted');
      c.strokeStyle = grid; c.fillStyle = muted; c.lineWidth = 1; c.textAlign = 'left';
      for (const t of nice(L.y0, L.y1, Math.max(3, Math.floor(L.ph / 56)))) { const y = Math.round(Y(t)) + .5; if (y < L.t - 1 || y > L.t + L.ph * L.vh + 1) continue; c.beginPath(); c.moveTo(L.l, y); c.lineTo(L.l + L.pw, y); c.stroke(); c.fillText((s.yFmt || compact)(t), L.l + L.pw + 6, y); }
      // x axis labels
      c.textAlign = 'center'; const nl = Math.max(2, Math.floor(L.pw / 96)), xs = s.xv || s.x.map((_, i) => i);
      for (let k = 0; k < nl; k++) { const i = Math.round(k / (nl - 1) * (s.x.length - 1)); const lab = s.xFmt ? s.xFmt(s.x[i], i) : s.x[i]; c.textAlign = k === 0 ? 'left' : k === nl - 1 ? 'right' : 'center'; c.fillText(lab, X(xs[i]), L.h - 10); }
      c.save(); c.beginPath(); c.rect(L.l, L.t - 2, L.pw, L.ph + 4); c.clip();
      for (const ly of s.layers) this.layer(ly, X, Y, xs);
      for (const hl of s.hlines || []) { c.strokeStyle = hl.color || muted; c.setLineDash([5, 4]); c.beginPath(); c.moveTo(L.l, Y(hl.y)); c.lineTo(L.l + L.pw, Y(hl.y)); c.stroke(); c.setLineDash([]); }
      for (const vl of s.vlines || []) { const x = X(vl.x); c.strokeStyle = vl.color || muted; c.setLineDash(vl.solid ? [] : [5, 4]); c.beginPath(); c.moveTo(x, L.t); c.lineTo(x, L.t + L.ph); c.stroke(); c.setLineDash([]); }
      c.restore();
      c.textAlign = 'left';
      for (const hl of s.hlines || []) if (hl.label) { c.fillStyle = hl.color || muted; c.fillText(hl.label, L.l + 4, Y(hl.y) - 8); }
      for (const vl of s.vlines || []) if (vl.label) { c.fillStyle = vl.color || muted; c.textAlign = vl.right ? 'right' : 'left'; c.fillText(vl.label, X(vl.x) + (vl.right ? -4 : 4), L.t + 8 + (vl.row || 0) * 14); }
      if (this.hover != null) {
        const i = this.hover, x = X(xs[i]); c.strokeStyle = muted; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x, L.t); c.lineTo(x, L.t + L.ph); c.stroke(); c.setLineDash([]);
        for (const ly of s.layers) if (ly.dot && ly.y && ly.y[i - (ly.start || 0)] != null) { c.fillStyle = ly.color; c.beginPath(); c.arc(x, Y(ly.y[i - (ly.start || 0)]), 3.5, 0, 7); c.fill(); }
      }
    }
    layer(ly, X, Y, xs) {
      const c = this.ctx, L = this.L, st = ly.start || 0; c.globalAlpha = ly.alpha == null ? 1 : ly.alpha;
      const pts = (arr) => arr.map((v, k) => [X(xs[st + k]), v]);
      if (ly.type === 'line' || ly.type === 'area') {
        const p = pts(ly.y).filter((q) => q[1] != null); if (!p.length) { c.globalAlpha = 1; return; }
        c.beginPath(); p.forEach((q, k) => k ? c.lineTo(q[0], Y(q[1])) : c.moveTo(q[0], Y(q[1])));
        c.strokeStyle = ly.color; c.lineWidth = ly.width || 1.6; c.setLineDash(ly.dash || []); c.lineJoin = 'round'; c.stroke(); c.setLineDash([]);
        if (ly.type === 'area') { const by = ly.base != null ? Y(ly.base) : L.t + L.ph * L.vh, g = c.createLinearGradient(0, L.t, 0, L.t + L.ph * L.vh); g.addColorStop(0, ly.color + '38'); g.addColorStop(1, ly.color + '00'); c.lineTo(p[p.length - 1][0], by); c.lineTo(p[0][0], by); c.closePath(); c.fillStyle = g; c.globalAlpha = 1; c.fill(); }
      } else if (ly.type === 'band') {
        const a = pts(ly.hi), b = pts(ly.lo); c.beginPath(); a.forEach((q, k) => k ? c.lineTo(q[0], Y(q[1])) : c.moveTo(q[0], Y(q[1]))); for (let k = b.length - 1; k >= 0; k--) c.lineTo(b[k][0], Y(b[k][1])); c.closePath(); c.fillStyle = ly.color; c.fill();
      } else if (ly.type === 'paths') {
        c.strokeStyle = ly.color; c.lineWidth = 1; for (const row of ly.rows) { c.beginPath(); row.forEach((v, k) => k ? c.lineTo(X(xs[st + k]), Y(v)) : c.moveTo(X(xs[st + k]), Y(v))); c.stroke(); }
      } else if (ly.type === 'candle') {
        const n = ly.c.length, bw = Math.max(1, Math.min(10, L.pw / n * 0.7));
        for (let k = 0; k < n; k++) { if (ly.o[k] == null || ly.h[k] == null) continue; const x = X(xs[st + k]), up = ly.c[k] >= ly.o[k]; c.strokeStyle = c.fillStyle = up ? css('--up') : css('--down'); c.lineWidth = 1; c.beginPath(); c.moveTo(x, Y(ly.h[k])); c.lineTo(x, Y(ly.l[k])); c.stroke(); const y1 = Y(Math.max(ly.o[k], ly.c[k])), y2 = Y(Math.min(ly.o[k], ly.c[k])); c.fillRect(x - bw / 2, y1, bw, Math.max(1, y2 - y1)); }
      } else if (ly.type === 'bars') {
        const vmax = Math.max(...ly.y.filter((v) => v != null), 1), hgt = L.ph * 0.17, bw = Math.max(1, L.pw / ly.y.length * 0.7);
        ly.y.forEach((v, k) => { if (v == null) return; c.fillStyle = ly.color; c.fillRect(X(xs[st + k]) - bw / 2, L.t + L.ph - v / vmax * hgt, bw, v / vmax * hgt); });
      } else if (ly.type === 'hist') {
        const e = ly.edges; ly.counts.forEach((v, k) => { const x0 = X(e[k]), x1 = X(e[k + 1]), colr = typeof ly.color === 'function' ? ly.color(k) : ly.color; c.fillStyle = colr; c.fillRect(x0 + .5, Y(v), Math.max(1, x1 - x0 - 1), Y(0) - Y(v)); });
      }
      c.globalAlpha = 1;
    }
    onMove(mx, my) {
      const s = this.spec, L = this.L; if (!s || !s.tip) return;
      const xs = s.xv || s.x.map((_, i) => i), xv = L.x0 + (mx - L.l) / L.pw * (L.x1 - L.x0);
      let best = 0, bd = Infinity; for (let i = 0; i < xs.length; i++) { const d = Math.abs(xs[i] - xv); if (d < bd) { bd = d; best = i; } }
      if (mx < L.l || mx > L.l + L.pw) return; this.hover = best; this.draw();
      const html = s.tip(best); if (!html) { this.tt.classList.add('hidden'); return; }
      this.tt.innerHTML = html; this.tt.classList.remove('hidden');
      const tw = this.tt.offsetWidth, x = this.X(xs[best]); this.tt.style.left = Math.max(4, Math.min(L.w - tw - 4, x + 14 > L.w - tw ? x - tw - 14 : x + 14)) + 'px'; this.tt.style.top = '8px';
    }
  }
  window.Plot = Plot; window.fmtCompact = compact;
})();
