// A scalar field over a grid, drawn flat: colors (viridis) and contour lines (marching
// squares). Shared by the landscape and race widgets.
//
//   drawField(g, { xs, ys, zs, lo, hi }, { left, top, width, height });
//
// zs[i][j] is the value at (xs[j], ys[i]); null leaves a hole. ys grows upward.

const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];

// t in [0, 1] → [r, g, b].
export function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(t));
  const f = t - i;
  return VIRIDIS[i].map((c, k) => c + (VIRIDIS[i + 1][k] - c) * f);
}

export function drawField(g, { xs, ys, zs, lo, hi }, box, { levels = 14 } = {}) {
  const { left, top, width: pw, height: ph } = box;
  const X = a => left + ((a - xs[0]) / (xs[xs.length - 1] - xs[0])) * pw;
  const Y = b => top + ph - ((b - ys[0]) / (ys[ys.length - 1] - ys[0])) * ph;
  const t = v => (v - lo) / (hi - lo || 1);

  // Colors: one pixel per grid point, stretched with smoothing.
  const img = document.createElement("canvas");
  img.width = xs.length; img.height = ys.length;
  const ic = img.getContext("2d");
  const data = ic.createImageData(xs.length, ys.length);
  for (let i = 0; i < ys.length; i++) {
    for (let j = 0; j < xs.length; j++) {
      const k = ((ys.length - 1 - i) * xs.length + j) * 4;
      const v = zs[i][j];
      const [r, gg, b] = v == null ? [255, 255, 255] : viridis(t(v));
      data.data.set([r, gg, b, 255], k);
    }
  }
  ic.putImageData(data, 0, 0);
  const cw = pw / (xs.length - 1), ch = ph / (ys.length - 1);
  g.save();
  g.beginPath(); g.rect(left, top, pw, ph); g.clip();
  g.imageSmoothingEnabled = true;
  g.drawImage(img, left - cw / 2, top - ch / 2, pw + cw, ph + ch);

  g.strokeStyle = "rgba(255,255,255,0.45)";
  g.lineWidth = 1;
  for (let l = 1; l < levels; l++) {
    const level = lo + ((hi - lo) * l) / levels;
    g.beginPath();
    contour(xs, ys, zs, level, (a1, b1, a2, b2) => { g.moveTo(X(a1), Y(b1)); g.lineTo(X(a2), Y(b2)); });
    g.stroke();
  }
  g.restore();
}

// Calls segment(x1, y1, x2, y2) for each piece of the contour line at `level`.
export function contour(xs, ys, zs, level, segment) {
  for (let i = 0; i < ys.length - 1; i++) {
    for (let j = 0; j < xs.length - 1; j++) {
      const v = [zs[i][j], zs[i][j + 1], zs[i + 1][j + 1], zs[i + 1][j]];
      if (v.some(x => x == null)) continue;
      const c = [[xs[j], ys[i]], [xs[j + 1], ys[i]], [xs[j + 1], ys[i + 1]], [xs[j], ys[i + 1]]];
      const cross = [];
      for (let k = 0; k < 4; k++) {
        const a = v[k], b = v[(k + 1) % 4];
        if ((a < level) !== (b < level)) {
          const f = (level - a) / (b - a);
          const p = c[k], q = c[(k + 1) % 4];
          cross.push([p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f]);
        }
      }
      if (cross.length >= 2) segment(cross[0][0], cross[0][1], cross[1][0], cross[1][1]);
      if (cross.length === 4) segment(cross[2][0], cross[2][1], cross[3][0], cross[3][1]);
    }
  }
}
