// Small images in the browser, with no dependency: the inputs of the examples (as
// encoded by TrainViz.Image), conv filters and feature maps. Shared by the conv,
// examples, embeddings and confusion widgets.
//
//   const images = createImages(data.images);   // %{w, h, c, data: [base64]}
//   images.canvas(i, 3)                         // example i, each pixel 3×3 CSS pixels
//   images.draw(g, i, x, y, size)               // into a 2D context, fit in size×size

export function bytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

// Signed bytes (Nx :s8).
export function signedBytes(b64) {
  const u = bytes(b64);
  return new Int8Array(u.buffer, u.byteOffset, u.length);
}

// t in [-1, 1] → [r, g, b]: blue for negative, white at 0, red for positive.
export function diverging(t) {
  t = Math.max(-1, Math.min(1, t));
  const a = Math.abs(t);
  const end = t < 0 ? [37, 99, 235] : [220, 38, 38];
  return end.map(c => Math.round(255 + (c - 255) * Math.pow(a, 0.8)));
}

// t in [0, 1] → [r, g, b]: black to white through a warm ramp (inferno-like), for maps
// that are never negative.
const RAMP = [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]];
export function heat(t) {
  t = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(t));
  const f = t - i;
  return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f));
}

// A canvas of w×h pixels, color(x, y) → [r, g, b], shown at `scale` CSS pixels a pixel
// with sharp edges.
export function pixelCanvas(w, h, color, scale = 1) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  const img = g.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, gg, b] = color(x, y);
      img.data.set([r, gg, b, 255], (y * w + x) * 4);
    }
  }
  g.putImageData(img, 0, 0);
  c.style.width = `${w * scale}px`;
  c.style.height = `${h * scale}px`;
  c.style.imageRendering = "pixelated";
  return c;
}

// Draws a canvas from pixelCanvas into a context, fit in a box, sharp.
export function drawPixels(g, canvas, x, y, width, height) {
  g.save();
  g.imageSmoothingEnabled = false;
  g.drawImage(canvas, x, y, width, height);
  g.restore();
}

// The inputs of the examples. `spec` is null when the inputs are not images.
export function createImages(spec) {
  if (!spec) return null;
  const { w, h, c } = spec;
  const cache = new Map();

  function canvas(i) {
    if (!cache.has(i)) {
      const px = bytes(spec.data[i]);
      cache.set(i, pixelCanvas(w, h, (x, y) => {
        const k = (y * w + x) * c;
        return c === 3 ? [px[k], px[k + 1], px[k + 2]] : [px[k], px[k], px[k]];
      }));
    }
    return cache.get(i);
  }

  return {
    w, h, c,
    count: spec.data.length,
    // A new element each time (one canvas element can only be in one place).
    element(i, scale = 2) {
      const src = canvas(i);
      const el = document.createElement("canvas");
      el.width = w; el.height = h;
      el.getContext("2d").drawImage(src, 0, 0);
      el.style.width = `${w * scale}px`;
      el.style.height = `${h * scale}px`;
      el.style.imageRendering = "pixelated";
      return el;
    },
    // Fits example i in a size×size box at (x, y), keeping its proportions.
    draw(g, i, x, y, size) {
      const k = size / Math.max(w, h);
      drawPixels(g, canvas(i), x + (size - w * k) / 2, y + (size - h * k) / 2, w * k, h * k);
    },
    // A data URL, for <img> in HTML strings (tooltips, table cells).
    url(i) {
      return canvas(i).toDataURL();
    },
  };
}
