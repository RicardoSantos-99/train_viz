// A small 3D renderer on a 2D canvas, with no dependencies: a shaded surface over a grid
// or a cloud of points, lines on top, a floor with axes, drag to orbit, pinch (or
// ctrl/cmd + wheel) to zoom, double-click to reset. Painter's algorithm: cells and points
// are sorted by depth.
//
//   const scene = createScene(canvas, { format: v => v.toFixed(2) });
//   scene.set({ xs, ys, zs, zRange, colors: t => [r, g, b], lines: [...], labels: { x, y, z } });
//   scene.set({ bounds: { x: [lo, hi], y: [lo, hi], z: [lo, hi] }, cube: true, ticks: false,
//               points: [{ p: [x, y, z], color: "#1f77b4" }], labels });

export function createScene(canvas, options = {}) {
  const ctx = canvas.getContext("2d");
  const format = options.format || (v => String(Math.round(v * 100) / 100));
  const zFormat = options.zFormat || format;
  const initial = { yaw: -0.75, pitch: 0.62, zoom: 1 };
  let view = { ...initial };
  let data = null;
  let width = 0, height = 0, pending = false;

  function set(next) {
    data = next;
    redraw();
  }

  function resize(w, h) {
    const dpr = window.devicePixelRatio || 1;
    width = w; height = h;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    redraw();
  }

  function redraw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  }

  // The height of the box (the floor is 2 × 2): flatter for a surface, a cube for points.
  let H = 0.9;

  function bounds() {
    if (data.bounds) return data.bounds;
    const { xs, ys, zRange } = data;
    return { x: [xs[0], xs[xs.length - 1]], y: [ys[0], ys[ys.length - 1]], z: zRange };
  }

  // Data → box coordinates: x and y in [-1, 1], z in [-H/2, H/2].
  function toBox(x, y, z) {
    const { x: [x0, x1], y: [y0, y1], z: [z0, z1] } = bounds();
    return [
      ((x - x0) / (x1 - x0 || 1)) * 2 - 1,
      ((y - y0) / (y1 - y0 || 1)) * 2 - 1,
      ((z - z0) / (z1 - z0 || 1)) * H - H / 2,
    ];
  }

  // Box → screen: turn around the vertical axis (yaw), tilt (pitch), perspective.
  function project([X, Y, Z]) {
    const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
    const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    const x = X * cy - Y * sy;
    const y = X * sy + Y * cy;
    const depth = y * cp - Z * sp;
    const up = Z * cp + y * sp;
    const scale = Math.min(width, height) * 0.36 * view.zoom;
    const persp = 5 / (5 + depth);
    return [width / 2 + x * scale * persp, height / 2 + 0.05 * height - up * scale * persp, depth];
  }

  function draw() {
    ctx.clearRect(0, 0, width, height);
    if (!data) return;
    H = data.cube ? 1.6 : 0.9;
    const floorZ = -H / 2;

    drawFloor(floorZ);
    drawBackAxis();
    if (data.zs) drawSurface();
    if (data.points) drawPoints(data.points);
    drawAxes(floorZ);

    // Lines on top of everything, so a path is never hidden behind a hill.
    for (const line of data.lines || []) drawLine(line);
  }

  function drawPoints(points) {
    const shown = points
      .map(pt => {
        const [x, y, depth] = project(toBox(...pt.p));
        return { x, y, depth, pt };
      })
      .sort((a, b) => b.depth - a.depth);
    for (const { x, y, pt } of shown) dotAt(x, y, pt.r || 3.2, pt.color, "rgba(255,255,255,0.9)", 0.8);
  }

  function drawSurface() {
    const { xs, ys, zs, colors } = data;
    // The surface: one quad per grid cell, far to near.
    const cells = [];
    for (let i = 0; i < ys.length - 1; i++) {
      for (let j = 0; j < xs.length - 1; j++) {
        const z = [zs[i][j], zs[i][j + 1], zs[i + 1][j + 1], zs[i + 1][j]];
        if (z.some(v => v == null)) continue;
        const box = [
          toBox(xs[j], ys[i], z[0]), toBox(xs[j + 1], ys[i], z[1]),
          toBox(xs[j + 1], ys[i + 1], z[2]), toBox(xs[j], ys[i + 1], z[3]),
        ];
        const screen = box.map(project);
        const depth = (screen[0][2] + screen[1][2] + screen[2][2] + screen[3][2]) / 4;
        cells.push({ box, screen, depth, t: (z[0] + z[1] + z[2] + z[3]) / 4 });
      }
    }
    cells.sort((a, b) => b.depth - a.depth);

    const light = normalize([-0.45, -0.55, 0.7]);
    const [z0, z1] = data.zRange;
    for (const c of cells) {
      const n = normalize(cross(sub(c.box[1], c.box[0]), sub(c.box[3], c.box[0])));
      const shade = 0.6 + 0.4 * Math.abs(dot(n, light));
      const [r, g, b] = colors((c.t - z0) / (z1 - z0 || 1));
      ctx.beginPath();
      c.screen.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = `rgb(${r * shade},${g * shade},${b * shade})`;
      ctx.fill();
      ctx.strokeStyle = `rgb(${r * shade * 0.86},${g * shade * 0.86},${b * shade * 0.86})`;
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }
  }

  function drawFloor(floorZ) {
    ctx.strokeStyle = "#e5e7eb";
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const t = -1 + k / 2;
      segment([t, -1, floorZ], [t, 1, floorZ]);
      segment([-1, t, floorZ], [1, t, floorZ]);
    }
  }

  function drawAxes(floorZ) {
    const { labels = {} } = data;
    const { x: [x0, x1], y: [y0, y1], z: zRange } = bounds();
    const ticks = data.ticks !== false;
    ctx.fillStyle = "#6b7280";
    ctx.font = "11px Inter, system-ui, sans-serif";

    // The x ticks on whichever edge of the floor is closer to the viewer, likewise y.
    const nearY = project([0, -1, floorZ])[2] < project([0, 1, floorZ])[2] ? -1 : 1;
    const nearX = project([-1, 0, floorZ])[2] < project([1, 0, floorZ])[2] ? -1 : 1;
    for (let k = 0; ticks && k <= 4; k++) {
      const t = -1 + k / 2;
      text(format(x0 + ((x1 - x0) * k) / 4), [t, nearY * 1.12, floorZ]);
      text(format(y0 + ((y1 - y0) * k) / 4), [nearX * 1.12, t, floorZ]);
    }
    ctx.fillStyle = "#374151";
    ctx.font = "600 11px Inter, system-ui, sans-serif";
    const gap = ticks ? 1.32 : 1.14;
    if (labels.x) text(labels.x, [0, nearY * gap, floorZ]);
    if (labels.y) text(labels.y, [nearX * gap, 0, floorZ]);

    // The ticks of the vertical axis, at the back corner.
    const corner = backCorner(floorZ);
    ctx.fillStyle = "#6b7280";
    ctx.font = "11px Inter, system-ui, sans-serif";
    for (let k = 0; ticks && k <= 2; k++) {
      const z = zRange[0] + ((zRange[1] - zRange[0]) * k) / 2;
      text(zFormat(z), [corner[0] * 1.1, corner[1] * 1.1, -H / 2 + (H * k) / 2], "right");
    }
    if (labels.z) {
      ctx.fillStyle = "#374151";
      ctx.font = "600 11px Inter, system-ui, sans-serif";
      text(labels.z, [corner[0], corner[1], H / 2 + 0.25]);
    }
  }

  // The corner of the floor farthest from the viewer.
  function backCorner(floorZ) {
    const nearY = project([0, -1, floorZ])[2] < project([0, 1, floorZ])[2] ? -1 : 1;
    const nearX = project([-1, 0, floorZ])[2] < project([1, 0, floorZ])[2] ? -1 : 1;
    return [-nearX, -nearY];
  }

  // Behind the surface, as it is at the back.
  function drawBackAxis() {
    const corner = backCorner(-H / 2);
    ctx.strokeStyle = "#9ca3af";
    ctx.lineWidth = 1;
    segment([corner[0], corner[1], -H / 2], [corner[0], corner[1], H / 2]);
  }

  function drawLine({ points, color, width = 2.5 }) {
    if (!points.length) return;
    const screen = points.map(([x, y, z]) => project(toBox(x, y, z)));
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    for (const [style, w] of [["white", width + 3], [color, width]]) {
      ctx.strokeStyle = style;
      ctx.lineWidth = w;
      ctx.beginPath();
      screen.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
    }
    for (const [x, y] of screen.slice(1, -1)) dotAt(x, y, 2.4, color, "white", 1);
    const [sx, sy] = screen[0];
    dotAt(sx, sy, 4.5, "white", color, 2.2);
    const [ex, ey] = screen[screen.length - 1];
    dotAt(ex, ey, 6, color, "white", 2);
  }

  function dotAt(x, y, r, fill, stroke, lw) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.stroke();
  }

  function segment(a, b) {
    const [ax, ay] = project(a), [bx, by] = project(b);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }

  function text(s, at, align = "center") {
    const [x, y] = project(at);
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    // A white outline keeps labels readable over the surface.
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.strokeText(s, x, y);
    ctx.fillText(s, x, y);
  }

  // Orbit and zoom.
  let drag = null;
  canvas.style.cursor = "grab";
  canvas.style.touchAction = "none";
  canvas.addEventListener("pointerdown", e => {
    drag = { x: e.clientX, y: e.clientY, yaw: view.yaw, pitch: view.pitch };
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = "grabbing";
  });
  canvas.addEventListener("pointermove", e => {
    if (!drag) return;
    view.yaw = drag.yaw + (e.clientX - drag.x) * 0.008;
    view.pitch = Math.max(0.05, Math.min(1.5, drag.pitch + (e.clientY - drag.y) * 0.008));
    redraw();
  });
  const end = () => { drag = null; canvas.style.cursor = "grab"; };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  // Only pinch (which browsers send as ctrl + wheel) or ctrl/cmd + wheel zooms: a plain
  // wheel keeps scrolling the notebook.
  canvas.addEventListener("wheel", e => {
    if (!(e.ctrlKey || e.metaKey)) return;
    e.preventDefault();
    view.zoom = Math.max(0.5, Math.min(3, view.zoom * Math.exp(-e.deltaY * 0.01)));
    redraw();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => { view = { ...initial }; redraw(); });

  return { set, resize, redraw };
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function normalize(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
}
