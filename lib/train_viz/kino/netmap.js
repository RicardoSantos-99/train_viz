// The map view of TrainViz.Kino.Graph: one block per layer of any Axon model, top to
// bottom, grouped by the dots in the names (encoder.blocks.0...), groups collapsed until
// opened. Layers are colored by a number of each epoch: how much they moved, their
// gradient norm, their weight norm.
import { esc, num, compact, sequential, sequentialCss, INK, INK2, INK3, ACCENT, FONT_FAMILY, ICON, tooltip, scaleKey, widthOf, niceTicks } from "./ui.js";

const NS = "http://www.w3.org/2000/svg";
const NODE_W = 196, NODE_H = 52, PILL_H = 30, GROUP_H = 56, DUMMY_W = 14, GAP_X = 24, GAP_Y = 28;
const HEAD = 30, PAD = 14, MARGIN = 18; // an open group's header and padding, the map's margin
const TOP = "⊤", BOTTOM = "⊥";          // where connections enter and leave an open group
const EDGE = "#b4b4bc";
const VISIBLE = 26; // levels of groups open, outermost first, while the map stays under this many blocks
const CHUNK = 12;   // flat models past VISIBLE blocks are cut into sections of this many

const METRICS = {
  update: { label: "update size", long: "how far the layer moved since the epoch before, relative to its weights (‖Δw‖ / ‖w‖)", log: true },
  grad: { label: "gradient norm", long: "the norm of the loss gradient of the layer's parameters", log: true },
  norm: { label: "weight norm", long: "the norm of all the layer's parameters", log: true },
  std: { label: "weight spread", long: "the standard deviation of the layer's weights", log: true },
  size: { label: "parameters", long: "how many parameters the layer holds", log: true },
  none: { label: "nothing", long: "", log: false },
};

const el = (tag, attrs = {}) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};

const shapeText = s => {
  if (!s) return "";
  if (Array.isArray(s) && s.length && Array.isArray(s[0])) return s.map(shapeText).join(", ");
  if (!Array.isArray(s)) return typeof s === "object" ? Object.values(s).map(shapeText).join(", ") : "";
  const dims = s.slice(1).map(d => (d === null ? "?" : String(d)));
  return dims.length ? dims.join("×") : "scalar";
};

const opText = ops => ops.join(" · ");

export class NetMap {
  constructor(host, map, { stats }) {
    this.host = host;
    this.nodes = map.nodes;
    this.total = map.size;
    this.stats = stats;          // () => [{epoch, layers}]
    this.at = -1;                // index in stats
    this.metric = null;          // chosen by the user, else automatic
    this.selected = null;
    this.zoom = null;
    this.byId = new Map(this.nodes.map((n, i) => [n.id, { ...n, index: i }]));
    this.buildTree();

    host.innerHTML = `
      <div class="tv-bar nm-bar">
        <label>color by <select class="nm-metric"></select></label>
        <input type="search" class="nm-search" placeholder="Find a layer" spellcheck="false">
        <span class="tv-spacer"></span>
        <button class="nm-expand" title="Open every group">Expand all</button>
        <button class="nm-collapse" title="Close every group">Collapse</button>
        <span class="tv-seg nm-zoom"><button class="icon nm-out" title="Zoom out">${ICON.minus}</button><button class="nm-fit" title="Fit the width">Fit</button><button class="icon nm-in" title="Zoom in">${ICON.plus}</button></span>
      </div>
      <div class="nm-body">
        <div class="nm-scroll"><svg class="nm-svg"></svg></div>
        <div class="nm-panel"></div>
      </div>
      <div class="nm-foot">
        <div class="tv-key nm-key"></div>
        <div class="tv-caption nm-caption"></div>
      </div>`;
    const $ = s => host.querySelector(s);
    this.$ = $;
    this.svg = $(".nm-svg");
    this.scroll = $(".nm-scroll");
    this.tip = tooltip($(".nm-body"));

    $(".nm-metric").onchange = e => { this.metric = e.target.value; this.paint(); };
    $(".nm-expand").onclick = () => { for (const g of this.groups.values()) g.open = true; this.relayout(); };
    $(".nm-collapse").onclick = () => { for (const g of this.groups.values()) g.open = false; this.relayout(); };
    $(".nm-in").onclick = () => this.setZoom(this.zoom * 1.25);
    $(".nm-out").onclick = () => this.setZoom(this.zoom / 1.25);
    $(".nm-fit").onclick = () => this.setZoom(this.fitZoom());
    this.scroll.addEventListener("wheel", e => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      this.setZoom(this.zoom * Math.exp(-e.deltaY * 0.0025));
    }, { passive: false });
    const search = $(".nm-search");
    search.addEventListener("input", () => this.paint());
    search.addEventListener("keydown", e => { if (e.key === "Enter") this.find(search.value); if (e.key === "Escape") { search.value = ""; this.paint(); } });

    this.relayout();
  }

  // ---------- groups ----------

  // A group per dotted prefix of the names; chains of single groups merge, groups of one
  // layer dissolve. Flat names past VISIBLE layers are cut into consecutive sections.
  buildTree() {
    const root = { id: "", label: "", children: [], leaves: [], open: true, parent: null };
    const groups = new Map([["", root]]);
    const dotted = this.nodes.some(n => n.name.includes("."));
    if (dotted) {
      for (const n of this.nodes) {
        const parts = n.name.split(".");
        let parent = root;
        for (let k = 1; k < parts.length; k++) {
          const id = parts.slice(0, k).join(".");
          if (!groups.has(id)) {
            const g = { id, label: id, children: [], leaves: [], open: false, parent };
            groups.set(id, g);
            parent.children.push(g);
          }
          parent = groups.get(id);
        }
        parent.leaves.push(n.id);
      }
    } else if (this.nodes.length > VISIBLE) {
      for (let i = 0; i < this.nodes.length; i += CHUNK) {
        const part = this.nodes.slice(i, i + CHUNK);
        const id = `§${i}`;
        const g = { id, label: `${part[0].name} … ${part[part.length - 1].name}`, children: [], leaves: part.map(n => n.id), open: false, parent: root, section: true };
        groups.set(id, g);
        root.children.push(g);
      }
    } else root.leaves = this.nodes.map(n => n.id);

    // Merge a group into its only child group; dissolve a group holding one layer.
    const simplify = g => {
      g.children.forEach(simplify);
      g.children = g.children.flatMap(c => {
        if (c.children.length === 1 && c.leaves.length === 0) {
          const only = c.children[0];
          only.parent = g;
          groups.delete(c.id);
          return [only];
        }
        if (c.children.length === 0 && c.leaves.length === 1) {
          g.leaves.push(c.leaves[0]);
          groups.delete(c.id);
          return [];
        }
        return [c];
      });
    };
    simplify(root);
    groups.delete("");
    this.root = root;
    this.groups = groups;
    // Each layer's chain of groups, outermost first.
    this.ancestry = new Map();
    const walk = (g, chain) => {
      for (const l of g.leaves) this.ancestry.set(l, chain);
      for (const c of g.children) walk(c, [...chain, c]);
    };
    walk(root, []);
    for (const g of groups.values()) g.members = this.members(g);

    // Open whole levels of groups, outermost first, while the map stays small: every
    // block of a level looks the same, open or closed.
    let level = [...root.children];
    let visible = root.leaves.length + level.length;
    while (level.length) {
      const added = level.reduce((s, g) => s + g.children.length + g.leaves.length - 1, 0);
      if (visible + added > VISIBLE) break;
      level.forEach(g => (g.open = true));
      visible += added;
      level = level.flatMap(g => g.children);
    }
  }

  members(g) {
    const out = [...g.leaves];
    for (const c of g.children) out.push(...this.members(c));
    return out;
  }

  // ---------- layout ----------

  // The map is laid out from the inside out: an open group is laid out in its own box,
  // which is then one block among the others of the group around it. Connections from
  // outside a group come in through one point at the top of its box and leave through one
  // at the bottom, so a group reads like a layer that can be opened.
  relayout() {
    this.laid = this.layoutGroup(this.root);
    this.size = { w: this.laid.w + 2 * MARGIN, h: this.laid.h + 2 * MARGIN };
    if (this.zoom === null) this.zoom = this.fitZoom();
    // The buttons say what they would change: nothing to open, nothing to close.
    const groups = [...this.groups.values()];
    const expand = this.host.querySelector(".nm-expand"), collapse = this.host.querySelector(".nm-collapse");
    if (expand) { expand.disabled = !groups.some(g => !g.open); expand.title = groups.length ? "Open every group" : "This model has no groups of layers"; }
    if (collapse) { collapse.disabled = !groups.some(g => g.open); collapse.title = groups.length ? "Close every group" : "This model has no groups of layers"; }
    this.render();
  }

  leaf(n) {
    const kind = n.op === "input" ? "input" : n.size > 0 ? "layer" : "op";
    const text = kind === "input" ? `${n.name} · ${shapeText(n.shape)}` : `${opText(n.ops)}  →  ${shapeText(n.shape)}`;
    const w = kind === "layer" ? NODE_W : Math.max(90, Math.min(NODE_W + 20, 26 + 6.4 * text.length));
    return { id: n.id, kind, node: n, w, h: kind === "layer" ? NODE_H : PILL_H, members: [n.id] };
  }

  layoutGroup(g) {
    const isRoot = g === this.root;
    const items = [];
    for (const c of g.children) {
      if (c.open) items.push(this.layoutGroup(c));
      else items.push({ id: `g:${c.id}`, kind: "group", group: c, members: c.members, w: NODE_W + 8, h: GROUP_H, size: c.members.reduce((s, id) => s + (this.byId.get(id).size || 0), 0) });
    }
    for (const l of g.leaves) items.push(this.leaf(this.byId.get(l)));
    const first = it => Math.min(...it.members.map(m => this.byId.get(m).index));
    items.sort((a, b) => first(a) - first(b));
    const holder = new Map();
    items.forEach(it => it.members.forEach(m => holder.set(m, it.id)));

    const edges = new Map();
    const add = (a, b) => edges.set(`${a}>${b}`, [a, b]);
    for (const n of this.nodes) {
      const hn = holder.get(n.id);
      for (const p of n.parents) {
        const hp = holder.get(p);
        if (hn && hp) { if (hp !== hn) add(hp, hn); }
        else if (hn && !isRoot) add(TOP, hn);
        else if (hp && !isRoot) add(hp, BOTTOM);
      }
    }
    const list = [...edges.values()];
    const all = [...items];
    if (list.some(([a]) => a === TOP)) all.unshift({ id: TOP, kind: "port", w: 0, h: 0, members: [] });
    if (list.some(([, b]) => b === BOTTOM)) all.push({ id: BOTTOM, kind: "port", w: 0, h: 0, members: [] });
    const lay = sugiyama(all, list, isRoot ? 0 : HEAD, isRoot ? 0 : PAD);
    if (isRoot) return { ...lay, items: all };
    const w = Math.max(lay.w + 2 * PAD, 150);
    const shift = (w - lay.w) / 2;
    for (const it of all) it.x += shift;
    lay.dummies.forEach(d => (d.x += shift));
    return {
      id: `g:${g.id}`, kind: "open", group: g, members: g.members, items: all, paths: lay.paths, dummies: lay.dummies, w, h: lay.h,
      size: g.members.reduce((s, id) => s + (this.byId.get(id).size || 0), 0),
      top: all.find(i => i.id === TOP), bottom: all.find(i => i.id === BOTTOM),
    };
  }

  fitZoom() {
    const avail = Math.max(240, this.scroll.clientWidth || widthOf(this.host, 320, 1100) - 300);
    return Math.max(0.35, Math.min(1, (avail - 8) / this.size.w));
  }

  setZoom(z) {
    const old = this.zoom;
    this.zoom = Math.max(0.25, Math.min(2, z));
    const s = this.scroll;
    const cx = (s.scrollLeft + s.clientWidth / 2) / old, cy = (s.scrollTop + s.clientHeight / 2) / old;
    this.sizeSvg();
    s.scrollLeft = cx * this.zoom - s.clientWidth / 2;
    s.scrollTop = cy * this.zoom - s.clientHeight / 2;
  }

  sizeSvg() {
    const { w, h } = this.size;
    this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    this.svg.style.width = `${Math.round(w * this.zoom)}px`;
    this.svg.style.height = `${Math.round(h * this.zoom)}px`;
    this.scroll.style.height = `${Math.min(620, Math.max(200, Math.round(h * this.zoom) + 4))}px`;
  }

  // ---------- drawing ----------

  render() {
    const svg = this.svg;
    svg.innerHTML = "";
    this.sizeSvg();
    const defs = el("defs");
    const arrow = el("marker", { id: "nm-arrow", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse", markerUnits: "userSpaceOnUse" });
    arrow.append(el("path", { d: "M1,1 L7,4 L1,7", fill: "none", stroke: "context-stroke", "stroke-width": 1.4, "stroke-linecap": "round", "stroke-linejoin": "round" }));
    defs.append(arrow);
    svg.append(defs);
    this.edgeEls = [];
    this.blockEls = new Map();
    this.abs = new Map();
    this.drawLayout(this.laid, MARGIN, MARGIN, svg, 0);
    this.paint();
  }

  // Draws the blocks and connections of one level at (ox, oy), then the open groups' own.
  drawLayout(lay, ox, oy, parent, depth) {
    const layer = el("g", { transform: `translate(${ox},${oy})` });
    parent.append(layer);
    const byId = new Map(lay.items.map(i => [i.id, i]));
    const dummies = lay.dummies;
    const at = id => byId.get(id) || dummies.get(id);

    // Open groups: their box and header under everything else.
    for (const it of lay.items) {
      if (it.kind !== "open") continue;
      const x0 = it.x - it.w / 2, y0 = it.y - it.h / 2;
      const box = el("g", { class: "nm-open" });
      box.append(el("rect", { x: x0, y: y0, width: it.w, height: it.h, rx: 12, fill: depth % 2 ? "rgba(255,255,255,0.75)" : "rgba(37,125,224,0.035)", stroke: "#d9e3ef" }));
      const head = el("g", { class: "nm-head", tabindex: 0 });
      const chev = el("path", { d: `M${x0 + 11},${y0 + 10} l3.5,3.5 l3.5,-3.5`, class: "nm-chevron" });
      const label = el("text", { x: x0 + 24, y: y0 + 16, class: "nm-grouplabel" });
      label.textContent = clip(short(it.group.label, it.group.parent), Math.max(8, Math.floor((it.w - 90) / 6.5)));
      const count = el("text", { x: x0 + it.w - 11, y: y0 + 16, class: "nm-groupsize", "text-anchor": "end" });
      count.textContent = compact(it.size);
      const hit = el("rect", { x: x0, y: y0, width: it.w, height: HEAD - 4, fill: "transparent" });
      const title = el("title");
      title.textContent = `${it.group.label}: click to close`;
      head.append(hit, chev, label, count, title);
      head.addEventListener("click", () => { it.group.open = false; this.relayout(); });
      head.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); it.group.open = false; this.relayout(); } });
      box.append(head);
      layer.append(box);
    }

    // Connections of this level.
    const gEdges = el("g", { class: "nm-edges" });
    layer.append(gEdges);
    // Several connections out of (or into) one block leave (or reach) it side by side,
    // in the order of where they go, instead of all from its middle.
    const outs = new Map(), ins = new Map();
    for (const path of lay.paths) {
      const from = path[0], to = path[path.length - 1];
      if (!outs.has(from)) outs.set(from, []);
      if (!ins.has(to)) ins.set(to, []);
      outs.get(from).push({ path, key: at(path[1]).x });
      ins.get(to).push({ path, key: at(path[path.length - 2]).x });
    }
    const offset = new Map();
    const spread = (groups, side) => {
      for (const [id, list] of groups) {
        const n = at(id);
        if (list.length < 2 || n.kind === "port" || n.kind === "open") continue;
        const step = Math.min(16, (n.w - 28) / (list.length - 1));
        list.sort((p, q) => p.key - q.key).forEach((e, i) => offset.set(`${side}${lay.paths.indexOf(e.path)}`, (i - (list.length - 1) / 2) * step));
      }
    };
    spread(outs, "o");
    spread(ins, "i");
    lay.paths.forEach((path, i) => {
      const a = at(path[0]), b = at(path[path.length - 1]);
      const dx = offset.get(`o${i}`) || 0, ex = offset.get(`i${i}`) || 0;
      const start = a.kind === "port" ? [a.x, a.y] : a.kind === "open" ? [a.x - a.w / 2 + a.bottom.x, a.y - a.h / 2 + a.bottom.y] : [a.x + dx, a.y + a.h / 2];
      const into = b.kind === "open" || b.kind === "port";
      const end = b.kind === "port" ? [b.x, b.y] : b.kind === "open" ? [b.x - b.w / 2 + b.top.x, b.y - b.h / 2] : [b.x + ex, b.y - b.h / 2 - 1.5];
      const pts = [start, ...path.slice(1, -1).map(id => [at(id).x, at(id).y]), end];
      let d = `M${pts[0][0]},${pts[0][1]}`;
      for (let i = 1; i < pts.length; i++) {
        const [px, py] = pts[i - 1], [x, y] = pts[i];
        const my = (py + y) / 2;
        d += ` C${px},${my} ${x},${my} ${x},${y}`;
      }
      const p = el("path", { d, fill: "none", stroke: EDGE, "stroke-width": 1.3 });
      if (!into) p.setAttribute("marker-end", "url(#nm-arrow)");
      gEdges.append(p);
      this.edgeEls.push({ path: p, from: path[0], to: path[path.length - 1] });
    });
    // A port's line from the box's border to the first block inside is part of the box.
    const gNodes = el("g", { class: "nm-nodes" });
    layer.append(gNodes);
    for (const n of lay.items) {
      this.abs.set(n.id, [ox + n.x, oy + n.y]);
      if (n.kind === "port") continue;
      if (n.kind === "open") {
        this.drawLayout(n, ox + n.x - n.w / 2, oy + n.y - n.h / 2, parent, depth + 1);
        for (const m of n.members) if (!this.abs.has(m)) this.abs.set(m, [ox + n.x, oy + n.y]);
        continue;
      }
      gNodes.append(this.drawBlock(n));
    }
  }

  drawBlock(n) {
    const g = el("g", { class: `nm-block nm-${n.kind}`, transform: `translate(${n.x - n.w / 2},${n.y - n.h / 2})`, tabindex: 0, role: "button" });
    if (n.kind === "group") {
      g.append(el("rect", { x: 5, y: 5, width: n.w - 4, height: n.h - 4, rx: 11, class: "nm-stack" }));
      g.append(el("rect", { x: 0, y: 0, width: n.w - 4, height: n.h - 4, rx: 11, class: "nm-shape" }));
      const t1 = el("text", { x: 12, y: 20, class: "nm-name" });
      t1.textContent = clip(short(n.group.label, n.group.parent), 24);
      const t2 = el("text", { x: 12, y: 37, class: "nm-meta" });
      const layersIn = n.group.members.filter(id => this.byId.get(id).size > 0).length;
      t2.textContent = `${layersIn} layer${layersIn === 1 ? "" : "s"} · ${compact(n.size)} params`;
      const chev = el("path", { d: `M${n.w - 24},${(n.h - 4) / 2 - 4} l4,4 l-4,4`, class: "nm-chevron" });
      g.append(t1, t2, chev);
    } else if (n.kind === "layer") {
      g.append(el("rect", { x: 0, y: 0, width: n.w, height: n.h, rx: 10, class: "nm-shape" }));
      const t1 = el("text", { x: 12, y: 20, class: "nm-name" });
      t1.textContent = clip(lastPart(n.node.name, n.node.id, this.ancestry), 21);
      const t3 = el("text", { x: n.w - 11, y: 20, class: "nm-size", "text-anchor": "end" });
      t3.textContent = compact(n.node.size);
      const t2 = el("text", { x: 12, y: 38, class: "nm-meta" });
      t2.textContent = clip(`${opText(n.node.ops)}${n.node.shape ? `  →  ${shapeText(n.node.shape)}` : ""}`, 26);
      const spark = el("path", { class: "nm-spark", fill: "none", "stroke-width": 1.4, "stroke-linejoin": "round" });
      g.append(t1, t3, t2, spark);
    } else {
      g.append(el("rect", { x: 0, y: 0, width: n.w, height: n.h, rx: n.h / 2, class: "nm-shape" }));
      const t = el("text", { x: n.w / 2, y: n.h / 2 + 4, class: "nm-op", "text-anchor": "middle" });
      const shape = shapeText(n.node.shape);
      t.textContent = n.kind === "input" ? `${n.node.name}${shape ? ` · ${shape}` : ""}` : `${opText(n.node.ops)}${shape ? `  →  ${shape}` : ""}`;
      g.append(t);
    }
    g.addEventListener("mouseenter", e => this.hover(n, e));
    g.addEventListener("mousemove", e => this.hover(n, e));
    g.addEventListener("mouseleave", () => { this.tip.hide(); this.highlight(null); });
    g.addEventListener("click", () => this.click(n));
    g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); this.click(n); } });
    this.blockEls.set(n.id, { g, n });
    return g;
  }

  click(n) {
    if (n.kind === "group") { n.group.open = true; this.selected = null; this.relayout(); return; }
    this.selected = this.selected === n.id ? null : n.id;
    this.paint();
  }

  hover(n, e) {
    const r = this.$(".nm-body").getBoundingClientRect();
    this.tip.show(this.describe(n), e.clientX - r.left, e.clientY - r.top);
    this.highlight(n.id);
  }

  highlight(id) {
    for (const e of this.edgeEls) {
      const on = id && (e.from === id || e.to === id);
      e.path.setAttribute("stroke", on ? INK2 : EDGE);
      e.path.setAttribute("stroke-width", on ? 2 : 1.3);
    }
  }

  find(text) {
    const q = text.trim().toLowerCase();
    if (!q) return;
    const hit = this.nodes.find(n => n.name.toLowerCase().includes(q));
    if (!hit) { this.$(".nm-search").classList.add("nm-miss"); return; }
    this.$(".nm-search").classList.remove("nm-miss");
    for (const g of this.ancestry.get(hit.id) || []) g.open = true;
    this.selected = hit.id;
    this.relayout();
    const p = this.abs.get(hit.id);
    if (p) this.scroll.scrollTo({ left: p[0] * this.zoom - this.scroll.clientWidth / 2, top: p[1] * this.zoom - this.scroll.clientHeight / 2, behavior: "smooth" });
  }

  // ---------- numbers ----------

  statsAt() {
    const all = this.stats();
    if (!all.length) return null;
    const i = this.at < 0 || this.at >= all.length ? all.length - 1 : this.at;
    return all[i];
  }

  available() {
    const all = this.stats();
    const has = k => all.some(s => Object.values(s.layers).some(v => typeof v[k] === "number"));
    const out = [];
    if (has("update")) out.push("update");
    if (has("grad")) out.push("grad");
    if (all.length) out.push("norm", "std");
    out.push("size", "none");
    return out;
  }

  currentMetric() {
    const av = this.available();
    if (this.metric && av.includes(this.metric)) return this.metric;
    return av[0];
  }

  // A block's value for a metric at the epoch shown. A group: its layers' values,
  // weighted by their size (geometric mean for metrics read on a log scale).
  value(n, metric, snap = this.statsAt()) {
    const layersOf = n.kind === "group" ? n.group.members.map(id => this.byId.get(id)).filter(x => x.layer) : n.node && n.node.layer ? [n.node] : [];
    if (!layersOf.length) return null;
    if (metric === "size") return layersOf.reduce((s, x) => s + x.size, 0);
    if (!snap) return null;
    let sw = 0, s = 0;
    for (const x of layersOf) {
      const st = snap.layers[x.layer];
      const v = st && st[metric];
      if (typeof v !== "number" || !(v > 0)) continue;
      const w = Math.max(1, x.size);
      sw += w; s += w * Math.log(v);
    }
    return sw ? Math.exp(s / sw) : null;
  }

  domain(metric) {
    const vals = [];
    const blocks = [...this.blockEls.values()].map(b => b.n).filter(n => n.kind === "layer" || n.kind === "group");
    if (metric === "size") for (const n of blocks) { const v = this.value(n, metric); if (v > 0) vals.push(v); }
    else for (const snap of this.stats()) for (const n of blocks) { const v = this.value(n, metric, snap); if (v > 0) vals.push(v); }
    if (!vals.length) return null;
    return [Math.min(...vals), Math.max(...vals)];
  }

  // ---------- paint: colors, selection, panel, legend ----------

  paint() {
    const select = this.$(".nm-metric");
    const av = this.available();
    const metric = this.currentMetric();
    if (select.dataset.av !== av.join()) {
      select.innerHTML = av.map(k => `<option value="${k}">${METRICS[k].label}</option>`).join("");
      select.dataset.av = av.join();
    }
    select.value = metric;
    const dom = metric === "none" ? null : this.domain(metric);
    const t = v => {
      if (!dom || !(v > 0)) return null;
      const [a, b] = dom.map(Math.log);
      return b > a ? (Math.log(v) - a) / (b - a) : 0.5;
    };
    const q = this.$(".nm-search").value.trim().toLowerCase();
    for (const { g, n } of this.blockEls.values()) {
      const shape = g.querySelector(".nm-shape");
      let fill = "white", ink = INK, meta = INK2;
      if (n.kind === "layer" || n.kind === "group") {
        const v = this.value(n, metric);
        const tt = t(v);
        if (tt !== null) {
          const k = 0.06 + 0.8 * tt;
          fill = sequentialCss(k);
          if (k > 0.55) { ink = "white"; meta = "rgba(255,255,255,0.82)"; }
        }
        if (n.kind === "layer") this.spark(g, n, metric, k => (k > 0.55 ? "rgba(255,255,255,0.9)" : ACCENT), t(v));
      } else if (n.kind === "input") { fill = "#eef5fd"; }
      else fill = "#f4f4f6";
      shape.setAttribute("fill", fill);
      const sel = this.selected === n.id;
      const match = q && (n.kind === "group" ? n.group.label.toLowerCase().includes(q) || n.group.members.some(id => this.byId.get(id).name.toLowerCase().includes(q)) : n.node.name.toLowerCase().includes(q));
      shape.setAttribute("stroke", match ? ACCENT : n.kind === "input" ? "#b6d5f8" : "#d2d2d7");
      shape.setAttribute("stroke-width", match ? 2 : 1);
      let ring = g.querySelector(".nm-ring");
      if (sel && !ring) {
        const w = Number(shape.getAttribute("width")), h = Number(shape.getAttribute("height"));
        ring = el("rect", { x: -3.5, y: -3.5, width: w + 7, height: h + 7, rx: Number(shape.getAttribute("rx")) + 3.5, class: "nm-ring" });
        g.prepend(ring);
      } else if (!sel && ring) ring.remove();
      g.querySelectorAll(".nm-name, .nm-op").forEach(e => e.setAttribute("fill", ink));
      g.querySelectorAll(".nm-meta, .nm-size").forEach(e => e.setAttribute("fill", meta));
      g.querySelectorAll(".nm-chevron").forEach(e => e.setAttribute("stroke", meta));
      g.style.opacity = q && !match ? 0.45 : 1;
    }

    // Legend and caption.
    const key = this.$(".nm-key");
    const info = METRICS[metric];
    const parts = [];
    if (dom) parts.push(scaleKey(sequential, sig2(dom[0]), sig2(dom[1]), { label: info.label + (info.log ? " (log)" : "") }));
    parts.push(`<span class="muted">${compact(this.total)} parameters · ${this.nodes.length} nodes${this.groups.size ? ` · ${this.groups.size} groups` : ""}</span>`);
    key.innerHTML = parts.join("");
    const snap = this.statsAt();
    let caption = info.long ? `Color: ${info.long}${metric === "size" ? "." : snap ? `, at epoch ${snap.epoch}.` : "."}` : "";
    if (metric === "update") caption += " A layer far below the others barely learns; one far above may be unstable.";
    if (metric === "grad") caption += " Gradients that shrink toward the input are vanishing; ones that grow are exploding.";
    if (!this.stats().length) caption = "Each block is a layer, with what it outputs and its parameters; activations and dropout are folded into the layer before them. During training the blocks take the color of how much each layer moves." + (this.groups.size ? " Click a group to open it." : "");
    this.$(".nm-caption").textContent = caption;
    this.panel();
  }

  spark(g, n, metric, color, tt) {
    const path = g.querySelector(".nm-spark");
    const all = this.stats();
    if (!path) return;
    if (metric === "size" || metric === "none" || all.length < 2) { path.setAttribute("d", ""); return; }
    const vals = all.map(s => this.value(n, metric, s)).filter(v => v > 0).map(Math.log);
    if (vals.length < 2) { path.setAttribute("d", ""); return; }
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const x0 = n.w - 58, w = 46, y0 = n.h - 18, h = 10;
    const d = vals.map((v, i) => `${i ? "L" : "M"}${(x0 + (i / (vals.length - 1)) * w).toFixed(1)},${(y0 + h - (hi > lo ? (v - lo) / (hi - lo) : 0.5) * h).toFixed(1)}`).join("");
    path.setAttribute("d", d);
    path.setAttribute("stroke", color(tt === null ? 0 : 0.06 + 0.8 * tt));
  }

  describe(n) {
    if (n.kind === "group") {
      const g = n.group;
      const layersIn = g.members.filter(id => this.byId.get(id).size > 0).length;
      return `<div><b>${esc(g.label)}</b></div><div class="m">${layersIn} layers · ${esc(compact(n.size))} parameters · click to open</div>`;
    }
    const x = n.node;
    const rows = [`<div><b>${esc(x.name)}</b></div><div class="m">${esc(opText(x.ops))}${x.shape ? ` → ${esc(shapeText(x.shape))}` : ""}</div>`];
    for (const p of x.params || []) rows.push(`<div class="m">${esc(p.name)} ${esc(p.shape.join("×"))} · ${esc(compact(p.size))}</div>`);
    const metric = this.currentMetric();
    const v = n.kind === "layer" && metric !== "none" ? this.value(n, metric) : null;
    if (v !== null) rows.push(`<div style="margin-top:3px"><b>${esc(num(v))}</b> <span class="m">${esc(METRICS[metric].label)}</span></div>`);
    return rows.join("");
  }

  // The panel of the selected layer: what it is, its numbers over the epochs, its weights.
  panel() {
    const box = this.$(".nm-panel");
    const n = this.selected && this.blockEls.get(this.selected) && this.blockEls.get(this.selected).n;
    if (!n || !n.node) {
      box.innerHTML = `<div class="nm-empty">Click a layer for its parameters, its numbers over the epochs and the histogram of its weights.</div>`;
      return;
    }
    const x = n.node;
    const snap = this.statsAt();
    const st = snap && x.layer ? snap.layers[x.layer] : null;
    const parts = [`<div class="tv-panel-title">${esc(x.name)}</div><div class="muted">${esc(opText(x.ops))}${x.shape ? ` → ${esc(shapeText(x.shape))}` : ""}</div>`];
    if (x.params && x.params.length) {
      parts.push(`<table class="tv-table nm-params"><tr><th>parameter</th><th>shape</th><th class="n">count</th></tr>${x.params.map(p => `<tr><td>${esc(p.name)}</td><td class="num">${esc(p.shape.join("×"))}</td><td class="n">${esc(p.size.toLocaleString())}</td></tr>`).join("")}</table>`);
    }
    if (x.layer) {
      const all = this.stats();
      const rows = ["update", "grad", "norm", "std"].filter(k => all.some(s => s.layers[x.layer] && typeof s.layers[x.layer][k] === "number"));
      if (rows.length) {
        parts.push(`<div class="nm-metrics">${rows.map(k => {
          const series = all.map(s => (s.layers[x.layer] || {})[k]);
          const v = st ? st[k] : null;
          return `<div class="nm-mrow"><span class="muted">${METRICS[k].label}</span><b class="num">${esc(num(v))}</b>${sparkSvg(series, all.indexOf(snap))}</div>`;
        }).join("")}</div>`);
      }
      if (st && st.hist) parts.push(`<div class="muted" style="margin-top:8px">weights at epoch ${esc(String(snap.epoch))} · mean ${esc(num(st.mean))} · sd ${esc(num(st.std))}</div>${histSvg(st.hist)}`);
    }
    if (x.op === "input" || !x.layer) parts.push(`<div class="muted" style="margin-top:6px">${x.op === "input" ? "An input of the model." : "No parameters: it reshapes or combines what comes in."}</div>`);
    parts.push(`<button class="nm-close" style="margin-top:8px">Close</button>`);
    box.innerHTML = parts.join("");
    box.querySelector(".nm-close").onclick = () => { this.selected = null; this.paint(); };
  }

  setEpoch(i) { this.at = i; this.paint(); }
}

// Layered layout of blocks top to bottom: ranks by the longest path from the top,
// invisible points on connections that skip ranks (so they get a lane of their own), a
// few sweeps to order each rank by its neighbors, then each block toward its neighbors.
// A TOP port sits on the top border, a BOTTOM port on the bottom one. Sets x and y (the
// center) on every item; returns the connections as lists of ids, the invisible points,
// and the size.
function sugiyama(items, edges, head, pad) {
  const index = new Map(items.map((it, i) => [it.id, i]));
  const preds = new Map(items.map(it => [it.id, []]));
  for (const [a, b] of edges) if (index.get(a) < index.get(b)) preds.get(b).push(a);
  const hasTop = items.some(i => i.id === TOP);
  let maxRank = 0;
  for (const it of items) {
    if (it.id === TOP) { it.rank = 0; continue; }
    if (it.id === BOTTOM) continue;
    it.rank = hasTop ? 1 : 0;
    for (const p of preds.get(it.id)) it.rank = Math.max(it.rank, items[index.get(p)].rank + 1);
    maxRank = Math.max(maxRank, it.rank);
  }
  const bottom = items.find(i => i.id === BOTTOM);
  if (bottom) bottom.rank = maxRank + 1;
  const R = (bottom ? bottom.rank : maxRank) + 1;

  const dummies = new Map();
  const node = id => dummies.get(id) || items[index.get(id)];
  const paths = [];
  let k = 0;
  for (const [a, b] of edges) {
    const ra = node(a).rank, rb = node(b).rank;
    const path = [a];
    for (let r = ra + 1; r < rb; r++) {
      const id = `·${k++}`;
      dummies.set(id, { id, kind: "dummy", w: DUMMY_W, h: 0, rank: r, pos: index.get(a) + 0.5 });
      path.push(id);
    }
    path.push(b);
    paths.push(path);
  }
  items.forEach((it, i) => (it.pos = i));
  const all = [...items, ...dummies.values()];
  const ranks = Array.from({ length: R }, () => []);
  for (const n of all) ranks[n.rank].push(n);
  const up = new Map(all.map(n => [n.id, []])), down = new Map(all.map(n => [n.id, []]));
  for (const p of paths) for (let i = 0; i + 1 < p.length; i++) { down.get(p[i]).push(p[i + 1]); up.get(p[i + 1]).push(p[i]); }

  ranks.forEach(L => L.sort((a, b) => a.pos - b.pos).forEach((n, i) => (n.order = i)));
  const bary = (n, nb) => { const ns = nb.get(n.id); return ns.length ? ns.reduce((s, m) => s + node(m).order, 0) / ns.length : n.order; };
  for (let sweep = 0; sweep < 8; sweep++) {
    const seq = sweep % 2 === 0 ? ranks.slice(1) : ranks.slice(0, -1).reverse();
    const nb = sweep % 2 === 0 ? up : down;
    for (const L of seq) {
      L.forEach(n => (n.b = bary(n, nb)));
      L.sort((a, b) => a.b - b.b || a.pos - b.pos).forEach((n, i) => (n.order = i));
    }
  }

  for (const L of ranks) {
    let x = 0;
    for (const n of L) { n.x = x + n.w / 2; x += n.w + GAP_X; }
    L.forEach(n => (n.x -= x / 2));
  }
  const place = (L, nb) => {
    const want = L.map(n => { const ns = nb.get(n.id); return ns.length ? ns.reduce((s, m) => s + node(m).x, 0) / ns.length : n.x; });
    const a = want.slice(), b = want.slice();
    const gap = (p, q) => (p.w + q.w) / 2 + (p.w && q.w ? GAP_X : 8);
    for (let i = 1; i < L.length; i++) a[i] = Math.max(a[i], a[i - 1] + gap(L[i - 1], L[i]));
    for (let i = L.length - 2; i >= 0; i--) b[i] = Math.min(b[i], b[i + 1] - gap(L[i], L[i + 1]));
    L.forEach((n, i) => (n.x = (a[i] + b[i]) / 2));
    for (let i = 1; i < L.length; i++) L[i].x = Math.max(L[i].x, L[i - 1].x + gap(L[i - 1], L[i]));
  };
  for (let pass = 0; pass < 10; pass++) {
    if (pass % 2 === 0) for (let r = 1; r < R; r++) place(ranks[r], up);
    else for (let r = R - 2; r >= 0; r--) place(ranks[r], down);
  }

  // y: the top port on the border, the blocks below the header, the bottom port on the
  // bottom border.
  let y = head;
  ranks.forEach((L, r) => {
    if (L.length && L.every(n => n.kind === "port" || n.kind === "dummy") && (r === 0 || r === R - 1) && L.some(n => n.kind === "port")) {
      if (r === 0) { L.forEach(n => (n.y = 0)); return; }
      y += pad - GAP_Y;
      L.forEach(n => (n.y = y));
      return;
    }
    const h = Math.max(L.length ? 0 : 0, ...L.map(n => n.h), 0);
    L.forEach(n => (n.y = y + h / 2));
    y += h + GAP_Y;
  });
  const height = bottom ? bottom.y : y - GAP_Y + pad;
  const minX = Math.min(...all.map(n => n.x - n.w / 2)), maxX = Math.max(...all.map(n => n.x + n.w / 2));
  all.forEach(n => (n.x -= minX));
  return { paths, dummies, w: maxX - minX, h: height };
}

function short(label, parent) {
  if (parent && parent.id && label.startsWith(parent.id + ".")) return label.slice(parent.id.length + 1);
  return label;
}

// A layer's name without the groups it is drawn in.
function lastPart(name, id, ancestry) {
  const chain = ancestry.get(id) || [];
  const inner = chain[chain.length - 1];
  if (inner && name.startsWith(inner.id + ".")) return name.slice(inner.id.length + 1);
  return name;
}

// Two significant digits, for the ends of a scale.
function sig2(v) {
  if (!Number.isFinite(v)) return "";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return compact(v);
  return String(+v.toPrecision(2));
}

function clip(s, n) { return s.length > n ? s.slice(0, n - 1) + "…" : s; }

function sparkSvg(values, at) {
  const pts = values.map((v, i) => [i, v]).filter(([, v]) => typeof v === "number" && v > 0);
  if (pts.length < 2) return `<span></span>`;
  const w = 90, h = 22;
  const ys = pts.map(([, v]) => Math.log(v));
  const lo = Math.min(...ys), hi = Math.max(...ys);
  const X = i => 2 + (i / (values.length - 1)) * (w - 4), Y = v => h - 3 - (hi > lo ? (Math.log(v) - lo) / (hi - lo) : 0.5) * (h - 6);
  const d = pts.map(([i, v], k) => `${k ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  const cur = pts.find(([i]) => i === at) || pts[pts.length - 1];
  return `<svg width="${w}" height="${h}" class="nm-sparkline"><path d="${d}" fill="none" stroke="${ACCENT}" stroke-width="1.5" stroke-linejoin="round"/><circle cx="${X(cur[0])}" cy="${Y(cur[1])}" r="2.8" fill="${ACCENT}" stroke="white" stroke-width="1.5"/></svg>`;
}

function histSvg({ lo, hi, counts }) {
  if (!counts || !counts.length) return "";
  const w = 250, h = 70, n = counts.length, m = Math.max(1, ...counts);
  const bw = (w - 4) / n;
  const bars = counts.map((c, i) => {
    const bh = (c / m) * (h - 18);
    return `<rect x="${(2 + i * bw + 0.5).toFixed(1)}" y="${(h - 14 - bh).toFixed(1)}" width="${Math.max(1, bw - 1).toFixed(1)}" height="${bh.toFixed(1)}" rx="1.5" fill="${ACCENT}" opacity="0.85"/>`;
  }).join("");
  const zero = lo < 0 && hi > 0 ? `<line x1="${(2 + ((0 - lo) / (hi - lo)) * (w - 4)).toFixed(1)}" x2="${(2 + ((0 - lo) / (hi - lo)) * (w - 4)).toFixed(1)}" y1="2" y2="${h - 14}" stroke="${INK3}" stroke-width="1"/>` : "";
  return `<svg width="${w}" height="${h}" class="nm-hist">${bars}${zero}<line x1="2" x2="${w - 2}" y1="${h - 13.5}" y2="${h - 13.5}" stroke="#c2c2c2"/><text x="2" y="${h - 2}" class="nm-axis">${esc(sig2(lo))}</text><text x="${w - 2}" y="${h - 2}" text-anchor="end" class="nm-axis">${esc(sig2(hi))}</text></svg>`;
}

export const NETMAP_CSS = `
  .nm-bar .nm-search { width: 160px; }
  .nm-body { display: flex; gap: 14px; align-items: flex-start; position: relative; }
  .nm-scroll { flex: 1; min-width: 0; overflow: auto; border: 1px solid #e3e3e6; border-radius: 12px; background:
    radial-gradient(circle, #e9e9ee 1px, transparent 1.2px) 0 0 / 18px 18px, #fcfcfd; }
  .nm-svg { display: block; margin: 0 auto; }
  .nm-panel { width: 280px; flex: none; font-size: 12px; }
  .nm-empty { color: ${INK3}; padding: 10px 4px; line-height: 1.5; }
  .nm-block { cursor: pointer; outline: none; }
  .nm-block .nm-shape { transition: fill .35s ease, stroke .15s; filter: drop-shadow(0 1px 1.5px rgba(0,0,0,.06)); }
  .nm-block:hover .nm-shape, .nm-block:focus-visible .nm-shape { stroke: ${INK2}; }
  .nm-stack { fill: #f0f0f3; stroke: #d2d2d7; }
  .nm-ring { fill: none; stroke: ${INK}; stroke-width: 2; }
  .nm-name { font: 600 12px ${FONT_FAMILY}; }
  .nm-meta, .nm-size { font: 11px ${FONT_FAMILY}; }
  .nm-size { font-variant-numeric: tabular-nums; }
  .nm-op { font: 11.5px ${FONT_FAMILY}; }
  .nm-chevron { fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; color: #5a6b80; }
  .nm-group .nm-chevron { color: ${INK2}; }
  .nm-grouplabel { font: 600 11px ${FONT_FAMILY}; fill: #5a6b80; cursor: pointer; paint-order: stroke; stroke: #fbfcfe; stroke-width: 4px; stroke-linejoin: round; }
  .nm-grouplabel:hover { fill: ${INK}; }
  .nm-groupsize { font: 11px ${FONT_FAMILY}; fill: ${INK3}; font-variant-numeric: tabular-nums; }
  .nm-head { cursor: pointer; outline: none; }
  .nm-head:hover .nm-grouplabel, .nm-head:focus-visible .nm-grouplabel { fill: ${INK}; }
  .nm-search.nm-miss { border-color: #d23637; }
  .nm-axis { font: 10px ${FONT_FAMILY}; fill: ${INK2}; }
  .nm-params { margin: 8px 0; width: 100%; }
  .nm-metrics { margin-top: 8px; display: grid; gap: 4px; }
  .nm-mrow { display: grid; grid-template-columns: 1fr auto 92px; align-items: center; gap: 8px; }
  .nm-foot { margin-top: 6px; }
  @media (max-width: 720px) { .nm-body { flex-direction: column; } .nm-panel { width: 100%; } }
`;
