// Widget for TrainViz.Kino.Graph: the network as neurons (a chain of dense layers, at any
// size) or as a map of its layers (any Axon model), with one epoch slider for both.
import { mount, player, esc } from "./ui.js";
import { pushThinned, budgetFor } from "./network.js";
import { Neurons, NEURONS_CSS } from "./neurons.js";
import { NetMap, NETMAP_CSS } from "./netmap.js";

export function init(ctx, payload) {
  const opts = payload.opts;
  const history = payload.history;   // weight snapshots, for the neurons
  const stats = payload.stats || [];  // layer statistics, for the map
  const hasNeurons = opts.neurons !== false;
  const hasMap = !!opts.map;
  let view = opts.view || (hasNeurons ? "neurons" : "map");
  let follow = true;

  let maxAbs = 0;
  const maxOf = snap => {
    let m = 0;
    for (const l of snap.layers) {
      for (const row of l.kernel) for (const w of row) m = Math.max(m, Math.abs(w));
      if (l.bias) for (const b of l.bias) m = Math.max(m, Math.abs(b));
    }
    return m;
  };
  history.forEach(s => (maxAbs = Math.max(maxAbs, maxOf(s))));

  const $ = mount(ctx, `
    <style>
      .gr { max-width: 1100px; }
      ${NEURONS_CSS}
      ${NETMAP_CSS}
    </style>
    <div class="gr">
      <div class="tv-head">
        <span class="tv-title">Network</span>
        <span class="tv-sub gr-what"></span>
        <span class="tv-spacer"></span>
        <span class="tv-seg gr-views" ${hasNeurons && hasMap ? "" : "hidden"}>
          <button data-view="neurons" title="Every unit and its connections">Neurons</button>
          <button data-view="map" title="The layers and how they connect">Map</button>
        </span>
      </div>
      <div class="gr-neurons"></div>
      <div class="gr-map"></div>
      <div class="tv-time">
        <button class="gr-play"></button>
        <input type="range" class="gr-epochs" min="0" max="0" value="0" step="1">
        <span class="tv-sub gr-at"></span>
        <label title="Show each new epoch as it arrives"><input type="checkbox" class="gr-follow" checked>follow training</label>
      </div>
    </div>`);

  const neurons = hasNeurons ? new Neurons($(".gr-neurons"), opts, { maxAbs: () => maxAbs }) : null;
  const map = hasMap ? new NetMap($(".gr-map"), opts.map, { stats: () => stats }) : null;
  const index = { neurons: history.length - 1, map: stats.length - 1 };
  const list = () => (view === "neurons" ? history : stats);

  const slider = $(".gr-epochs");
  const play = player($(".gr-play"), start => {
    const n = list().length;
    if (n < 2) return false;
    if (start && index[view] >= n - 1) index[view] = -1;
    if (index[view] >= n - 1) return false;
    index[view]++;
    follow = false;
    $(".gr-follow").checked = false;
    draw();
    return index[view] < n - 1;
  }, 500);

  slider.addEventListener("input", () => {
    index[view] = Number(slider.value);
    follow = index[view] === list().length - 1;
    $(".gr-follow").checked = follow;
    draw();
  });
  $(".gr-follow").addEventListener("change", e => {
    follow = e.target.checked;
    if (follow) { index.neurons = history.length - 1; index.map = stats.length - 1; draw(); }
  });
  ctx.root.querySelectorAll(".gr-views button").forEach(b => b.addEventListener("click", () => {
    const from = list()[index[view]];
    view = b.dataset.view;
    // Keep the same epoch when switching.
    if (from) {
      const to = list();
      let k = to.findIndex(s => s.epoch === from.epoch);
      if (k < 0) k = to.length - 1;
      index[view] = k;
    }
    draw();
  }));

  function draw() {
    ctx.root.querySelectorAll(".gr-views button").forEach(b => b.classList.toggle("active", b.dataset.view === view));
    $(".gr-neurons").hidden = view !== "neurons";
    $(".gr-map").hidden = view !== "map";
    const items = list();
    const i = Math.min(index[view], items.length - 1);
    slider.max = Math.max(0, items.length - 1);
    slider.value = Math.max(0, i);
    slider.disabled = items.length < 2;
    const at = items[i];
    $(".gr-at").textContent = at ? `epoch ${at.epoch ?? i}` + (items.length > 1 ? ` · ${i + 1} of ${items.length}` : "") : "before training";
    if (view === "neurons") {
      const st = opts.topology;
      $(".gr-what").textContent = st ? `${[st.input.units, ...st.layers.map(l => l.units)].join(" → ")} units` : "";
      neurons.set(at || null);
      neurons.draw();
    } else {
      $(".gr-what").textContent = `${opts.map.nodes.filter(n => n.size > 0).length} layers with parameters`;
      map.setEpoch(i);
    }
  }

  // An event that arrives while init runs finds everything defined; a burst becomes one draw.
  let scheduled = false;
  const schedule = () => {
    if (scheduled) return;
    scheduled = true;
    setTimeout(() => { scheduled = false; draw(); }, 30);
  };

  ctx.handleEvent("reset", () => {
    history.length = 0; stats.length = 0; maxAbs = 0;
    index.neurons = -1; index.map = -1;
    schedule();
  });
  ctx.handleEvent("snapshot", snap => {
    const shown = history[index.neurons];
    if (pushThinned(history, snap, budgetFor(snap)) && !follow) index.neurons = Math.max(0, history.indexOf(shown));
    maxAbs = Math.max(maxAbs, maxOf(snap));
    if (follow) index.neurons = history.length - 1;
    schedule();
  });
  ctx.handleEvent("stats", s => {
    stats.push(s);
    if (follow) index.map = stats.length - 1;
    schedule();
  });

  draw();
}

export { esc };
