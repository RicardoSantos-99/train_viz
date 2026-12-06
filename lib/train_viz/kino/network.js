// Network math shared by the TrainViz widgets.

// ---------- activation functions ----------

const sigmoid = z => 1 / (1 + Math.exp(-z));
const softplus = z => Math.log1p(Math.exp(-Math.abs(z))) + Math.max(z, 0);

export const ACTIVATIONS = {
  linear: z => z,
  relu: z => Math.max(0, z),
  relu6: z => Math.min(6, Math.max(0, z)),
  leaky_relu: z => (z > 0 ? z : 0.01 * z),
  elu: z => (z > 0 ? z : Math.exp(z) - 1),
  celu: z => (z > 0 ? z : Math.exp(z) - 1),
  selu: z => 1.0507009873554805 * (z > 0 ? z : 1.6732632423543772 * (Math.exp(z) - 1)),
  gelu: z => 0.5 * z * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3))),
  silu: z => z * sigmoid(z),
  mish: z => z * Math.tanh(softplus(z)),
  sigmoid,
  hard_sigmoid: z => Math.max(0, Math.min(1, 0.2 * z + 0.5)),
  hard_silu: z => z * Math.max(0, Math.min(1, 0.2 * z + 0.5)),
  hard_tanh: z => Math.max(-1, Math.min(1, z)),
  log_sigmoid: z => -softplus(-z),
  softplus,
  softsign: z => z / (1 + Math.abs(z)),
  tanh: Math.tanh,
  exp: Math.exp,
};

export function activate(name, z) {
  if (name === "softmax" || name === "log_softmax") {
    const m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return name === "softmax" ? e.map(v => v / s) : e.map(v => Math.log(v / s));
  }
  const f = ACTIVATIONS[name] || ACTIVATIONS.linear;
  return z.map(f);
}

// Forward pass through a chain of dense layers: [{kernel, bias}], one activation per layer.
// Returns the activations of every layer, starting with the input itself.
export function forward(weights, activations, x) {
  const acts = [x.slice()];
  for (let l = 0; l < weights.length; l++) {
    const { kernel, bias } = weights[l];
    const previous = acts[l];
    const n = kernel[0].length;
    const z = new Array(n);
    for (let j = 0; j < n; j++) {
      let s = bias ? bias[j] : 0;
      for (let i = 0; i < previous.length; i++) s += previous[i] * kernel[i][j];
      z[j] = s;
    }
    acts.push(activate(activations[l], z));
  }
  return acts;
}

// The weights of each topology layer, taken from a snapshot; null when missing or mismatched.
export function weightsFromTopology(topo, snap) {
  if (!snap) return topo.layers.map(() => null);
  const byName = new Map(snap.layers.map(l => [l.name, l]));
  const sizes = [topo.input.units, ...topo.layers.map(l => l.units)];
  return topo.layers.map((layer, l) => {
    const p = byName.get(layer.name);
    if (!p || p.kernel.length !== sizes[l] || (p.kernel[0] || []).length !== sizes[l + 1]) return null;
    return p;
  });
}

// ---------- snapshot history ----------

// Same rule as TrainViz.History: past `max`, halve the older half (keeping the first
// snapshot), so the epoch slider still covers the whole training with bounded memory.
// Returns true when it thinned.
export function pushThinned(history, snap, max) {
  history.push(snap);
  if (history.length <= max) return false;
  const half = Math.floor(history.length / 2);
  const old = history.slice(0, half).filter((_, i) => i % 2 === 0);
  history.splice(0, history.length, ...old, ...history.slice(half));
  return true;
}

// How many weight snapshots to keep: the same budget as TrainViz.History.budget/1.
export function budgetFor(snap) {
  let n = 0;
  for (const l of snap.layers || []) n += (l.kernel ? l.kernel.length * (l.kernel[0]?.length || 1) : 0) + (l.bias ? l.bias.length : 0);
  return Math.min(500, Math.max(20, Math.trunc(4000000 / Math.max(n, 1))));
}
