// Conta da rede, compartilhada pelos widgets do TreinoViz.

// ---------- funções de ativação ----------

const sigmoid = z => 1 / (1 + Math.exp(-z));
const softplus = z => Math.log1p(Math.exp(-Math.abs(z))) + Math.max(z, 0);

export const ATIVACOES = {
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

export function aplicar(nome, z) {
  if (nome === "softmax" || nome === "log_softmax") {
    const m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return nome === "softmax" ? e.map(v => v / s) : e.map(v => Math.log(v / s));
  }
  const f = ATIVACOES[nome] || ATIVACOES.linear;
  return z.map(f);
}


// Passagem por uma cadeia de camadas densas: [{kernel, bias}], ativações por camada.
// Devolve as ativações de todas as camadas, começando pela própria entrada.
export function passagem(pesos, ativacoes, x) {
  const acts = [x.slice()];
  for (let l = 0; l < pesos.length; l++) {
    const { kernel, bias } = pesos[l];
    const anterior = acts[l];
    const n = kernel[0].length;
    const z = new Array(n);
    for (let j = 0; j < n; j++) {
      let s = bias ? bias[j] : 0;
      for (let i = 0; i < anterior.length; i++) s += anterior[i] * kernel[i][j];
      z[j] = s;
    }
    acts.push(aplicar(ativacoes[l], z));
  }
  return acts;
}

// Pesos de cada camada da topologia, tirados de um snapshot; null se faltar ou não bater.
export function pesosDaTopologia(topo, snap) {
  if (!snap) return topo.camadas.map(() => null);
  const porNome = new Map(snap.camadas.map(c => [c.nome, c]));
  const tam = [topo.entrada.unidades, ...topo.camadas.map(c => c.unidades)];
  return topo.camadas.map((c, l) => {
    const p = porNome.get(c.nome);
    if (!p || p.kernel.length !== tam[l] || (p.kernel[0] || []).length !== tam[l + 1]) return null;
    return p;
  });
}
