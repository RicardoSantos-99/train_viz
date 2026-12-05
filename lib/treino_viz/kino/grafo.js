// Widget do TreinoViz.Kino.Grafo: desenha a rede em SVG a partir da
// topologia (se houver) e dos parâmetros emitidos a cada época.

const NS = "http://www.w3.org/2000/svg";
const W = 700, H = 400, MX = 80, MY = 34, MAX_HIST = 500;
const LIMIAR_ATIVADO = 0.5;

// ---------- utilidades ----------

function el(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

function fmt(v) {
  if (!Number.isFinite(v)) return String(v);
  return (v >= 0 ? "+" : "") + v.toFixed(3);
}

function clamp(t) { return Math.max(-1, Math.min(1, t)); }

// Pesos: azul (+) / vermelho (−).
function corPeso(t) {
  t = clamp(t);
  const a = 0.12 + 0.88 * Math.abs(t);
  return t >= 0 ? `rgba(37, 99, 235, ${a})` : `rgba(220, 38, 38, ${a})`;
}

// Ativações: âmbar (+) / roxo (−), branco perto de zero.
function corAtivacao(t) {
  t = clamp(t);
  const a = 0.06 + 0.94 * Math.abs(t);
  return t >= 0 ? `rgba(245, 158, 11, ${a})` : `rgba(124, 58, 237, ${a})`;
}

// ---------- funções de ativação ----------

const sigmoid = z => 1 / (1 + Math.exp(-z));
const softplus = z => Math.log1p(Math.exp(-Math.abs(z))) + Math.max(z, 0);

const ATIVACOES = {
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

function aplicar(nome, z) {
  if (nome === "softmax" || nome === "log_softmax") {
    const m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return nome === "softmax" ? e.map(v => v / s) : e.map(v => Math.log(v / s));
  }
  const f = ATIVACOES[nome] || ATIVACOES.linear;
  return z.map(f);
}

// Leva a ativação para [-1, 1] para colorir. Faixas conhecidas usam a própria faixa;
// as abertas (relu, linear...) dividem pelo maior |valor| da camada.
const LIMITADAS_01 = new Set(["sigmoid", "softmax", "hard_sigmoid"]);
const LIMITADAS_11 = new Set(["tanh", "softsign", "hard_tanh"]);

function normalizar(nome, valores) {
  if (LIMITADAS_01.has(nome) || LIMITADAS_11.has(nome)) return valores.map(clamp);
  const m = Math.max(1e-9, ...valores.map(Math.abs));
  return valores.map(v => v / m);
}

// ---------- widget ----------

export function init(ctx, payload) {
  const opts = payload.opts;
  const topo = opts.topologia;
  const historico = payload.historico;
  const amostras = opts.amostras;
  const rotulos = opts.rotulos;

  let maxAbs = 0;
  historico.forEach(s => (maxAbs = Math.max(maxAbs, maxDe(s))));
  let indice = historico.length - 1;
  let aoVivo = true;
  let modo = topo ? "ativacoes" : "pesos";
  let amostraAtual = null;

  const nEntradas = topo
    ? topo.entrada.unidades
    : (amostras && amostras[0] ? amostras[0].length : 0);

  // Faixa de cada entrada: das amostras, se houver; senão a :faixa das opções.
  const faixas = Array.from({ length: nEntradas }, (_, i) => {
    if (amostras && amostras.length) {
      const col = amostras.map(r => r[i]);
      return [Math.min(...col), Math.max(...col)];
    }
    return opts.faixa;
  });
  let entrada = amostras && amostras.length
    ? amostras[0].slice()
    : faixas.map(([a, b]) => (a + b) / 2);
  if (amostras && amostras.length) amostraAtual = 0;

  ctx.root.innerHTML = `
    <style>
      .tv { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; max-width: ${W}px; }
      .tv-topo { display: flex; align-items: baseline; gap: 12px; margin-bottom: 4px; flex-wrap: wrap; }
      .tv-titulo { font-weight: 600; font-size: 15px; }
      .tv-epoca { color: #6b7280; font-variant-numeric: tabular-nums; }
      .tv-modos { margin-left: auto; display: inline-flex; border: 1px solid #d1d5db; border-radius: 6px; overflow: hidden; }
      .tv-modos button { border: 0; background: white; padding: 3px 10px; font: inherit; cursor: pointer; color: #374151; }
      .tv-modos button.ativo { background: #1f2937; color: white; }
      .tv-modos button:disabled { color: #d1d5db; cursor: not-allowed; }
      .tv-svg { width: 100%; height: auto; display: block; }
      .tv-svg line { transition: stroke .25s, stroke-width .25s; }
      .tv-svg .tv-no { transition: fill .25s, stroke .25s, stroke-width .25s; }
      .tv-svg line:hover { stroke: #111827 !important; }
      .tv-svg text { font-size: 12px; fill: #374151; }
      .tv-svg .tv-valor { font-size: 10px; fill: #6b7280; font-variant-numeric: tabular-nums; }
      .tv-svg .tv-rodape { fill: #9ca3af; }
      .tv-linha { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 4px; }
      .tv-epocas { flex: 1; min-width: 200px; }
      .tv-entrada { display: inline-flex; align-items: center; gap: 4px; font-variant-numeric: tabular-nums; }
      .tv-entrada input { width: 110px; }
      .tv-entrada span { width: 48px; display: inline-block; }
      .tv-painel { border-top: 1px solid #e5e7eb; margin-top: 6px; padding-top: 6px; }
      .tv-btn { border: 1px solid #d1d5db; background: white; border-radius: 6px; padding: 3px 10px; font: inherit; cursor: pointer; }
      .tv-btn:hover { background: #f3f4f6; }
      .tv-saida { color: #374151; font-variant-numeric: tabular-nums; }
      .tv-legenda { display: flex; gap: 14px; color: #6b7280; margin-top: 6px; flex-wrap: wrap; }
      .tv-amostra { display: inline-block; width: 16px; height: 4px; vertical-align: middle; margin-right: 4px; border-radius: 2px; }
      .tv-bola { display: inline-block; width: 10px; height: 10px; vertical-align: middle; margin-right: 4px; border-radius: 50%; border: 1px solid #374151; }
      .tv-quadrado .tv-bola { border-radius: 2px; }
      .tv-vazio { fill: #9ca3af; }
      .tv-aviso { color: #b45309; }
    </style>
    <div class="tv">
      <div class="tv-topo">
        <span class="tv-titulo">Rede</span>
        <span class="tv-epoca"></span>
        <span class="tv-modos">
          <button data-modo="pesos">pesos</button>
          <button data-modo="ativacoes">ativações</button>
        </span>
      </div>
      <svg class="tv-svg" viewBox="0 0 ${W} ${H}"></svg>
      <div class="tv-linha">
        <span>época</span>
        <input type="range" class="tv-epocas" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="tv-vivo" checked> ao vivo</label>
      </div>
      <div class="tv-painel">
        <div class="tv-linha tv-entradas"></div>
        <div class="tv-linha">
          <button class="tv-btn tv-sortear">amostra aleatória</button>
          <span class="tv-saida"></span>
        </div>
      </div>
      <div class="tv-legenda"></div>
      <div class="tv-aviso"></div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const svg = $(".tv-svg");
  const rotuloEpoca = $(".tv-epoca");
  const sliderEpoca = $(".tv-epocas");
  const vivo = $(".tv-vivo");
  const painel = $(".tv-painel");
  const legenda = $(".tv-legenda");
  const aviso = $(".tv-aviso");
  const saida = $(".tv-saida");
  const botaoSortear = $(".tv-sortear");
  const botoesModo = [...ctx.root.querySelectorAll(".tv-modos button")];

  if (!topo) {
    botoesModo.find(b => b.dataset.modo === "ativacoes").disabled = true;
    botoesModo.find(b => b.dataset.modo === "ativacoes").title =
      "Passe o modelo Axon para o Grafo.new/2 para ver ativações";
  }
  if (!amostras || !amostras.length) botaoSortear.style.display = "none";
  if (opts.forma === "quadrado") ctx.root.querySelector(".tv").classList.add("tv-quadrado");

  const desconhecidas = topo
    ? topo.camadas.map(c => c.ativacao).filter(a => !(a in ATIVACOES) && a !== "softmax" && a !== "log_softmax")
    : [];
  if (desconhecidas.length) {
    aviso.textContent = `Ativação desconhecida (${[...new Set(desconhecidas)].join(", ")}) tratada como linear.`;
  }

  // Controles de entrada.
  const controles = [];
  const caixaEntradas = $(".tv-entradas");
  for (let i = 0; i < nEntradas; i++) {
    const [a, b] = faixas[i];
    const nome = (opts.entradas && opts.entradas[i]) || `x${i + 1}`;
    const wrap = document.createElement("label");
    wrap.className = "tv-entrada";
    wrap.innerHTML = `${nome} <input type="range" min="${a}" max="${b}" step="${(b - a) / 200 || 0.01}"> <span></span>`;
    const input = wrap.querySelector("input");
    const valor = wrap.querySelector("span");
    input.value = entrada[i];
    input.addEventListener("input", () => {
      entrada[i] = Number(input.value);
      amostraAtual = null;
      desenhar();
    });
    caixaEntradas.append(wrap);
    controles.push({ input, valor });
  }

  botaoSortear.addEventListener("click", () => {
    amostraAtual = Math.floor(Math.random() * amostras.length);
    entrada = amostras[amostraAtual].slice();
    controles.forEach((c, i) => (c.input.value = entrada[i]));
    desenhar();
  });

  botoesModo.forEach(b => b.addEventListener("click", () => {
    if (b.disabled) return;
    modo = b.dataset.modo;
    desenhar();
  }));

  sliderEpoca.addEventListener("input", () => {
    indice = Number(sliderEpoca.value);
    aoVivo = indice === historico.length - 1;
    vivo.checked = aoVivo;
    desenhar();
  });

  vivo.addEventListener("change", () => {
    aoVivo = vivo.checked;
    if (aoVivo) { indice = historico.length - 1; desenhar(); }
  });

  ctx.handleEvent("snapshot", snap => {
    historico.push(snap);
    if (historico.length > MAX_HIST) { historico.shift(); indice = Math.max(0, indice - 1); }
    maxAbs = Math.max(maxAbs, maxDe(snap));
    sliderEpoca.max = historico.length - 1;
    if (aoVivo) { indice = historico.length - 1; desenhar(); }
  });

  // ---------- estrutura ----------

  // Estrutura da rede: da topologia, se houver; senão da cadeia de camadas do snapshot.
  function estrutura(snap) {
    if (topo) {
      return {
        tam: [topo.entrada.unidades, ...topo.camadas.map(c => c.unidades)],
        nomes: topo.camadas.map(c => c.nome),
        ativacoes: topo.camadas.map(c => c.ativacao),
      };
    }
    if (!snap) return null;
    const cad = cadeia(snap.camadas);
    if (!cad.length) return null;
    return {
      tam: [cad[0].kernel.length, ...cad.map(c => c.kernel[0].length)],
      nomes: cad.map(c => c.nome),
      ativacoes: null,
    };
  }

  // Pesos de cada camada da estrutura, ou null se faltarem ou não baterem.
  function pesosDe(est, snap) {
    if (!snap) return est.nomes.map(() => null);
    const porNome = new Map(snap.camadas.map(c => [c.nome, c]));
    return est.nomes.map((nome, l) => {
      const c = porNome.get(nome);
      if (!c || c.kernel.length !== est.tam[l] || (c.kernel[0] || []).length !== est.tam[l + 1]) return null;
      return c;
    });
  }

  let chave = null, arestas = [], nos = [], rotulosSaida = [];

  // Espessura da aresta: de 0,3 px até opts.espessura px, proporcional a t ∈ [0, 1].
  const espMax = Number(opts.espessura) > 0 ? Number(opts.espessura) : 3;
  function espessura(t) { return 0.3 + (espMax - 0.3) * Math.min(1, t); }

  function nomeEntrada(j) { return (opts.entradas && opts.entradas[j]) || `x${j + 1}`; }
  function nomeSaida(j, n) { return (opts.saidas && opts.saidas[j]) || (n === 1 ? "ŷ" : `ŷ${j + 1}`); }

  function construir(est) {
    svg.innerHTML = "";
    arestas = []; nos = []; rotulosSaida = [];
    const { tam } = est;
    const nSaida = tam[tam.length - 1];
    const maior = Math.max(...tam);
    const funcoes = est.ativacoes ? (opts.funcoes || false) : false;
    const topo = { grafico: 46, nome: 32, ambos: 60 }[funcoes] || MY;
    const base = H - 22;
    const passo = Math.min(58, (base - topo) / maior);
    const usaMapas = mapasAtivos(est);
    const r = usaMapas ? Math.max(6, Math.min(22, passo * 0.36)) : Math.max(3, Math.min(13, passo * 0.3));

    // Margens do tamanho dos nomes (estimativa de 6,6 px por caractere a 12 px).
    const larg = s => s.length * 6.6;
    const nomesE = Array.from({ length: tam[0] }, (_, j) => nomeEntrada(j));
    const nomesS = Array.from({ length: nSaida }, (_, j) => nomeSaida(j, nSaida));
    const mxE = Math.min(W * 0.3, Math.max(40, Math.max(...nomesE.map(larg)) + r + 14));
    const mxS = Math.min(W * 0.3, Math.max(40, Math.max(...nomesS.map(larg)) + 52 + r + 14));
    const xs = tam.map((_, i) => mxE + i * (W - mxE - mxS) / (tam.length - 1));
    const ys = tam.map(n => Array.from({ length: n }, (_, j) => (topo + base) / 2 + (j - (n - 1) / 2) * passo));
    // Valores embaixo dos nós só quando cabem no espaço entre um nó e o seguinte.
    const mostrarValores = maior <= 12 && (maior === 1 || passo - 2 * r >= 13);
    const quadrado = opts.forma === "quadrado";

    const defs = el("defs");
    const gA = el("g"), gN = el("g"), gT = el("g");
    svg.append(defs, gA, gN, gT);
    cacheMapa = null;

    for (let l = 0; l < tam.length - 1; l++) {
      for (let i = 0; i < tam[l]; i++) {
        for (let j = 0; j < tam[l + 1]; j++) {
          const [x1, y1, x2, y2] = pontas(xs[l], ys[l][i], xs[l + 1], ys[l + 1][j], opts.arestas === "borda" ? r + 0.5 : 0, quadrado);
          const line = el("line", { x1, y1, x2, y2, stroke: "#e5e7eb", "stroke-width": 0.6 });
          const title = el("title");
          line.append(title);
          gA.append(line);
          arestas.push({ line, title, l, i, j });
        }
      }
    }

    tam.forEach((n, l) => {
      for (let j = 0; j < n; j++) {
        const estilo = { fill: "#f3f4f6", stroke: "#374151", "stroke-width": 1, class: "tv-no" };
        const circle = quadrado
          ? el("rect", { x: xs[l] - r, y: ys[l][j] - r, width: 2 * r, height: 2 * r, rx: Math.min(4, r / 3), ...estilo })
          : el("circle", { cx: xs[l], cy: ys[l][j], r, ...estilo });
        const title = el("title");
        circle.append(title);
        let img = null, ponto = null;
        if (usaMapas) {
          img = el("image", { x: xs[l] - r, y: ys[l][j] - r, width: 2 * r, height: 2 * r, preserveAspectRatio: "none" });
          if (!quadrado) {
            const id = `tv-clip-${l}-${j}`;
            const clip = el("clipPath", { id });
            clip.append(el("circle", { cx: xs[l], cy: ys[l][j], r }));
            defs.append(clip);
            img.setAttribute("clip-path", `url(#${id})`);
          }
          img.style.display = "none";
          gN.append(img);
        }
        gN.append(circle);
        if (usaMapas) {
          ponto = el("circle", { r: Math.max(2, r * 0.14), fill: "white", stroke: "#111827", "stroke-width": 1.2 });
          ponto.style.display = "none";
          ponto.style.pointerEvents = "none";
          gN.append(ponto);
        }
        let valor = null;
        if (mostrarValores) {
          valor = el("text", { x: xs[l], y: ys[l][j] + r + 11, "text-anchor": "middle", class: "tv-valor" });
          gT.append(valor);
        }
        nos.push({ circle, title, valor, img, ponto, l, j, cx: xs[l], cy: ys[l][j], r });
      }
    });

    nomesE.forEach((txt, j) => {
      const t = el("text", { x: xs[0] - (r + 7), y: ys[0][j] + 4, "text-anchor": "end" });
      t.textContent = txt;
      gT.append(t);
    });
    const ls = tam.length - 1;
    nomesS.forEach((txt, j) => {
      const t = el("text", { x: xs[ls] + r + 7, y: ys[ls][j] + 4, "text-anchor": "start" });
      t.textContent = txt;
      gT.append(t);
      rotulosSaida.push({ t, nome: txt });
    });

    if (funcoes) {
      est.ativacoes.forEach((a, l) => {
        const x = xs[l + 1];
        if (funcoes === "grafico" || funcoes === "ambos") gT.append(glifo(a, x, 8));
        if (funcoes === "nome" || funcoes === "ambos") gT.append(pilula(a, x, funcoes === "ambos" ? 38 : 8));
      });
    }

    // Rodapé: nome, ativação e unidades de cada camada, sob a coluna dela.
    tam.forEach((n, l) => {
      const t = el("text", { x: xs[l], y: H - 4, "text-anchor": "middle", class: "tv-rodape" });
      if (l === 0) t.textContent = `entrada · ${n}`;
      else {
        const ativ = est.ativacoes ? ` · ${est.ativacoes[l - 1]}` : "";
        t.textContent = `${est.nomes[l - 1]}${ativ} · ${n}`;
      }
      gT.append(t);
    });
  }

  // ---------- mapas de calor ----------

  const eixos = Array.isArray(opts.eixos) ? opts.eixos : [0, 1];
  const resolucao = Math.max(8, Math.min(64, Number(opts.resolucao) || 24));
  let cacheMapa = null;

  function mapasAtivos(est) {
    return !!(opts.mapas && est.ativacoes && nEntradas >= 2);
  }

  // Cor opaca (misturada ao branco) para t ∈ [-1, 1]: âmbar +, roxo −.
  function rgb(t) {
    t = clamp(t);
    const a = Math.abs(t);
    const c = t >= 0 ? [245, 158, 11] : [124, 58, 237];
    return c.map(v => Math.round(255 * (1 - a) + v * a));
  }

  // Para cada pixel da grade, roda a rede e guarda a ativação de cada neurônio.
  // Só recalcula quando mudam os pesos (época) ou as entradas fora dos eixos.
  function calcularMapas(est, pesos) {
    const [a, b] = eixos;
    const fixas = entrada.map((v, i) => (i === a || i === b ? null : v));
    const chaveMapa = `${indice}|${JSON.stringify(fixas)}|${chave}`;
    if (cacheMapa && cacheMapa.chave === chaveMapa) return;

    const N = resolucao;
    const [a0, a1] = faixas[a], [b0, b1] = faixas[b];
    const valores = est.tam.map(n => Array.from({ length: n }, () => new Float32Array(N * N)));
    const x = entrada.slice();
    for (let py = 0; py < N; py++) {
      for (let px = 0; px < N; px++) {
        x[a] = a0 + ((px + 0.5) / N) * (a1 - a0);
        x[b] = b1 - ((py + 0.5) / N) * (b1 - b0);
        const acts = passagem(est, pesos, x);
        for (let l = 0; l < acts.length; l++)
          for (let j = 0; j < acts[l].length; j++) valores[l][j][py * N + px] = acts[l][j];
      }
    }

    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = N;
    const c2d = canvas.getContext("2d");
    const urls = valores.map((camada, l) => camada.map((v, j) => {
      let escala;
      if (l === 0) escala = Math.max(Math.abs(faixas[j][0]), Math.abs(faixas[j][1]), 1e-9);
      else {
        const f = est.ativacoes[l - 1];
        escala = LIMITADAS_01.has(f) || LIMITADAS_11.has(f) ? 1 : Math.max(1e-9, ...Array.from(v, Math.abs));
      }
      const img = c2d.createImageData(N, N);
      for (let p = 0; p < N * N; p++) {
        const [r, g, bb] = rgb(v[p] / escala);
        img.data[4 * p] = r; img.data[4 * p + 1] = g; img.data[4 * p + 2] = bb; img.data[4 * p + 3] = 255;
      }
      c2d.putImageData(img, 0, 0);
      return canvas.toDataURL();
    }));
    cacheMapa = { chave: chaveMapa, urls };
  }

  function desenharMapas(est, pesos, comPonto) {
    calcularMapas(est, pesos);
    const [a, b] = eixos;
    const [a0, a1] = faixas[a], [b0, b1] = faixas[b];
    const fx = (entrada[a] - a0) / ((a1 - a0) || 1);
    const fy = (entrada[b] - b0) / ((b1 - b0) || 1);
    for (const n of nos) {
      if (!n.img) continue;
      n.img.setAttribute("href", cacheMapa.urls[n.l][n.j]);
      n.img.style.display = "";
      n.circle.setAttribute("fill", "transparent");
      if (comPonto) {
        n.ponto.setAttribute("cx", n.cx - n.r + fx * 2 * n.r);
        n.ponto.setAttribute("cy", n.cy + n.r - fy * 2 * n.r);
        n.ponto.style.display = "";
      } else {
        n.ponto.style.display = "none";
      }
    }
  }

  // ---------- passagem pela rede ----------

  function passagem(est, pesos, x) {
    const acts = [x.slice()];
    for (let l = 0; l < pesos.length; l++) {
      const { kernel, bias } = pesos[l];
      const anterior = acts[l];
      const z = Array.from({ length: est.tam[l + 1] }, (_, j) => {
        let s = bias ? bias[j] : 0;
        for (let i = 0; i < anterior.length; i++) s += anterior[i] * kernel[i][j];
        return s;
      });
      acts.push(aplicar(est.ativacoes[l], z));
    }
    return acts;
  }

  // ---------- desenho ----------

  function desenhar() {
    const snap = indice >= 0 ? historico[indice] : null;
    const est = estrutura(snap);

    if (!est) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" class="tv-vazio">aguardando o treino…</text>`;
      chave = null;
      rotuloEpoca.textContent = "";
      painel.style.display = "none";
      return;
    }

    const novaChave = JSON.stringify(est);
    if (novaChave !== chave) { construir(est); chave = novaChave; }

    const pesos = pesosDe(est, snap);
    const completos = pesos.every(p => p);
    const verAtivacoes = modo === "ativacoes" && est.ativacoes;

    botoesModo.forEach(b => b.classList.toggle("ativo", b.dataset.modo === modo));
    painel.style.display = verAtivacoes ? "" : "none";
    controles.forEach((c, i) => (c.valor.textContent = entrada[i].toFixed(2)));

    if (verAtivacoes && completos) desenharAtivacoes(est, pesos);
    else desenharPesos(est, pesos);
    const comMapas = mapasAtivos(est) && completos;
    if (comMapas) desenharMapas(est, pesos, verAtivacoes);

    if (snap) {
      const ep = snap.epoca === null || snap.epoca === undefined ? indice : snap.epoca;
      rotuloEpoca.textContent = `época ${ep} · ${indice + 1}/${historico.length}`;
    } else {
      rotuloEpoca.textContent = "antes do treino";
    }
    sliderEpoca.max = Math.max(0, historico.length - 1);
    sliderEpoca.value = Math.max(0, indice);

    if (verAtivacoes && !completos) saida.textContent = "as ativações aparecem quando chegar a primeira época";
    legenda.innerHTML = verAtivacoes
      ? `<span><span class="tv-bola" style="background:rgba(245,158,11,1)"></span>ativação positiva</span>
         <span><span class="tv-bola" style="background:rgba(124,58,237,1)"></span>negativa</span>
         <span><span class="tv-bola" style="background:white;border:3px solid #b45309"></span>anel = ativado (≥ ${LIMIAR_ATIVADO * 100}% da faixa)</span>
         <span>aresta = sinal (peso × ativação de origem), azul + / vermelho −</span>`
      : `<span><span class="tv-amostra" style="background:#2563eb"></span>peso positivo</span>
         <span><span class="tv-amostra" style="background:#dc2626"></span>peso negativo</span>
         <span>espessura = |peso|</span>
         <span>${comMapas ? "" : "cor do nó = viés"}</span>`;
    if (comMapas) {
      const [a, b] = eixos;
      legenda.innerHTML += `<span>nó = mapa da resposta do neurônio: horizontal ${nomeEntrada(a)}, vertical ${nomeEntrada(b)}${verAtivacoes ? "; ponto branco = entrada atual" : ""}${nEntradas > 2 ? "; demais entradas fixas nos controles" : ""}</span>`;
    }
  }

  function desenharPesos(est, pesos) {
    for (const o of rotulosSaida) {
      o.t.textContent = o.nome;
      o.t.style.fontWeight = "";
      o.t.style.fill = "";
    }
    for (const a of arestas) {
      const p = pesos[a.l];
      if (!p) {
        a.line.setAttribute("stroke", "#e5e7eb");
        a.line.setAttribute("stroke-width", 0.6);
        a.title.textContent = `${est.nomes[a.l]}[${a.i} → ${a.j}]`;
        continue;
      }
      const w = p.kernel[a.i][a.j];
      a.line.setAttribute("stroke", corPeso(w / (maxAbs || 1)));
      a.line.setAttribute("stroke-width", espessura(Math.abs(w) / (maxAbs || 1)));
      a.title.textContent = `${est.nomes[a.l]}[${a.i} → ${a.j}]  peso ${fmt(w)}`;
    }
    for (const n of nos) {
      n.circle.setAttribute("stroke", "#374151");
      n.circle.setAttribute("stroke-width", 1);
      if (n.valor) n.valor.textContent = "";
      if (n.l === 0) {
        n.circle.setAttribute("fill", "#f3f4f6");
        n.title.textContent = `entrada ${n.j}`;
        continue;
      }
      const p = pesos[n.l - 1];
      const b = p && p.bias ? p.bias[n.j] : null;
      n.circle.setAttribute("fill", b === null ? "#f3f4f6" : corPeso(b / (maxAbs || 1)));
      n.title.textContent = `${est.nomes[n.l - 1]} unidade ${n.j}` + (b === null ? "" : `  viés ${fmt(b)}`);
    }
  }

  function desenharAtivacoes(est, pesos) {
    const acts = passagem(est, pesos, entrada);

    // Normalização por camada: entrada pela faixa; as demais pela ativação.
    const norm = acts.map((a, l) => {
      if (l === 0) return a.map((v, i) => {
        const m = Math.max(Math.abs(faixas[i][0]), Math.abs(faixas[i][1]), 1e-9);
        return v / m;
      });
      return normalizar(est.ativacoes[l - 1], a);
    });

    // Sinal em cada aresta, normalizado pelo maior |sinal| da mesma camada.
    const maxSinal = pesos.map((p, l) => {
      let m = 1e-9;
      for (let i = 0; i < est.tam[l]; i++)
        for (let j = 0; j < est.tam[l + 1]; j++) m = Math.max(m, Math.abs(p.kernel[i][j] * acts[l][i]));
      return m;
    });

    for (const a of arestas) {
      const w = pesos[a.l].kernel[a.i][a.j];
      const s = w * acts[a.l][a.i];
      const t = s / maxSinal[a.l];
      a.line.setAttribute("stroke", corPeso(t));
      a.line.setAttribute("stroke-width", espessura(Math.abs(t)));
      a.title.textContent = `${est.nomes[a.l]}[${a.i} → ${a.j}]  peso ${fmt(w)} × ${fmt(acts[a.l][a.i])} = sinal ${fmt(s)}`;
    }

    for (const n of nos) {
      const v = acts[n.l][n.j];
      const t = norm[n.l][n.j];
      const ativado = Math.abs(t) >= LIMIAR_ATIVADO;
      n.circle.setAttribute("fill", corAtivacao(t));
      n.circle.setAttribute("stroke", ativado ? (t >= 0 ? "#b45309" : "#5b21b6") : "#9ca3af");
      n.circle.setAttribute("stroke-width", ativado ? 3 : 1);
      if (n.valor) n.valor.textContent = v.toFixed(2);
      n.title.textContent = n.l === 0
        ? `entrada ${n.j} = ${fmt(v)}`
        : `${est.nomes[n.l - 1]} unidade ${n.j}: ${est.ativacoes[n.l - 1]} = ${fmt(v)}${ativado ? " (ativado)" : ""}`;
    }

    const ultima = acts[acts.length - 1];
    const escolhidos = escolher(est.ativacoes[est.ativacoes.length - 1], ultima);
    rotulosSaida.forEach((o, j) => {
      const ganhou = escolhidos.has(j);
      o.t.textContent = `${o.nome}  ${ultima[j].toFixed(2)}${ganhou ? "  ◀" : ""}`;
      o.t.style.fontWeight = ganhou ? "700" : "";
      o.t.style.fill = ganhou ? "#b45309" : "";
    });

    let texto = escolhidos.size
      ? `escolha da rede: ${[...escolhidos].map(j => rotulosSaida[j].nome).join(", ")}`
      : "nenhuma saída acima de 0,5";
    if (amostraAtual !== null) {
      texto = `amostra #${amostraAtual} · ` + texto;
      if (rotulos && rotulos[amostraAtual] !== undefined) {
        const v = rotulos[amostraAtual];
        const nome = ultima.length > 1 && Number.isInteger(v) && rotulosSaida[v] ? rotulosSaida[v].nome : v;
        texto += ` · resposta certa: ${nome}`;
      }
    }
    saida.textContent = texto;
  }

  desenhar();
}

// Camadas encadeadas: para no primeiro kernel cujo tamanho não bate com a camada anterior.
function cadeia(camadas) {
  const ok = [];
  for (const c of camadas) {
    if (!c.kernel.length || !c.kernel[0].length) break;
    if (ok.length && ok[ok.length - 1].kernel[0].length !== c.kernel.length) break;
    ok.push(c);
  }
  return ok;
}

function maxDe(snap) {
  let m = 0;
  for (const c of snap.camadas) {
    for (const row of c.kernel) for (const w of row) m = Math.max(m, Math.abs(w));
    if (c.bias) for (const b of c.bias) m = Math.max(m, Math.abs(b));
  }
  return m;
}

// Quais saídas "ganharam": com várias saídas exclusivas (softmax, linear...) é a maior;
// com sigmoide, cada saída é independente e conta se passar de 0,5.
function escolher(ativacao, valores) {
  const independentes = ativacao === "sigmoid" || ativacao === "hard_sigmoid";
  if (independentes) return new Set(valores.flatMap((v, j) => (v >= 0.5 ? [j] : [])));
  if (valores.length === 1) return new Set(valores[0] >= 0.5 ? [0] : []);
  let m = 0;
  valores.forEach((v, j) => { if (v > valores[m]) m = j; });
  return new Set([m]);
}

// Mini gráfico da função de ativação, desenhado acima da coluna da camada.
function glifo(nome, cx, y) {
  const w = 48, h = 26, x0 = cx - w / 2, meio = y + h / 2;
  const g = el("g");
  const title = el("title");
  title.textContent = `ativação: ${nome}`;
  g.append(title);
  g.append(el("rect", { x: x0, y, width: w, height: h, rx: 5, fill: "#f9fafb", stroke: "#e5e7eb" }));
  g.append(el("line", { x1: x0 + 3, y1: meio, x2: x0 + w - 3, y2: meio, stroke: "#e5e7eb" }));
  g.append(el("line", { x1: cx, y1: y + 3, x2: cx, y2: y + h - 3, stroke: "#e5e7eb" }));

  if (nome === "softmax" || nome === "log_softmax") {
    // Softmax não é por neurônio: desenha barras de uma distribuição.
    [0.15, 0.6, 0.25].forEach((p, i) => {
      const bh = p * (h - 6);
      g.append(el("rect", { x: x0 + 12 + i * 9, y: y + h - 3 - bh, width: 6, height: bh, fill: "#4b5563", rx: 1 }));
    });
    return g;
  }

  const f = ATIVACOES[nome] || ATIVACOES.linear;
  const zs = Array.from({ length: 41 }, (_, i) => -3 + (6 * i) / 40);
  const vs = zs.map(f);
  const m = Math.max(1e-9, ...vs.map(Math.abs));
  const d = zs.map((z, i) => {
    const px = cx + (z / 3) * (w / 2 - 4);
    const py = meio - (vs[i] / m) * (h / 2 - 3);
    return `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
  }).join(" ");
  g.append(el("path", { d, fill: "none", stroke: "#4b5563", "stroke-width": 1.6 }));
  return g;
}

// Pontas da aresta: no centro dos nós (recuo 0) ou na borda (recuo = raio, ou
// meio lado do quadrado: aí o recuo cresce na diagonal para encostar na aresta do quadrado).
function pontas(x1, y1, x2, y2, recuo, quadrado = false) {
  if (!recuo) return [x1, y1, x2, y2];
  const dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1;
  const cx = dx / d, cy = dy / d;
  const k = quadrado ? recuo / Math.max(Math.abs(cx), Math.abs(cy), 1e-9) : recuo;
  const ux = cx * k, uy = cy * k;
  return [x1 + ux, y1 + uy, x2 - ux, y2 - uy];
}

// Nome da ativação numa etiqueta, acima da coluna da camada.
function pilula(nome, cx, y) {
  const w = Math.max(40, nome.length * 7 + 14), h = 18;
  const g = el("g");
  g.append(el("rect", { x: cx - w / 2, y, width: w, height: h, rx: 9, fill: "#f3f4f6", stroke: "#e5e7eb" }));
  const t = el("text", { x: cx, y: y + 13, "text-anchor": "middle" });
  t.style.fontSize = "11px";
  t.style.fill = "#374151";
  t.textContent = nome;
  g.append(t);
  return g;
}
