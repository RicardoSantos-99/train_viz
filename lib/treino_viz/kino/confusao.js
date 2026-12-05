// Widget do TreinoViz.Kino.Confusao: matriz de confusão por época, métricas por
// classe e os exemplos de cada célula (erros mais confiantes primeiro).

import { passagem, pesosDaTopologia } from "./rede.js";

const MAX_HIST = 500, MAX_LISTA = 25;

export function init(ctx, payload) {
  const opts = payload.opts;
  const topo = opts.topologia;
  const historico = payload.historico;
  const X = opts.amostras, Y = opts.rotulos;
  const ativacoes = topo.camadas.map(c => c.ativacao);
  const ultima = topo.camadas[topo.camadas.length - 1];
  const binario = ultima.unidades === 1;
  const limiar = ["sigmoid", "hard_sigmoid"].includes(ultima.ativacao) ? 0.5 : 0;
  const K = binario ? 2 : ultima.unidades;
  const classes = Array.from({ length: K }, (_, k) => (opts.classes && opts.classes[k]) ?? (binario ? String(k) : `classe ${k}`));
  const nomeEntrada = i => (opts.entradas && opts.entradas[i]) || `x${i + 1}`;

  let indice = historico.length - 1;
  let aoVivo = true;
  let selecionada = null; // [certa, prevista]
  let cache = { indice: null };

  ctx.root.innerHTML = `
    <style>
      .tc { font-family: Inter, system-ui, sans-serif; color: #1f2937; font-size: 13px; }
      .tc-topo { display: flex; gap: 12px; align-items: baseline; margin-bottom: 8px; flex-wrap: wrap; }
      .tc-titulo { font-weight: 600; font-size: 15px; }
      .tc-info { color: #6b7280; font-variant-numeric: tabular-nums; }
      .tc-corpo { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
      table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .tc-mat td, .tc-mat th { padding: 0; }
      .tc-mat th { font-weight: 500; color: #4b5563; font-size: 12px; padding: 3px 6px; }
      .tc-mat th.tc-lin { text-align: right; }
      .tc-cel { width: 70px; height: 52px; text-align: center; cursor: pointer; border: 2px solid white; border-radius: 6px; }
      .tc-cel:hover { border-color: #111827; }
      .tc-cel.sel { border-color: #111827; box-shadow: inset 0 0 0 1px #111827; }
      .tc-cel b { display: block; font-size: 15px; }
      .tc-cel small { opacity: .8; }
      .tc-eixo { color: #6b7280; font-size: 12px; }
      .tc-met td, .tc-met th { padding: 3px 8px; text-align: right; border-bottom: 1px solid #f3f4f6; }
      .tc-met th { color: #6b7280; font-weight: 500; }
      .tc-met td:first-child, .tc-met th:first-child { text-align: left; }
      .tc-lista { margin-top: 12px; max-height: 320px; overflow: auto; }
      .tc-lista table { font-size: 12px; }
      .tc-lista td, .tc-lista th { padding: 3px 8px; text-align: right; border-bottom: 1px solid #f3f4f6; }
      .tc-lista th { color: #6b7280; font-weight: 500; position: sticky; top: 0; background: white; }
      .tc-dica { color: #9ca3af; }
      .tc-linha { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
      .tc-epocas { flex: 1; }
    </style>
    <div class="tc">
      <div class="tc-topo"><span class="tc-titulo">Matriz de confusão</span><span class="tc-info tc-epoca"></span><span class="tc-info tc-acc"></span></div>
      <div class="tc-corpo">
        <div>
          <div class="tc-eixo" style="margin-left:90px">prevista pela rede →</div>
          <table class="tc-mat"></table>
          <div class="tc-eixo">↑ classe certa (linhas) · % da linha</div>
        </div>
        <div><table class="tc-met"></table></div>
      </div>
      <div class="tc-lista"><span class="tc-dica">clique numa célula para ver os exemplos</span></div>
      <div class="tc-linha">
        <span>época</span>
        <input type="range" class="tc-epocas" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="tc-vivo" checked> ao vivo</label>
      </div>
    </div>`;

  const $ = s => ctx.root.querySelector(s);
  const mat = $(".tc-mat"), met = $(".tc-met"), lista = $(".tc-lista");
  const slider = $(".tc-epocas"), vivo = $(".tc-vivo");

  slider.addEventListener("input", () => {
    indice = Number(slider.value);
    aoVivo = indice === historico.length - 1;
    vivo.checked = aoVivo;
    desenhar();
  });
  vivo.addEventListener("change", () => {
    aoVivo = vivo.checked;
    if (aoVivo) { indice = historico.length - 1; desenhar(); }
  });
  // Os eventos só guardam o snapshot; o desenho vem depois, num setTimeout: assim um
  // evento entregue ainda durante o init não usa nada antes de existir, e uma rajada
  // de eventos vira um desenho só.
  let agendado = false;
  function agendar() {
    if (agendado) return;
    agendado = true;
    setTimeout(() => { agendado = false; desenhar(); }, 30);
  }
  ctx.handleEvent("snapshot", snap => {
    historico.push(snap);
    if (historico.length > MAX_HIST) { historico.shift(); indice = Math.max(0, indice - 1); }
    slider.max = historico.length - 1;
    if (aoVivo) { indice = historico.length - 1; agendar(); }
  });

  // Previsões de todas as amostras com os pesos da época mostrada.
  function prever(pesos) {
    if (cache.indice === indice && cache.n === historico.length) return cache.r;
    const r = X.map(x => {
      const acts = passagem(pesos, ativacoes, x);
      const out = acts[acts.length - 1];
      if (binario) {
        const p = out[0];
        const prob = limiar === 0.5 ? p : 1 / (1 + Math.exp(-p));
        return { classe: p >= limiar ? 1 : 0, probs: [1 - prob, prob] };
      }
      let m = 0;
      out.forEach((v, k) => { if (v > out[m]) m = k; });
      let probs = out;
      if (ultima.ativacao !== "softmax") {
        const mx = Math.max(...out), e = out.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
        probs = e.map(v => v / s);
      }
      return { classe: m, probs };
    });
    cache = { indice, n: historico.length, r };
    return r;
  }

  function desenhar() {
    const snap = indice >= 0 ? historico[indice] : null;
    const pesos = pesosDaTopologia(topo, snap);
    slider.max = Math.max(0, historico.length - 1);
    slider.value = Math.max(0, indice);
    if (!snap || pesos.some(p => !p)) {
      $(".tc-epoca").textContent = "aguardando a primeira época…";
      return;
    }
    $(".tc-epoca").textContent = `época ${snap.epoca ?? indice} · ${indice + 1}/${historico.length}`;

    const prev = prever(pesos);
    const M = Array.from({ length: K }, () => new Array(K).fill(0));
    prev.forEach((p, i) => { const c = Y[i]; if (c >= 0 && c < K) M[c][p.classe]++; });
    const total = X.length;
    const certas = M.reduce((s, linha, k) => s + linha[k], 0);
    $(".tc-acc").textContent = `· acurácia ${((certas / total) * 100).toFixed(1)}% (${certas}/${total})`;

    // Matriz: diagonal em verde, erros em vermelho, intensidade pela fração da linha.
    let html = `<tr><th></th>${classes.map(c => `<th>${c}</th>`).join("")}</tr>`;
    M.forEach((linha, c) => {
      const soma = linha.reduce((a, b) => a + b, 0) || 1;
      html += `<tr><th class="tc-lin">${classes[c]}</th>`;
      linha.forEach((n, p) => {
        const f = n / soma;
        const cor = c === p ? `rgba(16, 185, 129, ${0.1 + 0.8 * f})` : `rgba(220, 38, 38, ${n ? 0.12 + 0.8 * f : 0.03})`;
        const escuro = f > 0.55;
        const sel = selecionada && selecionada[0] === c && selecionada[1] === p ? " sel" : "";
        html += `<td class="tc-cel${sel}" data-c="${c}" data-p="${p}" style="background:${cor};color:${escuro ? "white" : "#111827"}">
                   <b>${n}</b><small>${(f * 100).toFixed(0)}%</small></td>`;
      });
      html += "</tr>";
    });
    mat.innerHTML = html;
    mat.querySelectorAll(".tc-cel").forEach(td => td.addEventListener("click", () => {
      selecionada = [Number(td.dataset.c), Number(td.dataset.p)];
      desenhar();
    }));

    // Precisão, revocação e F1 por classe.
    let m = `<tr><th>classe</th><th>precisão</th><th>revocação</th><th>F1</th><th>amostras</th></tr>`;
    for (let k = 0; k < K; k++) {
      const vp = M[k][k];
      const previstas = M.reduce((s, linha) => s + linha[k], 0);
      const reais = M[k].reduce((a, b) => a + b, 0);
      const prec = previstas ? vp / previstas : 0, rev = reais ? vp / reais : 0;
      const f1 = prec + rev ? (2 * prec * rev) / (prec + rev) : 0;
      const pct = v => `${(v * 100).toFixed(1)}%`;
      m += `<tr><td>${classes[k]}</td><td>${pct(prec)}</td><td>${pct(rev)}</td><td>${pct(f1)}</td><td>${reais}</td></tr>`;
    }
    met.innerHTML = m;

    if (selecionada) listar(prev, ...selecionada);
  }

  // Exemplos da célula escolhida; nos erros, os mais confiantes primeiro.
  function listar(prev, c, p) {
    const itens = [];
    prev.forEach((r, i) => { if (Y[i] === c && r.classe === p) itens.push({ i, conf: r.probs[p], r }); });
    itens.sort((a, b) => b.conf - a.conf);
    const titulo = c === p
      ? `${itens.length} acertos de “${classes[c]}”`
      : `${itens.length} erros: era “${classes[c]}”, a rede disse “${classes[p]}” (mais confiantes primeiro)`;
    if (!itens.length) { lista.innerHTML = `<b>${titulo}</b>`; return; }
    const nIn = X[0].length;
    const cab = `<tr><th>#</th>${Array.from({ length: nIn }, (_, j) => `<th>${nomeEntrada(j)}</th>`).join("")}
                 ${classes.map(k => `<th>p(${k})</th>`).join("")}</tr>`;
    const linhas = itens.slice(0, MAX_LISTA).map(({ i, r }) =>
      `<tr><td>${i}</td>${X[i].map(v => `<td>${v.toFixed(3)}</td>`).join("")}
       ${r.probs.map((q, k) => `<td style="${k === p ? "font-weight:700" : ""}">${q.toFixed(3)}</td>`).join("")}</tr>`).join("");
    const mais = itens.length > MAX_LISTA ? `<div class="tc-dica">mostrando ${MAX_LISTA} de ${itens.length}</div>` : "";
    lista.innerHTML = `<b>${titulo}</b><table>${cab}${linhas}</table>${mais}`;
  }

  desenhar();
}
