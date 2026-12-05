# TreinoViz

Visualização de treino de redes neurais em Elixir, no Livebook.

O treino só **emite eventos** (`TreinoViz.emitir/2`, via `:telemetry`) e os widgets só **escutam**.
Assim o mesmo visualizador serve para um perceptron escrito à mão, para um `Axon.Loop`
e, mais tarde, para algoritmos genéticos.

## O que já existe

* `TreinoViz.Axon.anexar/2`: liga um `Axon.Loop` aos visualizadores, emitindo a cada N passos.
* `TreinoViz.Kino.curvas/1`: curvas de métricas ao vivo.
* `TreinoViz.Kino.fronteira/3`: fronteira de decisão de um classificador linear em 2D.
* `TreinoViz.Kino.Decisao`: mapa de decisão grande de qualquer rede densa: classe escolhida
  em cada ponto, fronteira suave, amostras com os erros destacados, leitura sob o mouse.
* `TreinoViz.Kino.Histogramas`: distribuições por camada a cada época: pesos (agora × início
  e percentis no tempo), gradientes e ativações, com neurônios mortos e saturados.
* `TreinoViz.Kino.Confusao`: matriz de confusão a cada época, com precisão, revocação e F1
  por classe; clique numa célula para ver os exemplos, os erros mais confiantes primeiro.
* `TreinoViz.Kino.Comparar`: várias execuções sobrepostas, uma cor por execução, com
  suavização como no TensorBoard e uma tabela com a última e a melhor de cada métrica.
* `execucao:` em `TreinoViz.Axon.anexar/2` e nos widgets separa treinos no mesmo notebook;
  `hiperparametros:` registra a configuração de cada um.
* `TreinoViz.Kino.Grafo`: a rede como grafo, montada a partir do modelo Axon:
  pesos, ativações para uma entrada, mapas de calor por neurônio, nomes de entradas
  e saídas, controle de épocas. Veja as opções em `TreinoViz.Kino.Grafo`.

## Notebooks

* `notebooks/marco1_perceptron.livemd`: perceptron, curvas e fronteira.
* `notebooks/rede_como_grafo.livemd`: XOR com o grafo e mapas de calor.
* `notebooks/jogo.livemd`: agente de jogo com entradas e saídas nomeadas, mapa de decisão,
  matriz de confusão e comparação de estilos.
* `notebooks/diagnostico.livemd`: treino saudável × taxa alta demais, com histogramas.
* `notebooks/comparar.livemd`: o mesmo XOR com cinco configurações de otimizador e taxa.

## Testes

```bash
mix test
```
