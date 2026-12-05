# Roda o treino do marco 1 sem Livebook e confere os eventos emitidos.
# Uso: mix run scripts/verificar.exs
{:ok, _} = Agent.start_link(fn -> [] end, name: :eventos)
TreinoViz.ouvir(:verificar, fn m, meta -> Agent.update(:eventos, &[{m, meta} | &1]) end)

key = Nx.Random.key(42)
{a, key} = Nx.Random.normal(key, -1.5, 0.8, shape: {200, 2})
{b, _} = Nx.Random.normal(key, 1.5, 0.8, shape: {200, 2})
x = Nx.concatenate([a, b])
y = Nx.concatenate([Nx.broadcast(0.0, {200, 1}), Nx.broadcast(1.0, {200, 1})])

# Widgets também precisam funcionar fora do Livebook (só não renderizam).
_ = TreinoViz.Kino.curvas()
_ = TreinoViz.Kino.fronteira(x, y)

dados = Stream.zip(Nx.to_batched(x, 20, leftover: :discard), Nx.to_batched(y, 20, leftover: :discard))

modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

modelo
|> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.sgd(learning_rate: 0.1), log: 0)
|> Axon.Loop.metric(:accuracy)
|> TreinoViz.Axon.anexar(a_cada: 5)
|> Axon.Loop.run(dados, Axon.ModelState.empty(), epochs: 10)

eventos = Agent.get(:eventos, &Enum.reverse/1)
passos = for {m, %{tipo: :passo} = meta} <- eventos, do: {meta.passo, m}
epocas = for {_, %{tipo: :epoca} = meta} <- eventos, do: meta

IO.inspect(length(passos), label: "eventos de passo (esperado 40)")
IO.inspect(length(epocas), label: "eventos de época (esperado 10)")
IO.inspect(hd(passos), label: "primeiro passo")
IO.inspect(List.last(passos), label: "último passo")
IO.inspect(Map.keys(hd(epocas).params), label: "camadas")
