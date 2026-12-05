# Runs the milestone 1 training without Livebook and checks the emitted events.
# Usage: mix run scripts/check.exs
{:ok, _} = Agent.start_link(fn -> [] end, name: :events)
TrainViz.listen(:check, fn m, meta -> Agent.update(:events, &[{m, meta} | &1]) end)

key = Nx.Random.key(42)
{a, key} = Nx.Random.normal(key, -1.5, 0.8, shape: {200, 2})
{b, _} = Nx.Random.normal(key, 1.5, 0.8, shape: {200, 2})
x = Nx.concatenate([a, b])
y = Nx.concatenate([Nx.broadcast(0.0, {200, 1}), Nx.broadcast(1.0, {200, 1})])

# Widgets must also work outside Livebook (they just do not render).
_ = TrainViz.Kino.curves()
_ = TrainViz.Kino.boundary(x, y)

data = Stream.zip(Nx.to_batched(x, 20, leftover: :discard), Nx.to_batched(y, 20, leftover: :discard))

model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

model
|> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.sgd(learning_rate: 0.1), log: 0)
|> Axon.Loop.metric(:accuracy)
|> TrainViz.Axon.attach(every: 5)
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 10)

events = Agent.get(:events, &Enum.reverse/1)
steps = for {m, %{type: :step} = meta} <- events, do: {meta.step, m}
epochs = for {_, %{type: :epoch} = meta} <- events, do: meta

IO.inspect(length(steps), label: "step events (expected 39: the first iteration is skipped)")
IO.inspect(length(epochs), label: "epoch events (expected 10)")
IO.inspect(hd(steps), label: "first step")
IO.inspect(List.last(steps), label: "last step")
IO.inspect(Map.keys(hd(epochs).params), label: "layers")
