# Training from a script, without Livebook: a small convolutional network on MNIST,
# its progress in the terminal, the run recorded to runs/, and a report to open in any
# browser, offline.
#
#     elixir examples/mnist.exs          # 3 epochs
#     elixir examples/mnist.exs 5
#
# Writes runs/mnist-<time>.tvr and mnist-report.html in the current folder.
Mix.install([
  {:train_viz, path: Path.join(__DIR__, "..")},
  {:axon, "~> 0.8.0"},
  {:exla, ">= 0.0.0"},
  # fine 0.2 does not compile with EXLA 0.13; drop this line when a newer EXLA fixes it.
  {:fine, "~> 0.1.0", override: true},
  {:scidata, "~> 0.1"},
  # The report's widgets (Health, Histograms, Performance...) run on Kino, even here.
  {:kino, "~> 0.14"}
])

Nx.global_default_backend(EXLA.Backend)
Nx.Defn.global_default_options(compiler: EXLA)

epochs =
  case System.argv() do
    [n] -> String.to_integer(n)
    [] -> 3
  end

IO.puts("Loading MNIST...")
{{images, _, _}, {labels, _, _}} = Scidata.MNIST.download()
{{test_images, _, _}, {test_labels, _, _}} = Scidata.MNIST.download_test()

to_x = fn bytes, n ->
  bytes |> Nx.from_binary(:u8) |> Nx.reshape({n, 28, 28, 1}) |> Nx.divide(255.0)
end

to_y = fn bytes ->
  bytes |> Nx.from_binary(:u8) |> Nx.new_axis(1) |> Nx.equal(Nx.iota({1, 10})) |> Nx.as_type(:f32)
end

x = to_x.(images, 60_000)
y = to_y.(labels)
x_test = to_x.(test_images, 10_000)
y_test = to_y.(test_labels)

model =
  Axon.input("x", shape: {nil, 28, 28, 1})
  |> Axon.conv(8, kernel_size: 3, activation: :relu)
  |> Axon.max_pool(kernel_size: 2)
  |> Axon.conv(16, kernel_size: 3, activation: :relu)
  |> Axon.max_pool(kernel_size: 2)
  |> Axon.flatten()
  |> Axon.dense(10, activation: :softmax)

data =
  Stream.zip(
    Nx.to_batched(x, 128, leftover: :discard),
    Nx.to_batched(y, 128, leftover: :discard)
  )

# One line per epoch, a progress bar during it, and the problems TrainViz.Health finds.
TrainViz.Terminal.start()

model
|> Axon.Loop.trainer(
  :categorical_cross_entropy,
  Polaris.Optimizers.adam(learning_rate: 1.0e-3),
  log: 0
)
|> Axon.Loop.metric(:accuracy)
|> TrainViz.Axon.attach(
  run: "mnist",
  every: 20,
  model: model,
  loss: :categorical_cross_entropy,
  hyperparams: [optimizer: :adam, lr: 1.0e-3, batch: 128],
  validation: {x_test[0..1999], y_test[0..1999]},
  gradients: {x[0..255], y[0..255]},
  record: [path: "runs", data: x, note: "examples/mnist.exs"]
)
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: epochs)

# The run just recorded: the most recent in the folder.
[run | _] = TrainViz.Runs.list("runs", name: "mnist")
path = TrainViz.Report.write(run, "mnist-report.html")
IO.puts("\nReport: #{Path.expand(path)}")
