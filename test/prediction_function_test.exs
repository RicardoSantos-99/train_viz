defmodule Tycho.PredictionFunctionTest do
  # A function where the widgets and analyses take a model: what a game allows is not in
  # the network, and a forbidden move must not count as the answer.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Predict

  setup :configure_livebook_bridge

  @n 2500

  # Three moves, of which one is not allowed, another one for each row; the data is sorted,
  # so a sample whose rows were taken for the first ones would get the wrong moves.
  setup_all do
    {x, key} = Nx.Random.normal(Nx.Random.key(2), shape: {@n, 4})
    forbidden = Nx.quotient(Nx.multiply(Nx.iota({@n}), 3), @n)
    legal = Nx.not_equal(Nx.new_axis(forbidden, 1), Nx.iota({1, 3}))
    # The best of the allowed ones, by a rule the network can learn.
    {rule, _} = Nx.Random.normal(key, shape: {4, 3})
    y = Nx.select(legal, Nx.dot(x, rule), -100.0) |> Nx.argmax(axis: 1)

    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(3)

    masked = fn params, x, rows ->
      Nx.select(Nx.take(legal, rows), Axon.predict(model, params, x), Nx.Constants.neg_infinity())
    end

    %{x: x, y: y, legal: legal, model: model, masked: masked}
  end

  defp train(ctx, run) do
    onehot = Nx.equal(Nx.new_axis(ctx.y, 1), Nx.iota({1, 3})) |> Nx.as_type(:f32)
    loss = &Axon.Losses.categorical_cross_entropy(&1, &2, from_logits: true, reduction: :mean)

    ctx.model
    |> Axon.Loop.trainer(loss, Polaris.Optimizers.adam(learning_rate: 0.01), log: 0, seed: 0)
    |> Tycho.Axon.attach(run: run)
    |> Axon.Loop.run(
      Stream.zip(Nx.to_batched(ctx.x, 100), Nx.to_batched(onehot, 100)),
      Axon.ModelState.empty(),
      epochs: 2
    )
    |> case do
      # Axon 0.8 returns the model state, 0.9 the loop state.
      %Axon.Loop.State{step_state: %{model_state: state}} -> state
      state -> state
    end
  end

  test "probabilities: the moves not allowed get none, whatever the sample and the batches",
       ctx do
    state = train(ctx, "p")
    probs = Predict.build(ctx.masked).(state, ctx.x)
    assert Nx.shape(probs) == {@n, 3}
    assert Nx.to_number(Nx.sum(Nx.select(ctx.legal, 0, probs))) == 0.0
    assert Nx.to_number(Nx.all_close(Nx.sum(probs, axes: [1]), 1.0, atol: 1.0e-4)) == 1

    # A sample of the rows: each one gets its own moves.
    {[xs], rows} = Tycho.Args.sample([ctx.x], 1300)
    sampled = Predict.build(ctx.masked, rows).(state, xs)
    assert Nx.to_number(Nx.all_close(sampled, Nx.take(probs, Nx.tensor(rows)), atol: 1.0e-5)) == 1

    # Probabilities with the forbidden ones put to 0, divided by what is left or not.
    softmax = fn params, x -> Axon.Activations.softmax(Axon.predict(ctx.model, params, x)) end
    zeroed = fn params, x, rows -> Nx.multiply(softmax.(params, x), Nx.take(ctx.legal, rows)) end

    assert Nx.to_number(Nx.all_close(Predict.build(zeroed).(state, ctx.x), probs, atol: 1.0e-4)) ==
             1

    # A function that does not need the rows, and the model itself.
    plain = fn params, x -> Axon.predict(ctx.model, params, x) end
    assert Predict.build(plain).(state, xs) == Predict.build(ctx.model).(state, xs)
  end

  test "the analyses follow the function, in training", ctx do
    slices = Tycho.Slices.track(ctx.masked, ctx.x, ctx.y, samples: 1200, id: :pf_slices)
    unmasked = Tycho.Slices.track(ctx.model, ctx.x, ctx.y, samples: 1200, id: :pf_plain)
    examples = Tycho.Examples.track(ctx.masked, ctx.x, ctx.y, samples: 300, id: :pf_examples)
    calibration = Tycho.Calibration.track(ctx.masked, ctx.x, ctx.y, samples: 300, id: :pf_cal)

    # A number: the score of the best move allowed.
    best = fn params, x, rows ->
      ctx.masked.(params, x, rows) |> Nx.reduce_max(axes: [1], keep_axes: true)
    end

    target = Nx.reduce_max(ctx.x, axes: [1])
    regression = Tycho.Regression.track(best, ctx.x, target, samples: 300, id: :pf_regression)

    state = train(ctx, "pf")

    expected = fn samples ->
      {[y], rows} = Tycho.Args.sample([ctx.y], samples)
      answers = Predict.build(ctx.masked).(state, ctx.x) |> Nx.argmax(axis: 1)
      Nx.mean(Nx.not_equal(Nx.take(answers, Nx.tensor(rows)), y)) |> Nx.to_number()
    end

    last = Tycho.Slices.result(slices).last
    assert_in_delta last.error, expected.(1200), 1.0e-6
    # Without the function it is blamed for moves it could not have made.
    assert Tycho.Slices.result(unmasked).last.error > last.error + 0.1

    wrong = for e <- Tycho.Examples.result(examples).examples, e.predicted != e.label, do: e
    assert_in_delta length(wrong) / 300, expected.(300), 1.0e-6

    assert %{accuracy: accuracy, ece: ece, nll: nll} = Tycho.Calibration.result(calibration).last
    assert_in_delta 1 - accuracy, expected.(300), 1.0e-6
    assert is_number(ece) and is_number(nll)

    assert %{metrics: metrics} = Tycho.Regression.result(regression)
    assert is_number(List.last(metrics).rmse)

    for tracker <- [slices, unmasked], do: Tycho.Slices.stop(tracker)
    Tycho.Examples.stop(examples)
    Tycho.Calibration.stop(calibration)
    Tycho.Regression.stop(regression)
  end

  test "the widgets take it, and the landscape and the attributions", ctx do
    {f, x, y} = {ctx.masked, ctx.x, ctx.y}
    moves = ~w(left up right)

    # The loss of the probabilities: a forbidden move has no score to compare.
    loss = fn y, scores ->
      p = scores |> Predict.probabilities() |> Nx.take_along_axis(Nx.new_axis(y, 1), axis: 1)
      p |> Nx.max(1.0e-7) |> Nx.log() |> Nx.mean() |> Nx.negate()
    end

    widgets = [
      confusion: Tycho.Kino.Confusion.new(f, x, y, classes: moves, samples: 400, id: :pf1),
      examples: Tycho.Kino.Examples.new(f, x, y, classes: moves, samples: 400, id: :pf2),
      calibration: Tycho.Kino.Calibration.new(f, x, y, samples: 400, id: :pf3),
      slices: Tycho.Kino.Slices.new(f, x, y, classes: moves, samples: 400, id: :pf4),
      landscape:
        Tycho.Kino.Landscape.new(f, x, y, loss: loss, resolution: 5, samples: 64, id: :pf5),
      sharpness: Tycho.Kino.Sharpness.new(f, x, y, loss: loss, samples: 64, id: :pf6)
    ]

    attribution =
      Tycho.Kino.Attribution.new(f, x, y: y, classes: moves, examples: 5, id: :pf7)

    state = train(ctx, "pfw")
    Process.sleep(1500)

    for {name, w} <- widgets do
      data = connect(w, nil, 20_000)
      refute data[:error], "#{name}: #{inspect(data[:error])}"
      assert inspect(data, limit: :infinity) != ""
      refute inspect(data, limit: :infinity) =~ ~r/:nan|:infinity|:neg_infinity/, "#{name}"
    end

    epochs = connect(attribution).epochs
    push_event(attribution, "explain", %{"example" => 3, "key" => List.last(epochs).key})

    assert_send_event(
      attribution,
      "explained",
      %{example: 3, probabilities: p, values: values, check: check, score: score},
      5000
    )

    row = Enum.at(connect(attribution).indices, 3)
    forbidden = ctx.legal[row] |> Nx.to_list() |> Enum.find_index(&(&1 == 0))
    assert Enum.at(p, forbidden) == 0.0 and Enum.all?(values, &is_number/1)
    assert is_number(check) and is_number(score)

    # The same, without Kino: the row must be said.
    explain = Tycho.Attribution.explainer(f)
    assert_raise ArgumentError, ~r/say it with row:/, fn -> explain.(state, x[3..3], []) end
    by_model = Tycho.Attribution.explainer(ctx.model)
    class = rem(forbidden + 1, 3)
    a = explain.(state, x[row..row], row: row, class: class)
    b = by_model.(state, x[row..row], class: class)
    assert Nx.to_number(Nx.all_close(a.attribution, b.attribution, atol: 1.0e-4)) == 1

    # A function that does not ask for the rows explains the same.
    plain = Tycho.Attribution.explainer(fn params, x -> Axon.predict(ctx.model, params, x) end)
    c = plain.(state, x[row..row], class: class)
    assert Nx.to_number(Nx.all_close(c.attribution, b.attribution, atol: 1.0e-4)) == 1

    for i <- 1..7, do: Tycho.stop(:"pf#{i}")
  end

  test "what is not a prediction function is told", ctx do
    {x, y} = {ctx.x, ctx.y}
    run = fn fun -> Predict.build(fun).(%{}, x) end

    assert_raise ArgumentError, ~r/fn params, x -> ... end or fn params, x, rows/, fn ->
      Tycho.Slices.track(fn x -> x end, x, y)
    end

    assert_raise ArgumentError, ~r/a row per row of x \(1024\), got: shape \{3\}/, fn ->
      run.(fn _, _ -> Nx.tensor([1, 2, 3]) end)
    end

    assert_raise ArgumentError, ~r/must return a tensor .*got: :ok/, fn ->
      run.(fn _, _, _ -> :ok end)
    end

    # These draw the layers: a function has none.
    for new <- [
          &Tycho.Kino.Embeddings.new(&1, x, y),
          &Tycho.Kino.Conv.new(&1, x),
          &Tycho.Kino.Decision.new(&1, x, y)
        ] do
      assert_raise ArgumentError, ~r/inside the layers of the model/, fn -> new.(ctx.masked) end
    end
  end
end
