# When the target is a number

Examples, Confusion and Decision assume classes. When the network predicts a number (a
price, a duration, a temperature), the questions are others: how far the predictions
are, for which examples, and whether the errors have a shape.

## Before training

`Tycho.Kino.Data` (and `Tycho.Data.check/3`) sees a numeric target and adds a
**Target** tab:

```elixir
Tycho.Kino.Data.new(x_train, y_train, test: {x_val, y_val}, features: names)
```

* its distribution in train and test, side by side, with their statistics and the
  largest gap between them (Kolmogorov-Smirnov): a split by time or place often shows
  here;
* values far from the others (more than 3.5 robust standard deviations from the median,
  measured with the median absolute deviation, which the extreme values themselves do
  not move): typos, unit errors, or a genuine long tail;
* **a cap**: many rows at exactly the largest (or smallest) value, as when a census
  records every value above a limit as the limit. The model cannot learn past it;
* a long tail (skewness above 1.5): predicting the log often trains better;
* each feature's correlation with the target, Pearson and Spearman (any relation that
  only goes up or down). One near ±1 is flagged as critical: a feature computed from the
  target, or measured after it, gives it away and will not be there when predicting.

A target with a few integer values (a rating from 1 to 5) looks like classes: pass
`task: :regression`.

## During training

```elixir
Tycho.Kino.Regression.new(model, x_val, y_val, features: names, target: "price")
```

![Predicted against actual prices, and the residuals](images/regression.png)

Rendered before the training, it predicts `x_val` at the end of every epoch (from the
weights in the epoch events of `Tycho.Axon.attach/2`), with a slider and ▶:

* **predicted × actual**, with the diagonal where they would be equal;
* **residuals × prediction** and **residuals × a feature** (chosen from a list), with
  the mean residual in bins: a curve means the model missed a shape, a funnel an error
  that grows with the value (try the log of the target), a pattern against a feature
  something it has not captured;
* **the histogram of the residuals**, with a normal curve of the same spread;
* the metrics at the epoch: R², RMSE, MAE, bias (the mean residual) and the largest
  error, and RMSE by epoch;
* **largest errors** and **errors that grew**: examples whose mean error over the last
  fifth of the epochs is clearly above the lowest it had before (a fifth of the target's
  spread, and half again). Many of them while the training loss still falls is
  overfitting, example by example.

Clicking an example shows its prediction over the epochs and its inputs, and picks it
out in every chart; with `Tycho.Selection`, in the other widgets on the same data
too.

### A transformed target

A model trained on a standardized or log target predicts in those units. Give the
widget the inverse, and everything is measured in the target's own units:

```elixir
Tycho.Kino.Regression.new(model, x_val, Nx.log(y_val), inverse: &Nx.exp/1)
```

With several outputs, `output:` picks the column.

## Without a notebook

```elixir
tracker = Tycho.Regression.track(model, x_val, y_val)
# ... train ...
result = Tycho.Regression.result(tracker)
List.last(result.metrics)   # %{r2, rmse, mae, bias, max_error, n, mse, epoch}
result.worst                # rows of x_val, largest error first
result.growing              # rows whose error grew
Tycho.Regression.stop(tracker)
```

`Tycho.Regression.metrics/2` computes the metrics of any two lists.

[`regression.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/regression.livemd) (*EXLA*) goes through all of it on California housing
prices: a capped target, a leak made on purpose, the errors' geography, and a second
training on the log of the price without the capped districts.
