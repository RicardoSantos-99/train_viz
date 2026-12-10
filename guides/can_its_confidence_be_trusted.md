# Can its confidence be trusted?

A classifier gives a probability with each answer. Accuracy says how often the answer
is right; calibration says whether the probability means what it says: among the
predictions made with 90% confidence, are 90% right? It matters as soon as something
is decided from the probability: a threshold, a ranking, sending the uncertain cases to
a person, combining models.

Deep networks trained long are usually *overconfident*: they say 99% and are right 90%
of the time. It does not show in the accuracy, and it grows while the accuracy holds.

## During training

```elixir
Tycho.Kino.Calibration.new(model, x_val, y_val, classes: ["cat", "dog", "bird"])
```

![An overconfident network: the reliability diagram and what a temperature would fix](images/calibration.png)

Rendered before the training, it predicts `x_val` at the end of every epoch (from the
weights in the epoch events of `Tycho.Axon.attach/2`), with a slider and ▶:

* **the reliability diagram**: the predictions grouped by their confidence; each bar is
  the share right in its group, the dashed diagonal where it would equal the
  confidence. Red between a bar and the diagonal: overconfident there; blue:
  underconfident. Faint bars hold few predictions: their height is noise;
* **the confidence of the predictions**, right and wrong: a calibrated model can still
  be of little use if every prediction sits near the same confidence;
* **confidence and accuracy by epoch**: the space between the two lines is the gap;
* **ECE and NLL by epoch**, solid, and dashed what they would be after temperature
  scaling (below);
* the metrics at the epoch, and the findings in words.

The selector next to the slider switches from the predicted class's confidence to the
probability of one class. For a binary classifier, class 1 gives the usual diagram: of
the examples given a probability of 0.3 of being positive, are 30% positive?
(`class: 1` opens the widget on it.)

The same without a widget, for a script or a test:

```elixir
tracker = Tycho.Calibration.track(model, x_val, y_val)
# ... train ...
Tycho.Calibration.result(tracker).findings
```

Or after it, for a model you already have:

```elixir
probs = Axon.predict(model, state, x_test)
Tycho.Calibration.observe(probs, y_test).findings
```

The probabilities are one column per class, or the single one of a sigmoid.

## What the numbers mean

* **ECE** (expected calibration error): the gap between confidence and accuracy in
  each group, weighted by its size. Below 0.03 is well calibrated for most uses; 0.1
  means the probabilities are off by 10 points on average.
* **Gap**: the mean confidence minus the accuracy. Positive is overconfident.
* **NLL**: the validation loss of a classifier (cross-entropy of the true class). A
  confident mistake costs it a lot, so it is the first to rise when the confidence
  outgrows the correctness: an NLL climbing while the accuracy holds is
  overconfidence, not a worse model at answering.
* **Brier**: the squared distance between the probabilities and the one-hot answer;
  between the two in how much it punishes a confident mistake.

## Confidence that outgrows correctness

On the validation set, a long training often goes like this: the accuracy rises, then
flattens; the NLL falls, then climbs back. From that point the training keeps lowering
its own loss by making its probabilities more extreme, not by being right more often.
The widget says from which epoch ("Confidence outgrew correctness from epoch 31").

Stopping there (early stopping on the validation loss, not on the accuracy) keeps
honest probabilities. So does what follows, which costs no accuracy: when the accuracy was
still rising after that epoch, stopping there gives up what it won since (see [Is it
generalizing?](generalizing.md#the-loss-climbs-and-the-accuracy-too)), and the finding says
so.

## Temperature scaling

Divide the logits by one number `T` before the softmax. It changes no prediction (the
largest logit stays the largest) and only how sure the model is: `T > 1` softens,
`T < 1` sharpens. `T` is fitted on a validation set by minimizing the NLL.

The widget fits it at every epoch and shows what it would give (the dashed lines, and
the temperature chip). To use it:

```elixir
probs_val = Axon.predict(model, state, x_val)
fit = Tycho.Calibration.temperature(probs_val, Nx.to_flat_list(y_val))
fit.t                                   # e.g. 1.8

probs_test = Axon.predict(model, state, x_test) |> Tycho.Calibration.scale(fit.t)
Tycho.Calibration.measure(probs_test, Nx.to_flat_list(y_test)).ece
```

Fit `T` on one set and judge it on another: on the set it was fitted to, it always looks
a little better than it is. `scale/2` takes probabilities (it takes their log as the
logits); dividing the logits of the model's last layer by `T` is the same.

It says "would fix most of it" when the ECE would at least halve, and "part of it" from a
fifth less. When only the mistakes would cost less (a lower NLL at about the same ECE), it
says that.

When `T` does not fix it (the reliability bars far from the diagonal in a shape a
single number cannot bend), the miscalibration differs between kinds of examples:
look at it class by class, and at the examples it is most confidently wrong about
(`Tycho.Kino.Examples`, its "mislabeled" and "never learned" tabs).

## Answer by answer

An average does not see a rare class. In a public set of card payments, 1 in 600 is a fraud.
To find more of them, a network was trained with a weight of 545 on their loss, which is how
much rarer they are. Over 42,721 payments kept aside its confidence and its accuracy agree:
an ECE of 0.021, well calibrated. When it answers "fraud" it says 70.7% on average, and it is
right 10.2% of the 645 times. So the confidence is also compared answer by answer:

> **Too sure when it answers fraud.** It says 70.7% on average, and it is right 10.2% of the
> 645 times.

It is told of an answer given 10 times or more, 5 points or more from how often it is right,
and by more than chance gives. In 2,760 models that are right exactly as often as they say, it
was never told.

With a weight in the loss (or with copies of the rare rows) this is what to expect: the
network learned the probabilities of the weighted data, where a fraud is as common as the
rest. A temperature does not fix it, as it moves all the answers alike. For two classes, with
the weight `w` on class 1, this takes the weight back:

```elixir
p = probabilities[[.., 1]]
Nx.divide(p, Nx.add(p, Nx.multiply(w, Nx.subtract(1, p))))
```

With weights of 10, 50 and 545, the mean probability of fraud came to 0.16%, 0.16% and 0.18%,
and 0.16% of the payments are. The order of the payments does not change, so neither do the
ones found with a threshold that moves along.

Two other things it says of rare classes:

* **Too few followed to judge**: the widget follows 2000 rows by default, evenly spaced, and
  none of the 57 frauds of the validation set was among them. `samples:` takes more, and the
  finding says how many are enough. Or give it rows chosen for it.
* The health panel compares the accuracy with that of always giving the most common answer
  ([Is something broken?](something_broken.md#accuracy-with-a-rare-class)).

Without a weight, the same happens to classes that are taken for one another. A network that
tells what people are doing from the sensors of their phones has an ECE of 0.015. When it
answers "standing" it says 91.3% and is right 77.0% of the time; when it answers "sitting",
82.0% and 96.4%.

## A model with one answer

Of 1003 photos of skin in a public dataset, 67% are moles. A network that calls every one of
them a mole, with 67% of confidence, is perfectly calibrated and of no use. Neither number
says so, and the findings do:

> **The same answer to every example: mole.** All 1003 got it, and 671 are of it: the
> accuracy (66.9%) is its share of the examples, the largest. The answers tell no example
> from another.

More often it is some of the classes. Trained for 10 epochs, a small network is right 67.1%
of the time and never answers melanoma, nor three other classes ("Never its answer"; a class
counts from 10 examples on). Training longer brings some of them back, and a weight in the
loss more of them, as a trade: over 30 epochs, with the square root of how rare each class is
as its weight, the share of the melanomas it finds went from 13% to 56%, and that of wrong
answers overall from 28.4% to 34.7% (3 trainings of each). Which of the two is the better
model is not in the numbers: it is in what a missed melanoma costs.

[`calibration.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/calibration.livemd) shows all of this on a small network that becomes
overconfident.
