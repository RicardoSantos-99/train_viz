# Before training: is the data sound?

Many trainings fail before the first epoch, because of the data: a NaN that turns the
loss into NaN, a feature in dollars beside one in fractions, a class too rare for the
loss to care about, test rows that are also in the training set. None of these raise
an error. Check before training:

```elixir
Tycho.Kino.Data.new(x, y, test: {x_test, y_test}, features: names, classes: classes)
```

![The data check: findings in order of severity, each with what to do, and the classes in train and test](images/data.png)

The widget lists what deserves attention first, most serious first, each with what to
do about it. The tabs below hold the details:

* **Classes**: rows per class in train and test, each as a share of its own set, so
  the two can be compared at a glance.
* **Features** (tables): one row per feature with a small histogram, the range, mean,
  standard deviation, NaN count and the largest |z|, flagged when constant, extreme or
  drifting between train and test. Click one for a larger histogram with the train and
  test means marked.
* **Pixels** (images): the distribution of all pixel values, and the mean image of each
  class. A blurry but clear shape means the class is drawn consistently; a frame or a
  mark only one class has is worth a look, because the network will use it.
* **Duplicates & leakage**: identical training rows, the groups whose labels disagree
  (no model can get those right), and test rows copied from training (the test score
  counts them as new). Shown as values or as pictures.
* **Outliers**: the rows furthest from the rest. For tables, by the largest |z| of
  their values; for images, by the distance to the mean image of their class.

| Finding | Why it matters | What to do |
|---|---|---|
| Test rows also in training | the test score overstates how the model does on new data | remove them from one side |
| NaN or infinite values | one NaN in a batch makes the loss NaN | fill (mean, flag column) or drop |
| Identical rows, different labels | no model can get them all right | find the wrong label, or drop them |
| Train and test differ | the test set does not look like the training set | check how the split was made |
| Extreme values | a typo, a unit error or a long tail | look at the rows; fix, clip or take a log |
| Very different scales | gradient descent struggles | standardize each feature |
| Unbalanced classes | accuracy can look fine while rare classes are ignored | watch per-class recall; class weights or resampling |
| Duplicated rows | copies weigh more in the loss | usually harmless; many of them mean a join or append went wrong |
| Constant features | no information | drop them |
| Pixels not scaled | networks train better on inputs around 0 to 1 | divide by the maximum |

`Tycho.Data.check/3` returns the same report as a map, without Kino: useful in a
script, or in a test that should fail when the data goes bad.

Statistics, histograms, outliers and mean images come from a sample of the rows
(`samples:`, a million values by default, about 1300 MNIST digits); NaN, duplicates,
leakage and class counts always cover every row. On the binary backend all of MNIST,
train and test, takes about two seconds. Duplicates are exact copies, byte for byte:
near-duplicates (the same photo, resized) are not found.

Notebook: [`data_check.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/data_check.livemd).
