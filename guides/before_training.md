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
  the two can be compared at a glance. Below, for tables, what each feature says about the
  class by itself: its AUC, and how many rows a rule on it alone gets right.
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
| A feature that gives the class away | it may be measured after the fact, and not be there when predicting | ask when it is known; drop it, or take a rule on it as the score to beat |
| Other shares of the classes in the test set | the probabilities and the threshold learned are off there, and the two accuracies cannot be compared | look at the recall of each class; check the split |
| NaN or infinite values | one NaN in a batch makes the loss NaN | fill (mean, flag column) or drop |
| Identical rows, different labels | no model can get them all right | find the wrong label, or drop them |
| Train and test differ | the test set does not look like the training set | check how the split was made |
| Extreme values | a typo, a unit error or a long tail | look at the rows; fix, clip or take a log |
| Very different scales | gradient descent struggles | standardize each feature, [inside the model](for_whom_does_it_fail.md#give-it-the-data-in-its-own-units) to keep reading it in its own units |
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

## A feature that knows too much

The finding to take most seriously is the one that looks like good news. In a public
dataset of telephone customers, predicting who leaves is 84% right with what is known of
them, and 97% right with two more columns: a satisfaction score, with nothing on when it
was asked, and a churn score, which is the output of another model. Nothing in the training
shows it: the loss falls, train and test agree. The check does:

> **Features that almost give the class away.** With one feature alone, a rule gets right
> 93.9% of the rows (Satisfaction Score, AUC 0.949), 87.1% of the rows (Churn Score, AUC
> 0.941). Always saying the most common class gets 73.5%.

It cannot know when a column is measured. You can: would it be there, with that value, at
the moment the model has to answer?

## Text, and other ids

The words of a text are ids, and ids are names: word 9000 is not an extreme value, nor far
from word 12. A table of integers from 0 to beyond 255, all the columns on about the same
scale and without names, is read as ids, and only what makes sense for them is checked:
classes, copies and leakage. The widget says when it did that; `tokens: true` or
`tokens: false` decides it.

Say what each row says, and the copies are those of the texts and not of their ids:

```elixir
Tycho.Kino.Data.new(x, y, text: sentences, test: {x_test, y_test}, test_text: test_sentences)
```

Two sentences whose words are not in the vocabulary, or that are cut at the same word, become
the same row. In the 6920 sentences of SST-2, 11 rows hold the ids of another sentence: “a
well-executed spy-thriller .” and “a reality-snubbing hodgepodge .” are the same to the
network, and one is positive and the other negative. Without the sentences that looks like a
wrong label. With them it is what it is, *Different texts became the same row*: a larger
vocabulary, pieces of words or a longer row can tell them apart, and a longer training cannot.

Notebook: [`data_check.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/data_check.livemd).
