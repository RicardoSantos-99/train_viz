# Inside a convolutional network

```elixir
Tycho.Kino.Conv.new(model, x_test, y: y_test, classes: Enum.map(0..9, &to_string/1))
```

![The filters of two convolutions and what each channel sees in a digit](images/conv.png)

**Filters.** One small picture per filter of every convolution (Axon's kernels are
`{height, width, in, out}`): blue where the filter wants bright input, red where it
wants dark. In the first layer the input channels are the image's, so a filter reads as
the pattern it responds to: an edge, a stroke, a blob. In deeper layers each filter has
one small square per input channel: how much it weighs each map of the layer before. A
slider goes back through the epochs, and *change since start* shows only what training
added to the random initial filters. Click a filter to see it larger, with the size of
its weights and its distance from the start over the epochs.

**Feature maps.** Pick one of a few examples of `x` (`examples:`, 12 by default): each
spatial layer shows one map per channel, dark blue where that channel's filter found its
pattern, at the epoch of the slider, with the network's prediction for the example.
A convolution followed by an activation is shown after the activation. Clicking a filter
outlines the maps it makes, and clicking a map, its filter. `Tycho.Conv` is the
computation, usable without Kino.

## Images in the other widgets

`Tycho.Image` turns the examples of `x` into small pictures for the browser, with no
dependency. The layout is read from the shape: `{n, h, w}` (grayscale), `{n, h, w, c}`
(channels last, as Axon uses) or `{n, c, h, w}` (channels first, as `Scidata.MNIST`
gives), with `c` 1 or 3. For flat rows, give it: `image: {28, 28}`. With images,
`Tycho.Kino.Examples` shows each example's picture, `Tycho.Kino.Confusion` a
gallery per cell and `Tycho.Kino.Embeddings` the picture of the point under the
mouse. `image: false` turns them off.

## Use EXLA

Convolutions are slow on Nx's default backend, which is plain Elixir: a small CNN on a
few thousand MNIST digits takes seconds per epoch with EXLA and minutes without.

```elixir
Mix.install([
  {:tycho, github: "RicardoSantos-99/tycho"},
  {:axon, "~> 0.8.0"},
  {:exla, ">= 0.0.0"},
  {:fine, "~> 0.1.0", override: true},
  {:scidata, "~> 0.1"},
  {:kino_vega_lite, "~> 0.1"}
])

Nx.global_default_backend(EXLA.Backend)
Nx.Defn.global_default_options(compiler: EXLA)
```

and `compiler: EXLA` in `Axon.Loop.run/4`. EXLA 0.13 does not compile with `fine` 0.2,
hence the pin.

Notebook: [`convolutions.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/convolutions.livemd) (a small CNN on MNIST, with every widget).
