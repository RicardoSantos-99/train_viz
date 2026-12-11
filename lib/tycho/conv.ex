defmodule Tycho.Conv do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :from_axon, 1}
            ]}

  @moduledoc """
  What a convolutional network learns, as pictures: the filters of each convolution and
  the feature maps they produce for one example.

      layers = Tycho.Conv.filter_layers(model)          # ["conv_0", "conv_1"]
      Tycho.Conv.filters(params["conv_0"]["kernel"])    # one image per filter

      maps = Tycho.Conv.map_layers(model, x)            # spatial layers, in order
      fun = Tycho.Conv.maps(model, maps)
      fun.(params, example)                                # one image per channel

  `Tycho.Kino.Conv` draws both, epoch by epoch; this module is the computation.

  **Filters.** A 2D convolution's kernel is `{kh, kw, in, out}` (Axon's layout): for
  each of the `out` filters, one `kh × kw` slice per input channel. In the first layer the
  input channels are the image's (one for grayscale), so a filter can be read as a small
  picture of the pattern it responds to: an edge, a stroke, a blob. In deeper layers each
  slice weighs one of the previous layer's maps.

  **Feature maps.** The output of a spatial layer for one example: one `h × w` map per
  channel, high where that channel's filter found its pattern. A convolution followed
  only by an activation is shown after the activation, as in `Tycho.Embeddings`.
  """

  alias Tycho.{Embeddings, Topology}

  @conv_ops [:conv, :conv_transpose, :depthwise_conv]

  @doc """
  The names of the 2D convolutions of `model`, in order (layers whose kernel in `params`
  has rank 4, when `params` is given).
  """
  def filter_layers(model, params \\ nil) do
    names =
      for %{op: op, name: name} <- Topology.named_nodes(model), op in @conv_ops, do: name

    if params do
      data = Tycho.Predict.model_state(params).data
      Enum.filter(names, &match?(%{"kernel" => %Nx.Tensor{shape: {_, _, _, _}}}, data[&1]))
    else
      names
    end
  end

  @doc """
  The filters of a kernel `{kh, kw, in, out}` as `%{kh, kw, in, out, shown_in, shown_out,
  scale, data}`: `data` is base64 of signed bytes in the order filter, input channel, row,
  column, each byte being `value / scale · 127` with `scale` the largest absolute weight.
  At most `max_out` filters and `max_in` input channels are kept.
  """
  def filters(kernel, opts \\ []) do
    Tycho.Args.finite!(kernel, "the weights")
    {kh, kw, cin, cout} = Nx.shape(kernel)
    shown_in = min(cin, Keyword.get(opts, :max_in, 16))
    shown_out = min(cout, Keyword.get(opts, :max_out, 64))

    k =
      kernel
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.as_type(:f32)
      |> Nx.slice([0, 0, 0, 0], [kh, kw, shown_in, shown_out])
      |> Nx.transpose(axes: [3, 2, 0, 1])

    scale = k |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    scale = if scale > 0, do: scale, else: 1.0

    data =
      k
      |> Nx.multiply(127 / scale)
      |> Nx.round()
      |> Nx.clip(-127, 127)
      |> Nx.as_type(:s8)
      |> Nx.to_binary()
      |> Base.encode64()

    %{
      kh: kh,
      kw: kw,
      in: cin,
      out: cout,
      shown_in: shown_in,
      shown_out: shown_out,
      scale: scale,
      data: data
    }
  end

  @doc """
  The spatial layers of `model` worth showing as maps, in order: `[%{name, op, h, w,
  channels, source}]`, `source` being the convolution whose filters made the channels
  (`nil` when there is none before it). `x` gives the input shape.
  """
  def map_layers(model, x) do
    nodes = Map.new(Topology.named_nodes(model), &{&1.name, &1})
    by_id = Map.new(nodes, fn {_, n} -> {n.id, n} end)

    for %{name: name, op: op, dims: [h, w, c]} <- Embeddings.layers(model, x), op != :input do
      %{name: name, op: op, h: h, w: w, channels: c, source: source(nodes[name], by_id)}
    end
  end

  # Walks up single-parent layers to the convolution that made these channels.
  defp source(nil, _), do: nil
  defp source(%{op: op, name: name}, _) when op in @conv_ops, do: name
  defp source(%{op: :input}, _), do: nil
  defp source(%{parents: [parent]}, by_id), do: source(by_id[parent], by_id)
  defp source(_, _), do: nil

  @doc """
  `fn params, example -> [%{name, h, w, channels, shown, lo, hi, data}] end` for the
  layers from `map_layers/2`: `data` is base64 of bytes, channel by channel, each map row
  by row, `0..255` spanning `lo..hi` (the range of that layer for this example). At most
  `max_channels` channels per layer (default 64). `example` is one example with the
  batch axis (`{1, ...}`).
  """
  def maps(model, layers, opts \\ []) do
    max = Keyword.get(opts, :max_channels, 64)
    outputs = Embeddings.outputs(model, Enum.map(layers, & &1.name))

    fn params, example ->
      out = outputs.(params, example)
      Enum.map(layers, &encode_map(&1, out[&1.name], max))
    end
  end

  defp encode_map(layer, t, max) do
    Tycho.Args.finite!(t, "the outputs of #{layer.name}")
    {1, h, w, c} = Nx.shape(t)
    shown = min(c, max)

    t =
      t
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.as_type(:f32)
      |> Nx.reshape({h, w, c})
      |> Nx.slice([0, 0, 0], [h, w, shown])
      |> Nx.transpose(axes: [2, 0, 1])

    lo = t |> Nx.reduce_min() |> Nx.to_number()
    hi = t |> Nx.reduce_max() |> Nx.to_number()
    # Signed values are drawn around 0, so 0 must sit in the middle, also when every value
    # of the map is negative: the widget paints the upper half as positive.
    {lo, hi} = if lo < 0, do: {-max(-lo, hi), max(-lo, hi)}, else: {lo, hi}
    span = if hi > lo, do: hi - lo, else: 1.0

    data =
      t
      |> Nx.subtract(lo)
      |> Nx.multiply(255 / span)
      |> Nx.round()
      |> Nx.clip(0, 255)
      |> Nx.as_type(:u8)
      |> Nx.to_binary()
      |> Base.encode64()

    %{name: layer.name, h: h, w: w, channels: c, shown: shown, lo: lo, hi: hi, data: data}
  end
end
