defmodule TreinoViz.Kino.CompararTest do
  use ExUnit.Case, async: false
  alias TreinoViz.Kino.Comparar

  test "aceita passos e épocas de várias execuções sem cair" do
    layout = Comparar.new(id: :teste_comparar, metricas: [:loss, "accuracy"])
    assert %Kino.Layout{} = layout

    for {exec, taxa} <- [{"lenta", 0.001}, {:rapida, 0.1}, {nil, nil}], passo <- 0..3 do
      hiper = if taxa, do: %{taxa: taxa}, else: %{}
      meta = %{tipo: :passo, passo: passo, execucao: exec, hiperparametros: hiper}
      TreinoViz.emitir(%{"loss" => 1.0 / (passo + 1), "accuracy" => passo / 4}, meta)
    end

    TreinoViz.emitir(%{}, %{tipo: :epoca, epoca: 0, execucao: "lenta", params: %{}})
    # época de uma execução que ainda não mandou passos
    TreinoViz.emitir(%{}, %{tipo: :epoca, epoca: 0, execucao: "nova", params: %{}})

    assert :telemetry.list_handlers([:treino_viz, :evento])
           |> Enum.any?(&(&1.id == :teste_comparar))

    TreinoViz.parar(:teste_comparar)
  end
end
