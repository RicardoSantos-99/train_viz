defmodule TreinoViz.TopologiaTest do
  use ExUnit.Case, async: true
  alias TreinoViz.Topologia

  test "lê camadas densas, unidades e ativações, ignorando dropout" do
    modelo =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(6, activation: :tanh)
      |> Axon.dropout(rate: 0.1)
      |> Axon.dense(4)
      |> Axon.relu()
      |> Axon.dense(3, activation: :softmax)

    assert Topologia.de_axon(modelo) == %{
             entrada: %{nome: "x", unidades: 2},
             camadas: [
               %{nome: "dense_0", unidades: 6, ativacao: "tanh"},
               %{nome: "dense_1", unidades: 4, ativacao: "relu"},
               %{nome: "dense_2", unidades: 3, ativacao: "softmax"}
             ]
           }
  end

  test "os nomes batem com os parâmetros do Axon" do
    modelo = Axon.input("x", shape: {nil, 3}) |> Axon.dense(5, activation: :relu) |> Axon.dense(1)
    {init, _} = Axon.build(modelo)
    params = init.(Nx.template({1, 3}, :f32), Axon.ModelState.empty()).data

    nomes = Enum.map(Topologia.de_axon(modelo).camadas, & &1.nome)
    assert Enum.sort(nomes) == Enum.sort(Map.keys(params))
  end

  test "nomes dados pelo usuário" do
    modelo = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, name: "saida")
    assert [%{nome: "saida"}] = Topologia.de_axon(modelo).camadas
  end

  test "rejeita camadas não suportadas" do
    modelo = Axon.input("x", shape: {nil, 4}) |> Axon.layer_norm() |> Axon.dense(1)
    assert_raise ArgumentError, ~r/ainda não é suportada/, fn -> Topologia.de_axon(modelo) end
  end

  test "rejeita redes que não são cadeia" do
    x = Axon.input("x", shape: {nil, 2})
    modelo = Axon.add(Axon.dense(x, 3), Axon.dense(x, 3))
    assert_raise ArgumentError, ~r/cadeia/, fn -> Topologia.de_axon(modelo) end
  end
end
