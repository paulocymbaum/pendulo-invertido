"""Testes da política REDE_NEURAL (rede Q): forward determinístico, limites e interface."""

import numpy as np

from controle.politicas import ControlPolicy
from controle.rede import ACOES_DISCRETAS, F_MAX, gradiente_q, init_pesos, q_valores
from controle.rede import RedeNeuralPolicy


def test_q_forward_deterministico_e_estavel():
    """Mesmos pesos + mesmo estado → mesmo vetor de Q (política determinística)."""
    pesos = init_pesos(np.random.default_rng(0))
    estado = np.array([0.0, 0.0, np.pi / 2, 0.0])
    a = q_valores(estado, pesos)
    b = q_valores(estado, pesos)
    assert np.array_equal(a, b)
    assert a.shape == (len(ACOES_DISCRETAS),)


def test_acao_eh_o_degrau_de_maior_q():
    """A ação escolhida é o degrau do atuador com maior Q — e dentro do atuador ±F_MAX."""
    pesos = init_pesos(np.random.default_rng(1))
    politica = RedeNeuralPolicy(pesos)
    estado = np.array([0.0, 0.0, np.pi / 2, 0.0])
    forca = politica.acao(estado)
    esperado = float(ACOES_DISCRETAS[int(np.argmax(q_valores(estado, pesos)))])
    assert forca == esperado
    assert abs(forca) <= F_MAX


def test_eh_ControlPolicy_intercambiavel():
    """REDE_NEURAL herda a interface do estudo (reset + acao) — pronta para o comparativo."""
    politica = RedeNeuralPolicy(init_pesos(np.random.default_rng(2)))
    assert isinstance(politica, ControlPolicy)
    politica.reset()
    estado = np.array([0.0, 0.0, 0.2, 0.0])
    assert isinstance(politica.acao(estado), float)
    assert politica.acao(estado) == politica.acao(estado)


def test_gradiente_q_tem_a_forma_dos_pesos():
    """∂Q_a/∂pesos por chave tem o mesmo shape do peso (backprop do MSE à mão)."""
    rng = np.random.default_rng(3)
    pesos = init_pesos(rng)
    estado = np.array([0.1, -0.2, 1.2, 0.3])
    grad = gradiente_q(estado, pesos, acao_idx=2)
    for chave in pesos:
        assert grad[chave].shape == pesos[chave].shape
    # o gradiente só mexe na coluna da ação tomada (resto da W2 fica zero)
    assert np.abs(grad["w2"][:, 0]).sum() == 0.0
    assert np.abs(grad["w2"][:, 2]).sum() > 0.0