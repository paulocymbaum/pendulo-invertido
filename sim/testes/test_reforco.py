"""Testes do aprendizado por reforço (DQN): recompensa, determinismo e mecanismo."""

import numpy as np
import pytest

from controle.rede import ACOES_DISCRETAS, RedeNeuralPolicy, init_pesos
from fisica.dinamica import DT, F_MAX, passo_rk4
from treino.reforco import (
    EPISODIOS,
    ESTADO0_PERPENDICULAR,
    custos_canonicos,
    esta_estavel,
    pesos_canonicos,
    recompensa,
    treinar,
)


def test_pesos_canonicos_recuperam_da_perpendicular():
    """Guard-rail do PRODUTO: a REDE_NEURAL publicada recupera da perpendicular.

    Critério honesto do RL: θ final < 0.25 rad e SEM TORNADO (|θ| max < 2π — a
    recuperação gira uma volta parcial, mas não entra em giro infinito). O PID
    canônico no MESMO cenário termina θ +5.95 rad com o carrinho a 113 m.
    """
    politica = RedeNeuralPolicy(pesos_canonicos())
    estado = np.array(ESTADO0_PERPENDICULAR)
    pico = 0.0
    for _ in range(250):
        estado = passo_rk4(estado, politica.acao(estado), DT)
        pico = max(pico, abs(float(estado[2])))
    assert pico < 2 * np.pi
    assert abs(float(estado[2])) < 0.25


def test_custos_canonicos_batem_com_o_checkpoint():
    """Os custos registrados são coerentes entre si (início ≫ melhor, ambos > 0)."""
    custo_inicial, custo_melhor = custos_canonicos()
    assert custo_inicial > 1000.0  # sem controle desde a perpendicular, o custo explode
    assert 0.0 < custo_melhor < custo_inicial


def test_recompensa_premia_segurar_em_pe():
    """Com o BÔNUS DE PERMANÊNCIA, |θ| < 0.15 sem esforço é recompensa POSITIVA;
    perpendicular parada é negativa — o reforço aponta para a upright."""
    estado_bom = np.array([0.0, 0.0, 0.02, 0.0])
    estado_perpendicular = np.array(ESTADO0_PERPENDICULAR)
    assert recompensa(estado_bom, 0.0) > 1.0
    assert recompensa(estado_perpendicular, 0.0) < 0.0
    assert recompensa(estado_bom, 0.0) > recompensa(estado_perpendicular, 0.0)


def test_dqn_curto_e_deterministico_por_seed():
    """Mesma seed → mesmos pesos e mesmo histórico (padrão determinístico do estudo)."""
    pesos_a, historico_a, _, _, _ = treinar(seed=7, episodios=5)
    pesos_b, historico_b, _, _, _ = treinar(seed=7, episodios=5)
    assert historico_a == historico_b
    for chave in pesos_a:
        assert np.array_equal(pesos_a[chave], pesos_b[chave])


def test_dqn_curto_muda_os_pesos_do_replay():
    """Com replay cheio (≥ MIN_REPLAY), os pesos SAEM da inicialização (o DQN treina).

    40 episódios com corte de queda geram transições suficientes para disparar
    o replay (8 episódios não geram — e é CORRETO que nada treine sem buffer).
    """
    rng = np.random.default_rng(7)
    iniciais = init_pesos(rng)
    finais, _, _, _, _ = treinar(seed=7, episodios=40)
    mudou = any(not np.array_equal(iniciais[chave], finais[chave]) for chave in iniciais)
    assert mudou


def test_dqn_para_por_estabilidade_com_paciencia():
    """MECANISMO de parada: estavel_fn sempre True + paciência 1 → termina na primeira
    iteração sem melhora do melhor, muito antes do orçamento (treina ATÉ A
    ESTABILIDADE, não até o orçamento)."""
    _, historico, _, _, parou = treinar(
        seed=7,
        episodios=EPISODIOS,
        estavel_fn=lambda q: True,
        paciencia_estabilidade=1,
    )
    assert parou
    assert len(historico) < 50


def test_esta_estavel_reconhece_o_checkpoint_canonico():
    """O critério de estabilidade REAL (sem tornado + em pé) reconhece a rede publicada —
    é o mesmo critério do guard-rail do produto, avaliado pelo mecanismo de parada."""
    assert esta_estavel(pesos_canonicos()) is True


def test_config_invalida_reprova_com_erro_claro():
    """Falha aberta: chamada inválida não passa silenciosamente."""
    with pytest.raises((KeyError, TypeError)):
        treinar(seed=1, episodios="muitos")


def test_estado_inicial_e_a_perpendicular_pedida():
    """O pior caso pedido: θ = π/2 (haste perpendicular à vertical) e carrinho parado na origem."""
    assert ESTADO0_PERPENDICULAR[2] == pytest.approx(np.pi / 2)
    assert ESTADO0_PERPENDICULAR[:2] == [0.0, 0.0]
    assert ESTADO0_PERPENDICULAR[3] == 0.0
    assert F_MAX == 10.0  # o atuador visto pelo RL é o do cart-pole simples
    assert len(ACOES_DISCRETAS) == 9  # degraus de força que a rede Q pontua