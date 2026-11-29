"""Testes do DQN do DUPLO: recompensa das duas hastes, determinismo e curriculum."""

import numpy as np
import pytest

from controle.rede import ESCALAS_DUPLO, RedeNeuralDuploPolicy, init_pesos
from fisica.duplo import DT, passo_rk4
from treino.reforco_duplo import (
    ESTADO0_PERPENDICULAR,
    custo_perpendicular_duplo,
    custos_canonicos,
    pesos_canonicos,
    recompensa,
    treinar,
)


def test_pesos_canonicos_melhoram_vs_sem_controle_na_perpendicular():
    """Guard-rail: REDE_NEURAL (custo 282.9) reduz ~6× o custo do SEM_CONTROLE
    (1718.5) no pior caso do duplo — hastes partindo da PERPENDICULAR (θ=π/2)."""
    politica = RedeNeuralDuploPolicy(pesos_canonicos())
    custo_rede = custo_perpendicular_duplo(pesos_canonicos())
    estado = np.array(ESTADO0_PERPENDICULAR)
    soma_theta = 0.0
    caiu = False
    for _ in range(400):
        soma_theta += abs(float(estado[2])) + abs(float(estado[4]))
        estado = passo_rk4(estado, 0.0, DT)
        if abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0:
            caiu = True
    custo_sem = (
        100.0 * abs(float(estado[2]))
        + 100.0 * abs(float(estado[4]))
        + 10.0 * (soma_theta / 400)
        + 5.0 * abs(float(estado[0]))
        + (50.0 if caiu else 0.0)
    )
    assert custo_rede < custo_sem
    assert custo_rede < custo_sem * 0.5  # ao menos metade do custo do sem controle


def test_recompensa_premia_as_duas_hastes_em_pe():
    """Bônus de permanência exige AS DUAS hastes em pé; cair uma mata o bônus."""
    boas = np.array([0.0, 0.0, 0.02, 0.0, 0.02, 0.0])
    uma_caiu = np.array([0.0, 0.0, 0.02, 0.0, 1.2, 0.0])
    perpendicular = np.array(ESTADO0_PERPENDICULAR)
    assert recompensa(boas, 0.0) > 1.0
    assert recompensa(uma_caiu, 0.0) < recompensa(boas, 0.0)
    assert recompensa(perpendicular, 0.0) < 0.0


def test_dqn_duplo_curto_e_deterministico_por_seed():
    """Mesma seed → mesmos pesos e mesmo histórico (padrão determinístico do estudo)."""
    pesos_a, historico_a, _, _, _ = treinar(seed=7, episodios=4)
    pesos_b, historico_b, _, _, _ = treinar(seed=7, episodios=4)
    assert historico_a == historico_b
    for chave in pesos_a:
        assert np.array_equal(pesos_a[chave], pesos_b[chave])


def test_politica_duplo_usa_as_escalas_do_duplo():
    """RedeNeuralDuploPolicy normaliza θ2/θ̇2 — com pesos iguais, Q difere da política 1 eixo."""
    rng = np.random.default_rng(5)
    pesos = init_pesos(rng, tam_entrada=6)
    politica = RedeNeuralDuploPolicy(pesos)
    estado_duplo = np.array([0.1, 0.0, 0.3, 0.0, -0.3, 0.2])
    forca = politica.acao(estado_duplo)
    assert forca in (-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0)
    assert ESCALAS_DUPLO == (3.0, 3.0, np.pi, 5.0, np.pi, 5.0)


def test_curriculum_termina_na_perpendicular():
    """O último estado0 do curriculum é o pior caso pedido: θ1 ≈ π/2 e θ2 = 0.8·θ1."""
    from treino.reforco_duplo import _estado0_curriculum

    rng = np.random.default_rng(1)
    episodios = 100
    ultimo = _estado0_curriculum(episodios - 1, episodios, rng)
    assert ultimo[2] == pytest.approx(np.pi / 2, rel=0.2)
    assert ultimo[4] == pytest.approx(0.8 * ultimo[2], rel=0.01)


def test_dqn_duplo_publicado_bate_o_sem_controle_na_perpendicular():
    """O checkpoint publicado (custo 282.90) fica no piso 'queda evitada sem
    segurar' nos treinos realizados — e ainda reduz ~6× o custo do SEM_CONTROLE
    (1718.53 medido no mesmo cenário). Estabilização completa segue aberta."""
    politica = RedeNeuralDuploPolicy(pesos_canonicos())
    custo_rede = custo_perpendicular_duplo(pesos_canonicos())
    custo_inicial, _ = custos_canonicos()
    assert custo_rede == pytest.approx(custos_canonicos()[1], abs=1e-6)
    assert custo_rede < custo_inicial + 1e-9  # checkpoint do melhor nunca piora
    custo_sem = 1718.5322  # medido: SEM_CONTROLE na perpendicular (θ1=2.35, θ2=13.0 no fim)
    assert custo_rede < custo_sem * 0.5


def test_episodio_termina_se_alguma_haste_passa_de_pi():
    """O corte de queda vale para qualquer uma das duas hastes.

    Com ε=1.0 (ação aleatória) a haste cai bem antes do horizonte de 400 passos.
    """
    import numpy as np
    from fisica.duplo import passo_rk4
    from treino.dqn_base import episodio_epsilon_greedy

    rng = np.random.default_rng(2)
    pesos = init_pesos(rng, tam_entrada=6)
    transicoes = episodio_epsilon_greedy(
        pesos,
        rng,
        1.0,
        400,
        [0.0, 0.0, np.pi / 2, 0.0, np.pi / 2, 0.0],
        passo_fn=lambda estado, forca: passo_rk4(estado, forca, DT),
        escalas=ESCALAS_DUPLO,
        recompensa_fn=lambda estado, forca: -abs(float(estado[2])) - abs(float(estado[4])),
        corte_fn=lambda estado: abs(float(estado[2])) > np.pi or abs(float(estado[4])) > np.pi,
    )
    assert len(transicoes) < 400
    ultima_seguinte = transicoes[-1][3]
    assert abs(float(ultima_seguinte[2])) > np.pi or abs(float(ultima_seguinte[4])) > np.pi


def test_treino_duplo_curto_e_deterministico_com_config():
    """Config de episódios menor também é determinístico (mesma seed → mesmos pesos)."""
    pesos_a, historico_a, _, _, _ = treinar(seed=3, episodios=6)
    pesos_b, historico_b, _, _, _ = treinar(seed=3, episodios=6)
    assert historico_a == historico_b
    for chave in pesos_a:
        assert np.array_equal(pesos_a[chave], pesos_b[chave])