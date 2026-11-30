"""Testes do DQN do DUPLO: recompensa das duas hastes, determinismo e curriculum."""

import numpy as np
import pytest

from controle.rede import ESCALAS_DUPLO, RedeNeuralDuploPolicy, init_pesos
from fisica.duplo import DT, passo_rk4
from treino.reforco_duplo import (
    PLANO_CUSTO_DUPLO,
    ESTADO0_PERPENDICULAR,
    custo_robusto_duplo,
    custos_canonicos,
    pesos_canonicos,
    recompensa,
    treinar,
)


def _custo_robusto_sem_controle():
    """Custo MÉDIO do SEM_CONTROLE nos mesmos cenários do plano de avaliação do duplo."""
    from treino.dqn_base import custo_medio_cenarios

    class SemControle:
        acao = staticmethod(lambda estado: 0.0)

    return custo_medio_cenarios(SemControle(), PLANO_CUSTO_DUPLO)


def test_pesos_canonicos_melhoram_vs_sem_controle_na_perpendicular():
    """Guard-rail: REDE_NEURAL reduz drasticamente o custo ROBUSTO do SEM_CONTROLE
    nos cenários ao redor das perpendiculares (hastes partindo de θ1=π/2 ± desvios)."""
    custo_sem = _custo_robusto_sem_controle()
    custo_rede = custo_robusto_duplo(pesos_canonicos())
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


def test_curriculum_cobre_a_vizinhanca_do_estado_do_estudo():
    """O curriculum amostra o REGIME DO ESTUDO: desvios de θ (0.12–0.37), θ2
    proporcional e chutes de velocidade — o território comparável do LQR/PD.

    O ramo perpendicular saiu: com o corte honesto de 1 rad, episódio
    perpendicular morre no 1º passo — sem sinal de aprendizado."""
    from treino.reforco_duplo import _estado0_do_episodio

    rng = np.random.default_rng(1)
    com_velocidade = 0
    maiores_theta = 0
    for _ in range(200):
        estado0 = _estado0_do_episodio(0, 200, rng)
        theta1 = abs(float(estado0[2]))
        assert theta1 <= 0.37 + 1e-9, "θ1 fica na vizinhança do estado do estudo"
        assert abs(float(estado0[4])) <= theta1 * 1.5 + 1e-9, "θ2 proporcional a θ1"
        if (
            abs(float(estado0[1])) > 0.01
            or abs(float(estado0[3])) > 0.01
            or abs(float(estado0[5])) > 0.01
        ):
            com_velocidade += 1
        if theta1 > 0.3:
            maiores_theta += 1
    assert com_velocidade >= 100, "deve haver chutes de velocidade"
    assert maiores_theta >= 10, "deve cobrir desvios maiores de θ"


def test_dqn_duplo_publicado_bate_o_sem_controle_com_custo_robusto():
    """O checkpoint publicado é o de MENOR custo médio nos cenários (custo_robusto_duplo)
    e bate o SEM_CONTROLE nos mesmos cenários. Estabilização completa segue aberta."""
    custo_rede = custo_robusto_duplo(pesos_canonicos())
    custo_inicial, _ = custos_canonicos()
    assert custo_rede == pytest.approx(custos_canonicos()[1], abs=1e-6)
    assert custo_rede < custo_inicial + 1e-9  # checkpoint do melhor nunca piora
    assert custo_rede < _custo_robusto_sem_controle() * 0.5


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Limitação registrada (2026-11-29): o Double-DQN de 9 degraus + MLP 32 não "
        "alcança o padrão LQR/PD (|θ|<0.25, sem queda de 1 rad nos 6 cenários do "
        "estudo) — 5 treinos / ~7 mil episódios, zero políticas estáveis. LQR/PD "
        "entregam max |θ|≈0.21 com folga. Próximo passo: ação contínua (PPO/DDPG) "
        "ou degraus finos. Ao resolver, REMOVER este xfail."
    ),
)
def test_checkpoint_publicado_nao_cai_no_estado_do_estudo():
    """RÉGUA DOS CLÁSSICOS no estado exato do estudo: o checkpoint publicado tem de
    terminar o episódio SEM queda (|θ| ≤ 1 rad nas duas hastes) — a mesma corrida do
    comparativo/mede.py. O critério de queda do TREINO (1 rad) e o da publicação
    agora coincidem; nunca mais publicar checkpoint que cai na régua da comparação."""
    import numpy as np
    from controle.rede import RedeNeuralDuploPolicy
    from fisica.duplo import DT, limitar_forca, passo_rk4
    from treino.evolucao_duplo import ESTADO_INICIAL_DUPLO

    politica = RedeNeuralDuploPolicy(pesos_canonicos())
    estado = np.array(ESTADO_INICIAL_DUPLO)
    for _ in range(400):
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
        assert abs(float(estado[2])) <= 1.0, f"θ1 caiu: {float(estado[2]):.3f}"
        assert abs(float(estado[4])) <= 1.0, f"θ2 caiu: {float(estado[4]):.3f}"


def test_episodio_termina_se_alguma_haste_passa_da_queda():
    """O corte de queda vale para qualquer uma das duas hastes — na RÉGUA DOS
    CLÁSSICOS (1 rad), o MESMO _corte_na_queda usado pelo treino.

    Com ε=1.0 (ação aleatória) a perturbação padrão do estudo cai bem antes do
    horizonte de 400 passos.
    """
    import numpy as np
    from fisica.duplo import passo_rk4
    from treino.dqn_base import episodio_epsilon_greedy
    from treino.reforco_duplo import _corte_na_queda

    rng = np.random.default_rng(2)
    pesos = init_pesos(rng, tam_entrada=6)
    transicoes = episodio_epsilon_greedy(
        pesos,
        rng,
        1.0,
        400,
        [0.0, 0.0, 0.12, -0.04, -0.08, 0.0],
        passo_fn=lambda estado, forca: passo_rk4(estado, forca, DT),
        escalas=ESCALAS_DUPLO,
        recompensa_fn=lambda estado, forca: -abs(float(estado[2])) - abs(float(estado[4])),
        corte_fn=_corte_na_queda,
    )
    assert len(transicoes) < 400
    ultima_seguinte = transicoes[-1][3]
    assert abs(float(ultima_seguinte[2])) > 1.0 or abs(float(ultima_seguinte[4])) > 1.0


def test_treino_duplo_curto_e_deterministico_com_config():
    """Config de episódios menor também é determinístico (mesma seed → mesmos pesos)."""
    pesos_a, historico_a, _, _, _ = treinar(seed=3, episodios=6)
    pesos_b, historico_b, _, _, _ = treinar(seed=3, episodios=6)
    assert historico_a == historico_b
    for chave in pesos_a:
        assert np.array_equal(pesos_a[chave], pesos_b[chave])