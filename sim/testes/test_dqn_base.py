"""Testes unitários do mecanismo DQN genérico (dqn_base): Double-DQN, checkpoint do
melhor, critério de convergência e avaliação robusta multi-cenário."""

import numpy as np
import pytest

from controle.rede import ESCALAS_1_EIXO, init_pesos, q_valores
from treino.dqn_base import (
    _atualizar_melhor,
    _convergiu,
    custo_medio_cenarios,
    estavel_em_cenarios,
    sem_queda_e_em_pe,
    treinar_replay,
)

DT = 0.02


def test_double_dqn_alvo_avalia_a_acao_escolhida_pela_online():
    """Double-DQN: o alvo usa a rede-ALVO para avaliar a ação que a rede-ONLINE escolheu
    (não max da alvo, nem valores da online) — correção de superestimação."""
    rng = np.random.default_rng(3)
    online = init_pesos(rng)
    alvo = init_pesos(rng)
    estado = np.array([0.1, 0.0, 0.3, 0.0])
    seguinte = np.array([0.2, 0.0, 0.6, 0.1])
    buffer = [(estado.copy(), 0, 1.0, seguinte.copy(), False)]
    pesos_antes = {chave: np.array(valor, copy=True) for chave, valor in online.items()}
    config = {"gamma": 0.9, "taxa": 0.01, "tam_batch": 1, "rng": rng, "escalas": ESCALAS_1_EIXO}

    # alvo do Double-DQN, computado à mão com os pesos PRÉ-update (o erro vem deles)
    melhor_a = int(np.argmax(q_valores(seguinte, pesos_antes, ESCALAS_1_EIXO)))
    esperado = float(q_valores(estado, pesos_antes, ESCALAS_1_EIXO)[0]) - (
        1.0 + 0.9 * float(q_valores(seguinte, alvo, ESCALAS_1_EIXO)[melhor_a])
    )

    treinar_replay(online, alvo, buffer, config, gradiente_fn=lambda s, a: {chave: 1.0 for chave in online})

    celula_antes = pesos_antes["w1"][0, 0]
    observado = -(online["w1"][0, 0] - celula_antes) / 0.01  # gradiente constante → Δcélula = -taxa · erro
    assert observado == pytest.approx(esperado, rel=1e-6)


def test_double_dqn_difere_do_dqn_quando_online_e_alvo_divergem():
    """Com online ≠ alvo, o alvo do Double-DQN NÃO é max(Q_alvo): prova de que a correção
    está ativa (com max da alvo o valor seria outro)."""
    rng = np.random.default_rng(5)
    online = init_pesos(rng)
    alvo = init_pesos(rng)
    seguinte = np.array([0.3, 0.1, 0.4, -0.2])
    melhor_a = int(np.argmax(q_valores(seguinte, online, ESCALAS_1_EIXO)))
    double = float(q_valores(seguinte, alvo, ESCALAS_1_EIXO)[melhor_a])
    max_alvo = float(np.max(q_valores(seguinte, alvo, ESCALAS_1_EIXO)))
    assert double != pytest.approx(max_alvo)


def test_convergiu_exige_estagnacao_e_criterio():
    """Parada por estabilidade: sem critério → nunca; estagnação incompleta → não;
    estagnado + política cumpre o critério → sim; estagnado + critério falha → não."""

    def cumpre(pesos):
        return True

    def falha(pesos):
        return False

    assert _convergiu(None, 5, {}, 5) is False
    assert _convergiu(cumpre, 5, {"w": 1}, 4) is False
    assert _convergiu(cumpre, 5, {"w": 1}, 5) is True
    assert _convergiu(falha, 5, {"w": 1}, 25) is False


def test_atualizar_melhor_checkpoint_monotono():
    """O checkpoint do melhor nunca piora: melhora só com custo menor; empate/piora mantém."""
    melhor = {"w": np.array([1.0])}
    q_online = {"w": np.array([9.0])}
    historico = []
    melhor_custo, melhorou = _atualizar_melhor(10.0, historico, q_online, melhor, None)
    assert melhorou and melhor_custo == 10.0 and melhor["w"][0] == 9.0
    melhor_custo, melhorou = _atualizar_melhor(12.0, historico, q_online, melhor, 10.0)
    assert not melhorou and melhor_custo == 10.0 and melhor["w"][0] == 9.0
    melhor_custo, melhorou = _atualizar_melhor(9.5, historico, q_online, melhor, 10.0)
    assert melhorou and melhor_custo == 9.5 and melhor["w"][0] == 9.0
    assert historico == [10.0, 12.0, 9.5]


def test_custo_medio_cenarios_media_de_todos_os_cenarios():
    """O custo robusto é a MÉDIA aritmética do custo de cada cenário do plano."""
    class Parada:
        acao = staticmethod(lambda estado: 0.0)

    def passo(estado, forca):
        return estado  # estático: custo determinístico por cenário

    plano = ([[0.0, 0.0, 0.3, 0.0], [0.0, 0.0, 0.5, 0.0]], 10, passo, lambda e: [float(e[2])], lambda e: False)
    # custo por cenário = 100·|θ| + 10·θ (sem esforço, sem deslocamento, sem queda)
    media = custo_medio_cenarios(Parada(), plano)
    assert media == pytest.approx((33.0 + 55.0) / 2, rel=1e-9)


def test_estavel_em_cenarios_falso_se_um_cenario_falha():
    """Estabilidade REAL: um único cenário com tornado reprova a política inteira."""
    class Parada:
        acao = staticmethod(lambda estado: 0.0)

    cenarios_seguros = [[0.0, 0.0, 0.2, 0.0], [0.0, 0.0, -0.2, 0.0]]
    cenarios_com_tornado = cenarios_seguros + [[0.0, 0.0, 7.0, 0.0]]
    plano_seguro = (cenarios_seguros, 5, lambda e, f: e, lambda e: [0.0], lambda e: abs(float(e[2])) > 2 * np.pi)
    plano_ruim = (cenarios_com_tornado, 5, lambda e, f: e, lambda e: [0.0], lambda e: abs(float(e[2])) > 2 * np.pi)

    def ok_fn(estado):
        return True

    assert estavel_em_cenarios(Parada(), plano_seguro, ok_fn) is True
    assert estavel_em_cenarios(Parada(), plano_ruim, ok_fn) is False


def test_sem_queda_e_em_pe_false_quando_a_politica_cai():
    """Complemento do caminho feliz: cenário com queda (queda_fn dispara) → False."""
    class Parada:
        acao = staticmethod(lambda estado: 0.0)

    episodio_cai = ([0.0, 0.0, 5.0, 0.0], 5, lambda e, f: e)
    episodio_seguro = ([0.0, 0.0, 0.1, 0.0], 5, lambda e, f: e)

    def queda(estado):
        return abs(float(estado[2])) > 2 * np.pi

    def ok_fn(estado):
        return abs(float(estado[2])) < 0.25

    assert sem_queda_e_em_pe(Parada().acao, episodio_cai, queda, ok_fn) is False
    assert sem_queda_e_em_pe(Parada().acao, episodio_seguro, queda, ok_fn) is True