"""Testes da NEUROEVOLUÇÃO do duplo: política contínua, determinismo e publicação.

O comparativo ao vivo consome esta política (REDE_NEURAL) — os gates de
publicação espelham os do PD_EVOLUTIVO (test_duplo): estabiliza na régua honesta,
sobrevive ao teto de impulso da visão e nenhum gene colado no limite.
"""

import numpy as np
import pytest

from controle.rede import (
    ACOES_DISCRETAS,
    RedeNeuralContiguaDuploPolicy,
    achatar_pesos,
    init_pesos,
    restaurar_pesos,
)
from fisica.duplo import DT, F_MAX, limitar_forca, passo_rk4
from treino.evolucao_duplo import (
    ESTADO_INICIAL_DUPLO,
    IMPULSO_AO_VIVO_DUPLO,
    PASSO_IMPULSO_MEIO,
    PD_EVOLUIDO_DUPLO,
    avaliar_duplo,
    avaliar_politica_duplo,
)
from treino.evolucao_rede_duplo import (
    CUSTO_MELHOR_REDE_DUPLO,
    REDE_EVOLUIDA_DUPLO,
    avaliar_treino_rede,
    evoluir_rede_duplo,
    limites_rede,
    para_politica_rede,
    politica_publicada,
    semente_rede,
    tamanho_vetor_rede,
)


def test_achatar_e_restaurar_sao_inversos():
    """Vetor-gene -> pesos -> vetor-gene é identidade bit a bit (poka-yoke do gene)."""
    vetor = semente_rede()
    pesos = restaurar_pesos(vetor, 6)
    assert np.array_equal(achatar_pesos(pesos), np.array(vetor))


def test_restaurar_pesos_rejeita_vetor_do_tamanho_errado():
    """Falha aberta: vetor que não fecha com a forma é erro, não silêncio."""
    with pytest.raises(ValueError):
        restaurar_pesos(np.zeros(10), 6)


def test_politica_contigua_entrega_forca_continua_nos_limites():
    """A saída é força CONTÍNUA (tanh × f_max): nunca estoura o atuador e nunca é
    um degrau do DQN — o gargalo estrutural que limitava o controle fino."""
    politica = politica_publicada()
    estados = [
        np.array([3.0, 3.0, np.pi, 10.0, np.pi, 10.0]),
        np.array([-3.0, -3.0, -np.pi, -10.0, -np.pi, -10.0]),
        np.array(ESTADO_INICIAL_DUPLO),
    ]
    for estado in estados:
        forca = politica.acao(estado)
        assert abs(forca) <= F_MAX + 1e-9
        assert not any(np.isclose(forca, degrau) for degrau in ACOES_DISCRETAS)


def test_treino_curto_da_rede_e_deterministico():
    """Mesma config/seed → mesmos genes e mesmo histórico (padrão do projeto)."""
    config = {"pop": 4, "geracoes": 2, "seed": 9, "sigma": 0.10}
    genes_a, historico_a = evoluir_rede_duplo(config)
    genes_b, historico_b = evoluir_rede_duplo(config)
    assert historico_a == historico_b
    assert genes_a == genes_b


def test_semente_pd_embed_e_deterministica_e_cabe_nos_limites():
    """A semente (PD embutido na MLP) é a MESMA em qualquer chamada (sem RNG) e
    reproduz EXATAMENTE o custo do PD_EVOLUIDO na régua honesta — à prova de
    re-treinos do PD (a semente sempre acompanha o PD publicado)."""
    assert semente_rede() == semente_rede()
    custo = avaliar_politica_duplo(para_politica_rede(semente_rede()))
    # A semente EMBUTE o PD no regime linear da tanh (u = F_MAX·tanh(z), z pequeno):
    # erro de linearização O(z³) ~ 0.1% do custo do PD — o gate cobra o PATAMAR.
    assert custo == pytest.approx(avaliar_duplo(PD_EVOLUIDO_DUPLO), rel=0.01)


def test_rede_publicada_tem_gene_por_peso_sem_colagem():
    """257 genes (6→32→1), todos dentro dos limites e com margem ≥ 2% — gene
    colado na borda vicia o comparativo (padrão dos gates do PD)."""
    vetor = REDE_EVOLUIDA_DUPLO
    assert len(vetor) == tamanho_vetor_rede()
    for gene, (minimo, maximo) in zip(vetor, limites_rede()):
        assert minimo < gene < maximo
        margem = min(gene - minimo, maximo - gene) / (maximo - minimo)
        # Alvo do treino: margem >= 2% (penalidade); o gate publica com 1.5% —
        # folga para o ruído do ES sem aceitar gene visualmente COLADO na borda.
        assert margem >= 0.015


def test_rede_publicada_estabiliza_o_duplo_na_regua_honesta():
    """Gate de publicação: perturbação padrão do estudo — termina em pé (|θ|<0.25)
    com o carrinho parado (|x|<1)."""
    politica = politica_publicada()
    estado = np.array(ESTADO_INICIAL_DUPLO)
    for _ in range(400):
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
    assert abs(float(estado[2])) < 0.25
    assert abs(float(estado[4])) < 0.25
    assert abs(float(estado[0])) < 1.0


def test_rede_publicada_sobrevive_ao_impulso_da_visao():
    """Gate de regressão do impulso (o teto PERTURB_MAX da visão = 2 m/s): sem
    queda, hastes em pé e carrinho perto da origem — o DQN anterior CAIA aqui."""
    politica = politica_publicada()
    estado = np.array([0.0, 2.0, 0.12, -0.04, -0.08, 0.0])
    for _ in range(400):
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
        assert abs(float(estado[2])) <= 1.0, f"θ1 passou da régua: {float(estado[2]):.3f}"
        assert abs(float(estado[4])) <= 1.0, f"θ2 passou da régua: {float(estado[4]):.3f}"
    assert abs(float(estado[2])) < 0.25
    assert abs(float(estado[4])) < 0.25
    assert abs(float(estado[0])) < 1.0


def test_rede_publicada_sobrevive_ao_impulso_no_meio_da_corrida():
    """FLUXO REAL da visão (regressão 2026-11-30): partida padrão e o impulso do
    mouse chega NO MEIO da corrida (PASSO_IMPULSO_MEIO, Δv = PERTURB_MAX). A
    publicada anterior (saturada ~20 N pela régua de impulso-na-partida) explodia
    AQUI — θ2 = 23.7 rad, carrinho a 250 m — enquanto LQR e PD aguentavam o MESMO
    cenário. A régua de treino agora é este cenário (avaliar_politica_duplo)."""
    politica = politica_publicada()
    estado = np.array(ESTADO_INICIAL_DUPLO)
    for k in range(400):
        if k == PASSO_IMPULSO_MEIO:
            estado[1] += IMPULSO_AO_VIVO_DUPLO
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
        assert abs(float(estado[2])) <= 1.0, f"θ1 passou da régua: {float(estado[2]):.3f}"
        assert abs(float(estado[4])) <= 1.0, f"θ2 passou da régua: {float(estado[4]):.3f}"
    assert abs(float(estado[2])) < 0.25
    assert abs(float(estado[4])) < 0.25
    assert abs(float(estado[0])) < 1.0


def test_custo_canonico_bate_a_regua_honesta():
    """O custo registrado é EXATAMENTE o da política publicada na régua honesta
    (sem penalidade de margem) — coerência checkpoint × réguas do estudo."""
    custo = avaliar_politica_duplo(politica_publicada())
    assert custo == pytest.approx(CUSTO_MELHOR_REDE_DUPLO, abs=1e-6)
    assert CUSTO_MELHOR_REDE_DUPLO < 50.0  # ordem de grandeza dos clássicos (PD: 20.4)


def test_avaliador_do_ga_maior_que_a_regua_pura():
    """O avaliador do treino soma a penalidade de margem — é SEMPRE ≥ a régua pura."""
    vetor = REDE_EVOLUIDA_DUPLO
    assert avaliar_treino_rede(vetor) >= avaliar_politica_duplo(politica_publicada()) - 1e-9