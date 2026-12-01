"""Testes do pêndulo DUPLO: conservação de energia valida M/c/g; LQR estabiliza."""

import numpy as np

from controle.lqr_duplo import LqrDuploPolicy
from fisica.duplo import DT, energia, limitar_forca, passo_rk4
from treino.evolucao_duplo import (
    IMPULSO_AO_VIVO_DUPLO,
    LIMITES_DUPLO,
    PASSO_IMPULSO_MEIO,
    PD_EVOLUIDO_DUPLO,
    evoluir_duplo,
)


def test_determinismo():
    """Mesma entrada -> mesma trajetória (RK4 determinístico)."""
    estado_a = np.array([0.0, 0.0, 1.0, 0.0, 0.4, 0.0])
    estado_b = estado_a.copy()
    for _ in range(60):
        estado_a = passo_rk4(estado_a, 2.0, DT)
        estado_b = passo_rk4(estado_b, 2.0, DT)
    assert np.array_equal(estado_a, estado_b)


def test_energia_conservada_sem_forca():
    """Passivo (F=0): a energia mecânica se conserva — valida M, c e g da EOM.

    Amplitude grande (θ1=0.7) em dt=0.005: o drift observado (≈7e-5) é erro de
    integração do RK4 na fase rápida e escala com dt⁴ (sondado: 0.076@0.02 →
    6.9e-5@0.005), não defeito do modelo.
    """
    estado = np.array([0.0, 0.0, 0.7, 0.0, 0.3, 0.0])
    e0 = energia(estado)
    for _ in range(1600):
        estado = passo_rk4(estado, 0.0, 0.005)
    desvio = abs(energia(estado) - e0)
    assert desvio < 5e-4


def test_upright_e_instavel_sem_controle():
    """Perturbação pequena na upright sem controle cresce (dinâmica invertida correta)."""
    estado = np.array([0.0, 0.0, 0.05, 0.0, -0.03, 0.0])
    for _ in range(100):
        estado = passo_rk4(estado, 0.0, DT)
    assert abs(float(estado[2])) > 0.3


def test_lqr_estabiliza_a_partir_de_perturbacao():
    """LQR traz o duplo de volta à upright a partir de θ1=0.1, θ2=-0.06."""
    politica = LqrDuploPolicy()
    estado = np.array([0.0, 0.0, 0.10, 0.0, -0.06, 0.0])
    for _ in range(400):
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
    assert abs(float(estado[2])) < 0.05
    assert abs(float(estado[4])) < 0.05
    assert abs(float(estado[0])) < 1.5


def test_lqr_recupera_impulso_no_carrinho():
    """Chute de velocidade no carrinho (o mesmo que o mouse envia): LQR recupera."""
    politica = LqrDuploPolicy()
    estado = np.array([0.0, 1.2, 0.0, 0.0, 0.0, 0.0])
    for _ in range(400):
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
    assert abs(float(estado[2])) < 0.05
    assert abs(float(estado[4])) < 0.05


def test_ga_estagio1_reproduz_o_melhor_conhecido():
    """Guard-rail: o estágio 1 (defaults) reproduz o melhor conhecido (determinístico)."""
    melhor, _ = evoluir_duplo()
    esperado = [6.51, -22.65, -642.69, -17.78, 1658.06, 209.13]
    assert [round(g, 2) for g in melhor] == esperado


def test_pd_evoluido_estabiliza_o_duplo():
    """O painel PD_EVOLUTIVO da visão ao vivo: ganhos evoluídos seguram o duplo."""
    politica = LqrDuploPolicy(ganhos_k=np.array(PD_EVOLUIDO_DUPLO))
    estado = np.array([0.0, 0.0, 0.12, -0.04, -0.08, 0.0])
    for _ in range(400):
        estado = passo_rk4(estado, politica.acao(estado), DT)
    assert abs(float(estado[2])) < 0.05
    assert abs(float(estado[4])) < 0.05


def test_pd_evoluido_sobrevive_ao_impulso_da_visao():
    """REGRESSÃO 2026-11-29: o ótimo do GA na régua SEM impulso (custo 7.56 só no
    cenário padrão) EXPLODIA com o chute da visão — θ2 = 22 rad e o carrinho a
    470 m sob impulso de 1.5 m/s. O publicado tem de aguentar o TETO que o
    servidor aplica (PERTURB_MAX = 2 m/s) sem queda, com o carrinho perto da
    origem — o GA agora avalia padrão + impulso (avaliar_duplo)."""
    politica = LqrDuploPolicy(ganhos_k=np.array(PD_EVOLUIDO_DUPLO))
    estado = np.array([0.0, 2.0, 0.12, -0.04, -0.08, 0.0])
    for _ in range(400):
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
        assert abs(float(estado[2])) <= 1.0, f"θ1 passou da régua: {float(estado[2]):.3f}"
        assert abs(float(estado[4])) <= 1.0, f"θ2 passou da régua: {float(estado[4]):.3f}"
    assert abs(float(estado[2])) < 0.25
    assert abs(float(estado[4])) < 0.25
    assert abs(float(estado[0])) < 1.0, "o carrinho não pode ficar vagando após o chute"


def test_pd_evoluido_sobrevive_ao_impulso_no_meio_da_corrida():
    """FLUXO REAL da visão (regressão 2026-11-30): impulso do mouse NO MEIO da
    corrida — o cenário que a régua de treino agora avalia para TODOS."""
    politica = LqrDuploPolicy(ganhos_k=np.array(PD_EVOLUIDO_DUPLO))
    estado = np.array([0.0, 0.0, 0.12, -0.04, -0.08, 0.0])
    for k in range(400):
        if k == PASSO_IMPULSO_MEIO:
            estado[1] += IMPULSO_AO_VIVO_DUPLO
        estado = passo_rk4(estado, limitar_forca(politica.acao(estado)), DT)
        assert abs(float(estado[2])) <= 1.0, f"θ1 passou da régua: {float(estado[2]):.3f}"
        assert abs(float(estado[4])) <= 1.0, f"θ2 passou da régua: {float(estado[4]):.3f}"
    assert abs(float(estado[2])) < 0.25
    assert abs(float(estado[4])) < 0.25
    assert abs(float(estado[0])) < 1.0


def test_pd_evoluido_nao_satura_nos_limites():
    """Nenhum gene do ótimo pode ficar COLADO no limite do GA: gene == bound é
    sinal de caixa de busca apertada — o comparativo GA×LQR fica viciado quando
    o ótimo real está fora dos limites (foi exatamente o caso: kθ1/−400, kθ2/500,
    kθ2d/120)."""
    for gene, (minimo, maximo) in zip(PD_EVOLUIDO_DUPLO, LIMITES_DUPLO):
        assert minimo < gene < maximo
