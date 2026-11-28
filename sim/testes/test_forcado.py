"""Testes do pêndulo FORCADO (V de 2 hastes, 1 junta): energia, instabilidade, LQR."""

import numpy as np

from controle.lqr_forcado import LqrForcadoPolicy
from fisica.forcado import ALPHA, energia, passo_rk4


def test_determinismo():
    """Mesma entrada -> mesma trajetória (RK4 determinístico)."""
    estado_a = np.array([0.0, 0.0, 0.6, 0.0])
    estado_b = estado_a.copy()
    for _ in range(60):
        estado_a = passo_rk4(estado_a, 1.5, 0.02)
        estado_b = passo_rk4(estado_b, 1.5, 0.02)
    assert np.array_equal(estado_a, estado_b)


def test_energia_conservada_sem_forca():
    """Passivo (F=0): energia se conserva (valida M/c/g por construção)."""
    estado = np.array([0.0, 0.0, 0.6, 0.0])
    e0 = energia(estado)
    for _ in range(1600):
        estado = passo_rk4(estado, 0.0, 0.005)
    assert abs(energia(estado) - e0) < 5e-4


def test_upright_e_instavel_sem_controle():
    """θ1 pequeno sem controle cresce (upright = máximo de V no corpo em V)."""
    estado = np.array([0.0, 0.0, 0.05, 0.0])
    for _ in range(100):
        estado = passo_rk4(estado, 0.0, 0.02)
    assert abs(float(estado[2])) > 0.3


def test_lqr_estabiliza_a_partir_de_perturbacao():
    """LQR traz o V de volta à upright a partir de θ=0.12 rad."""
    politica = LqrForcadoPolicy()
    estado = np.array([0.0, 0.0, 0.12, 0.0])
    for _ in range(400):
        estado = passo_rk4(estado, politica.acao(estado), 0.02)
    assert abs(float(estado[2])) < 0.05
    assert abs(float(estado[0])) < 1.5


def test_lqr_recupera_impulso_no_carrinho():
    """Chute de velocidade no carrinho (o que o mouse envia): LQR recupera."""
    politica = LqrForcadoPolicy()
    estado = np.array([0.0, 1.2, 0.0, 0.0])
    for _ in range(400):
        estado = passo_rk4(estado, politica.acao(estado), 0.02)
    assert abs(float(estado[2])) < 0.05
    assert abs(float(estado[0])) < 2.0


def test_simetria_do_v():
    """No equilíbrio instável, V simétrico: as duas hastes ficam em ±ALPHA (estrutura)."""
    assert ALPHA > 0.0
    estado = np.array([0.0, 0.0, 0.0, 0.0])
    assert float(estado[2]) == 0.0
    e0 = energia(estado)
    estado_perturbado = np.array([0.0, 0.0, 0.2, 0.0])
    assert energia(estado_perturbado) < e0, "θ=0 deve ser MÁXIMO de V (upright instável)"
