"""Testes da fisica do cart-pole (determinismo e equilibrio)."""

import numpy as np

from fisica.dinamica import DT, derivada, passo_rk4


def test_upright_perfeito_e_equilibrio_estavel():
    """theta=0 exato sem forca deve permanecer em equilibrio (RK4 nao inventa dinamica)."""
    estado = np.array([0.0, 0.0, 0.0, 0.0])
    atual = estado.copy()
    for _ in range(250):
        atual = passo_rk4(atual, 0.0, DT)
    assert float(np.max(np.abs(atual))) < 1e-9


def test_determinismo_mesma_entrada_mesma_trajetoria():
    """Mesma entrada e mesma seed implicita -> mesma trajetoria, sempre."""
    estado_a = np.array([0.0, 0.0, 0.2, 0.0])
    estado_b = estado_a.copy()
    for _ in range(50):
        estado_a = passo_rk4(estado_a, 1.5, DT)
        estado_b = passo_rk4(estado_b, 1.5, DT)
    assert np.array_equal(estado_a, estado_b)


def test_derivada_tem_estrutura_fisica():
    """theta>0 parado com forca nula: theta_dot=0 e theta_dd>0 (a haste cai para o lado do theta)."""
    estado = np.array([0.0, 0.0, 0.2, 0.0])
    d = derivada(estado, 0.0)
    assert d[2] == 0.0  # theta_dot comeca parado
    assert d[3] > 0.0
