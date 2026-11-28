"""Dinamica do cart-pole classico (Barto/Sutton). Convencoes: docs/GLOSSARIO.md.

Unidades SI: x em m, theta em rad (0 = upright, positivo para a direita),
forca em N (positiva empurra o carrinho para a direita), g para baixo.
"""

import numpy as np

G = 9.81            # m/s^2
M_CARRINHO = 1.0    # kg
M_HASTE = 0.1       # kg
L = 0.5             # m, distancia do pivo ao centro de massa da haste
F_MAX = 10.0        # N, limite do atuador
DT = 0.02           # s, passo padrao (50 Hz)
HORIZONTE = 5.0     # s, horizonte padrao dos episodios


def limitar_forca(forca):
    """Satura a forca no limite do atuador (poka-yoke fisico)."""
    return float(np.clip(forca, -F_MAX, F_MAX))


def derivada(estado, forca):
    """d Estado/dt do cart-pole nao linear. Estado: [x, x_dot, theta, theta_dot]."""
    _, x_dot, theta, theta_dot = estado
    seno = float(np.sin(theta))
    cosseno = float(np.cos(theta))
    massa_total = M_CARRINHO + M_HASTE
    temp = (forca + M_HASTE * L * theta_dot * theta_dot * seno) / massa_total
    theta_dd = (G * seno - cosseno * temp) / (L * (4.0 / 3.0 - M_HASTE * cosseno * cosseno / massa_total))
    x_dd = temp - M_HASTE * L * theta_dd * cosseno / massa_total
    return np.array([x_dot, x_dd, theta_dot, theta_dd])


def passo_rk4(estado, forca, dt=DT):
    """Um passo de integracao Runge-Kutta 4 (deterministico)."""
    k1 = derivada(estado, forca)
    k2 = derivada(estado + dt * 0.5 * k1, forca)
    k3 = derivada(estado + dt * 0.5 * k2, forca)
    k4 = derivada(estado + dt * k3, forca)
    return estado + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
