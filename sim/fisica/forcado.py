"""Pêndulo FORCADO: DUAS hastes rígidas, UMA junta (estrutura em V).

As duas hastes são rigidamente conectadas no pivô do carrinho com meio-ângulo
ALPHA entre cada haste e o eixo central do corpo — o corpo é UM sólido único
(1 junta, 1 DOF de rotação θ). Estrutura pedida pelo dono (2 hastes, 1 junta).
Ângulos ABSOLUTOS a partir da upright (θ=0 = eixo central em pé); SI; y-up.

Estado: [x, x_dot, th, th_dot]
EOM: M(q) q̈ + c(q, q̇) + g(q) = [F, 0]  — M exata + bias numérico de T/V
(correção por construção: impossível errar derivação manual).
"""

import numpy as np

G = 9.81
M_CARRINHO = 1.0
M = 0.1        # massa de CADA haste (2 hastes)
L = 0.5        # m, comprimento de cada haste
A = L / 2.0    # m, com de cada haste
I = M * L * L / 12.0
ALPHA = 0.5235987755982988  # rad (30°): meio-ângulo do V (abertura total 60°)
F_MAX = 20.0
DT = 0.02
HORIZONTE = 8.0
H_FD = 1e-5


def limitar_forca(forca):
    """Satura a força do atuador (poka-yoke físico)."""
    return float(np.clip(forca, -F_MAX, F_MAX))


def _cinetica(q, u):
    """T(q, u): puramente geométrico (quadrático em u)."""
    _, th = q
    x_dot, th_dot = u
    total = 0.5 * M_CARRINHO * x_dot * x_dot + I * th_dot * th_dot
    for sinal in (1.0, -1.0):
        ang = th + sinal * ALPHA
        vx = x_dot + A * np.cos(ang) * th_dot
        vy = -A * np.sin(ang) * th_dot
        total += 0.5 * M * (vx * vx + vy * vy)
    return float(total)


def _potencial(q):
    """V(q): alturas dos coms das duas hastes (θ=0 = máximo → instável)."""
    _, th = q
    total = 0.0
    for sinal in (1.0, -1.0):
        total += M * G * A * np.cos(th + sinal * ALPHA)
    return float(total)


def matriz_massa(q):
    """M(q) EXATA: T é quadrático em u → M_ij = C(e_i+e_j) − C(e_i) − C(e_j)."""
    e = np.eye(2)
    mt = np.zeros((2, 2))
    for i in range(2):
        for j in range(i, 2):
            valor = _cinetica(q, e[i] + e[j]) - _cinetica(q, e[i]) - _cinetica(q, e[j])
            mt[i, j] = valor
            mt[j, i] = valor
    return mt


def matrizes(estado):
    """M(q), c(q, q̇) e g(q): M exata; c = Ṁu − ∂T/∂q e g = ∂V/∂q por FD."""
    q = np.array([estado[0], estado[2]])
    u = np.array([estado[1], estado[3]])
    mt = matriz_massa(q)
    mdot = np.zeros((2, 2))
    c_vec = np.zeros(2)
    g_vec = np.zeros(2)
    for k in range(2):
        mais = q.copy()
        menos = q.copy()
        mais[k] += H_FD
        menos[k] -= H_FD
        mdot += (matriz_massa(mais) - matriz_massa(menos)) / (2.0 * H_FD) * u[k]
        g_vec[k] = (_potencial(mais) - _potencial(menos)) / (2.0 * H_FD)
    c_vec = mdot @ u - np.array(
        [(_cinetica(q + H_FD * e, u) - _cinetica(q - H_FD * e, u)) / (2.0 * H_FD) for e in np.eye(2)]
    )
    return mt, c_vec, g_vec


def derivada(estado, forca):
    """d estado/dt: resolve M q̈ = [F,0] - c - g e devolve o vetor de 4 posições."""
    mt, c_vec, g_vec = matrizes(estado)
    lado_direito = np.array([forca, 0.0]) - c_vec - g_vec
    q_dd = np.linalg.solve(mt, lado_direito)
    return np.array([estado[1], q_dd[0], estado[3], q_dd[1]])


def passo_rk4(estado, forca, dt=DT):
    """Um passo RK4 (determinístico)."""
    k1 = derivada(estado, forca)
    k2 = derivada(estado + dt * 0.5 * k1, forca)
    k3 = derivada(estado + dt * 0.5 * k2, forca)
    k4 = derivada(estado + dt * k3, forca)
    return estado + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def energia(estado):
    """Energia mecânica total (T + V) — consistente com a EOM por construção."""
    q = np.array([estado[0], estado[2]])
    u = np.array([estado[1], estado[3]])
    return float(_cinetica(q, u) + _potencial(q))