"""Dinâmica do pêndulo invertido DUPLO: duas hastes uniformes, duas juntas.

Clássico subatuado da literatura (Underactuated Robotics): a junta do carrinho
é ATUADA (força no eixo x) e a junta entre as hastes é PASSIVA. Hastes
UNIFORMES (com no meio, I = m·l²/12); ângulos ABSOLUTOS a partir da upright
(θ=0 em pé); unidades SI; y para cima.

CORREÇÃO POR CONSTRUÇÃO: T(q, u) e V(q) são funções puras da geometria; a
massa M(q) sai EXATA do caráter quadrático de T em u (M_ij = C(e_i+e_j) −
C(e_i) − C(e_j)) e o vetor de Coriolis vem de Ṁu − ∂T/∂q por diferenças
finitas — elimina erros de derivação manual (o teste de energia é o juiz).

Estado: [x, x_dot, th1, th1_dot, th2, th2_dot]
EOM: M(q) q̈ + c(q, q̇) + g(q) = [F, 0, 0]
"""

import numpy as np

G = 9.81
M_CARRINHO = 1.0
M1 = 0.1   # massa da haste 1
M2 = 0.1   # massa da haste 2
L1 = 0.5   # m, comprimento da haste 1
L2 = 0.5   # m, comprimento da haste 2
A1 = L1 / 2.0        # m, com da haste 1
A2 = L2 / 2.0        # m, com da haste 2
I1 = M1 * L1 * L1 / 12.0
I2 = M2 * L2 * L2 / 12.0
F_MAX = 20.0
DT = 0.02
HORIZONTE = 8.0
H_FD = 1e-5  # passo das diferenças finitas em q


def limitar_forca(forca):
    """Satura a força do atuador (poka-yoke físico)."""
    return float(np.clip(forca, -F_MAX, F_MAX))


def _cinetica(q, u):
    """T(q, u): puramente geométrico (quadrático em u)."""
    _, th1, th2 = q
    x_dot, th1_dot, th2_dot = u
    vx1 = x_dot + A1 * np.cos(th1) * th1_dot
    vy1 = -A1 * np.sin(th1) * th1_dot
    vx2 = x_dot + L1 * np.cos(th1) * th1_dot + A2 * np.cos(th2) * th2_dot
    vy2 = -L1 * np.sin(th1) * th1_dot - A2 * np.sin(th2) * th2_dot
    return float(
        0.5 * M_CARRINHO * x_dot * x_dot
        + 0.5 * M1 * (vx1 * vx1 + vy1 * vy1)
        + 0.5 * M2 * (vx2 * vx2 + vy2 * vy2)
        + 0.5 * I1 * th1_dot * th1_dot
        + 0.5 * I2 * th2_dot * th2_dot
    )


def _potencial(q):
    """V(q): alturas dos coms (y para cima; upright θ=0 = máximo → instável)."""
    _, th1, th2 = q
    return float(
        M1 * G * A1 * np.cos(th1)
        + M2 * G * L1 * np.cos(th1)
        + M2 * G * A2 * np.cos(th2)
    )


def matriz_massa(q):
    """M(q) EXATA: T é quadrático em u → M_ij = C(e_i+e_j) − C(e_i) − C(e_j)."""
    e = np.eye(3)
    mt = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            valor = _cinetica(q, e[i] + e[j]) - _cinetica(q, e[i]) - _cinetica(q, e[j])
            mt[i, j] = valor
            mt[j, i] = valor
    return mt


def matrizes(estado):
    """M(q), c(q, q̇) e g(q): M exata; c = Ṁu − ∂T/∂q e g = ∂V/∂q por FD."""
    q = np.array([estado[0], estado[2], estado[4]])
    u = np.array([estado[1], estado[3], estado[5]])
    mt = matriz_massa(q)
    mdot = np.zeros((3, 3))
    c_vec = np.zeros(3)
    g_vec = np.zeros(3)
    for k in range(3):
        mais = q.copy()
        menos = q.copy()
        mais[k] += H_FD
        menos[k] -= H_FD
        mdot += (matriz_massa(mais) - matriz_massa(menos)) / (2.0 * H_FD) * u[k]
        g_vec[k] = (_potencial(mais) - _potencial(menos)) / (2.0 * H_FD)
    c_vec = mdot @ u - np.array(
        [(_cinetica(q + H_FD * e, u) - _cinetica(q - H_FD * e, u)) / (2.0 * H_FD) for e in np.eye(3)]
    )
    return mt, c_vec, g_vec


def derivada(estado, forca):
    """d estado/dt: resolve M q̈ = [F,0,0] - c - g e devolve o vetor de 6 posições."""
    mt, c_vec, g_vec = matrizes(estado)
    lado_direito = np.array([forca, 0.0, 0.0]) - c_vec - g_vec
    q_dd = np.linalg.solve(mt, lado_direito)
    return np.array([estado[1], q_dd[0], estado[3], q_dd[1], estado[5], q_dd[2]])


def passo_rk4(estado, forca, dt=DT):
    """Um passo RK4 (determinístico)."""
    k1 = derivada(estado, forca)
    k2 = derivada(estado + dt * 0.5 * k1, forca)
    k3 = derivada(estado + dt * 0.5 * k2, forca)
    k4 = derivada(estado + dt * k3, forca)
    return estado + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def energia(estado):
    """Energia mecânica total (T + V) — consistente com a EOM por construção."""
    q = np.array([estado[0], estado[2], estado[4]])
    u = np.array([estado[1], estado[3], estado[5]])
    return float(_cinetica(q, u) + _potencial(q))
