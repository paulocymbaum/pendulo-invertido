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

import math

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

# Eixos canônicos como tuplas PURAS (sem numpy): a EOM inteira roda em float
# do Python — 5-8x mais rápido que trigonometria de escalar do numpy.
_EIXOS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def limitar_forca(forca):
    """Satura a força do atuador (poka-yoke físico)."""
    return float(min(F_MAX, max(-F_MAX, forca)))


def _cinetica(q, u):
    """T(q, u): puramente geométrico (quadrático em u)."""
    _, th1, th2 = q
    x_dot, th1_dot, th2_dot = u
    c1 = math.cos(th1)
    s1 = math.sin(th1)
    c2 = math.cos(th2)
    s2 = math.sin(th2)
    vx1 = x_dot + A1 * c1 * th1_dot
    vy1 = -A1 * s1 * th1_dot
    vx2 = x_dot + L1 * c1 * th1_dot + A2 * c2 * th2_dot
    vy2 = -L1 * s1 * th1_dot - A2 * s2 * th2_dot
    return (
        0.5 * M_CARRINHO * x_dot * x_dot
        + 0.5 * M1 * (vx1 * vx1 + vy1 * vy1)
        + 0.5 * M2 * (vx2 * vx2 + vy2 * vy2)
        + 0.5 * I1 * th1_dot * th1_dot
        + 0.5 * I2 * th2_dot * th2_dot
    )


def _potencial(q):
    """V(q): alturas dos coms (y para cima; upright θ=0 = máximo → instável)."""
    _, th1, th2 = q
    return (
        M1 * G * A1 * math.cos(th1)
        + M2 * G * L1 * math.cos(th1)
        + M2 * G * A2 * math.cos(th2)
    )


def matriz_massa(q):
    """M(q) EXATA: T é quadrático em u → M_ij = C(e_i+e_j) − C(e_i) − C(e_j).

    C(e_k) é calculado UMA vez e reaproveitado nas 6 entradas (era 18 chamadas
    de _cinetica; agora 9) — mesmo valor exato, menos da metade do custo.
    """
    q = (float(q[0]), float(q[1]), float(q[2]))
    base = tuple(_cinetica(q, eixo) for eixo in _EIXOS)
    mt = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        ei = _EIXOS[i]
        for j in range(i, 3):
            ej = _EIXOS[j]
            soma = (ei[0] + ej[0], ei[1] + ej[1], ei[2] + ej[2])
            valor = _cinetica(q, soma) - base[i] - base[j]
            mt[i][j] = valor
            mt[j][i] = valor
    return np.array(mt)


def matrizes(estado):
    """M(q), c(q, q̇) e g(q): M exata; c = Ṁu − ∂T/∂q e g = ∂V/∂q por FD."""
    q = (float(estado[0]), float(estado[2]), float(estado[4]))
    u = (float(estado[1]), float(estado[3]), float(estado[5]))
    u_np = np.array(u)
    mt = matriz_massa(q)
    mdot = np.zeros((3, 3))
    c_parcial = [0.0, 0.0, 0.0]
    g_vec = np.zeros(3)
    for k in range(3):
        mais = list(q)
        menos = list(q)
        mais[k] += H_FD
        menos[k] -= H_FD
        mais_t = tuple(mais)
        menos_t = tuple(menos)
        mdot += (matriz_massa(mais_t) - matriz_massa(menos_t)) / (2.0 * H_FD) * u[k]
        g_vec[k] = (_potencial(mais_t) - _potencial(menos_t)) / (2.0 * H_FD)
        c_parcial[k] = (_cinetica(mais_t, u) - _cinetica(menos_t, u)) / (2.0 * H_FD)
    c_vec = mdot @ u_np - np.array(c_parcial)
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
    q = (float(estado[0]), float(estado[2]), float(estado[4]))
    u = (float(estado[1]), float(estado[3]), float(estado[5]))
    return float(_cinetica(q, u) + _potencial(q))
