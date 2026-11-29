"""Controlador LQR para o pêndulo DUPLO: linearização numérica + Riccati.

A e B saem do JACOBIANO NUMÉRICO da própria EOM não-linear (fisica.duplo,
validada por energia/instabilidade) na upright — consistência por construção
com a dinâmica, sem repetir a derivação à mão. CARE via scipy.
"""

import numpy as np
from scipy.linalg import solve_continuous_are

from controle.politicas import ControlPolicy
from fisica.duplo import derivada, limitar_forca

Q_DUPLO = np.diag([60.0, 12.0, 260.0, 12.0, 200.0, 10.0])
R_DUPLO = np.array([[1.0]])
H_JAC = 1e-6
H_FORCA = 1.0


def linearizar():
    """A (6x6) e B (6x1) por diferenças finitas da EOM não-linear na upright."""
    origem = np.zeros(6)
    a = np.zeros((6, 6))
    for coluna in range(6):
        mais = origem.copy()
        menos = origem.copy()
        mais[coluna] += H_JAC
        menos[coluna] -= H_JAC
        a[:, coluna] = (derivada(mais, 0.0) - derivada(menos, 0.0)) / (2.0 * H_JAC)
    b = np.zeros((6, 1))
    b[:, 0] = (derivada(origem, H_FORCA) - derivada(origem, -H_FORCA)) / (2.0 * H_FORCA)
    return a, b


def ganhos_lqr(q_mat=Q_DUPLO, r_mat=R_DUPLO):
    """K (1x6) via solve_continuous_are (scipy) — robusto e battle-tested."""
    a, b = linearizar()
    s_matriz = solve_continuous_are(a, b, q_mat, r_mat)
    return np.linalg.solve(r_mat, b.T @ s_matriz)


class LqrDuploPolicy(ControlPolicy):
    """Política linear u = −K·estado (u = −K·(estado − referência) com referência nula),
    K pré-computado pelo LQR — ou evoluído pelo GA (mesma interface ControlPolicy)."""

    nome = "LQR_DUPLO"
    descricao = "LQR na linearização da upright (Riccati via Hamiltoniano, numpy puro)."

    def __init__(self, ganhos_k=None):
        self.K = ganhos_k if ganhos_k is not None else ganhos_lqr()

    def reset(self):
        return None

    def acao(self, estado):
        erro = np.asarray(estado, dtype=float)
        return limitar_forca(-float((self.K @ erro).item()))


class SemControleDuplo(ControlPolicy):
    """Baseline comparativo do duplo: nenhum atuador (o duplo cai)."""

    nome = "SEM_CONTROLE"
    descricao = "Baseline sem atuação: a queda que os controladores evitam."

    def reset(self):
        return None

    def acao(self, estado):
        return 0.0
