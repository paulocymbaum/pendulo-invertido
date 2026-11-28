"""Controlador LQR para o pêndulo FORCADO (V de 2 hastes, 1 junta).

A e B por Jacobiano numérico da EOM não-linear na upright (consistência por
construção com fisica/forcado.py); CARE via scipy; lei clássica u = −K·estado.
"""

import numpy as np
from scipy.linalg import solve_continuous_are

from fisica.forcado import derivada, limitar_forca

Q_FORCADO = np.diag([50.0, 12.0, 220.0, 12.0])
R_FORCADO = np.array([[1.0]])
H_JAC = 1e-6
H_FORCA = 1.0


def linearizar():
    """A (4x4) e B (4x1) por diferenças finitas da EOM não-linear na upright."""
    origem = np.zeros(4)
    a = np.zeros((4, 4))
    for coluna in range(4):
        mais = origem.copy()
        menos = origem.copy()
        mais[coluna] += H_JAC
        menos[coluna] -= H_JAC
        a[:, coluna] = (derivada(mais, 0.0) - derivada(menos, 0.0)) / (2.0 * H_JAC)
    b = np.zeros((4, 1))
    b[:, 0] = (derivada(origem, H_FORCA) - derivada(origem, -H_FORCA)) / (2.0 * H_FORCA)
    return a, b


def ganhos_lqr(q_mat=Q_FORCADO, r_mat=R_FORCADO):
    """K (1x4) via solve_continuous_are (scipy)."""
    a, b = linearizar()
    s_matriz = solve_continuous_are(a, b, q_mat, r_mat)
    return np.linalg.solve(r_mat, b.T @ s_matriz)


class LqrForcadoPolicy:
    """Política linear u = −K (estado − referência), K pré-computado pelo LQR."""

    nome = "LQR_FORCADO"
    descricao = "LQR do pêndulo forcado (V de 2 hastes, 1 junta), linearização na upright."

    def __init__(self, ganhos_k=None):
        self.K = ganhos_k if ganhos_k is not None else ganhos_lqr()

    def reset(self):
        return None

    def acao(self, estado):
        erro = estado - np.zeros(4)
        return limitar_forca(-float((self.K @ erro).item()))