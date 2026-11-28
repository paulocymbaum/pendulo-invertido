"""Testes das politicas: PID estabiliza; baseline cai. A prova do estudo em miniatura."""

import numpy as np

from controle.politicas import PidPolicy, SemControlePolicy
from fisica.dinamica import DT, passo_rk4


def simular(politica, passos=250):
    """Roda um episodio curto a partir da perturbacao padrao e devolve o estado final."""
    estado = np.array([0.0, 0.0, 0.2, 0.0])
    politica.reset()
    for _ in range(passos):
        estado = passo_rk4(estado, politica.acao(estado), DT)
    return estado


def test_pid_estabiliza_a_haste():
    """Critério do estudo: 5 s apos a perturbacao, |theta| < 0.05 rad e |x| < 1 m."""
    final = simular(PidPolicy())
    assert abs(float(final[2])) < 0.05
    assert abs(float(final[0])) < 1.0


def test_sem_controle_cai():
    """Baseline sem controle deve cair (|theta| > 1 rad em 2 s) — a queda que o PID evita."""
    final = simular(SemControlePolicy(), passos=100)
    assert abs(float(final[2])) > 1.0


def test_reset_zera_estado_interno_do_pid():
    """Duas corridas com reset entre elas sao identicas (politica pura e reutilizavel)."""
    politica = PidPolicy()
    primeira = simular(politica)
    politica.reset()
    segunda = simular(politica)
    assert np.allclose(primeira, segunda)
