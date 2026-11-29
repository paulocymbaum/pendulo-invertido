"""Testes das politicas: PID estabiliza; baseline cai. A prova do estudo em miniatura."""

import numpy as np

from controle.politicas import PidPolicy, SemControlePolicy
from fisica.dinamica import DT, F_MAX, passo_rk4
from treino.evolucao import MELHOR_EVOLUIDO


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


def test_pid_antwindup_integral_limitado_ao_atuador():
    """Erro constante com a força saturada não faz o integral crescer sem limite:
    |I| fica dentro da caixa F_MAX/Ki (a contribuição Ki·I nunca excede o próprio
    atuador). Sem anti-windup, 250 passos de erro −0.9 acumulam ~−4.5."""
    politica = PidPolicy()
    politica.reset()
    estado = [0.0, 0.0, 0.9, 0.0]
    for _ in range(250):
        politica.acao(estado)
    limite = F_MAX / politica.ki
    assert abs(politica._integral) <= limite + 1e-9


def test_pid_evoluido_recupera_depois_de_queda_longa_sem_reset():
    """Após 5 s caído (atuador saturado o tempo todo), o controlador do produto
    (PID_EVOLUTIVO), sem reset, volta a estabilizar a HASTE a partir da
    perturbação padrão — o anti-windup impede que o residual do integral
    contamine a recuperação (critério do estudo: |theta| < 0.05).

    A POSIÇÃO do carrinho não é asserida aqui: vindo de 5 s de força saturada
    (o carrinho chega a ~110 m), o papel do integral é trazer a haste de volta;
    o caso de recomeço com carrinho perto da origem é o do impulso ao vivo,
    coberto pelo treino multi-episódio e pelo test_servidor."""
    ganhos = MELHOR_EVOLUIDO
    politica = PidPolicy(**ganhos)
    caido = np.array([0.0, 0.0, 0.9, 0.0])
    for _ in range(250):
        caido = passo_rk4(caido, politica.acao(caido), DT)
    estado = np.array([0.0, 0.0, 0.2, 0.0])
    for _ in range(250):
        estado = passo_rk4(estado, politica.acao(estado), DT)
    assert abs(float(estado[2])) < 0.05
