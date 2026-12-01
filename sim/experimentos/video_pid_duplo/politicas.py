"""Controladores clássicos P·PI·PD·PID para o PÊNDULO DUPLO (vídeo de divulgação).

Família honesta para a comparação didática: todos partem dos MESMOS ganhos
proporcionais/derivativos do `PD_EVOLUITVO` (que já sabe segurar o duplo) e
ligam/desligam os termos:
  P   = proporcional ao estado (x, θ1, θ2)          — sem freio;
  PD  = P + derivativo (ẋ, θ̇1, θ̇2)                 — o amortecedor;
  PI  = P + integral de θ1 (anti-windup ±2 rad·s)   — a memória;
  PID = PD + integral                               — completo.
Sem o termo derivativo o duplo é incontrolável na prática (verificado na régua:
P e PI caem, PD e PID seguem em pé) — é exatamente a história que o vídeo conta.
Sem I/O; a física fica em `fisica.duplo` (fronteira: física sem ML).
"""

import numpy as np

from fisica.duplo import F_MAX
from treino.evolucao_duplo import PD_EVOLUIDO_DUPLO

IDX_PROP = [0, 2, 4]
IDX_DERIV = [1, 3, 5]
GANHOS_PROP = np.array([PD_EVOLUIDO_DUPLO[i] for i in IDX_PROP])
GANHOS_DERIV = np.array([PD_EVOLUIDO_DUPLO[i] for i in IDX_DERIV])
TECHO_INTEGRAL = 2.0
KI = 40.0


class ControladorClassico:
    """u = −[KP·(x,θ1,θ2)]·1{P} − [KD·(ẋ,θ̇1,θ̇2)]·1{D} − Ki·∫θ1·1{I}, saturado em ±F_MAX."""

    def __init__(self, nome, proporcional=True, derivativo=False, integral=False):
        self.nome = nome
        self.p, self.d, self.i = proporcional, derivativo, integral
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def acao(self, estado):
        u = 0.0
        if self.p:
            u -= float(GANHOS_PROP @ np.array([estado[i] for i in IDX_PROP]))
        if self.d:
            u -= float(GANHOS_DERIV @ np.array([estado[i] for i in IDX_DERIV]))
        if self.i:
            self.integral = float(
                np.clip(self.integral + float(estado[2]) * 0.02, -TECHO_INTEGRAL, TECHO_INTEGRAL)
            )
            u -= KI * self.integral
        return float(np.clip(u, -F_MAX, F_MAX))


def quarteto():
    """Os quatro controladores da comparação, na ordem do vídeo (P, PI, PD, PID)."""
    return [
        ControladorClassico("P", proporcional=True),
        ControladorClassico("PI", proporcional=True, integral=True),
        ControladorClassico("PD", proporcional=True, derivativo=True),
        ControladorClassico("PID", proporcional=True, derivativo=True, integral=True),
    ]
