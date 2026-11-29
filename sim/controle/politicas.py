"""Politicas de controle: puras, intercambiaveis, sobre a interface ControlPolicy.

Sem I/O, sem estado global, sem relogio de parede; dados entram por parametro.
Enum canonico dos nomes: contracts/trajetoria.schema.json (NUNCA renomear).
"""

from abc import ABC, abstractmethod

import numpy as np

from fisica.dinamica import DT, F_MAX, limitar_forca


class ControlPolicy(ABC):
    """Interface comum: toda politica e intercambiavel no experimento."""

    nome = "BASE"
    descricao = ""

    @abstractmethod
    def reset(self):
        """Zera o estado interno da politica (inicio de episodio)."""

    @abstractmethod
    def acao(self, estado):
        """Forca (N) a aplicar dado o estado observavel [x, x_dot, theta, theta_dot]."""


class SemControlePolicy(ControlPolicy):
    """Baseline: nenhum controle (a planta cai). Nome canonico no enum do contrato."""

    nome = "SEM_CONTROLE"
    descricao = "Baseline sem atuacao: perturbacao inicial e queda livre da haste."

    def reset(self):
        return None

    def acao(self, estado):
        return 0.0


class PidPolicy(ControlPolicy):
    """PID em cascata (padrao industrial para cart-pole).

    Malha externa (posicao do carrinho) gera a referencia de inclinacao:
        theta_ref = -kx*x - kdx*x_dot, saturada em +/- REF_MAX
    Malha interna (PID sobre theta) rastreia a referencia:
        u = -Kp*(theta_ref - theta) - Ki*integral(erro) + Kd*theta_dot
    Sinal 'com a haste': para segurar a pole caindo p/ direita (theta>0) o
    carrinho acelera para a direita (comportamento nao-minimo de fase).
    """

    nome = "PID"
    descricao = "PID em cascata: malha de posicao gera theta_ref; PID interno (Kp=60, Ki=3, Kd=14) rastreia."

    REF_MAX = 0.35  # rad, saturacao da referencia de inclinacao

    def __init__(self, kp=60.0, ki=3.0, kd=14.0, kx=0.2, kdx=0.4):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.kx = kx
        self.kdx = kdx
        self._integral = 0.0

    def reset(self):
        self._integral = 0.0

    def acao(self, estado):
        x, x_dot, theta, theta_dot = estado
        bruto = -self.kx * x - self.kdx * x_dot
        theta_ref = max(-self.REF_MAX, min(self.REF_MAX, bruto))
        erro = theta_ref - theta
        self._integral += erro * DT
        if self.ki > 0.0:
            # Anti-windup por saturação do integral (poka-yoke): a contribuição
            # Ki·I nunca excede o próprio atuador (±F_MAX) — o integral não
            # explode em queda longa e a precisão estática se preserva (I segue
            # livre dentro da caixa, eliminando o erro de regime).
            limite = F_MAX / self.ki
            self._integral = max(-limite, min(limite, self._integral))
        return limitar_forca(float(-self.kp * erro - self.ki * self._integral + self.kd * theta_dot))


def politicas_padrao():
    """Lista canonica do experimento comparativo (mesma ordem no relatorio)."""
    return [SemControlePolicy(), PidPolicy()]
