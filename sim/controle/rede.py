"""Política de REDE NEURAL (MLP em NumPy) sobre a interface ControlPolicy.

MLP 4 → 32 → 9: observação normalizada [x/3, ẋ/3, θ/π, θ̇/5] → tanh → **Q(s, ação)** para
9 níveis discretos de força (o atuador real tem degraus; o RL escolhe o degrau).
O aprendizado fica em `treino/reforco.py` (DQN — aprendizado por reforço); aqui a rede é
apenas uma política **determinística** (ação = argmax Q), pesos chegam por parâmetro —
sem I/O, sem framework, sem autograd (backprop do MSE derivado à mão no treino).
"""

import numpy as np

from controle.politicas import ControlPolicy
from fisica.dinamica import F_MAX

TAM_OCULTA = 32
N_ACOES = 9
# Degraus do atuador em N (o "motor" com marchas; o RL escolhe a marcha).
ACOES_DISCRETAS = np.array([-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0])


def _normalizar(estado):
    """Observação escalada: x e ẋ pela metade do trilho; θ e θ̇ por π/5 rad·s."""
    return np.array(
        [estado[0] / 3.0, estado[1] / 3.0, estado[2] / np.pi, estado[3] / 5.0],
        dtype=float,
    )


def init_pesos(rng, tam_oculta=TAM_OCULTA, n_acoes=N_ACOES):
    """Pesos iniciais (Xavier simplificado) como arrays NumPy — 4 → oculta → n_acoes."""
    w1 = rng.normal(0.0, 0.35, size=(4, tam_oculta))
    b1 = np.zeros(tam_oculta)
    w2 = rng.normal(0.0, 0.35, size=(tam_oculta, n_acoes))
    b2 = np.zeros(n_acoes)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def q_valores(estado, pesos):
    """Q(s, ·) para os 9 degraus de força: Q = tanh(s·W1 + b1)·W2 + b2 (vetor n_acoes)."""
    s = _normalizar(estado)
    oculta = np.tanh(s @ pesos["w1"] + pesos["b1"])
    return oculta @ pesos["w2"] + pesos["b2"]


class RedeNeuralPolicy(ControlPolicy):
    """Política REDE_NEURAL: rede Q determinística (ação = degrau de maior valor Q)."""

    nome = "REDE_NEURAL"
    descricao = (
        "MLP (4→32→9) treinada por aprendizado por reforço (DQN com replay + rede-alvo) "
        "a partir da haste perpendicular (θ = π/2)."
    )

    def __init__(self, pesos):
        self.pesos = {chave: np.array(valor, dtype=float) for chave, valor in pesos.items()}

    def reset(self):
        return None

    def acao(self, estado):
        """Força em N: o degrau do atuador com maior valor Q para o estado observado."""
        valores = q_valores(estado, self.pesos)
        return float(ACOES_DISCRETAS[int(np.argmax(valores))])

    def limite_atuador(self):
        """Documenta o poka-yoke da planta para quem lê a política (F_MAX do 1 eixo)."""
        return F_MAX


def gradiente_q(estado, pesos, acao_idx):
    """∂Q_a/∂pesos (para o backprop do MSE no DQN) — mesma forma dos pesos.

    Q_a = h·W2[:, a] + b2[a] com h = tanh(s·W1 + b1):
    ∂Q_a/∂W2[:, a] = h; ∂Q_a/∂b2[a] = 1; ∂Q_a/∂pre1 = W2[:, a]·(1 − h²);
    ∂Q_a/∂W1 = s ⊗ δ1 com δ1 = W2[:, a]·(1 − h²); ∂Q_a/∂b1 = δ1.
    """
    s = _normalizar(estado)
    oculta = np.tanh(s @ pesos["w1"] + pesos["b1"])
    delta1 = pesos["w2"][:, acao_idx] * (1.0 - oculta * oculta)
    gradiente = {
        "w2": np.zeros_like(pesos["w2"]),
        "b2": np.zeros_like(pesos["b2"]),
        "w1": np.outer(s, delta1),
        "b1": delta1.copy(),
    }
    gradiente["w2"][:, acao_idx] = oculta
    gradiente["b2"][acao_idx] = 1.0
    return gradiente