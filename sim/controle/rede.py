"""Política de REDE NEURAL (MLP em NumPy) sobre a interface ControlPolicy.

MLP N_entrada → 32 → 9: observação normalizada → tanh → **Q(s, ação)** para
9 níveis discretos de força (o atuador real tem degraus; o RL escolhe o degrau).
Duas variantes no estudo: **1 eixo** (entrada 4) e **DUPLO** (entrada 6, escalas
próprias de θ2/θ̇2). O aprendizado fica em `treino/reforco.py` e
`treino/reforco_duplo.py` (DQN — aprendizado por reforço); aqui a rede é apenas
uma política **determinística** (ação = argmax Q), pesos chegam por parâmetro —
sem I/O, sem framework, sem autograd (backprop do MSE derivado à mão no treino).
"""

import numpy as np

from controle.politicas import ControlPolicy
from fisica.dinamica import F_MAX
from fisica.duplo import F_MAX as F_MAX_DUPLO

TAM_OCULTA = 32
N_ACOES = 9
# Degraus do atuador em N (o "motor" com marchas; o RL escolhe a marcha).
ACOES_DISCRETAS = np.array([-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0])
# Escalas de normalização da observação por planta (x, ẋ, θ, θ̇ [, θ2, θ̇2]).
ESCALAS_1_EIXO = (3.0, 3.0, np.pi, 5.0)
ESCALAS_DUPLO = (3.0, 3.0, np.pi, 5.0, np.pi, 5.0)


def _normalizar(estado, escalas):
    """Observação escalada componente a componente (cada grandeza na sua unidade típica)."""
    return np.array([float(e) / float(s) for e, s in zip(estado, escalas)], dtype=float)


def init_pesos(rng, tam_entrada=4, tam_oculta=TAM_OCULTA, n_acoes=N_ACOES):
    """Pesos iniciais (Xavier simplificado) como arrays NumPy — tam_entrada → oculta → n_acoes."""
    w1 = rng.normal(0.0, 0.35, size=(tam_entrada, tam_oculta))
    b1 = np.zeros(tam_oculta)
    w2 = rng.normal(0.0, 0.35, size=(tam_oculta, n_acoes))
    b2 = np.zeros(n_acoes)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def q_valores(estado, pesos, escalas=ESCALAS_1_EIXO):
    """Q(s, ·) para os 9 degraus de força: Q = tanh(s·W1 + b1)·W2 + b2 (vetor n_acoes)."""
    s = _normalizar(estado, escalas)
    oculta = np.tanh(s @ pesos["w1"] + pesos["b1"])
    return oculta @ pesos["w2"] + pesos["b2"]


class RedeNeuralPolicy(ControlPolicy):
    """Política REDE_NEURAL do 1 eixo: rede Q determinística (ação = argmax Q)."""

    nome = "REDE_NEURAL"
    descricao = (
        "MLP (4→32→9) treinada por aprendizado por reforço (DQN com replay + rede-alvo) "
        "a partir da haste perpendicular (θ = π/2)."
    )
    escalas = ESCALAS_1_EIXO
    f_max = F_MAX

    def __init__(self, pesos):
        self.pesos = {chave: np.array(valor, dtype=float) for chave, valor in pesos.items()}

    def reset(self):
        return None

    def acao(self, estado):
        """Força em N: o degrau do atuador com maior valor Q para o estado observado."""
        valores = q_valores(estado, self.pesos, self.escalas)
        return float(ACOES_DISCRETAS[int(np.argmax(valores))])

    def limite_atuador(self):
        """Documenta o poka-yoke da planta para quem lê a política."""
        return self.f_max


class RedeNeuralDuploPolicy(RedeNeuralPolicy):
    """Política REDE_NEURAL do DUPLO (observação de 6 posições, atuador ±20 N)."""

    nome = "REDE_NEURAL"
    descricao = (
        "MLP (6→32→9) treinada por aprendizado por reforço (DQN com replay + rede-alvo) "
        "a partir das hastes perpendicular (θ1 = θ2 = π/2)."
    )
    escalas = ESCALAS_DUPLO
    f_max = F_MAX_DUPLO


def achatar_pesos(pesos):
    """Dict de pesos -> vetor plano (o vetor de GENES do GA neuroevolutivo)."""
    return np.concatenate(
        [pesos["w1"].ravel(), pesos["b1"], pesos["w2"].ravel(), pesos["b2"]]
    )


def restaurar_pesos(vetor, tam_entrada, tam_oculta=TAM_OCULTA, n_saida=1):
    """Vetor plano -> dict de pesos (inverso de `achatar_pesos`).

    `n_saida=1` é a política CONTÍNUA (a saída única é a força); o Q-head do
    DQN continua construível com n_saida=N_ACOES. Falha aberta se o vetor não
    fecha com a forma pedida (poka-yoke do gene).
    """
    vetor = np.asarray(vetor, dtype=float)
    n_w1 = tam_entrada * tam_oculta
    n_w2 = tam_oculta * n_saida
    esperado = n_w1 + tam_oculta + n_w2 + n_saida
    if vetor.size != esperado:
        raise ValueError(f"vetor de pesos tem {vetor.size}; esperados {esperado}")
    inicio_b1 = n_w1
    inicio_w2 = inicio_b1 + tam_oculta
    inicio_b2 = inicio_w2 + n_w2
    return {
        "w1": vetor[:inicio_b1].reshape(tam_entrada, tam_oculta),
        "b1": vetor[inicio_b1:inicio_w2],
        "w2": vetor[inicio_w2:inicio_b2].reshape(tam_oculta, n_saida),
        "b2": vetor[inicio_b2:],
    }


class RedeNeuralContiguaDuploPolicy(RedeNeuralDuploPolicy):
    """REDE_NEURAL de ação CONTÍNUA no duplo: a saída única já é a força em newtons
    (tanh × f_max) — sem os 9 degraus que limitavam o controle fino do DQN.

    Pesos treinados por NEUROEVOLUÇÃO (GA sobre o vetor de pesos, sem gradiente —
    `treino/evolucao_rede_duplo.py`) na régua honesta do estudo (padrão + impulso
    do servidor). O Double-DQN de degraus segue no repo como ACHADO do estudo
    (limitação registrada; ver xfail em test_reforco_duplo) — o comparativo ao
    vivo consome esta política.
    """

    descricao = (
        "MLP (6→32→1) neuroevolutiva: força CONTÍNUA (tanh×f_max), evoluída por "
        "algoritmo genético na régua honesta (perturbação padrão + impulso 2 m/s) "
        "— mesma interface ControlPolicy dos clássicos."
    )

    def acao(self, estado):
        """Força contínua em N: f_max·tanh(pre-ativação da saída única)."""
        return float(self.f_max * np.tanh(q_valores(estado, self.pesos, self.escalas)[0]))


def gradiente_q(estado, pesos, acao_idx, escalas=ESCALAS_1_EIXO):
    """∂Q_a/∂pesos (para o backprop do MSE no DQN) — mesma forma dos pesos.

    Q_a = h·W2[:, a] + b2[a] com h = tanh(s·W1 + b1):
    ∂Q_a/∂W2[:, a] = h; ∂Q_a/∂b2[a] = 1; ∂Q_a/∂pre1 = W2[:, a]·(1 − h²);
    ∂Q_a/∂W1 = s ⊗ δ1 com δ1 = W2[:, a]·(1 − h²); ∂Q_a/∂b1 = δ1.
    """
    s = _normalizar(estado, escalas)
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