"""Mecânica comum do DQN (replay + SGD + rede-alvo) compartilhada pelos treinos.

O aprendizado por reforço com rede neural do estudo usa a mesma mecânica nos
dois pêndulos (1 eixo e duplo): o que muda por planta é a física, a recompensa,
a condição inicial do curriculum e o ∇Q (escalas de normalização) — injetados
por `gradiente_fn` e pelos parâmetros abaixo. Sem autograd: backprop do MSE à mão
em `controle.rede.gradiente_q`.
"""

import json
from pathlib import Path

import numpy as np

from controle.rede import q_valores

TAM_BATCH_REPLAY = 64


def carregar_checkpoint(caminho):
    """Lê o checkpoint JSON do melhor e devolve (pesos, custo_inicial, custo_melhor)."""
    checkpoint = json.loads(Path(caminho).read_text(encoding="utf-8"))
    pesos = {chave: np.array(valor, dtype=float) for chave, valor in checkpoint["pesos"].items()}
    return pesos, checkpoint["custo_inicial"], checkpoint["custo_melhor"]


def custo_episodio(thetas_finais, soma_theta, soma_forca, total, desloc_final):
    """Custo do episódio no formato do estudo (menor é melhor).

    100·|θ| por haste + 10·θ médio + esforço do atuador + 5·|x|final.
    `thetas_finais` aceita 1 haste (cart-pole) ou mais (duplo) — mesmo peso.
    A penalidade de queda (+50) fica por conta do chamador (sabem o critério).
    """
    custo = sum(100.0 * abs(float(t)) for t in thetas_finais)
    custo += 10.0 * (soma_theta / total)
    custo += soma_forca / total
    custo += 5.0 * abs(float(desloc_final))
    return custo


def rodar_metricas_perpendicular(acao_fn, estado0, total, passo_fn, thetas_fn, queda_fn):
    """Roda um episódio determinístico da perpendicular e devolve as métricas de custo.

    (estado_final, soma_theta, soma_forca, caiu) — `acao_fn`/`passo_fn`/`thetas_fn`/
    `queda_fn` são injetados por planta (1 eixo × duplo diferem em física e ângulos).
    """
    estado = np.array(estado0)
    soma_theta = 0.0
    soma_forca = 0.0
    caiu = False
    for _ in range(total):
        forca = acao_fn(estado)
        soma_theta += sum(thetas_fn(estado))
        soma_forca += abs(forca)
        estado = passo_fn(estado, forca)
        if queda_fn(estado):
            caiu = True
    return estado, soma_theta, soma_forca, caiu


def custo_na_perpendicular(politica, estado0, total, passo_fn, thetas_fn, queda_fn):
    """Custo guloso de uma política REDE_NEURAL na perpendicular (+50 de queda).

    `thetas_fn(estado)` devolve a LISTA de ângulos que entram no custo (1 no
    cart-pole, 2 no duplo); `queda_fn(estado)` define a queda por planta.
    """
    estado, soma_theta, soma_forca, caiu = rodar_metricas_perpendicular(
        politica.acao,
        estado0,
        total,
        passo_fn,
        thetas_fn,
        queda_fn,
    )
    custo = custo_episodio(thetas_fn(estado), soma_theta, soma_forca, total, estado[0])
    if caiu:
        custo += 50.0
    return custo


def aplicar_gradiente(pesos, gradiente, taxa):
    """SGD simples: pesos ← pesos − taxa × gradiente (por chave)."""
    for chave in pesos:
        pesos[chave] = pesos[chave] - taxa * gradiente[chave]


def copiar_para_alvo(q_online, q_alvo):
    """Copia os pesos da rede online para a rede-alvo (estabilidade do DQN)."""
    for chave in q_alvo:
        q_alvo[chave] = q_online[chave].copy()


def treinar_replay(q_online, q_alvo, buffer, config, gradiente_fn):
    """Um batch de replay: minimiza (Q(s,a) − alvo)² por backprop à mão.

    `config` = {taxa, gamma, tam_batch, rng, escalas}; `gradiente_fn(estado,
    acao_idx)` devolve ∂Q_a/∂pesos (com as MESMAS escalas). O buffer guarda
    transições (s, a_idx, r, s1, terminal); o alvo é r + γ·max Q_alvo(s')
    (só r quando terminal).
    """
    rng = config["rng"]
    escalas = config["escalas"]
    indices = rng.integers(0, len(buffer), size=config["tam_batch"])
    for i in indices:
        estado, a_idx, recompensa_passo, seguinte, terminal = buffer[int(i)]
        futuro = 0.0 if terminal else config["gamma"] * float(np.max(q_valores(seguinte, q_alvo, escalas)))
        erro = float(q_valores(estado, q_online, escalas)[a_idx]) - (recompensa_passo + futuro)
        aplicar_gradiente(q_online, gradiente_fn(estado, a_idx), config["taxa"] * erro)