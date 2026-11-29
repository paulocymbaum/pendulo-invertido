"""Aprendizado por reforço com REDE NEURAL (DQN) — parte do PIOR caso do estudo.

O "pior caso de treino" pedido: a haste partindo **perpendicular** (θ = π/2, horizontal),
regime que nenhum controlador do estudo cobre (LQR só lineariza perto da upright e o PID
canônico diverge: θ final +5.95 rad com o carrinho a 113 m). Não há rótulos nem especialista:
a política aprende SOMENTE da recompensa (RL sem supervisão externa).

Algoritmo: **DQN** (deep Q-learning) com replay buffer + rede-alvo — escolhido após o
REINFORCE vanilla divergir nessa tarefa (policy gradient puro é de alta variância aqui).
A rede (MLP em NumPy, backprop do MSE à mão) aprende Q(s, degrau de força); no uso, a
ação é o degrau de maior valor Q. Tudo determinístico por seed (padrão do projeto).

Consumo: o episódio do RL é curto (5 s) e a planta é a mesma do estudo — RK4, SEM
alteração em `sim/fisica/` (fronteira: física sem ML).
"""

import json
from pathlib import Path

import numpy as np

from controle.rede import ESCALAS_1_EIXO, RedeNeuralPolicy
from experimentos.comparativo import PASTA_SAIDA, exportar_trajetoria, rodar_episodio
from fisica.dinamica import DT, F_MAX, passo_rk4
from treino import dqn_base
from treino.dqn_base import (
    carregar_checkpoint,
    custo_na_perpendicular,
)

ARQUIVO_CHECKPOINT = Path(__file__).resolve().parent / "pesos_rede_canonica.json"

THETA0_PERPENDICULAR = np.pi / 2  # rad — a haste HORIZONTAL (perpendicular à vertical)
ESTADO0_PERPENDICULAR = [0.0, 0.0, np.pi / 2, 0.0]
GAMMA = 0.995  # fator de desconto do retorno (horizonte longo para valorizar "segurar")
TAXA = 0.0015  # taxa de aprendizado do SGD do replay
TAM_REPLAY = 20000  # transições guardadas (FIFO)
TAM_BATCH_REPLAY = 64  # transições por batch de replay
MIN_REPLAY = 1000  # transições mínimas antes do primeiro treino
PASSOS_REPLAY_POR_EPISODIO = 16  # batches de replay por episódio coletado
EPISODIOS = 700
EPSILON_INICIAL = 1.0  # exploração ε-greedy
EPSILON_FINAL = 0.05
SYNC_ALVO_A_CADA = 500  # passos de ambiente entre cópias online → rede-alvo
PASSOS_EPISODIO = 250  # 5 s (mesmo horizonte do estudo)


def recompensa(estado, forca):
    """Recompensa densa por passo com forma de cosseno + BÔNUS DE PERMANÊNCIA.

    (1 − cos θ)/2 vale 0 na upright e 1 pendurada — suave, periódica, sem
    singularidade em π. O bônus de +2 por passo com |θ| < 0.15 ensina não só a
    CHEGAR, mas a PERMANECER em pé (era o que faltava: o melhor checkpoint do
    treino anterior chegava a θ≈0.37 e não travava na upright).
    """
    deitado = (1.0 - np.cos(float(estado[2]))) / 2.0
    seguro = abs(float(estado[2])) < 0.15
    bonus = 2.0 if seguro else 0.0
    return -(
        deitado
        + 0.05 * abs(float(estado[0])) / 3.0
        + 0.02 * abs(forca) / F_MAX
        + 0.01 * abs(float(estado[3])) / 10.0
    ) + bonus

def _estado0_do_episodio(episodio, episodios, rng):
    """Curriculum: θ0 cresce de 0.2 rad até a PERPENDICULAR nos primeiros 70% do treino.

    Aprender swing-up direto de π/2 é inviável para o DQN ingênuo (observado: custo
    oscila ~2000). O curriculum ensina primeiro a estabilizar perto da upright e
    generaliza para estados cada vez mais abertos — a MÉTRICA avaliada continua
    sempre sendo a perpendicular (o pior caso pedido).
    """
    limite = THETA0_PERPENDICULAR * min(1.0, 0.15 + 0.85 * episodio / max(1, 0.7 * episodios))
    theta0 = limite * (0.8 + 0.2 * float(rng.random()))
    return [0.0, 0.0, theta0, 0.0]


def _corte_na_queda(estado):
    """Corte do episódio: haste passou de pendurada (|θ| > π) → terminal.

    Evita encher o replay com milhares de transições 'pendurada girando'.
    """
    return abs(float(estado[2])) > np.pi


def esta_estavel(q_online):
    """Estabilidade do 1 eixo a partir da PERPENDICULAR — o MESMO critério do guard-rail
    do produto: sem tornado (|θ| nunca passa de 2π) e termina em pé (|θ| final < 0.25)."""
    return dqn_base.sem_queda_e_em_pe(
        RedeNeuralPolicy(q_online).acao,
        (ESTADO0_PERPENDICULAR, PASSOS_EPISODIO, lambda estado, forca: passo_rk4(estado, forca, DT)),
        lambda estado: abs(float(estado[2])) > 2 * np.pi,
        lambda estado: abs(float(estado[2])) < 0.25,
    )


CONFIG_DQN = {
    "tam_entrada": 4,
    "escalas": ESCALAS_1_EIXO,
    "passo_fn": passo_rk4,
    "recompensa_fn": recompensa,
    "corte_fn": _corte_na_queda,
    "estado0_fn": _estado0_do_episodio,
    "epsilon_inicial": EPSILON_INICIAL,
    "epsilon_final": EPSILON_FINAL,
    "passos_episodio": PASSOS_EPISODIO,
    "gamma": GAMMA,
    "taxa": TAXA,
    "tam_replay": TAM_REPLAY,
    "min_replay": MIN_REPLAY,
    "tam_batch": TAM_BATCH_REPLAY,
    "passos_replay_por_episodio": PASSOS_REPLAY_POR_EPISODIO,
    "sync_alvo": SYNC_ALVO_A_CADA,
    "estavel_fn": esta_estavel,
    "paciencia_estabilidade": 10,
}


def treinar(seed=7, episodios=EPISODIOS, verboso=False, estavel_fn=None, paciencia_estabilidade=None):
    """Roda o DQN ATÉ A ESTABILIDADE (ou o orçamento) e devolve
    (melhor_pesos, historico, custo_do_melhor, custo_inicial, parou_por_estabilidade).

    A política gulosa do DQN OSCILA entre episódios; o estudo publica o
    CHECKPOINT DO MELHOR custo na perpendicular, não o último — cópia completa,
    determinística pela seed (a mecânica genérica está em `treino.dqn_base`).
    `estavel_fn`/`paciencia_estabilidade` sobrepõem o critério de estabilidade do
    CONFIG_DQN (default: critério do estudo na perpendicular, paciência 10).
    """
    config = dict(CONFIG_DQN)
    if estavel_fn is not None:
        config["estavel_fn"] = estavel_fn
    if paciencia_estabilidade is not None:
        config["paciencia_estabilidade"] = paciencia_estabilidade
    return dqn_base.treinar_dqn(
        config,
        seed=seed,
        episodios=episodios,
        custo_fn=custo_perpendicular,
        verboso=verboso,
    )
    return dqn_base.treinar_dqn(
        CONFIG_DQN,
        seed=seed,
        episodios=episodios,
        custo_fn=custo_perpendicular,
        verboso=verboso,
    )


def custo_perpendicular(pesos, total=PASSOS_EPISODIO):
    """Custo guloso na perpendicular (formato do estudo + penalidade de queda)."""
    politica = RedeNeuralPolicy(pesos)
    return custo_na_perpendicular(
        politica,
        ESTADO0_PERPENDICULAR,
        total,
        lambda estado, forca: passo_rk4(estado, forca, DT),
        lambda estado: [abs(float(estado[2]))],
        lambda estado: abs(float(estado[2])) > 1.0,
    )


def pesos_canonicos():
    """Pesos do CHECKPOINT do melhor custo do 1 eixo (como arrays)."""
    pesos, _, _ = carregar_checkpoint(ARQUIVO_CHECKPOINT)
    return pesos


def custos_canonicos():
    """(custo_inicial, custo_melhor) do checkpoint do 1 eixo."""
    _, custo_inicial, custo_melhor = carregar_checkpoint(ARQUIVO_CHECKPOINT)
    return custo_inicial, custo_melhor


def exportar(pesos, historico):
    """Exporta REDE_NEURAL.json no contrato (partindo da perpendicular) + sidecar do treino.

    O enum do contrato já reserva `REDE_NEURAL` — nenhuma quebra de versão.
    """
    politica = RedeNeuralPolicy(pesos)
    politica.descricao = (
        "MLP (4→32→9) treinada por aprendizado por reforço (DQN, sem rótulos) a partir "
        f"da haste perpendicular: custo {historico[0]:.1f} → {historico[-1]:.2f}"
    )
    passos = rodar_episodio(politica, ESTADO0_PERPENDICULAR)
    destino = exportar_trajetoria(politica, passos)
    sidecar = {
        "estado0": ESTADO0_PERPENDICULAR,
        "custo_inicial": historico[0],
        "custo_final": historico[-1],
        "historico": historico,
        "pesos": {chave: np.asarray(valor).tolist() for chave, valor in pesos.items()},
    }
    caminho = PASTA_SAIDA / "rede_neural_treino.json"
    caminho.write_text(json.dumps(sidecar), encoding="utf-8")
    return destino, caminho


def main():
    """Treino canônico: imprime as constantes para re-registro no módulo."""
    pesos, historico, custo_melhor, custo_inicial, parou_por_estabilidade = treinar(verboso=True)
    print("CUSTO_INICIAL_REFORCO =", round(custo_inicial, 4))
    print("CUSTO_MELHOR_REFORCO =", round(custo_melhor, 4))
    print("HISTORICO_REFORCO =", historico)
    print("PESOS_REDE =", {chave: np.round(valor, 8).tolist() for chave, valor in pesos.items()})
    print("PAROU_POR_ESTABILIDADE =", parou_por_estabilidade)


if __name__ == "__main__":
    main()
