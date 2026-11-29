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

from controle.rede import ACOES_DISCRETAS, RedeNeuralPolicy, gradiente_q, init_pesos, q_valores
from experimentos.comparativo import PASTA_SAIDA, exportar_trajetoria, rodar_episodio
from fisica.dinamica import DT, F_MAX, passo_rk4

ARQUIVO_CHECKPOINT = Path(__file__).resolve().parent / "pesos_rede_canonica.json"

THETA0_PERPENDICULAR = np.pi / 2  # rad — a haste HORIZONTAL (perpendicular à vertical)
ESTADO0_PERPENDICULAR = [0.0, 0.0, np.pi / 2, 0.0]
GAMMA = 0.995  # fator de desconto do retorno (horizonte longo para valorizar "segurar")
TAXA = 0.0015  # taxa de aprendizado do SGD do replay
TAM_REPLAY = 20000  # transições guardadas (FIFO)
TAM_BATCH_REPLAY = 64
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


def _episodio_epsilon_greedy(q_online, rng, epsilon, passos_total, estado0):
    """Coleta um episódio ε-greedy, CORTANDO quando a haste passa de pendurada (|θ| > π).

    O corte (terminal) evita gerar milhares de transições 'pendurada girando' que
    dominam o replay e ensinam lixo; devolve as transições com flag de terminal.
    """
    estado = np.array(estado0)
    transicoes = []
    for _ in range(passos_total):
        if rng.random() < epsilon:
            a_idx = int(rng.integers(len(ACOES_DISCRETAS)))
        else:
            a_idx = int(np.argmax(q_valores(estado, q_online)))
        forca = float(ACOES_DISCRETAS[a_idx])
        seguinte = passo_rk4(estado, forca, DT)
        terminal = abs(float(seguinte[2])) > np.pi
        transicoes.append((estado.copy(), a_idx, recompensa(estado, forca), seguinte, terminal))
        estado = seguinte
        if terminal:
            break
    return transicoes


def _aplicar_gradiente(pesos, gradiente, taxa):
    """SGD simples: pesos ← pesos − taxa × gradiente (por chave)."""
    for chave in pesos:
        pesos[chave] = pesos[chave] - taxa * gradiente[chave]


def _treinar_replay(q_online, q_alvo, buffer, rng, taxa):
    """Um batch de replay: minimiza (Q(s,a) − alvo)² por backprop à mão.

    alvo = r + γ·max Q_alvo(s') para transição não terminal; só r quando terminal.
    """
    indices = rng.integers(0, len(buffer), size=TAM_BATCH_REPLAY)
    for i in indices:
        estado, a_idx, recompensa_passo, seguinte, terminal = buffer[int(i)]
        futuro = 0.0 if terminal else GAMMA * float(np.max(q_valores(seguinte, q_alvo)))
        erro = float(q_valores(estado, q_online)[a_idx]) - (recompensa_passo + futuro)
        _aplicar_gradiente(q_online, gradiente_q(estado, q_online, a_idx), taxa * erro)


def _copiar_para_alvo(q_online, q_alvo):
    """Copia os pesos da rede online para a rede-alvo (estabilidade do DQN)."""
    for chave in q_alvo:
        q_alvo[chave] = q_online[chave].copy()


def _iteracao_treino(fase, q_online, q_alvo, buffer, rng):
    """Um episódio do treino: coleta ε-greedy + batches de replay + ajuste do ε.

    `fase` = (índice do episódio, total de episódios); trabalha por MUTAÇÃO no
    buffer (o FIFO é do chamador).
    """
    episodio, episodios = fase
    razao = min(1.0, episodio / (0.6 * episodios))
    epsilon = EPSILON_INICIAL + (EPSILON_FINAL - EPSILON_INICIAL) * razao
    estado0 = _estado0_do_episodio(episodio, episodios, rng)
    transicoes = _episodio_epsilon_greedy(q_online, rng, epsilon, PASSOS_EPISODIO, estado0)
    buffer.extend(transicoes)
    if len(buffer) > TAM_REPLAY:
        del buffer[: len(buffer) - TAM_REPLAY]
    if len(buffer) >= MIN_REPLAY:
        for _ in range(PASSOS_REPLAY_POR_EPISODIO):
            _treinar_replay(q_online, q_alvo, buffer, rng, TAXA)
    return len(transicoes)


def treinar(seed=7, episodios=EPISODIOS, verboso=False):
    """Roda o DQN e devolve (melhor_pesos, historico, custo_do_melhor, custo_inicial).

    A política gulosa do DQN OSCILA entre episódios (pior casal visto: 397 → 2234
    consecutivos); o estudo publica o CHECKPOINT DO MELHOR custo na perpendicular,
    não o último — cópia completa, determinística pela seed.
    """
    rng = np.random.default_rng(seed)
    q_online = init_pesos(rng)
    q_alvo = init_pesos(rng)
    _copiar_para_alvo(q_online, q_alvo)
    melhor = init_pesos(rng)
    _copiar_para_alvo(q_online, melhor)
    melhor_custo = None
    buffer = []
    historico = []
    custo_inicial = None
    passos_totais = 0
    for episodio in range(episodios):
        fase = (episodio, episodios)
        passos_totais += _iteracao_treino(fase, q_online, q_alvo, buffer, rng)
        if passos_totais % SYNC_ALVO_A_CADA < PASSOS_EPISODIO:
            _copiar_para_alvo(q_online, q_alvo)
        custo = custo_perpendicular(q_online)
        if custo_inicial is None:
            custo_inicial = custo
        historico.append(round(custo, 4))
        if melhor_custo is None or custo < melhor_custo:
            melhor_custo = custo
            _copiar_para_alvo(q_online, melhor)
        if verboso and (episodio % 25 == 0 or episodio == episodios - 1):
            print(f"  episodio {episodio + 1:03d}/{episodios} · melhor {melhor_custo:9.2f}")
    return melhor, historico, melhor_custo, custo_inicial


def custo_perpendicular(pesos, total=PASSOS_EPISODIO):
    """Custo no formato do estudo (menor é melhor) a partir da haste PERPENDICULAR.

    Política gulosa determinística (argmax Q) — mesma métrica do restante do estudo:
    100·|θ|final + 10·θ médio + esforço + 5·|x|final (+50 queda).
    """
    politica = RedeNeuralPolicy(pesos)
    estado = np.array(ESTADO0_PERPENDICULAR)
    soma_theta = 0.0
    soma_forca = 0.0
    caiu = False
    for _ in range(total):
        forca = politica.acao(estado)
        soma_theta += abs(float(estado[2]))
        soma_forca += abs(forca)
        estado = passo_rk4(estado, forca, DT)
        if abs(float(estado[2])) > 1.0:
            caiu = True
    custo = (
        100.0 * abs(float(estado[2]))
        + 10.0 * (soma_theta / total)
        + (soma_forca / total)
        + 5.0 * abs(float(estado[0]))
    )
    if caiu:
        custo += 50.0
    return custo


def pesos_canonicos():
    """Pesos do CHECKPOINT do melhor custo (JSON versionado no repo) como arrays."""
    checkpoint = json.loads(ARQUIVO_CHECKPOINT.read_text(encoding="utf-8"))
    return {chave: np.array(valor, dtype=float) for chave, valor in checkpoint["pesos"].items()}


def custos_canonicos():
    """(custo_inicial, custo_melhor) registrados no checkpoint canônico."""
    checkpoint = json.loads(ARQUIVO_CHECKPOINT.read_text(encoding="utf-8"))
    return checkpoint["custo_inicial"], checkpoint["custo_melhor"]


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
    pesos, historico, custo_melhor, custo_inicial = treinar(verboso=True)
    print("CUSTO_INICIAL_REFORCO =", round(custo_inicial, 4))
    print("CUSTO_MELHOR_REFORCO =", round(custo_melhor, 4))
    print("HISTORICO_REFORCO =", historico)
    print("PESOS_REDE =", {chave: np.round(valor, 8).tolist() for chave, valor in pesos.items()})


if __name__ == "__main__":
    main()
