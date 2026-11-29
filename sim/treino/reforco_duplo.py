"""Aprendizado por reforço com REDE NEURAL (DQN) no pêndulo DUPLO — o pior caso do estudo.

O pior caso registrado do treino do duplo era a **semente PD com sinal invertido**
(custo 14547.92 na perturbação padrão) — "cai e gira". Aqui a REDE_NEURAL do duplo
(MLP 6→32→9 em NumPy puro) aprende POR REFORÇO (DQN, sem rótulos nem especialista) a
partir do pior caso de condição: **hastes PERPENDICULARES** (θ1 = θ2 = π/2), regime
que nem o LQR cobre (só lineariza perto da upright).

A mecânica DQN (replay/backprop/rede-alvo) é a comum do estudo (`treino.dqn_base`);
o que muda é a física (`fisica.duplo`), a recompensa sobre as DUAS hastes, o
curriculum até θ1 = θ2 = π/2 e o corte de queda em qualquer haste. Determinístico
por seed (padrão do projeto). Física intocada (fronteira: física sem ML).
"""

import json
from pathlib import Path

import numpy as np

from controle.rede import ACOES_DISCRETAS, ESCALAS_DUPLO, RedeNeuralDuploPolicy, gradiente_q, init_pesos, q_valores
from fisica.duplo import DT, F_MAX, passo_rk4
from treino.dqn_base import (
    carregar_checkpoint,
    copiar_para_alvo,
    custo_na_perpendicular,
    treinar_replay,
)

ARQUIVO_CHECKPOINT = Path(__file__).resolve().parent / "pesos_rede_duplo_canonica.json"

THETA0_PERPENDICULAR_DUPLO = np.pi / 2  # rad — as DUAS hastes horizontais
ESTADO0_PERPENDICULAR = [0.0, 0.0, np.pi / 2, 0.0, np.pi / 2, 0.0]
GAMMA = 0.995
TAXA = 0.0015
TAM_REPLAY = 20000
MIN_REPLAY = 1000
PASSOS_REPLAY_POR_EPISODIO = 16
TAM_BATCH_REPLAY_DUPLO = 64
EPISODIOS = 600
EPSILON_INICIAL = 1.0
EPSILON_FINAL = 0.05
SYNC_ALVO_A_CADA = 500
PASSOS_EPISODIO = 400  # 8 s — mesmo horizonte do estudo do duplo


def recompensa(estado, forca):
    """Recompensa densa sobre as DUAS hastes (cosseno) + esforço + bônus de permanência.

    Ambas as hastes em pé (|θ| < 0.15 nas duas) valem +3 por passo — o reforço
    aponta para o duplo SEGURANDO, não só para menos queda.
    """
    deitado = (1.0 - np.cos(float(estado[2]))) / 2.0 + (1.0 - np.cos(float(estado[4]))) / 2.0
    ambas_em_pe = abs(float(estado[2])) < 0.15 and abs(float(estado[4])) < 0.15
    bonus = 3.0 if ambas_em_pe else 0.0
    return -(
        deitado
        + 0.05 * abs(float(estado[0])) / 3.0
        + 0.02 * abs(forca) / F_MAX
        + 0.01 * (abs(float(estado[3])) + abs(float(estado[5]))) / 10.0
    ) + bonus


def _estado0_curriculum(episodio, episodios, rng):
    """Curriculum: θ1 e θ2 crescem juntos de 0.2 rad até π/2 (ambas perpendiculares)."""
    limite = THETA0_PERPENDICULAR_DUPLO * min(1.0, 0.15 + 0.85 * episodio / max(1, 0.7 * episodios))
    theta0 = limite * (0.8 + 0.2 * float(rng.random()))
    return [0.0, 0.0, theta0, 0.0, theta0 * 0.8, 0.0]


def _episodio_epsilon_greedy(q_online, rng, epsilon, passos_total, estado0):
    """Episódio ε-greedy com corte de queda em QUALQUER haste (|θ| > π → terminal)."""
    estado = np.array(estado0)
    transicoes = []
    for _ in range(passos_total):
        if rng.random() < epsilon:
            a_idx = int(rng.integers(len(ACOES_DISCRETAS)))
        else:
            a_idx = int(np.argmax(q_valores(estado, q_online, ESCALAS_DUPLO)))
        forca = float(ACOES_DISCRETAS[a_idx])
        seguinte = passo_rk4(estado, forca, DT)
        terminal = abs(float(seguinte[2])) > np.pi or abs(float(seguinte[4])) > np.pi
        transicoes.append((estado.copy(), a_idx, recompensa(estado, forca), seguinte, terminal))
        estado = seguinte
        if terminal:
            break
    return transicoes

def _iteracao_treino(fase, q_online, q_alvo, buffer, rng):
    """Um episódio do treino do duplo: coleta + replay (mecânica comum do dqn_base)."""
    episodio, episodios = fase
    razao = min(1.0, episodio / (0.6 * episodios))
    epsilon = EPSILON_INICIAL + (EPSILON_FINAL - EPSILON_INICIAL) * razao
    estado0 = _estado0_curriculum(episodio, episodios, rng)
    transicoes = _episodio_epsilon_greedy(q_online, rng, epsilon, PASSOS_EPISODIO, estado0)
    buffer.extend(transicoes)
    if len(buffer) > TAM_REPLAY:
        del buffer[: len(buffer) - TAM_REPLAY]
    if len(buffer) >= MIN_REPLAY:
        config = {
            "taxa": TAXA,
            "gamma": GAMMA,
            "tam_batch": TAM_BATCH_REPLAY_DUPLO,
            "rng": rng,
            "escalas": ESCALAS_DUPLO,
        }

        def gradiente_fn(estado, a_idx):
            # escalas da observação: DUPLO (θ2/θ̇2 entram pelo ESCALAS_DUPLO)
            return gradiente_q(estado, pesos=q_online, acao_idx=a_idx, escalas=ESCALAS_DUPLO)

        for _ in range(PASSOS_REPLAY_POR_EPISODIO):
            treinar_replay(q_online, q_alvo, buffer, config, gradiente_fn)
    return len(transicoes)


def treinar(seed=7, episodios=EPISODIOS, verboso=False):
    """Roda o DQN do duplo e devolve (melhor_pesos, historico, custo_do_melhor, custo_inicial).

    Checkpoint do MELHOR custo na perpendicular (a política gulosa oscila entre
    episódios) — cópia completa, determinística pela seed.
    """
    rng = np.random.default_rng(seed)
    q_online = init_pesos(rng, tam_entrada=6)
    q_alvo = init_pesos(rng, tam_entrada=6)
    copiar_para_alvo(q_online, q_alvo)
    melhor = init_pesos(rng, tam_entrada=6)
    copiar_para_alvo(q_online, melhor)
    melhor_custo = None
    buffer = []
    historico = []
    custo_inicial = None
    passos_totais = 0
    for episodio in range(episodios):
        fase = (episodio, episodios)
        passos_totais += _iteracao_treino(fase, q_online, q_alvo, buffer, rng)
        if passos_totais % SYNC_ALVO_A_CADA < PASSOS_EPISODIO:
            copiar_para_alvo(q_online, q_alvo)
        custo = custo_perpendicular_duplo(q_online)
        if custo_inicial is None:
            custo_inicial = custo
        historico.append(round(custo, 4))
        if melhor_custo is None or custo < melhor_custo:
            melhor_custo = custo
            copiar_para_alvo(q_online, melhor)
        if verboso and (episodio % 25 == 0 or episodio == episodios - 1):
            print(f"  episodio {episodio + 1:03d}/{episodios} · melhor {melhor_custo:9.2f}")
    return melhor, historico, melhor_custo, custo_inicial


def custo_perpendicular_duplo(pesos, total=PASSOS_EPISODIO):
    """Custo guloso na perpendicular (formato do estudo do duplo + queda)."""
    politica = RedeNeuralDuploPolicy(pesos)
    return custo_na_perpendicular(
        politica,
        ESTADO0_PERPENDICULAR,
        total,
        lambda estado, forca: passo_rk4(estado, forca, DT),
        lambda estado: [abs(float(estado[2])), abs(float(estado[4]))],
        lambda estado: abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0,
    )


def pesos_canonicos():
    """Pesos do CHECKPOINT do melhor custo do duplo (como arrays)."""
    pesos, _, _ = carregar_checkpoint(ARQUIVO_CHECKPOINT)
    return pesos


def custos_canonicos():
    """(custo_inicial, custo_melhor) do checkpoint do duplo."""
    _, custo_inicial, custo_melhor = carregar_checkpoint(ARQUIVO_CHECKPOINT)
    return custo_inicial, custo_melhor


def exportar(pesos, historico):
    """Exporta a fase REDE_NEURAL do duplo (esquema informal das gravações) + sidecar.

    O formato `trajetoria_duplo_gravada` é o mesmo das fases do GA (semente/
    estágio1/estágio2) — a nova fase entra na mesma animação e tabela.
    """
    politica = RedeNeuralDuploPolicy(pesos)
    estado = np.array(ESTADO0_PERPENDICULAR)
    passos = []
    soma_forca = 0.0
    for k in range(PASSOS_EPISODIO):
        forca = politica.acao(estado)
        soma_forca += abs(forca)
        passos.append(
            {
                "t": round(k * DT, 3),
                "x": round(float(estado[0]), 4),
                "th1": round(float(estado[2]), 4),
                "th2": round(float(estado[4]), 4),
            }
        )
        estado = passo_rk4(estado, forca, DT)
    payload = {
        "esquema": "trajetoria_duplo_gravada",
        "versao": 1,
        "meta": {
            "politica": "REDE_NEURAL",
            "descricao": (
                "rede neural (MLP 6→32→9) treinada por DQN a partir das hastes "
                "perpendiculares — aprendizado por reforço, sem rótulos"
            ),
            "dt": DT,
            "custo": round(custo_perpendicular_duplo(pesos), 2),
            "esforco_medio": round(soma_forca / PASSOS_EPISODIO, 2),
            "pesos": {chave: np.asarray(valor).tolist() for chave, valor in pesos.items()},
        },
        "passos": passos,
    }
    destino = Path(__file__).resolve().parents[2] / "web" / "public" / "trajetorias-duplo" / "rede_neural.json"
    destino.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return destino


def main():
    """Treino canônico: grava o checkpoint, exporta a fase e imprime as constantes.

    O CHECKPOINT é gravado ANTES do export — nunca perder os pesos do melhor
    por um erro na exportação da fase.
    """
    pesos, historico, custo_melhor, custo_inicial = treinar(verboso=True)
    checkpoint = {
        "esquema": "pesos_rede_duplo_canonica",
        "versao": 1,
        "algoritmo": "DQN",
        "seed": 7,
        "condicao_inicial": "theta1 = theta2 = pi/2 (hastes perpendicular)",
        "custo_inicial": custo_inicial,
        "custo_melhor": custo_melhor,
        "historico": historico,
        "pesos": {chave: np.asarray(valor).tolist() for chave, valor in pesos.items()},
    }
    ARQUIVO_CHECKPOINT.write_text(json.dumps(checkpoint, separators=(",", ":")), encoding="utf-8")
    destino = exportar(pesos, historico)
    print("CUSTO_INICIAL_REFORCO_DUPLO =", round(custo_inicial, 4))
    print("CUSTO_MELHOR_REFORCO_DUPLO =", round(custo_melhor, 4))
    print("HISTORICO_REFORCO_DUPLO =", historico)
    print("CHECKPOINT_DUPLO =", ARQUIVO_CHECKPOINT)
    print("FASE_REDE_NEURAL_DUPLO =", destino)


if __name__ == "__main__":
    main()
