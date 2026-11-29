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

from controle.rede import ESCALAS_DUPLO, RedeNeuralDuploPolicy
from fisica.duplo import DT, F_MAX, passo_rk4
from treino import dqn_base
from treino import dqn_base
from treino.dqn_base import (
    carregar_checkpoint,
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


def _corte_na_queda(estado):
    """Corte do episódio: QUALQUER haste passou de pendurada (|θ| > π) → terminal."""
    return abs(float(estado[2])) > np.pi or abs(float(estado[4])) > np.pi


def esta_estavel(q_online):
    """Estabilidade REAL do duplo: a política segura TODOS os cenários de avaliação
    (perpendicular ± perturbações em θ1) — ambas as hastes terminam em pé
    (|θ| < 0.25) sem tornado (|θ| nunca passa de 2π) em cada um."""
    return dqn_base.estavel_em_cenarios(
        RedeNeuralDuploPolicy(q_online),
        PLANO_AVALIACAO_DUPLO,
        lambda estado: abs(float(estado[2])) < 0.25 and abs(float(estado[4])) < 0.25,
    )


CONFIG_DQN_DUPLO = {
    "tam_entrada": 6,
    "escalas": ESCALAS_DUPLO,
    "passo_fn": passo_rk4,
    "recompensa_fn": recompensa,
    "corte_fn": _corte_na_queda,
    "estado0_fn": _estado0_curriculum,
    "epsilon_inicial": EPSILON_INICIAL,
    "epsilon_final": EPSILON_FINAL,
    "passos_episodio": PASSOS_EPISODIO,
    "gamma": GAMMA,
    "taxa": TAXA,
    "tam_replay": TAM_REPLAY,
    "min_replay": MIN_REPLAY,
    "tam_batch": TAM_BATCH_REPLAY_DUPLO,
    "passos_replay_por_episodio": PASSOS_REPLAY_POR_EPISODIO,
    "sync_alvo": SYNC_ALVO_A_CADA,
    "estavel_fn": esta_estavel,
    "paciencia_estabilidade": 10,
}


def treinar(seed=7, episodios=EPISODIOS, verboso=False, estavel_fn=None, paciencia_estabilidade=None):
    """Roda o DQN do duplo ATÉ A ESTABILIDADE (ou o orçamento) e devolve
    (melhor_pesos, historico, custo_do_melhor, custo_inicial, parou_por_estabilidade).

    Checkpoint do MELHOR custo na perpendicular (a política gulosa oscila entre
    episódios) — cópia completa, determinística pela seed (a mecânica genérica
    está em `treino.dqn_base`). `estavel_fn`/`paciencia_estabilidade` sobrepõem o
    critério de estabilidade do CONFIG_DQN_DUPLO.
    """
    config = dict(CONFIG_DQN_DUPLO)
    if estavel_fn is not None:
        config["estavel_fn"] = estavel_fn
    if paciencia_estabilidade is not None:
        config["paciencia_estabilidade"] = paciencia_estabilidade
    return dqn_base.treinar_dqn(
        config,
        seed=seed,
        episodios=episodios,
        custo_fn=custo_robusto_duplo,
        verboso=verboso,
    )


DESVIOS_DUPLO = [0.0, 0.1, -0.1, 0.2, -0.2]  # rad em θ1 ao redor de π/2


def _passo_duplo(estado, forca):
    return passo_rk4(estado, forca, DT)


def _thetas_duplo(estado):
    return [abs(float(estado[2])), abs(float(estado[4]))]


def _sem_tornado_duplo(estado):
    """Queda do duplo no critério do guard-rail: qualquer haste girou além de uma volta."""
    return abs(float(estado[2])) > 2 * np.pi or abs(float(estado[4])) > 2 * np.pi


CENARIOS_CUSTO_DUPLO = [
    [0.0, 0.0, np.pi / 2 + desvio, 0.0, 0.8 * (np.pi / 2 + desvio), 0.0]
    for desvio in DESVIOS_DUPLO
]
PLANO_AVALIACAO_DUPLO = (CENARIOS_CUSTO_DUPLO, PASSOS_EPISODIO, _passo_duplo, _thetas_duplo, _sem_tornado_duplo)
PLANO_CUSTO_DUPLO = PLANO_AVALIACAO_DUPLO


def custo_robusto_duplo(pesos, plano=PLANO_CUSTO_DUPLO):
    """Custo guloso MÉDIO nos cenários ao redor das perpendiculares (+ queda).

    Igual ao 1 eixo: média sobre θ1 ∈ π/2 ± {0, 0.1, 0.2} (θ2 = 0.8·θ1) torna o
    "melhor" robusto por construção em vez de frágil no estado exato.
    """
    return dqn_base.custo_medio_cenarios(RedeNeuralDuploPolicy(pesos), plano)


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
            "custo": round(custo_robusto_duplo(pesos), 2),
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
    pesos, historico, custo_melhor, custo_inicial, parou_por_estabilidade = treinar(verboso=True)
    checkpoint = {
        "esquema": "pesos_rede_duplo_canonica",
        "versao": 1,
        "algoritmo": "DQN",
        "seed": 7,
        "condicao_inicial": "theta1 = theta2 = pi/2 (hastes perpendicular)",
        "custo_inicial": custo_inicial,
        "custo_melhor": custo_melhor,
        "historico": historico,
        "parou_por_estabilidade": parou_por_estabilidade,
        "pesos": {chave: np.asarray(valor).tolist() for chave, valor in pesos.items()},
    }
    ARQUIVO_CHECKPOINT.write_text(json.dumps(checkpoint, separators=(",", ":")), encoding="utf-8")
    destino = exportar(pesos, historico)
    print("CUSTO_INICIAL_REFORCO_DUPLO =", round(custo_inicial, 4))
    print("CUSTO_MELHOR_REFORCO_DUPLO =", round(custo_melhor, 4))
    print("HISTORICO_REFORCO_DUPLO =", historico)
    print("PAROU_POR_ESTABILIDADE_DUPLO =", parou_por_estabilidade)
    print("CHECKPOINT_DUPLO =", ARQUIVO_CHECKPOINT)
    print("FASE_REDE_NEURAL_DUPLO =", destino)


if __name__ == "__main__":
    main()
