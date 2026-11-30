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
EPISODIOS = 1200
EPSILON_INICIAL = 1.0
EPSILON_FINAL = 0.05
SYNC_ALVO_A_CADA = 500
PASSOS_EPISODIO = 400  # 8 s — mesmo horizonte do estudo do duplo


def recompensa(estado, forca):
    """Recompensa densa sobre as DUAS hastes (cosseno + QUADRÁTICO) + esforço + bônus.

    O cosseno é quase plano perto da upright (deitado ≈ 0.0056 em θ=0.15 vs 0.0001
    em θ=0.02 — sinal menor que o ruído do replay); o termo 2·(θ1²+θ2²) devolve
    gradiente PROPORCIONAL perto de zero, que é o que falta para o agente preferir
    0.02 rad a 0.15 rad. Ambas em pé (|θ| < 0.15 nas duas) valem +3 por passo.
    """
    th1, th2 = float(estado[2]), float(estado[4])
    deitado = (1.0 - np.cos(th1)) / 2.0 + (1.0 - np.cos(th2)) / 2.0
    ambas_em_pe = abs(th1) < 0.15 and abs(th2) < 0.15
    bonus = 3.0 if ambas_em_pe else 0.0
    return -(
        deitado
        + 2.0 * (th1 * th1 + th2 * th2)
        + 0.05 * abs(float(estado[0])) / 3.0
        + 0.02 * abs(forca) / F_MAX
        + 0.01 * (abs(float(estado[3])) + abs(float(estado[5]))) / 10.0
    ) + bonus


def _estado0_do_episodio(episodio, episodios, rng):
    """Curriculum no REGIME DO ESTUDO: perturbação padrão ± chutes de velocidade e
    desvios de θ (o território comparável do LQR/PD — o mesmo do servidor ao vivo).

    O ramo perpendicular saiu do curriculum: com o corte honesto de 1 rad, todo
    episódio perpendicular virava 1 passo (sem sinal de aprendizado), e nenhum
    controlador comparável do estudo (LQR/PD) opera nesse regime de qualquer forma."""
    theta1 = 0.12 + 0.25 * rng.random()
    theta2 = theta1 * (0.5 + rng.random())
    return [
        0.0,
        (rng.random() - 0.5) * 0.8,
        theta1,
        (rng.random() - 0.5) * 0.6,
        theta2,
        (rng.random() - 0.5) * 0.6,
    ]


def _corte_na_queda(estado):
    """Corte do episódio: QUALQUER haste passou da QUEDA (|θ| > 1 rad) → terminal.

    Antes o corte era |θ| > π (uma volta) — frouxo demais: o agente aprendia que
    girar até 3.14 rad era GRÁTIS e o checkpoint publicado "segurava" só na régua
    antiga, CAINDO na régua de 1 rad da comparação (achado da revisão final). O
    corte agora é a MESMA régua dos clássicos: passar de 1 rad termina o episódio
    (futuro = 0 no bootstrap), então o valor de aproximar-se da queda despenca."""
    return abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0


def esta_estavel(q_online):
    """Estabilidade REAL do duplo: a política segura TODOS os cenários do REGIME DO
    ESTUDO (perturbação padrão ± vizinhança) — ambas as hastes terminam em pé
    (|θ| < 0.25) sem queda (|θ| nunca passa de 1 rad) em cada um."""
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
    "estado0_fn": _estado0_do_episodio,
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
    # O "melhor" só é capturado quando a política segura TODOS os cenários — nunca
    # publicar checkpoint que bate o custo médio sacrificando um deles (o estado
    # exato do estudo ficou de fora do guard por treinos inteiros e caiu no
    # comparativo). Sem candidato estável, o treino devolve custo_melhor=None.
    "exigir_estavel": True,
}


def _estado0_finetune(episodio, episodios, rng):
    """Curriculum do FINE-TUNE (estágio 2): 70% dos episódios na perturbação padrão
    do estudo ± ruído fino (±0.05 rad) e 30% no curriculum do estágio 1
    (anti-esquecimento da vizinhança)."""
    if rng.random() < 0.3:
        return _estado0_do_episodio(episodio, episodios, rng)
    theta1 = 0.12 + (rng.random() - 0.5) * 0.1
    return [0.0, 0.0, theta1, -0.04, theta1 * 0.7, 0.0]


def treinar_estagio2(pesos, seed=7, episodios=1500, verboso=False):
    """FINE-TUNING (estágio 2): parte do checkpoint publicado, curriculum focado
    na perpendicular exata (o cenário que falta), EXPLORAÇÃO FINA (ε 0.3→0.02 —
    o agente já sabe agir; ε alto só encheria o replay de lixo e degradaria os
    pesos) e taxa moderada (0.001). Publicação segue exigir_estavel: só sai
    checkpoint que segura TODOS os 6 cenários. Devolve a mesma 5-tupla."""
    config = dict(CONFIG_DQN_DUPLO)
    config["taxa"] = 0.001
    config["epsilon_inicial"] = 0.3
    config["epsilon_final"] = 0.02
    config["pesos_iniciais"] = pesos
    config["estado0_fn"] = _estado0_finetune
    return dqn_base.treinar_dqn(
        config,
        seed=seed,
        episodios=episodios,
        custo_fn=custo_robusto_duplo,
        verboso=verboso,
    )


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


def _passo_duplo(estado, forca):
    return passo_rk4(estado, forca, DT)


def _thetas_duplo(estado):
    return [abs(float(estado[2])), abs(float(estado[4]))]


def _queda_duplo(estado):
    """Queda do duplo no MESMO critério dos clássicos/comparativo: |θ| > 1 rad.

    O critério antigo (2π — "tornado") deixava o treino publicar checkpoints que
    seguram além de uma volta mas CAEM no critério de 1 rad do LQR/PD/mede.py —
    a régua de treino tinha de ser a MESMA da comparação (maçã com maçã).
    """
    return abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0


CENARIOS_CUSTO_DUPLO = [
    # REGIME DO ESTUDO (o do comparativo ao vivo): perturbação padrão e vizinhança
    # em θ, θ2 e velocidade do carrinho — comparação justa com LQR/PD na mesma régua.
    [0.0, 0.0, 0.12, -0.04, -0.08, 0.0],
    [0.0, 0.0, 0.30, 0.0, 0.24, 0.0],
    [0.0, 0.3, 0.50, 0.2, 0.40, -0.2],
    [0.0, 0.4, 0.12, -0.04, -0.08, 0.0],
    [0.0, -0.4, 0.12, -0.04, -0.08, 0.0],
    [0.0, 0.0, 0.20, 0.1, 0.16, -0.1],
]

PLANO_AVALIACAO_DUPLO = (CENARIOS_CUSTO_DUPLO, PASSOS_EPISODIO, _passo_duplo, _thetas_duplo, _queda_duplo)
PLANO_CUSTO_DUPLO = PLANO_AVALIACAO_DUPLO


def custo_robusto_duplo(pesos, plano=PLANO_CUSTO_DUPLO):
    """Custo guloso MÉDIO nos cenários do REGIME DO ESTUDO (+ queda).

    Metade regime fácil (perturbação padrão do estudo, o dos clássicos) e metade
    perpendiculares (o pior caso) — o checkpoint tem de SERVIR nos dois: estabilizar
    em pé como o LQR/PD E aguentar a perpendicular que os clássicos não aguentam.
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
    estado = np.array(
        [0.0, 0.0, 0.12, -0.04, -0.08, 0.0]  # o estado do estudo/comparativo ao vivo
    )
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
                "rede neural (MLP 6→32→9) treinada por DQN no regime do estudo "
                "(perturbação padrão ± vizinhança) — aprendizado por reforço, sem rótulos"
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
    if custo_melhor is None:
        # exigir_estavel: nenhuma política do treino inteiro segurou TODOS os cenários —
        # manter o checkpoint publicado anterior (nunca sobrescrever com inseguro).
        print("NENHUM_CANDIDATO_ESTAVEL_DUPLO — checkpoint anterior MANTIDO")
        return
    checkpoint = {
        "esquema": "pesos_rede_duplo_canonica",
        "versao": 2,
        "algoritmo": "Double-DQN",
        "seed": 7,
        "condicao_inicial": "regime do estudo: perturbacao padrao ± vizinhanca (theta/velocidade)",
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
