"""GA sem gradiente para o DUPLO: evolui os 6 ganhos do feedback linear.

Política comparativa PD_EVOLUTIVO da visão ao vivo (mesma ergonomia do
PID_EVOLUTIVO do 1 eixo): u = −K·estado com K evoluído pelo genetico.py
(sem gradiente/backprop). Episódios idênticos ao servidor ao vivo (mesma
condição inicial perturbada); determinístico; semente ingênua de PD e
elitismo — nunca fica pior que o ponto de partida.
"""

import numpy as np

from controle.lqr_duplo import LqrDuploPolicy
from fisica.duplo import DT, HORIZONTE, limitar_forca, passo_rk4
from treino import genetico

GENES_DUPLO = ("kx", "kxd", "kth1", "kth1d", "kth2", "kth2d")
# Calibração: o LQR (régua analítica) devolve [7.8, 11.8, -167.2, 0.4, 235.6, 31.3].
# Os limites antigos (±400/±500/±120) saturaram o ótimo do GA em 3 genes
# (kθ1=-400, kθ2=500, kθ2d=120) — o comparativo ficava viciado contra o GA.
# Novos tetos ≈ 2,5× o valor que batia no limite antigo, com folga sobre o LQR.
LIMITES_DUPLO = [
    (-30.0, 30.0),
    (-40.0, 40.0),
    (-1000.0, 1000.0),
    (-40.0, 40.0),
    (-2500.0, 2500.0),
    (-600.0, 600.0),
]
ESTADO_INICIAL_DUPLO = [0.0, 0.0, 0.12, -0.04, -0.08, 0.0]  # igual ao servidor ao vivo
IMPULSO_AO_VIVO_DUPLO = 2.0  # m/s — o MESMO teto de impulso da visão (PERTURB_MAX do servidor)
PD_NAIVO = [10.0, 0.0, 120.0, 5.0, -150.0, -10.0]  # semente ingênua de verdade: sinal de th1 INVERTIDO (empurra na direção da queda) — o GA precisa aprender sinais e magnitudes

# MELHOR DO ESTÁGIO 1 (defaults do genetico: pop 10, 10 ger, seed 42, sigma 0.12,
# régua honesta: padrão + impulso da visão NO MEIO da corrida). Consumidor: animação
# "treino duplo (gravado)" (fase 1). Guard-rail: test_duplo garante que evoluir_duplo()
# reproduz exatamente estes ganhos.
ESTAGIO1_EVOLUIDO_DUPLO = [
    6.513513320647723,
    -22.653118200956946,
    -642.6851207265377,
    -17.778984548818276,
    1658.0641358745374,
    209.12506479077945,
]

# MELHOR FINAL DO TREINO CANÔNICO EM 2 ESTÁGIOS na RÉGUA HONESTA (padrão + impulso
# da visão NO MEIO da corrida — passo 100, t = 2 s — + penalidade de margem de gene):
# estágio 2 pop 12, 25 ger, seed 7, sigma 0.088, semente = melhor do estágio 1.
# Custo 13966.03 (semente PD_NAIVO) → 22.09.
# REGRESSÃO 2026-11-30: a régua anterior avaliava o impulso só na PARTIDA e deixou
# publicar políticas que EXPLODIAM com o chute no meio do episódio (o fluxo real do
# usuário na visão). O PD atual aguenta o meio-impulso (gate dedicado).
# Consumidor: ComparativoDuplo no servidor ao vivo (painel PD_EVOLUTIVO).
# Guard-rail: test_duplo garante estabilização padrão + impulsos (partida e meio da
# corrida) e que NENHUM gene fica colado no limite.
PD_EVOLUIDO_DUPLO = [
    28.84632350550909,
    10.636570957292987,
    -860.3434596429553,
    -25.439690572531436,
    1133.21746939276,
    80.84989980818541,
]


def formatar(genes):
    """Linha legível com os 6 ganhos."""
    return " ".join(f"{g}={v:.2f}" for g, v in zip(GENES_DUPLO, genes))


def para_politica(genes):
    """Vetor de ganhos -> política do duplo (u = −K·estado)."""
    return LqrDuploPolicy(ganhos_k=np.array(genes))


def _aplicar_impulso_de_visao(estado, passo_atual, impulso_no_passo):
    """Δv da visão (IMPULSO_AO_VIVO_DUPLO) no carrinho quando o passo coincide —
    o fluxo real do usuário na animação: ele chuta no MEIO da corrida."""
    if impulso_no_passo is not None and passo_atual == impulso_no_passo:
        estado[1] += IMPULSO_AO_VIVO_DUPLO


def custo_episodio_politica(politica, estado_inicial, passos_total, impulso_no_passo=None):
    """Custo de UM episódio para QUALQUER ControlPolicy (queda 1 rad + erros +
    esforço + deslocamento). Régua única do treino — PD e REDE_NEURAL avaliadas
    pela MESMA função (maçã com maçã).

    `impulso_no_passo`: quando dado, aplica o impulso da visão NO MEIO da corrida."""
    estado = np.array(estado_inicial)
    soma_theta = 0.0
    soma_forca = 0.0
    caiu = False
    for k in range(passos_total):
        _aplicar_impulso_de_visao(estado, k, impulso_no_passo)
        forca = limitar_forca(politica.acao(estado))
        soma_theta += abs(float(estado[2])) + abs(float(estado[4]))
        soma_forca += abs(float(forca))
        estado = passo_rk4(estado, forca, DT)
        if abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0:
            caiu = True
    custo = (
        100.0 * abs(float(estado[2]))
        + 100.0 * abs(float(estado[4]))
        + 10.0 * (soma_theta / passos_total)
        + (soma_forca / passos_total)
        + 5.0 * abs(float(estado[0]))
    )
    if caiu:
        custo += 50.0
    return custo


def _custo_episodio_duplo(vetor, estado_inicial, passos_total):
    """Custo de UM episódio do duplo (delega à régua de política)."""
    return custo_episodio_politica(para_politica(vetor), estado_inicial, passos_total)


def estado_impulso_duplo():
    """Condição inicial do episódio de impulso na PARTIDA (consumido pelos gates)."""
    return [
        0.0,
        IMPULSO_AO_VIVO_DUPLO,
        ESTADO_INICIAL_DUPLO[2],
        ESTADO_INICIAL_DUPLO[3],
        ESTADO_INICIAL_DUPLO[4],
        ESTADO_INICIAL_DUPLO[5],
    ]


PASSO_IMPULSO_MEIO = 100  # t = 2 s — o usuário chuta no MEIO da corrida da visão


def avaliar_politica_duplo(politica, total=None):
    """Régua honesta para política PRONTA (MENOR é melhor): média de DOIS episódios.

    (a) perturbação padrão do comparativo e (b) padrão + IMPULSO DA VISÃO NO MEIO
    da corrida (passo 100, Δv = PERTURB_MAX) — o fluxo REAL do usuário na animação:
    ele chuta a qualquer momento, não só na partida. A régua anterior (impulso só
    na PARTIDA) deixou publicar uma política saturada (~20 N) que EXPLODIA com o
    chute no meio do episódio — θ2 = 23.7 rad, carrinho a 250 m, enquanto LQR e PD
    aguentavam o MESMO cenário (regressão registrada em 2026-11-30)."""
    passos_total = total or int(round(HORIZONTE / DT))
    padrao = custo_episodio_politica(politica, ESTADO_INICIAL_DUPLO, passos_total)
    meio_impulso = custo_episodio_politica(
        politica, ESTADO_INICIAL_DUPLO, passos_total, impulso_no_passo=PASSO_IMPULSO_MEIO
    )
    return (padrao + meio_impulso) / 2.0


def avaliar_duplo(vetor, total=None):
    """Custo do treino do PD (MENOR é melhor): delega à régua de política."""
    return avaliar_politica_duplo(para_politica(vetor), total)


def _penalidade_de_margem(vetor):
    """Empurra o ótimo para LONGE das bordas do GA: gene a menos de 2% da faixa
    soma penalidade proporcional — gene COLADO no limite vicia o comparativo
    (o estágio 2 da régua com impulso colou kθ1=-1000 e kθ1̇=-40 sem isso)."""
    penalidade = 0.0
    for gene, (minimo, maximo) in zip(vetor, LIMITES_DUPLO):
        faixa = maximo - minimo
        margem = min(gene - minimo, maximo - gene) / faixa
        if margem < 0.02:
            penalidade += 50.0 * (0.02 - margem)
    return penalidade


def avaliar_treino_duplo(vetor):
    """Avaliador do GA: régua honesta (2 episódios) + penalidade de margem de gene."""
    return avaliar_duplo(vetor) + _penalidade_de_margem(vetor)


def semente_naive():
    """Semente ingênua de PD: magnitudes plausíveis, porém com o sinal de kθ1
    INVERTIDO (empurra na direção da queda) — o GA precisa aprender sinais E
    magnitudes do zero (ver comentário de PD_NAIVO)."""
    return list(PD_NAIVO)


def evoluir_duplo(config=None, verboso=False):
    """GA do duplo: delega ao genético genérico e devolve (melhor, historico).

    O GA avalia com `avaliar_treino_duplo` (régua honesta + margem de gene);
    o custo REPORTADO (`avaliar_duplo`) fica puro, sem a penalidade."""
    c = genetico.padrao_config(config)
    c["semente"] = semente_naive()
    return genetico.evoluir(LIMITES_DUPLO, avaliar_treino_duplo, c, verboso)


def main():
    print("GA do DUPLO — evoluindo os 6 ganhos do feedback linear (sem gradiente)")
    custo_semente = avaliar_duplo(PD_NAIVO)
    print(f"  semente PD ingênua: custo {custo_semente:.2f} | {formatar(PD_NAIVO)}")
    melhor, historico = evoluir_duplo(verboso=True)
    custo_melhor = avaliar_duplo(melhor)
    ganho_pct = 100.0 * (custo_semente - custo_melhor) / max(custo_semente, 1e-9)
    print(f"  melhor evoluído    : custo {custo_melhor:.2f} | {formatar(melhor)}")
    print(f"  melhoria de custo: {ganho_pct:+.1f}% em {len(historico)} gerações")
    print("PD_EVOLUIDO_DUPLO =", [round(g, 2) for g in melhor])


if __name__ == "__main__":
    main()

# Histórico do melhor custo por geração do ESTÁGIO 2 (pop 12, 25 ger, seed 7,
# sigma 0.088, régua honesta padrão + impulso da visão NO MEIO da corrida,
# continuando do estágio 1). Consumidor: /api/treino (visão comparativa).
# Determinístico: evoluir_duplo com config estágio 2 reproduz exatamente
# (avaliar_treino_duplo).
TREINO_HISTORICO_DUPLO = [
    60.32767199967343,
    60.32767199967343,
    60.32767199967343,
    60.32767199967343,
    60.32767199967343,
    60.32767199967343,
    60.32767199967343,
    45.69431997374383,
    45.69431997374383,
    45.69431997374383,
    34.34007184025685,
    26.66973649257288,
    26.66973649257288,
    26.66973649257288,
    26.171607052338974,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
    22.124514539149647,
]
# Custo REAL da semente PD_NAIVO (sinal invertido) na régua honesta — antes este
# campo guardava custos da régua SEM impulso e depois da régua de impulso-na-partida
# (regressões registradas 2026-11-29 e 2026-11-30).
CUSTO_SEMENTE_DUPLO = 13966.026579789093
CUSTO_MELHOR_DUPLO = 22.085911617892073