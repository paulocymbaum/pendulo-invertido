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
# régua honesta: padrão + impulso 2 m/s). Consumidor: animação "treino duplo
# (gravado)" (fase 1). Guard-rail: test_duplo garante que evoluir_duplo()
# reproduz exatamente estes ganhos.
ESTAGIO1_EVOLUIDO_DUPLO = [
    -0.36895960220480006,
    -29.462551771077944,
    -881.4653212725393,
    -40.0,
    2341.358947476725,
    289.62589667970684,
]

# MELHOR FINAL DO TREINO CANÔNICO EM 2 ESTÁGIOS na RÉGUA HONESTA (padrão +
# impulso 2 m/s + penalidade de margem de gene): estágio 2 pop 12, 25 ger, seed 7,
# sigma 0.088, semente = melhor do estágio 1. Custo 12691.85 (semente PD_NAIVO) →
# 20.38 (com impulso) — e o ótimo anterior (7.56 na régua SEM impulso) EXPLODIA
# com o chute da visão (θ2 = 22 rad, carrinho a 470 m sob impulso 1.5).
# Estável nos 4 cenários medidos: padrão 19.2 · impulso 1.5 → 20.5 · impulso 3.0
# → 21.0 · vx 0.8 → 19.9 (todos sem queda, carrinho parado).
# Consumidor: ComparativoDuplo no servidor ao vivo (painel PD_EVOLUTIVO).
# Guard-rail: test_duplo garante que a política estabiliza o duplo e que NENHUM gene
# fica colado no limite (gene == bound vicia o comparativo GA×LQR).
PD_EVOLUIDO_DUPLO = [
    15.488422466278744,
    14.493210482657888,
    -935.2727230528254,
    -27.86619490349741,
    1886.290954836304,
    138.6319616314013,
]


def formatar(genes):
    """Linha legível com os 6 ganhos."""
    return " ".join(f"{g}={v:.2f}" for g, v in zip(GENES_DUPLO, genes))


def para_politica(genes):
    """Vetor de ganhos -> política do duplo (u = −K·estado)."""
    return LqrDuploPolicy(ganhos_k=np.array(genes))


def custo_episodio_politica(politica, estado_inicial, passos_total):
    """Custo de UM episódio para QUALQUER ControlPolicy (queda 1 rad + erros +
    esforço + deslocamento). Régua única do treino — PD e REDE_NEURAL avaliadas
    pela MESMA função (maçã com maçã)."""
    estado = np.array(estado_inicial)
    soma_theta = 0.0
    soma_forca = 0.0
    caiu = False
    for _ in range(passos_total):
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
    """Condição inicial do episódio de impulso: o MESMO chute da visão ao vivo."""
    return [
        0.0,
        IMPULSO_AO_VIVO_DUPLO,
        ESTADO_INICIAL_DUPLO[2],
        ESTADO_INICIAL_DUPLO[3],
        ESTADO_INICIAL_DUPLO[4],
        ESTADO_INICIAL_DUPLO[5],
    ]


def avaliar_politica_duplo(politica, total=None):
    """Régua honesta para política PRONTA (MENOR é melhor): média de DOIS episódios.

    (a) perturbação padrão do comparativo e (b) impulso de 2 m/s no carrinho —
    o MESMO chute que a visão ao vivo aplica (PERTURB_MAX do servidor). Sem o
    episódio (b), o GA evolui soluções que EXPLODEM com o impulso do usuário:
    o ótimo anterior do PD (custo 7.56 só no padrão) atingia θ2 = 22 rad com o
    carrinho a 470 m sob impulso de 1.5 m/s — ótimo na régua sem chute
    (regressão registrada em 2026-11-29). Espelho do `evolucao.py` (1 eixo),
    que já avaliava estática + impulso."""
    passos_total = total or int(round(HORIZONTE / DT))
    padrao = custo_episodio_politica(politica, ESTADO_INICIAL_DUPLO, passos_total)
    chutado = custo_episodio_politica(politica, estado_impulso_duplo(), passos_total)
    return (padrao + chutado) / 2.0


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
# sigma 0.088, régua honesta padrão + impulso 2 m/s, continuando do estágio 1).
# Consumidor: /api/treino (visão comparativa). Determinístico: evoluir_duplo
# com config estágio 2 reproduz exatamente (avaliar_treino_duplo).
TREINO_HISTORICO_DUPLO = [
    128.09240607304287,
    128.09240607304287,
    128.09240607304287,
    128.09240607304287,
    128.09240607304287,
    55.154866367869474,
    55.154866367869474,
    55.154866367869474,
    55.154866367869474,
    39.98921349651543,
    33.523359038877786,
    33.523359038877786,
    31.08323108043483,
    24.922344565354017,
    24.922344565354017,
    24.922344565354017,
    24.922344565354017,
    24.231510638608622,
    20.376910047538843,
    20.376910047538843,
    20.376910047538843,
    20.376910047538843,
    20.376910047538843,
    20.376910047538843,
    20.376910047538843,
]
# Custo REAL da semente PD_NAIVO (sinal invertido) na régua honesta — antes este
# campo guardava custos da régua SEM impulso (regressão registrada 2026-11-29).
CUSTO_SEMENTE_DUPLO = 12691.851685563946
CUSTO_MELHOR_DUPLO = 20.376910047538843