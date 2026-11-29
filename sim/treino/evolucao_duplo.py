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
PD_NAIVO = [10.0, 0.0, 120.0, 5.0, -150.0, -10.0]  # semente ingênua de verdade: sinal de th1 INVERTIDO (empurra na direção da queda) — o GA precisa aprender sinais e magnitudes

# MELHOR DO ESTÁGIO 1 (defaults do genetico: pop 10, 10 ger, seed 42, sigma 0.12) —
# consumidor: animação "treino duplo (gravado)" (fase 1: segura alguns segundos e cai).
# Guard-rail: test_duplo garante que evoluir_duplo() reproduz exatamente estes ganhos.
ESTAGIO1_EVOLUIDO_DUPLO = [
    23.869194631621113,
    -16.19764574479853,
    -626.5197986410275,
    -36.02490485486666,
    1894.7156105812383,
    215.27065260956113,
]

# MELHOR FINAL DO TREINO CANÔNICO EM 2 ESTÁGIOS (35 gerações, semente PD_NAIVO com
# sinal invertido). Estágio 2: pop 12, 25 ger, seed 7, SIGMA 0.088 — sonda de sigmas
# (0.10/0.088/0.07) escolheu 0.088 como o melhor custo SEM gene saturado no limite
# (0.10 colou kθ1=-1000 e 0.07 colou kx=30). Custo 23.85 (estágio 1) -> 7.56.
# Consumidor: ComparativoDuplo no servidor ao vivo (painel PD_EVOLUTIVO).
# Guard-rail: test_duplo garante que a política estabiliza o duplo e que NENHUM gene
# fica colado no limite (gene == bound vicia o comparativo GA×LQR).
PD_EVOLUIDO_DUPLO = [
    16.829149036521272,
    -14.949495546351667,
    -481.7262976962132,
    -25.8697276191929,
    1170.9449026186155,
    53.205313653912455,
]


def formatar(genes):
    """Linha legível com os 6 ganhos."""
    return " ".join(f"{g}={v:.2f}" for g, v in zip(GENES_DUPLO, genes))


def para_politica(genes):
    """Vetor de ganhos -> política do duplo (u = −K·estado)."""
    return LqrDuploPolicy(ganhos_k=np.array(genes))


def avaliar_duplo(vetor, total=None):
    """Custo do episódio do duplo (MENOR é melhor): quedas + erros + esforço.

    Força saturada na PLANTA (poka-yoke físico), igual ao servidor ao vivo —
    o limite não depende de a política lembrar de saturar.
    """
    passos_total = total or int(round(HORIZONTE / DT))
    politica = para_politica(vetor)
    estado = np.array(ESTADO_INICIAL_DUPLO)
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


def semente_naive():
    """Semente ingênua de PD: magnitudes plausíveis, porém com o sinal de kθ1
    INVERTIDO (empurra na direção da queda) — o GA precisa aprender sinais E
    magnitudes do zero (ver comentário de PD_NAIVO)."""
    return list(PD_NAIVO)


def evoluir_duplo(config=None, verboso=False):
    """GA do duplo: delega ao genético genérico e devolve (melhor, historico)."""
    c = genetico.padrao_config(config)
    c["semente"] = semente_naive()
    return genetico.evoluir(LIMITES_DUPLO, avaliar_duplo, c, verboso)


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
# sigma 0.088, continuando do melhor do estágio 1). Curta real de aprendizado:
# parte do estágio 1 (custo 23.85) e aprendeu sinais e magnitudes (custo 7.56).
# Consumidor: /api/treino (visão comparativa). Determinístico: evoluir_duplo
# com config estágio 2 reproduz exatamente.
TREINO_HISTORICO_DUPLO = [
    23.85471010946277,
    23.85471010946277,
    23.85471010946277,
    23.85471010946277,
    23.85471010946277,
    23.85471010946277,
    23.85471010946277,
    23.85471010946277,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
    7.563187906948812,
]
# Custo REAL da semente PD_NAIVO (sinal invertido) — antes este campo guardava
# 2257.39, que era o custo do melhor do estágio 1 ANTIGO, não o do PD_NAIVO.
CUSTO_SEMENTE_DUPLO = 14547.923220805405
CUSTO_MELHOR_DUPLO = 7.563187906948812