"""Aprendizado evolutivo SEM gradiente/backprop: GA recalcula os ganhos do PID.

Algoritmo genético canônico: população -> avaliação (custo do episódio) ->
elitismo + seleção por torneio + cruzamento uniforme + mutação gaussiana.
Determinístico (seed); o indivíduo semente são os ganhos canônicos do estudo,
então o elitismo GARANTE que o resultado nunca é pior que o ponto de partida.
Enum canônico do resultado: PID_EVOLUTIVO (contracts/trajetoria.schema.json).
"""

import json
from pathlib import Path

import numpy as np

from controle.politicas import PidPolicy
from experimentos.comparativo import ESTADO0, PASTA_SAIDA, exportar_trajetoria, rodar_episodio
from fisica.dinamica import DT, HORIZONTE, passo_rk4

GENES = ("kp", "ki", "kd", "kx", "kdx")
LIMITES = {
    "kp": (10.0, 90.0),
    "ki": (0.0, 8.0),
    "kd": (4.0, 20.0),
    "kx": (0.05, 1.5),
    "kdx": (0.05, 2.5),
}
SEMENTE_CANONICA = {"kp": 60.0, "ki": 3.0, "kd": 14.0, "kx": 0.2, "kdx": 0.4}

# Resultado da corrida canônica (pop 14, 18 ger, seed 42): custo 11.78 -> 0.86.
# Registrado como constante do estudo (consumidor: servidor ao vivo, 2 eixos).
# Guard-rail: test_treino garante que evoluir(seed=42) devolve exatamente estes ganhos.
MELHOR_EVOLUIDO = {"kp": 62.89, "ki": 1.37, "kd": 15.04, "kx": 0.05, "kdx": 0.11}


def formatar(ganhos):
    """Linha legível com os 5 ganhos (para log, HUD e descrição do contrato)."""
    return " ".join(f"{g}={ganhos[g]:.2f}" for g in GENES)


def limitar(ganhos):
    """Mantém cada gene dentro dos limites canônicos (poka-yoke genético)."""
    return {g: float(np.clip(ganhos[g], LIMITES[g][0], LIMITES[g][1])) for g in GENES}


def para_politica(ganhos):
    """Ganhos -> política pronta para episódio (mesma interface do comparativo)."""
    return PidPolicy(**ganhos)


def avaliar(ganhos, total=None):
    """Custo do episódio (MENOR é melhor): erro final + erro médio + esforço + queda."""
    passos_total = total or int(round(HORIZONTE / DT))
    politica = para_politica(ganhos)
    politica.reset()
    estado = ESTADO0.copy()
    soma_theta = 0.0
    soma_forca = 0.0
    caiu = False
    for _ in range(passos_total):
        forca = politica.acao(estado)
        soma_theta += abs(float(estado[2]))
        soma_forca += abs(forca)
        estado = passo_rk4(estado, forca, DT)
        if abs(float(estado[2])) > 1.0:
            caiu = True
    custo = (
        100.0 * abs(float(estado[2]))
        + 10.0 * (soma_theta / passos_total)
        + (soma_forca / passos_total)
        + 5.0 * abs(float(estado[0]))
    )
    if caiu:
        custo += 50.0
    return custo


def aleatorio(rng):
    """Indivíduo uniformemente amostrado dentro dos limites."""
    return {g: float(rng.uniform(LIMITES[g][0], LIMITES[g][1])) for g in GENES}


def mutar(ganhos, rng, sigma=0.12):
    """Mutação gaussiana por gene (sigma fração da faixa do gene)."""
    novo = dict(ganhos)
    for g in GENES:
        faixa = LIMITES[g][1] - LIMITES[g][0]
        novo[g] = novo[g] + float(rng.normal(0.0, sigma * faixa))
    return limitar(novo)


def cruzar(pai, mae, rng):
    """Cruzamento uniforme: cada gene vem de um dos pais com 50% de chance."""
    return {g: pai[g] if rng.random() < 0.5 else mae[g] for g in GENES}


def torneio(populacao, custos, rng, tamanho=3):
    """Seleção por torneio: o melhor de `tamanho` indivíduos sorteados."""
    ids = rng.choice(len(populacao), size=tamanho, replace=False)
    vencedor = min(ids, key=lambda i: custos[i])
    return populacao[vencedor]


def padrao_config(config):
    """Config do GA com defaults canônicos do estudo; overrides por chave."""
    base = {"pop": 14, "geracoes": 18, "seed": 42, "sigma": 0.12, "elite": 2, "semente": None}
    base.update(config or {})
    return base


def evoluir(config=None, verboso=False):
    """Roda o GA e devolve (melhor_ganhos, historico_de_melhor_custo_por_geracao)."""
    c = padrao_config(config)
    semente = c["semente"] or SEMENTE_CANONICA
    rng = np.random.default_rng(c["seed"])
    populacao = [dict(semente)] + [aleatorio(rng) for _ in range(c["pop"] - 1)]
    historico = []
    melhor = dict(semente)
    for geracao in range(c["geracoes"]):
        custos = [avaliar(ind) for ind in populacao]
        pares = sorted(zip(custos, populacao), key=lambda par: par[0])
        historico.append(float(pares[0][0]))
        melhor = dict(pares[0][1])
        if verboso:
            print(f"  gen {geracao + 1:02d}: custo {pares[0][0]:8.2f} | {formatar(melhor)}")
        nova = [dict(ind) for _, ind in pares[: c["elite"]]]
        while len(nova) < c["pop"]:
            pai = torneio(populacao, custos, rng)
            mae = torneio(populacao, custos, rng)
            nova.append(mutar(cruzar(pai, mae, rng), rng, c["sigma"]))
        populacao = nova
    return melhor, historico


def exportar_treino(ganhos, historico, custo_semente):
    """Exporta a trajetória do PID_EVOLUTIVO (contrato) + sidecar do treino (não-contrato)."""
    custo_melhor = avaliar(ganhos)
    politica = para_politica(ganhos)
    politica.nome = "PID_EVOLUTIVO"  # nome canônico do enum (sobrepõe o "PID" da classe)
    politica.descricao = (
        f"Ganhos evoluídos por GA sem gradiente (14 ind, 18 ger, seed 42); "
        f"custo {custo_semente:.1f} -> {custo_melhor:.1f}"
    )
    destino = exportar_trajetoria(politica, rodar_episodio(politica))
    sidecar = {
        "ganhos": ganhos,
        "custo_semente": custo_semente,
        "custo_melhor": custo_melhor,
        "historico": historico,
    }
    caminho = PASTA_SAIDA / "pid_evolutivo_treino.json"
    caminho.write_text(json.dumps(sidecar), encoding="utf-8")
    return destino, caminho, custo_melhor


def main():
    print("Aprendizado evolutivo (GA sem gradiente) — recalculando os ganhos do PID")
    custo_semente = avaliar(SEMENTE_CANONICA)
    print(f"  semente canônica: custo {custo_semente:.2f} | {formatar(SEMENTE_CANONICA)}")
    melhor, historico = evoluir(verboso=True)
    destino, sidecar, custo_melhor = exportar_treino(melhor, historico, custo_semente)
    ganho_pct = 100.0 * (custo_semente - custo_melhor) / max(custo_semente, 1e-9)
    print(f"  melhor evoluído : custo {custo_melhor:.2f} | {formatar(melhor)}")
    print(f"  melhoria de custo: {ganho_pct:+.1f}% em {len(historico)} gerações")
    print(f"  trajetória: {destino}")
    print(f"  sidecar do treino: {Path(sidecar).name}")


if __name__ == "__main__":
    main()
