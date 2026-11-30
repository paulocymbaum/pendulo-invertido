"""GA genérico (implementação ÚNICA): vetor de genes com limites por gene.

Seleção por torneio + cruzamento uniforme + mutação gaussiana + elitismo.
Consumidores: treino/evolucao.py (ganhos do PID) e treino/evolucao_duplo.py
(ganhos do feedback linear do duplo) — o gate de duplicação exige uma
implementação só, e a sequência do RNG é idêntica entre chamadas.
"""

import numpy as np

CONFIG_PADRAO = {"pop": 10, "geracoes": 10, "seed": 42, "sigma": 0.12, "elite": 2}


def padrao_config(config):
    """Defaults do GA; overrides por chave (pop/geracoes/seed/sigma/elite/semente).

    Falha aberta: `pop` < 3 derruba o torneio sem reposição — erro claro aqui,
    não dentro de gerações de evolução.
    """
    base = dict(CONFIG_PADRAO)
    base["semente"] = None
    base.update(config or {})
    if base["pop"] < 3:
        raise ValueError(f"pop deve ser >= 3 para o torneio sem reposicao (recebido {base['pop']})")
    return base


def limitar(genes, limites):
    """Mantém cada gene dentro dos seus limites (poka-yoke genético)."""
    return [float(np.clip(g, lo, hi)) for g, (lo, hi) in zip(genes, limites)]


def aleatorio(rng, limites):
    """Indivíduo uniformemente amostrado dentro dos limites."""
    return [float(rng.uniform(lo, hi)) for (lo, hi) in limites]


def mutar(genes, limites, rng, sigma):
    """Mutação gaussiana por gene (sigma fração da faixa do gene)."""
    novo = list(genes)
    for i, (lo, hi) in enumerate(limites):
        novo[i] = novo[i] + float(rng.normal(0.0, sigma * (hi - lo)))
    return limitar(novo, limites)


def cruzar(pai, mae, rng):
    """Cruzamento uniforme: cada gene vem de um dos pais com 50% de chance."""
    return [pai[i] if rng.random() < 0.5 else mae[i] for i in range(len(pai))]


def torneio(populacao, custos, rng, tamanho=3):
    """Seleção por torneio: o melhor de `tamanho` indivíduos sorteados."""
    ids = rng.choice(len(populacao), size=tamanho, replace=False)
    vencedor = min(ids, key=lambda i: custos[i])
    return populacao[vencedor]


def resolver_semente(config_semente, limites):
    """Semente do config validada (None = indivíduo aleatório com RNG próprio,
    sequência fixa e independente do RNG principal)."""
    if config_semente is None:
        return aleatorio(np.random.default_rng(0), limites)
    if len(config_semente) != len(limites):
        raise ValueError(
            f"semente tem {len(config_semente)} genes; esperados {len(limites)} (um por limite)"
        )
    return list(config_semente)


def evoluir(limites, avaliar, config=None, verboso=False):
    """Roda o GA e devolve (melhor_genes, historico_do_melhor_custo_por_geracao).

    `semente` no config é o indivíduo inicial de referência (entra na população
    e o elitismo GARANTE que o resultado nunca é pior que ele).
    """
    c = padrao_config(config)
    semente = resolver_semente(c["semente"], limites)
    rng = np.random.default_rng(c["seed"])
    populacao = [list(semente)] + [aleatorio(rng, limites) for _ in range(c["pop"] - 1)]
    historico = []
    melhor = list(semente)
    for geracao in range(c["geracoes"]):
        custos = [avaliar(ind) for ind in populacao]
        pares = sorted(zip(custos, populacao), key=lambda par: par[0])
        historico.append(float(pares[0][0]))
        melhor = list(pares[0][1])
        if verboso:
            print(f"  gen {geracao + 1:02d}: custo {pares[0][0]:8.2f} | genes {np.round(melhor, 2)}")
        nova = [list(ind) for _, ind in pares[: c["elite"]]]
        while len(nova) < c["pop"]:
            pai = torneio(populacao, custos, rng)
            mae = torneio(populacao, custos, rng)
            nova.append(mutar(cruzar(pai, mae, rng), limites, rng, c["sigma"]))
        populacao = nova
    return melhor, historico


def evoluir_es(limites, avaliar, config=None, verboso=False):
    """ES (1+λ) com σ decaindo: λ mutantes do MELHOR por geração, sem cruzamento.

    Modo para genes de ALTA dimensão (ex.: pesos de rede — treino/evolucao_rede_duplo.py):
    cruzamento uniforme entre candidatos de alta dimensão destrói estrutura aprendida
    (o GA vanilla estagna longe do ótimo); a estratégia de evolução refina a semente
    com passos gaussianos que encolhem 8× ao longo do treino (σ_g = σ·2^(−3g/G)).
    Elitismo por construção: o melhor NUNCA piora. Mesma interface e contrato do
    `evoluir` (devolve (melhor, historico), determinístico pela seed).
    """
    c = padrao_config(config)
    semente = resolver_semente(c["semente"], limites)
    rng = np.random.default_rng(c["seed"])
    melhor = list(semente)
    melhor_custo = float(avaliar(melhor))
    historico = []
    geracoes = max(1, c["geracoes"])
    for geracao in range(geracoes):
        sigma_g = c["sigma"] * 2.0 ** (-3.0 * geracao / geracoes)
        historico.append(melhor_custo)
        if verboso:
            print(f"  es gen {geracao + 1:02d}: custo {melhor_custo:8.2f} | sigma {sigma_g:.4f}")
        for _ in range(c["pop"] - 1):
            candidato = mutar(melhor, limites, rng, sigma_g)
            custo_c = float(avaliar(candidato))
            if custo_c < melhor_custo:
                melhor_custo = custo_c
                melhor = candidato
    return melhor, historico