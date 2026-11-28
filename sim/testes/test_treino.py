"""Testes do GA evolutivo: determinismo, elitismo (nunca piora) e limites dos genes."""

from treino.evolucao import (
    GENES,
    LIMITES,
    SEMENTE_CANONICA,
    avaliar,
    evoluir,
)


def test_evolucao_e_deterministica():
    """Mesma seed -> mesmos ganhos e mesmo histórico, sempre (reprodutibilidade do treino)."""
    ganhos_a, historico_a = evoluir({"pop": 6, "geracoes": 3, "seed": 42})
    ganhos_b, historico_b = evoluir({"pop": 6, "geracoes": 3, "seed": 42})
    assert ganhos_a == ganhos_b
    assert historico_a == historico_b


def test_elitismo_nunca_piora():
    """Com elitismo, o melhor custo por geração é não-crescente."""
    _, historico = evoluir({"pop": 6, "geracoes": 4, "seed": 7})
    for i in range(len(historico) - 1):
        assert historico[i + 1] <= historico[i] + 1e-9


def test_genes_evoluvidos_respeitam_limites():
    """Todo gene do indivíduo final fica dentro dos limites canônicos."""
    melhor, _ = evoluir({"pop": 6, "geracoes": 3, "seed": 1})
    for gene in GENES:
        assert LIMITES[gene][0] <= melhor[gene] <= LIMITES[gene][1]


def test_evolucao_ao_menos_iguala_a_semente():
    """Semente canônica na população + elitismo => resultado nunca pior que o ponto de partida."""
    melhor, _ = evoluir({"pop": 8, "geracoes": 5, "seed": 42})
    assert avaliar(melhor) <= avaliar(SEMENTE_CANONICA) + 1e-6
