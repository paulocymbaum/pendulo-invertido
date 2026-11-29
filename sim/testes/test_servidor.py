"""Testes do comparativo DUPLO ao vivo: 4 algoritmos em paralelo, perturbação
compartilhada e payload de treinamento com o custo da REDE_NEURAL."""

import pytest

from servidor.ao_vivo import (
    GANHOS_APRENDER,
    PERTURB_MAX,
    ComparativoDuplo,
    SimulacaoAprendizado,
    treino_json,
)


def test_comparativo_duplo_tem_quatro_paineis():
    """A visão ao vivo expõe QUATRO painéis: REDE_NEURAL, LQR, PD_EVOLUTIVO, SEM_CONTROLE."""
    comparativo = ComparativoDuplo()
    dados = comparativo.estado_json()
    nomes = [p["politica"] for p in dados["painel"]]
    assert nomes == ["REDE_NEURAL", "LQR", "PD_EVOLUTIVO", "SEM_CONTROLE"]
    assert all(abs(p["th1"]) < 0.5 for p in dados["painel"])


def test_perturbacao_duplo_e_compartilhada_pelos_paineis():
    """O MESMO impulso parte os QUATRO episódios (justo); depois cada um reage."""
    comparativo = ComparativoDuplo()
    comparativo.perturbar(1.2)
    velocidades = [float(e[1]) for e in comparativo.estados]
    assert velocidades == [1.2, 1.2, 1.2, 1.2], "o mesmo chute deve partir os quatro"
    for _ in range(10):
        comparativo.passo()
    dados = comparativo.estado_json()
    assert len(dados["painel"]) == 4 and dados["t"] > 0.0, "mesmo relógio para os quatro"
    th1_rede = dados["painel"][0]["th1"]
    th1_sem = dados["painel"][3]["th1"]
    assert th1_rede != th1_sem, "com controle e sem controle devem divergir"


def test_perturbacao_e_saturada():
    """Poka-yoke: impulso acima de PERTURB_MAX é limitado em TODOS os episódios."""
    comparativo = ComparativoDuplo()
    comparativo.perturbar(99.0)
    for estado in comparativo.estados:
        assert float(estado[1]) == PERTURB_MAX


def test_reiniciar_volta_ao_inicial():
    """reiniciar() zera t e restaura o mesmo estado inicial para os quatro."""
    comparativo = ComparativoDuplo()
    for _ in range(50):
        comparativo.passo()
    comparativo.reiniciar()
    assert comparativo.t == 0.0
    for estado in comparativo.estados:
        assert float(estado[2]) == comparativo.ESTADO_INICIAL[2]


def test_treino_json_traz_os_quatro_custos_na_mesma_metrica():
    """/api/treino (v2): custos de RN, LQR, PD e SEM_CONTROLE comparáveis entre si,
    todos no formato do estudo (perpendicular exata, menor é melhor)."""
    payload = treino_json()
    assert payload["versao"] == 2
    duplo = payload["duplo"]
    assert duplo["rede_neural_custo"] > 0
    assert duplo["lqr_custo"] > 0
    assert duplo["pd_evoluido_custo"] > 0
    assert duplo["pd_naivo_custo"] > duplo["pd_evoluido_custo"], "o GA deve melhorar a semente"


def test_rede_neural_responde_a_perturbacao():
    """Regressão do bug 'RN não responde': o MESMO impulso muda o estado da REDE_NEURAL
    e sua trajetória diverge do SEM_CONTROLE (a política reage ao novo estado)."""
    comparativo = ComparativoDuplo()

    def rn(painel):
        return [p for p in painel if p["politica"] == "REDE_NEURAL"][0]

    comparativo.perturbar(1.5)
    for _ in range(40):
        comparativo.passo()
    painel = comparativo.estado_json()["painel"]
    rn_depois = rn(painel)
    sem_depois = [p for p in painel if p["politica"] == "SEM_CONTROLE"][0]
    assert abs(rn_depois["th1"] - rn_depois["th2"]) > 0.001, "a RN deve reagir ao impulso"
    assert rn_depois["th1"] != sem_depois["th1"], "RN e SEM_CONTROLE devem divergir"


def test_treino_json_e_deterministico_no_cache():
    """O cache por processo devolve o MESMO payload (sem recomputar RK4 por GET)."""
    assert treino_json() is treino_json()


def test_aprender_troca_politica_e_recomeca():
    """Trocar para P/PI/PD/PID reseta t e troca os ganhos (falha clara em inválida)."""
    aprendizado = SimulacaoAprendizado()
    aprendizado.trocar_politica("PD")
    assert aprendizado.politica == "PD"
    assert aprendizado.ganhos["kd"] > 0
    with pytest.raises(ValueError):
        aprendizado.trocar_politica("MAGIA")


def test_aprender_pid_amortece_melhor_que_p():
    """LIÇÃO didática: com o mesmo empurrão, o P oscila muitas vezes (sem freio) e o
    PID assenta com poucas oscilações — os comportamentos clássicos dos livros."""
    def oscilacoes(nome):
        sim = SimulacaoAprendizado()
        sim.trocar_politica(nome)
        sim.perturbar(0.5)
        cruzou = 0
        anterior = abs(sim.theta)
        for _ in range(1000):
            sim.passo()
            atual = abs(sim.theta)
            if anterior > 0.15 and atual <= 0.15:
                cruzou += 1
            anterior = atual
        return cruzou, abs(sim.theta)

    cruzou_p, _ = oscilacoes("P")
    cruzou_pid, final_pid = oscilacoes("PID")
    assert cruzou_p >= 2, "o P puro deve OSCILAR (sem termo derivativo)"
    assert cruzou_pid < cruzou_p, "o PID deve amortecer mais que o P"
    assert final_pid < 0.05, "o PID deve assentar na upright"


def test_aprender_estado_json_decompoe_os_termos():
    """/api/aprender/estado devolve política, ganhos, θ, ω, torque e os TRÊS termos."""
    aprendizado = SimulacaoAprendizado()
    for _ in range(5):
        aprendizado.passo()
    dados = aprendizado.estado_json()
    assert dados["esquema"] == "aprendizado_1eixo"
    assert set(dados["termos"]) == {"p", "i", "d"}
    assert dados["politica"] in GANHOS_APRENDER
    assert dados["ganhos"] == GANHOS_APRENDER[dados["politica"]]


def test_rede_neural_no_ao_vivo_usa_o_checkpoint_publicado():
    """A política ao vivo carrega os PESOS CANÔNICOS publicados (não pesos aleatórios)."""
    from controle.rede import RedeNeuralDuploPolicy
    from servidor.ao_vivo import custo_rede_neural_duplo
    from treino.reforco_duplo import pesos_canonicos

    custo = custo_rede_neural_duplo()
    assert custo > 0
    politica = RedeNeuralDuploPolicy(pesos_canonicos())
    acao = politica.acao([0.0, 0.0, 0.1, 0.0, 0.1, 0.0])
    assert acao in (-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0)
