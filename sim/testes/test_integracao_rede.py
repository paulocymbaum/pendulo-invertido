"""Integração REDE_NEURAL: treino curto → checkpoint → exportação → episódio do comparativo,
e o contrato dos checkpoints canônicos publicados (v2, Double-DQN, campo de estabilidade)."""

import json
from pathlib import Path

import numpy as np

from controle.rede import RedeNeuralPolicy
from experimentos.comparativo import rodar_episodio
from fisica.dinamica import DT, passo_rk4
from treino import reforco_duplo
from treino.dqn_base import carregar_checkpoint
from treino.reforco import (
    ARQUIVO_CHECKPOINT,
    CENARIOS_ESTAVEIS,
    PASSOS_EPISODIO,
    exportar,
    esta_estavel,
    pesos_canonicos,
    treinar,
)


def _treino_curto(tmp_path):
    """Treino determinístico curto + checkpoint v2 gravado na pasta temporária."""
    pesos, historico, custo_melhor, custo_inicial, parou = treinar(seed=11, episodios=12, estavel_fn=None)
    checkpoint = {
        "esquema": "pesos_rede_canonica",
        "versao": 2,
        "algoritmo": "Double-DQN",
        "seed": 11,
        "custo_inicial": custo_inicial,
        "custo_melhor": custo_melhor,
        "historico": historico,
        "parou_por_estabilidade": parou,
        "pesos": {chave: np.asarray(valor).tolist() for chave, valor in pesos.items()},
    }
    caminho = tmp_path / "checkpoint_curto.json"
    caminho.write_text(json.dumps(checkpoint), encoding="utf-8")
    return caminho, pesos, historico


def test_integracao_treino_grava_e_exporta(tmp_path):
    """Pipeline completo do 1 eixo: treinar → gravar checkpoint → carregar → exportar fase
    e sidecar → rodar episódio com a política carregada (nada quebra na costura)."""
    caminho, pesos, historico = _treino_curto(tmp_path)

    pesos_de_volta, custo_inicial, custo_melhor = carregar_checkpoint(caminho)
    for chave in pesos:
        assert np.array_equal(pesos[chave], pesos_de_volta[chave])

    destino, sidecar = exportar(pesos_de_volta, historico, pasta=tmp_path)
    trajetoria = json.loads(Path(destino).read_text(encoding="utf-8"))
    assert trajetoria["schema"] == "trajetoria" and trajetoria["versao"] == 1
    assert trajetoria["meta"]["politica"] == "REDE_NEURAL"
    assert len(trajetoria["passos"]) > 1

    treino_json = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    assert treino_json["historico"] == historico
    assert "estado0" in treino_json

    politica = RedeNeuralPolicy(pesos_de_volta)
    passos = rodar_episodio(politica)
    assert len(passos) > 1


def test_checkpoint_canonico_1eixo_publicado_e_estavel():
    """O artefato publicado cumpre o contrato da correção: v2, Double-DQN, parou por
    estabilidade (a política segura todos os cenários) e custos coerentes com o histórico."""
    checkpoint = json.loads(ARQUIVO_CHECKPOINT.read_text(encoding="utf-8"))
    assert checkpoint["versao"] == 2
    assert checkpoint["algoritmo"] == "Double-DQN"
    assert checkpoint["parou_por_estabilidade"] is True
    assert len(checkpoint["historico"]) > 0
    assert checkpoint["custo_melhor"] <= min(checkpoint["historico"]) + 1e-6
    assert esta_estavel(pesos_canonicos()) is True


def test_checkpoint_canonico_duplo_registra_a_parada():
    """O duplo publicado registra honestamente que NÃO estabilizou (parou: false)."""
    checkpoint = json.loads(reforco_duplo.ARQUIVO_CHECKPOINT.read_text(encoding="utf-8"))
    assert checkpoint["versao"] == 2
    assert checkpoint["algoritmo"] == "Double-DQN"
    assert checkpoint["parou_por_estabilidade"] is False
    assert checkpoint["custo_melhor"] <= checkpoint["custo_inicial"] + 1e-9


def test_canonico_1eixo_seguro_cenario_a_cenario():
    """Prova cenário a cenário (integração com a física): a política publicada termina
    em pé (|θ| final < 0.25) sem tornado (pico < 2π) em TODOS os cenários de avaliação."""
    politica = RedeNeuralPolicy(pesos_canonicos())
    for i, cenario in enumerate(CENARIOS_ESTAVEIS):
        estado = np.array(cenario)
        pico = 0.0
        for _ in range(PASSOS_EPISODIO):
            estado = passo_rk4(estado, politica.acao(estado), DT)
            pico = max(pico, abs(float(estado[2])))
        assert pico < 2 * np.pi, f"cenário {i} entrou em tornado"
        assert abs(float(estado[2])) < 0.25, f"cenário {i} não terminou em pé"