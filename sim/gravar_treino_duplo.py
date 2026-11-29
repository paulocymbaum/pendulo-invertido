"""Grava as FASES do treinamento do duplo para a animação na web.

Re-simula com as políticas REAIS do treino (determinístico): a semente com
sinal invertido, o melhor do estágio 1 e o melhor do estágio 2 — e escreve
JSONs consumidos pela visão "treino duplo (gravado)".
"""

import json
from pathlib import Path

import numpy as np

from controle.lqr_duplo import LqrDuploPolicy
from fisica.duplo import DT, HORIZONTE, limitar_forca, passo_rk4
from treino.evolucao_duplo import ESTAGIO1_EVOLUIDO_DUPLO, PD_EVOLUIDO_DUPLO, PD_NAIVO, avaliar_duplo

DESTINO = Path(__file__).resolve().parents[1] / "web" / "public" / "trajetorias-duplo"

FASES = [
    ("semente", "geração 0 — semente do GA: PD com sinal INVERTIDO (cai e gira descontroladamente)", list(PD_NAIVO)),
    (
        "estagio1",
        "estágio 1 — melhor das gerações 1–10 (pop 10): segura em pé, porém com esforço quase saturado (custo 23.85)",
        list(ESTAGIO1_EVOLUIDO_DUPLO),
    ),
    (
        "estagio2",
        "estágio 2 — melhor final (gerações 11–35, partindo do estágio 1): mesmo GA refinado, estável com 8× menos esforço (custo 7.56)",
        list(PD_EVOLUIDO_DUPLO),
    ),
]


def _passo_json(k, estado):
    """Um passo do contrato gravado: t, carrinho e ângulos das duas hastes."""
    return {
        "t": round(k * DT, 3),
        "x": round(float(estado[0]), 4),
        "th1": round(float(estado[2]), 4),
        "th2": round(float(estado[4]), 4),
    }


def _payload(arquivo, descricao, passos, treino, ganhos):
    """Envelope do esquema trajetoria_duplo_gravada (v1); `treino` = {custo, esforco_medio}."""
    return {
        "esquema": "trajetoria_duplo_gravada",
        "versao": 1,
        "meta": {
            "politica": arquivo.upper(),
            "descricao": descricao,
            "dt": DT,
            "custo": treino["custo"],
            "esforco_medio": treino["esforco_medio"],
            "ganhos": [float(g) for g in ganhos],
        },
        "passos": passos,
    }


def gravar():
    """Roda os 3 episódios e escreve os JSONs em web/public/trajetorias-duplo/."""
    DESTINO.mkdir(parents=True, exist_ok=True)
    passos_total = int(HORIZONTE / DT)
    for arquivo, descricao, ganhos in FASES:
        politica = LqrDuploPolicy(ganhos_k=np.array(ganhos))
        estado = np.array([0.0, 0.0, 0.12, -0.04, -0.08, 0.0])
        passos = []
        soma_forca = 0.0
        for k in range(passos_total):
            forca = limitar_forca(politica.acao(estado))
            soma_forca += abs(float(forca))
            passos.append(_passo_json(k, estado))
            estado = passo_rk4(estado, forca, DT)
        custo = round(float(avaliar_duplo(ganhos)), 2)
        esforco_medio = round(soma_forca / passos_total, 2)
        treino = {"custo": custo, "esforco_medio": esforco_medio}
        payload = _payload(arquivo, descricao, passos, treino, ganhos)
        (DESTINO / f"{arquivo}.json").write_text(json.dumps(payload, separators=(",", ":")))
        print(f"{arquivo}: {len(passos)} passos · custo {custo} · esforço médio {esforco_medio} N")


if __name__ == "__main__":
    gravar()
