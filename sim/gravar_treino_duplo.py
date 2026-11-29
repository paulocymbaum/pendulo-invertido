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
    ("semente", "geração 0 — semente do GA: PD com sinal INVERTIDO (não segura nada)", list(PD_NAIVO)),
    (
        "estagio1",
        "estágio 1 — melhor da corrida (pop 10 · 10 ger): segura alguns segundos e cai",
        list(ESTAGIO1_EVOLUIDO_DUPLO),
    ),
    ("estagio2", "estágio 2 — melhor final do GA: estabiliza em pé", list(PD_EVOLUIDO_DUPLO)),
]


def gravar():
    """Roda os 3 episódios e escreve os JSONs em web/public/trajetorias-duplo/."""
    DESTINO.mkdir(parents=True, exist_ok=True)
    passos_total = int(HORIZONTE / DT)
    for arquivo, descricao, ganhos in FASES:
        politica = LqrDuploPolicy(ganhos_k=np.array(ganhos))
        estado = np.array([0.0, 0.0, 0.12, -0.04, -0.08, 0.0])
        passos = []
        for k in range(passos_total):
            forca = limitar_forca(politica.acao(estado))
            passos.append(
                {
                    "t": round(k * DT, 3),
                    "x": round(float(estado[0]), 4),
                    "th1": round(float(estado[2]), 4),
                    "th2": round(float(estado[4]), 4),
                }
            )
            estado = passo_rk4(estado, forca, DT)
        custo = round(float(avaliar_duplo(ganhos)), 2)
        payload = {
            "esquema": "trajetoria_duplo_gravada",
            "versao": 1,
            "meta": {
                "politica": arquivo.upper(),
                "descricao": descricao,
                "dt": DT,
                "custo": custo,
                "ganhos": [float(g) for g in ganhos],
            },
            "passos": passos,
        }
        (DESTINO / f"{arquivo}.json").write_text(json.dumps(payload, separators=(",", ":")))
        print(f"{arquivo}: {len(passos)} passos · custo {custo}")


if __name__ == "__main__":
    gravar()
