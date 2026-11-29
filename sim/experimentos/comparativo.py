"""Experimento comparativo: mesmas condicoes iniciais para todas as politicas.

Exporta as trajetorias no contrato `contracts/trajetoria.schema.json` para
web/public/trajetorias/ (o Vite serve como estatico local — sem backend).
Reprodutibilidade: seed, dt, integrador e versao do contrato vao no meta.
"""

import json
from pathlib import Path

import numpy as np

from controle.politicas import politicas_padrao
from fisica.dinamica import DT, HORIZONTE, limitar_forca, passo_rk4

ESTADO0 = np.array([0.0, 0.0, 0.2, 0.0])  # perturbacao inicial: 0.2 rad da upright
# Metadado de reprodutibilidade exigido pelo contrato (meta.seed): as políticas
# atuais são determinísticas, mas o campo garante o mesmo JSON para métodos
# estocásticos futuros (MPC estocástico, REDE_NEURAL com dataset embaralhado).
SEED = 42
RAIZ = Path(__file__).resolve().parents[2]
PASTA_SAIDA = RAIZ / "web" / "public" / "trajetorias"


def rodar_episodio(politica, estado0=None):
    """Integra um episodio completo e devolve a lista de passos do contrato.

    `estado0` opcional (padrão: a perturbação estática do estudo) — usado pela
    REDE_NEURAL, treinada a partir da haste perpendicular (θ = π/2).
    """
    estado = np.array(estado0) if estado0 is not None else ESTADO0.copy()
    politica.reset()
    total = int(round(HORIZONTE / DT))
    passos = []
    for i in range(total + 1):
        t = round(i * DT, 6)
        forca = limitar_forca(politica.acao(estado))
        passos.append(
            {
                "t": t,
                "x": round(float(estado[0]), 6),
                "theta": round(float(estado[2]), 6),
                "forca": round(forca, 6),
            }
        )
        estado = passo_rk4(estado, forca, DT)
    return passos


def exportar_trajetoria(politica, passos, pasta=PASTA_SAIDA):
    """Grava o JSON da trajetoria no contrato (versao 1) e devolve o caminho."""
    dados = {
        "schema": "trajetoria",
        "versao": 1,
        "meta": {
            "politica": politica.nome,
            "seed": SEED,
            "dt": DT,
            "integrador": "rk4",
            "descricao": politica.descricao,
        },
        "passos": passos,
    }
    pasta.mkdir(parents=True, exist_ok=True)
    destino = pasta / (politica.nome.lower() + ".json")
    destino.write_text(json.dumps(dados), encoding="utf-8")
    return destino


def main():
    print(f"Experimento comparativo — seed {SEED}, dt {DT}s, horizonte {HORIZONTE}s")
    for politica in politicas_padrao():
        passos = rodar_episodio(politica)
        destino = exportar_trajetoria(politica, passos)
        theta_final = passos[-1]["theta"]
        print(f"  {politica.nome}: {len(passos)} passos, theta final {theta_final:+.4f} rad -> {destino}")


if __name__ == "__main__":
    main()
