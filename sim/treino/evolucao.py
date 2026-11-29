"""Aprendizado evolutivo SEM gradiente/backprop: GA recalcula os ganhos do PID.

Delega o algoritmo genético ao `treino/genetico.py` (implementação única do
GA — exigida pelo gate de duplicação); os GENES são os 5 ganhos do PID e o
indivíduo semente são os ganhos canônicos do estudo. Determinístico (seed);
elitismo GARANTE que o resultado nunca é pior que o ponto de partida. Enum
canônico do resultado: PID_EVOLUTIVO (contracts/trajetoria.schema.json).
"""

import json
from pathlib import Path

import numpy as np

from controle.politicas import PidPolicy
from experimentos.comparativo import ESTADO0, PASTA_SAIDA, exportar_trajetoria, rodar_episodio
from fisica.dinamica import DT, HORIZONTE, passo_rk4
from treino import genetico

GENES = ("kp", "ki", "kd", "kx", "kdx")
LIMITES = {
    "kp": (10.0, 90.0),
    "ki": (0.0, 8.0),
    "kd": (4.0, 20.0),
    "kx": (0.05, 1.5),
    "kdx": (0.05, 2.5),
}
SEMENTE_CANONICA = {"kp": 60.0, "ki": 3.0, "kd": 14.0, "kx": 0.2, "kdx": 0.4}
IMPULSO_AO_VIVO = 1.5  # m/s, o mesmo chute que a visão ao vivo aplica ao eixo

# Resultado da corrida canônica (pop 14, 18 ger, seed 42; PID com anti-windup
# por saturação do integral e custo MULTI-EPISÓDIO: estática + impulso 1.5 m/s
# da visão ao vivo): custo 26.08 -> 1.47. Registrado como constante do estudo
# (consumidor: servidor ao vivo, 2 eixos). Guard-rail: test_treino garante que
# evoluir(seed=42) devolve exatamente estes ganhos.
MELHOR_EVOLUIDO = {
    "kp": 45.75697091559582,
    "ki": 4.170396445587477,
    "kd": 10.562164813690023,
    "kx": 0.05,
    "kdx": 0.1235218534133663,
}
LIMITES_VETOR = [LIMITES[g] for g in GENES]

# Treino canônico do PID — histórico do melhor custo por geração + custos de referência.
# Consumidor: /api/treino (visão comparativa). Determinístico: evoluir() reproduz.
HISTORICO_CANONICO_PID = [
    21.38498030655172,
    19.939678990713716,
    1.623748265249256,
    1.623748265249256,
    1.623748265249256,
    1.623748265249256,
    1.623748265249256,
    1.623748265249256,
    1.623748265249256,
    1.623748265249256,
    1.623748265249256,
    1.4918584574664406,
    1.4918584574664406,
    1.4918584574664406,
    1.4918584574664406,
    1.4690520246524232,
    1.4690520246524232,
    1.4690520246524232,
]
CUSTO_SEMENTE_PID = 26.08458754738233
CUSTO_MELHOR_PID = 1.4690520246524232


def formatar(ganhos):
    """Linha legível com os 5 ganhos (para log, HUD e descrição do contrato)."""
    return " ".join(f"{g}={ganhos[g]:.2f}" for g in GENES)


def limitar(ganhos):
    """Mantém cada gene dentro dos limites canônicos (poka-yoke genético)."""
    return {g: float(np.clip(ganhos[g], LIMITES[g][0], LIMITES[g][1])) for g in GENES}


def para_politica(ganhos):
    """Ganhos -> política pronta para episódio (mesma interface do comparativo)."""
    return PidPolicy(**ganhos)


def _custo_episodio(ganhos, estado_inicial, passos_total):
    """Custo de UM episódio: erro final + erro médio + esforço + queda."""
    politica = para_politica(ganhos)
    politica.reset()
    estado = np.array(estado_inicial)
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


def avaliar(ganhos, total=None):
    """Custo do treino (MENOR é melhor): média de DOIS episódios do estudo.

    (a) perturbação estática de 0.2 rad (comparativo gravado) e (b) impulso de
    1.5 m/s no carrinho — a MESMA condição que a visão ao vivo aplica. Sem o
    episódio (b) o GA otimiza só a estática e evolui ganhos frouxos que não
    recuperam o chute do usuário no servidor (regressão observada: θ_final
    −0.19 com o critério do estudo em 0.15).
    """
    passos_total = total or int(round(HORIZONTE / DT))
    estatica = _custo_episodio(ganhos, ESTADO0, passos_total)
    chutado = _custo_episodio(ganhos, [0.0, IMPULSO_AO_VIVO, 0.0, 0.0], passos_total)
    return (estatica + chutado) / 2.0


def avaliar_vetor(vetor, total=None):
    """Custo a partir do vetor de genes (interface do GA genérico)."""
    return avaliar(dict(zip(GENES, vetor)), total)


def semente_vetor():
    """Semente canônica como vetor na ordem de GENES."""
    return [SEMENTE_CANONICA[g] for g in GENES]


def padrao_config(config):
    """Defaults canônicos do estudo para o PID (pop/gerações acima do genérico)."""
    base = {"pop": 14, "geracoes": 18, "seed": 42, "sigma": 0.12, "elite": 2, "semente": None}
    base.update(config or {})
    return base


def evoluir(config=None, verboso=False):
    """GA do PID: delega ao genético genérico (mesma sequência de RNG) e
    devolve (ganhos_dict, historico_do_melhor_custo)."""
    c = padrao_config(config)
    c["semente"] = semente_vetor()
    melhor, historico = genetico.evoluir(LIMITES_VETOR, avaliar_vetor, c, verboso)
    return dict(zip(GENES, melhor)), historico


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
