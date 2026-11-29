"""Pendulo invertido DUPLO ao vivo: API local (http.server, stdlib only).

Compara ALGORITMOS DE CONTROLE no duplo em paralelo (mesmo relógio, mesmas
perturbações): REDE_NEURAL (Double-DQN), LQR (Riccati), PD_EVOLUTIVO (GA) e
SEM_CONTROLE (referência). O FRONTEND nunca integra dinamica (regra
`webSemFisica`): envia comandos de perturbacao e renderiza os estados daqui.

Endpoints:
  GET  /api/duplo/estado  -> snapshot comparativo {t, painel:[{politica, x, th1, th2, forca}]}
  GET  /api/treino        -> payload de treinamento (curvas do GA, ganhos, custos)
  POST /api/duplo/perturbacao -> {"impulso": ±2.0} (mesmo Δv para todos — justo)
  POST /api/duplo/reiniciar   -> volta ao estado inicial
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from controle.lqr_duplo import LqrDuploPolicy, SemControleDuplo, ganhos_lqr
from controle.rede import RedeNeuralDuploPolicy
from fisica.duplo import DT as DT_DUPLO
from fisica.duplo import limitar_forca as limitar_forca_duplo
from fisica.duplo import passo_rk4 as passo_rk4_duplo
from treino.dqn_base import custo_na_perpendicular
from treino.evolucao_duplo import (
    CUSTO_MELHOR_DUPLO,
    CUSTO_SEMENTE_DUPLO,
    ESTADO_INICIAL_DUPLO,
    GENES_DUPLO,
    HORIZONTE,
    PD_EVOLUIDO_DUPLO,
    PD_NAIVO,
    TREINO_HISTORICO_DUPLO,
    avaliar_duplo,
)
from treino.reforco_duplo import pesos_canonicos

PORTA = 8765
PERTURB_MAX = 2.0  # m/s, saturacao do impulso por comando (poka-yoke)

# Cache do payload /api/treino (determinístico — computado na primeira chamada).
_TREINO_CACHE = None


def custo_rede_neural_duplo(total=None):
    """Custo da REDE_NEURAL publicada no MESMO formato de `avaliar_duplo` (perpendicular
    exata, queda |θ| > 1 rad, força saturada na planta) — maçã com maçã na comparação
    de precisão contra LQR e PD_EVOLUTIVO."""

    def passo(estado, forca):
        return passo_rk4_duplo(estado, limitar_forca_duplo(forca), DT_DUPLO)

    def thetas(estado):
        return [abs(float(estado[2])), abs(float(estado[4]))]

    def queda(estado):
        return abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0

    passos_total = total or int(round(HORIZONTE / DT_DUPLO))
    politica = RedeNeuralDuploPolicy(pesos_canonicos())
    return custo_na_perpendicular(
        politica,
        ESTADO_INICIAL_DUPLO,
        passos_total,
        passo,
        thetas,
        queda,
    )


class ComparativoDuplo:
    """QUATRO episódios do duplo em paralelo (REDE_NEURAL, LQR, PD_EVOLUTIVO,
    SEM_CONTROLE) com perturbações COMPARTILHADAS — comparação justa, mesmo relógio."""

    ESTADO_INICIAL = [0.0, 0.0, 0.12, -0.04, -0.08, 0.0]

    def __init__(self):
        self.lock = threading.Lock()
        self.episodios = [
            ("REDE_NEURAL", RedeNeuralDuploPolicy(pesos_canonicos())),
            ("LQR", LqrDuploPolicy()),
            ("PD_EVOLUTIVO", LqrDuploPolicy(ganhos_k=np.array(PD_EVOLUIDO_DUPLO))),
            ("SEM_CONTROLE", SemControleDuplo()),
        ]
        self.reiniciar()

    def reiniciar(self):
        """Reinicia os QUATRO episódios na MESMA condição inicial (justo)."""
        with self.lock:
            self.t = 0.0
            for _, politica in self.episodios:
                politica.reset()
            self.estados = [np.array(self.ESTADO_INICIAL) for _ in self.episodios]
            self.forcas = [0.0 for _ in self.episodios]

    def perturbar(self, impulso):
        """Aplica o MESMO impulso nos QUATRO episódios (comparação justa)."""
        with self.lock:
            for estado in self.estados:
                estado[1] += float(np.clip(float(impulso), -PERTURB_MAX, PERTURB_MAX))

    def passo(self):
        """Um passo RK4 dos três episódios (mesma ordem, mesmo t); força saturada na PLANTA."""
        with self.lock:
            for i, (_, politica) in enumerate(self.episodios):
                forca = limitar_forca_duplo(politica.acao(self.estados[i]))
                self.forcas[i] = forca
                self.estados[i] = passo_rk4_duplo(self.estados[i], forca, DT_DUPLO)
            self.t += DT_DUPLO

    def estado_json(self):
        """Snapshot comparativo: um painel por política, MESMO relógio."""
        with self.lock:
            paineis = []
            for (nome, _), forca, estado in zip(self.episodios, self.forcas, self.estados):
                paineis.append(
                    {
                        "politica": nome,
                        "x": round(float(estado[0]), 4),
                        "th1": round(float(estado[2]), 4),
                        "th2": round(float(estado[4]), 4),
                        "forca": round(forca, 3),
                    }
                )
            return {
                "esquema": "estado_duplo_comparativo",
                "versao": 1,
                "t": round(self.t, 3),
                "painel": paineis,
            }


def treino_json():
    """Payload de TREINAMENTO para a visão comparativa: curvas do GA, ganhos e custos.

    DUPLO: histórico do ESTÁGIO 2 (25 gerações) + ganhos de referência (LQR) +
    custo da REDE_NEURAL publicada no MESMO formato dos clássicos (`avaliar_duplo`).

    Cache por processo: tudo é determinístico (constantes do estudo + Riccati +
    checkpoint da rede), então as avaliações rodam uma única vez — cada GET
    devolve o mesmo payload sem recomputar 400 passos de RK4.
    """
    global _TREINO_CACHE
    if _TREINO_CACHE is not None:
        return _TREINO_CACHE
    vetor_lqr = [float(g) for g in np.asarray(ganhos_lqr()).reshape(-1)]
    _TREINO_CACHE = {
        "esquema": "treino",
        "versao": 2,
        "duplo": {
            "politica": "PD_EVOLUTIVO",
            "treino": "GA sem gradiente · 2 estágios (10+25 ger) · semente PD com sinal invertido",
            "historico": [round(v, 4) for v in TREINO_HISTORICO_DUPLO],
            "custo_semente": round(CUSTO_SEMENTE_DUPLO, 4),
            "custo_melhor": round(CUSTO_MELHOR_DUPLO, 4),
            "ganhos_semente": dict(zip(GENES_DUPLO, PD_NAIVO)),
            "pd_naivo_ganhos": list(PD_NAIVO),
            "pd_evoluido_ganhos": list(PD_EVOLUIDO_DUPLO),
            "pd_naivo_custo": round(CUSTO_SEMENTE_DUPLO, 4),
            "pd_evoluido_custo": round(CUSTO_MELHOR_DUPLO, 4),
            "ganhos_melhor": dict(zip(GENES_DUPLO, PD_EVOLUIDO_DUPLO)),
            "lqr_ganhos": vetor_lqr,
            "lqr_custo": round(avaliar_duplo(vetor_lqr), 4),
            "rede_neural_custo": round(custo_rede_neural_duplo(), 4),
            "rede_neural_treino": "Double-DQN · replay 20k · sem rótulos nem especialista",
        },
    }
    return _TREINO_CACHE


class HandlerApi(BaseHTTPRequestHandler):
    """Rotas da API; a simulação comparativa vive no atributo de classe."""

    comparativo: ComparativoDuplo

    def _json(self, codigo, dados):
        corpo = json.dumps(dados).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        if self.path == "/api/duplo/estado":
            self._json(200, self.comparativo.estado_json())
        elif self.path == "/api/treino":
            self._json(200, treino_json())
        else:
            self._json(404, {"erro": "rota desconhecida"})

    def do_POST(self):
        comprimento = int(self.headers.get("Content-Length") or 0)
        try:
            corpo = json.loads(self.rfile.read(comprimento) or b"{}")
        except json.JSONDecodeError as erro:
            self._json(400, {"erro": f"JSON inválido: {erro}"})
            return
        if self.path == "/api/duplo/perturbacao":
            try:
                self.comparativo.perturbar(corpo.get("impulso"))
                self._json(200, {"ok": True})
            except (ValueError, TypeError) as erro:
                self._json(400, {"erro": str(erro)})
        elif self.path == "/api/duplo/reiniciar":
            self.comparativo.reiniciar()
            self._json(200, {"ok": True})
        else:
            self._json(404, {"erro": "rota desconhecida"})

    def log_message(self, formato, *args):
        print(f"[api] {formato % args}")


def laco_tempo_real(passo, dt, extras_maximos=5):
    """Repete `passo()` no ritmo do relógio de parede, com recuperação de atraso.

    Mesmo esquema para TODAS as simulações ao vivo (antes só o comparativo duplo
    tinha recuperação e o laço 1D acumulava drift): mantém um deadline e, se o
    passo custar mais que `dt`, dá passos extras limitados para `t` alcançar o
    tempo real. Exceção numérica NÃO mata a thread (o serviço segue do estado
    atual e o erro fica registrado — antes a simulação congelava em silêncio).
    """
    proximo = time.monotonic()
    while True:
        try:
            passo()
        except Exception as erro:  # thread de serviço: registra e segue, nunca morre calado
            print(f"[api] passo falhou (simulacao segue do estado atual): {erro!r}")
            proximo = time.monotonic() + dt
            time.sleep(dt)
            continue
        proximo += dt
        atraso = time.monotonic() - proximo
        extras = min(int(atraso / dt) + 1, extras_maximos) if atraso > 0.0 else 0
        for _ in range(extras):
            try:
                passo()
            except Exception as erro:  # idem: abandona o lote extra deste ciclo
                print(f"[api] passo extra falhou: {erro!r}")
                break
        proximo += extras * dt
        agora = time.monotonic()
        if proximo <= agora:
            proximo = agora + dt
        time.sleep(max(0.002, proximo - agora))


def main():
    comparativo = ComparativoDuplo()
    HandlerApi.comparativo = comparativo

    threading.Thread(target=laco_tempo_real, args=(comparativo.passo, DT_DUPLO), daemon=True).start()
    print(f"API ao vivo em http://127.0.0.1:{PORTA} (duplo: REDE_NEURAL · LQR · PD_EVOLUTIVO · SEM_CONTROLE, dt {DT_DUPLO}s)")
    ThreadingHTTPServer(("127.0.0.1", PORTA), HandlerApi).serve_forever()


if __name__ == "__main__":
    main()
