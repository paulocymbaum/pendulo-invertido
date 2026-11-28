"""Pendulo invertido de DOIS eixos ao vivo: API local (http.server, stdlib only).

Modelo: dois eixos DESACOPLADOS (aproximacao de pequenos angulos) — cada eixo e
um cart-pole 1D ja validado em `fisica.dinamica`, com politica PID propria.
O FRONTEND nunca integra dinamica (regra `webSemFisica`): envia comandos de
perturbacao e renderiza os estados recebidos daqui.

Endpoints:
  GET  /api/estado     -> snapshot {t, eixos:{x:{x,theta,forca}, y:{...}}}
  POST /api/perturbacao-> {"eixo": "x"|"y", "impulso": ±2.0}  (Delta v no carrinho)
  POST /api/reiniciar  -> volta ao estado inicial perturbado
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from controle.lqr_duplo import LqrDuploPolicy, SemControleDuplo, ganhos_lqr
from controle.politicas import PidPolicy
from fisica.dinamica import DT, limitar_forca, passo_rk4
from fisica.duplo import DT as DT_DUPLO, passo_rk4 as passo_rk4_duplo
from treino.evolucao import (
    CUSTO_MELHOR_PID,
    CUSTO_SEMENTE_PID,
    HISTORICO_CANONICO_PID,
    MELHOR_EVOLUIDO,
    SEMENTE_CANONICA,
)
from treino.evolucao_duplo import (
    CUSTO_MELHOR_DUPLO,
    CUSTO_SEMENTE_DUPLO,
    GENES_DUPLO,
    PD_EVOLUIDO_DUPLO,
    PD_NAIVO,
    TREINO_HISTORICO_DUPLO,
    avaliar_duplo,
)

PORTA = 8765
PERTURB_MAX = 2.0  # m/s, saturacao do impulso por comando (poka-yoke)


class SimulacaoAoVivo:
    """Estado dos dois eixos + politica por eixo. passo() e puro e testavel
    (a thread de tempo real só repete passo() no ritmo da parede).
    Politica: ganhos EVOLUIDOS do estudo (mais robustos a perturbacao forte)."""

    def __init__(self, ganhos=None):
        self.lock = threading.Lock()
        self.politicas = {"x": PidPolicy(**(ganhos or MELHOR_EVOLUIDO)), "y": PidPolicy(**(ganhos or MELHOR_EVOLUIDO))}
        self.reiniciar()

    def reiniciar(self):
        """Volta ao estado inicial perturbado (queda leve em ambos os eixos)."""
        with self.lock:
            self.t = 0.0
            self.eixos = {
                "x": np.array([0.0, 0.0, 0.15, 0.0]),
                "y": np.array([0.0, 0.0, -0.10, 0.0]),
            }
            self.forcas = {"x": 0.0, "y": 0.0}
            for politica in self.politicas.values():
                politica.reset()

    def perturbar(self, eixo, impulso):
        """Impulso de velocidade no carrinho do eixo (Delta v), saturado em +/-PERTURB_MAX."""
        if eixo not in self.eixos:
            raise ValueError(f"eixo inválido: {eixo!r} (use 'x' ou 'y')")
        with self.lock:
            self.eixos[eixo][1] += float(np.clip(float(impulso), -PERTURB_MAX, PERTURB_MAX))

    def passo(self):
        """Um passo de integracao dos dois eixos (RK4, politicas puras)."""
        with self.lock:
            for nome, estado in self.eixos.items():
                forca = limitar_forca(self.politicas[nome].acao(estado))
                self.forcas[nome] = forca
                self.eixos[nome] = passo_rk4(estado, forca, DT)
            self.t += DT

    def estado_json(self):
        """Snapshot do estado no formato consumido pelo frontend."""
        with self.lock:
            eixos = {}
            for nome, estado in self.eixos.items():
                eixos[nome] = {
                    "x": round(float(estado[0]), 4),
                    "theta": round(float(estado[2]), 4),
                    "forca": round(self.forcas[nome], 3),
                }
            return {"esquema": "estado_ao_vivo", "versao": 1, "t": round(self.t, 3), "politica": "PID_EVOLUTIVO", "eixos": eixos}


class ComparativoDuplo:
    """TRÊS episódios do duplo em paralelo (LQR, PD_EVOLUTIVO, SEM_CONTROLE)
    com perturbações COMPARTILHADAS — comparação justa, mesmo relógio."""

    ESTADO_INICIAL = [0.0, 0.0, 0.12, -0.04, -0.08, 0.0]

    def __init__(self):
        self.lock = threading.Lock()
        self.episodios = [
            ("LQR", LqrDuploPolicy()),
            ("PD_EVOLUTIVO", LqrDuploPolicy(ganhos_k=np.array(PD_EVOLUIDO_DUPLO))),
            ("SEM_CONTROLE", SemControleDuplo()),
        ]
        self.reiniciar()

    def reiniciar(self):
        """Reinicia os TRÊS episódios na MESMA condição inicial (justo)."""
        with self.lock:
            self.t = 0.0
            for _, politica in self.episodios:
                politica.reset()
            self.estados = [np.array(self.ESTADO_INICIAL) for _ in self.episodios]
            self.forcas = [0.0 for _ in self.episodios]

    def perturbar(self, impulso):
        """Aplica o MESMO impulso nos TRÊS episódios (comparação justa)."""
        with self.lock:
            for estado in self.estados:
                estado[1] += float(np.clip(float(impulso), -PERTURB_MAX, PERTURB_MAX))

    def passo(self):
        """Um passo RK4 dos três episódios (mesma ordem, mesmo t)."""
        with self.lock:
            for i, (_, politica) in enumerate(self.episodios):
                forca = politica.acao(self.estados[i])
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
    """Payload de TREINAMENTO para a visão comparativa: curvas do GA e ganhos.

    PID (1 eixo): histórico canônico (18 gerações, semente canônica → melhor evoluído).
    DUPLO: histórico combinado dos 2 estágios (semente com sinal invertido → melhor) +
    ganhos de referência (LQR) para a tabela de diferenças.
    """
    vetor_lqr = [float(g) for g in np.asarray(ganhos_lqr()).reshape(-1)]
    return {
        "esquema": "treino",
        "versao": 1,
        "pid": {
            "politica": "PID_EVOLUTIVO",
            "treino": "GA sem gradiente · 14 ind · 18 ger · semente canônica",
            "historico": [round(v, 4) for v in HISTORICO_CANONICO_PID],
            "custo_semente": round(CUSTO_SEMENTE_PID, 4),
            "custo_melhor": round(CUSTO_MELHOR_PID, 4),
            "ganhos_semente": dict(SEMENTE_CANONICA),
            "ganhos_melhor": dict(MELHOR_EVOLUIDO),
        },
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
        },
    }


class HandlerApi(BaseHTTPRequestHandler):
    """Rotas da API; as simulações vivem nos atributos de classe."""

    simulacao: SimulacaoAoVivo
    comparativo: ComparativoDuplo

    def _json(self, codigo, dados):
        corpo = json.dumps(dados).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        if self.path == "/api/estado":
            self._json(200, self.simulacao.estado_json())
        elif self.path == "/api/duplo/estado":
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
        if self.path == "/api/perturbacao":
            try:
                self.simulacao.perturbar(corpo.get("eixo"), corpo.get("impulso"))
                self._json(200, {"ok": True})
            except (ValueError, TypeError) as erro:
                self._json(400, {"erro": str(erro)})
        elif self.path == "/api/reiniciar":
            self.simulacao.reiniciar()
            self._json(200, {"ok": True})
        elif self.path == "/api/duplo/perturbacao":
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


def main():
    simulacao = SimulacaoAoVivo()
    comparativo = ComparativoDuplo()
    HandlerApi.simulacao = simulacao
    HandlerApi.comparativo = comparativo

    def laco_tempo_real():
        while True:
            inicio = time.monotonic()
            simulacao.passo()
            gasto = time.monotonic() - inicio
            time.sleep(max(0.0, DT - gasto))

    def laco_comparativo():
        """Relógio de parede COM recuperação: se o passo custar mais que DT_DUPLO
        (3 episódios × RK4 × FD), dá passos extras limitados para o t acompanhar
        o tempo real. Mesmo dt e mesmo RK4 — a física não muda."""
        proximo = time.monotonic()
        while True:
            comparativo.passo()
            proximo += DT_DUPLO
            atraso = time.monotonic() - proximo
            extras = min(int(atraso / DT_DUPLO) + 1, 5) if atraso > 0.0 else 0
            for _ in range(extras):
                comparativo.passo()
            proximo += extras * DT_DUPLO
            agora = time.monotonic()
            if proximo <= agora:
                proximo = agora + DT_DUPLO
            time.sleep(max(0.002, proximo - agora))

    threading.Thread(target=laco_tempo_real, daemon=True).start()
    threading.Thread(target=laco_comparativo, daemon=True).start()
    print(f"API ao vivo em http://127.0.0.1:{PORTA} (2 eixos + 2 hastes duplo, dt {DT}s)")
    ThreadingHTTPServer(("127.0.0.1", PORTA), HandlerApi).serve_forever()


if __name__ == "__main__":
    main()
