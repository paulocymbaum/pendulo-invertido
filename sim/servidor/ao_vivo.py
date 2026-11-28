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

from controle.lqr_forcado import LqrForcadoPolicy
from controle.politicas import PidPolicy
from fisica.dinamica import DT, limitar_forca, passo_rk4
from fisica.forcado import ALPHA, DT as DT_FORCADO, passo_rk4 as passo_rk4_forcado
from treino.evolucao import MELHOR_EVOLUIDO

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


class SimulacaoForcado:
    """Pêndulo FORCADO (V de 2 hastes, 1 junta) ao vivo: passo() puro e testável."""

    def __init__(self):
        self.lock = threading.Lock()
        self.politica = LqrForcadoPolicy()
        self.reiniciar()

    def reiniciar(self):
        """Volta ao estado inicial perturbado perto da upright (θ pequeno)."""
        with self.lock:
            self.t = 0.0
            self.estado = np.array([0.0, 0.0, 0.12, -0.04])
            self.forca = 0.0

    def perturbar(self, impulso):
        """Impulso de velocidade no carrinho (Δẋ), saturado em ±PERTURB_MAX."""
        with self.lock:
            self.estado[1] += float(np.clip(float(impulso), -PERTURB_MAX, PERTURB_MAX))

    def passo(self):
        """Um passo de integração RK4 com o LQR."""
        with self.lock:
            forca = self.politica.acao(self.estado)
            self.forca = forca
            self.estado = passo_rk4_forcado(self.estado, forca, DT_FORCADO)
            self.t += DT_FORCADO

    def estado_json(self):
        """Snapshot: as DUAS hastes do V (th1 = θ+ALPHA, th2 = θ−ALPHA) — 1 junta."""
        with self.lock:
            th = float(self.estado[2])
            return {
                "esquema": "estado_forcado",
                "versao": 1,
                "t": round(self.t, 3),
                "politica": "LQR_FORCADO",
                "carrinho": {"x": round(float(self.estado[0]), 4)},
                "hastes": {
                    "th1": round(th + ALPHA, 4),
                    "th2": round(th - ALPHA, 4),
                },
                "forca": round(self.forca, 3),
            }


class HandlerApi(BaseHTTPRequestHandler):
    """Rotas da API; as simulações vivem nos atributos de classe."""

    simulacao: SimulacaoAoVivo
    forcado: SimulacaoForcado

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
            self._json(200, self.forcado.estado_json())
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
                self.forcado.perturbar(corpo.get("impulso"))
                self._json(200, {"ok": True})
            except (ValueError, TypeError) as erro:
                self._json(400, {"erro": str(erro)})
        elif self.path == "/api/duplo/reiniciar":
            self.forcado.reiniciar()
            self._json(200, {"ok": True})
        else:
            self._json(404, {"erro": "rota desconhecida"})

    def log_message(self, formato, *args):
        print(f"[api] {formato % args}")


def main():
    simulacao = SimulacaoAoVivo()
    forcado = SimulacaoForcado()
    HandlerApi.simulacao = simulacao
    HandlerApi.forcado = forcado

    def laco_tempo_real():
        while True:
            inicio = time.monotonic()
            simulacao.passo()
            gasto = time.monotonic() - inicio
            time.sleep(max(0.0, DT - gasto))

    def laco_forcado():
        while True:
            inicio = time.monotonic()
            forcado.passo()
            gasto = time.monotonic() - inicio
            time.sleep(max(0.0, DT_FORCADO - gasto))

    threading.Thread(target=laco_tempo_real, daemon=True).start()
    threading.Thread(target=laco_forcado, daemon=True).start()
    print(f"API ao vivo em http://127.0.0.1:{PORTA} (2 eixos + forcado V, dt {DT}s)")
    ThreadingHTTPServer(("127.0.0.1", PORTA), HandlerApi).serve_forever()


if __name__ == "__main__":
    main()
