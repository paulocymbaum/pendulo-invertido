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
import math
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

# Ganhos DIDÁTICOS do pêndulo único com TORQUE NA BASE (pêndulo rotacional de
# sala de aula): cada família mostra o comportamento clássico dos livros
# (P oscila sem amortecer, PI corrige devagar com overshoot, PD amortecido,
# PID o melhor dos dois). u = −(kp·θ + ki·∫θ + kd·θ̇).
GANHOS_APRENDER = {
    "P": {"kp": 30.0, "ki": 0.0, "kd": 0.0},
    "PI": {"kp": 30.0, "ki": 2.0, "kd": 0.0},
    "PD": {"kp": 30.0, "ki": 0.0, "kd": 9.0},
    "PID": {"kp": 30.0, "ki": 12.0, "kd": 9.0},
}
INTEGRAL_MAX = 40.0  # anti-windup didático: soma dos erros nunca passa disso
PERTURB_APRENDER = 0.6  # rad/s — chute didático leve (P/PI oscilam com pouco)

# Pêndulo rotacional invertido (didático): θ̈ = (g/L)·sen(θ) + u/(m·L²) − b·θ̇
GRAVIDADE = 9.81  # m/s²
COMPRIMENTO = 1.0  # m (haste até a massa)
MASSA = 1.0  # kg na ponta da haste
AMORTECIMENTO = 0.15  # N·m·s (atrito viscoso da articulação)
TORQUE_MAX = 8.0  # N·m (saturação do atuador didático)
DT_APRENDER = 0.01  # s (passo fino: pêndulo gira rápido)


def _aceleracao_aprender(theta, omega, torque):
    """Aceleração angular do pêndulo invertido rotacional (física didática da tela)."""
    return (GRAVIDADE / COMPRIMENTO) * math.sin(theta) + torque / (MASSA * COMPRIMENTO**2) - AMORTECIMENTO * omega


def _passo_aprender(theta, omega, torque, dt=DT_APRENDER):
    """Um passo RK4 do pêndulo rotacional; devolve (theta, omega)."""
    k1_t = omega
    k1_w = _aceleracao_aprender(theta, omega, torque)
    k2_t = omega + dt * k1_w / 2
    k2_w = _aceleracao_aprender(theta + dt * k1_t / 2, omega + dt * k1_w / 2, torque)
    k3_t = omega + dt * k2_w / 2
    k3_w = _aceleracao_aprender(theta + dt * k2_t / 2, omega + dt * k2_w / 2, torque)
    k4_t = omega + dt * k3_w
    k4_w = _aceleracao_aprender(theta + dt * k3_t, omega + dt * k3_w, torque)
    return theta + dt * (k1_t + 2 * k2_t + 2 * k3_t + k4_t) / 6, omega + dt * (k1_w + 2 * k2_w + 2 * k3_w + k4_w) / 6


class SimulacaoAprendizado:
    """Pêndulo invertido ÚNICO ao vivo para ENSINO: política P, PI, PD ou PID pura.

    torque = −(kp·θ + ki·∫θ·dt + kd·θ̇) — cada termo isolado é devolvido no
    snapshot para a tela decompor visualmente o que o controlador "olha"
    (presente, passado acumulado, tendência futura).
    """

    THETA0 = 0.30  # rad — inclinação inicial visível (≈17°)

    def __init__(self):
        self.lock = threading.RLock()  # reentrante: trocar_politica → reiniciar (mesmo lock)
        self.politica = "PID"
        self.ganhos = dict(GANHOS_APRENDER["PID"])
        self.reiniciar()

    def trocar_politica(self, nome):
        """Troca a família de controle (P/PI/PD/PID) e recomeça o episódio."""
        if nome not in GANHOS_APRENDER:
            raise ValueError(f"política desconhecida: {nome!r} (use P, PI, PD ou PID)")
        with self.lock:
            self.politica = nome
            self.ganhos = dict(GANHOS_APRENDER[nome])
            self.reiniciar()

    def reiniciar(self):
        with self.lock:
            self.t = 0.0
            self.theta = self.THETA0
            self.omega = 0.0
            self.integral = 0.0
            self.torque = 0.0
            self.termos = {"p": 0.0, "i": 0.0, "d": 0.0}

    def perturbar(self, impulso):
        """Empurrão na haste (Δ velocidade angular), saturado em ±PERTURB_APRENDER."""
        with self.lock:
            self.omega += float(np.clip(float(impulso), -PERTURB_APRENDER, PERTURB_APRENDER))

    def passo(self):
        """Um passo RK4 com o controlador P/PI/PD/PID e termos decompostos."""
        with self.lock:
            erro = self.theta  # ângulo atual (presente)
            self.integral = float(np.clip(self.integral + erro * DT_APRENDER, -INTEGRAL_MAX, INTEGRAL_MAX))
            termo_p = -self.ganhos["kp"] * erro
            termo_i = -self.ganhos["ki"] * self.integral
            termo_d = -self.ganhos["kd"] * self.omega
            self.termos = {"p": termo_p, "i": termo_i, "d": termo_d}
            self.torque = float(np.clip(termo_p + termo_i + termo_d, -TORQUE_MAX, TORQUE_MAX))
            self.theta, self.omega = _passo_aprender(self.theta, self.omega, self.torque)
            self.t += DT_APRENDER

    def estado_json(self):
        with self.lock:
            return {
                "esquema": "aprendizado_1eixo",
                "versao": 1,
                "t": round(self.t, 3),
                "politica": self.politica,
                "ganhos": dict(self.ganhos),
                "theta": round(self.theta, 4),
                "omega": round(self.omega, 4),
                "torque": round(self.torque, 3),
                "termos": {chave: round(valor, 3) for chave, valor in self.termos.items()},
            }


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
    """Rotas da API; as simulações vivem nos atributos de classe."""

    comparativo: ComparativoDuplo
    aprendizado: SimulacaoAprendizado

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
        elif self.path == "/api/aprender/estado":
            self._json(200, self.aprendizado.estado_json())
        elif self.path == "/api/treino":
            self._json(200, treino_json())
        else:
            self._json(404, {"erro": "rota desconhecida"})

    def _post(self, path, corpo):
        """Executa o comando POST e devolve (codigo, dados) — ValueError vira 400 claro."""
        try:
            if path == "/api/duplo/perturbacao":
                self.comparativo.perturbar(corpo.get("impulso"))
                return 200, {"ok": True}
            if path == "/api/duplo/reiniciar":
                self.comparativo.reiniciar()
                return 200, {"ok": True}
            if path == "/api/aprender/politica":
                self.aprendizado.trocar_politica(corpo.get("politica"))
                return 200, {"ok": True, "politica": self.aprendizado.politica}
            if path == "/api/aprender/perturbar":
                self.aprendizado.perturbar(corpo.get("impulso"))
                return 200, {"ok": True}
            if path == "/api/aprender/reiniciar":
                self.aprendizado.reiniciar()
                return 200, {"ok": True}
            return 404, {"erro": "rota desconhecida"}
        except (ValueError, TypeError) as erro:
            return 400, {"erro": str(erro)}

    def do_POST(self):
        comprimento = int(self.headers.get("Content-Length") or 0)
        try:
            corpo = json.loads(self.rfile.read(comprimento) or b"{}")
        except json.JSONDecodeError as erro:
            self._json(400, {"erro": f"JSON inválido: {erro}"})
            return
        codigo, dados = self._post(self.path, corpo)
        self._json(codigo, dados)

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
    aprendizado = SimulacaoAprendizado()
    HandlerApi.comparativo = comparativo
    HandlerApi.aprendizado = aprendizado

    threading.Thread(target=laco_tempo_real, args=(comparativo.passo, DT_DUPLO), daemon=True).start()
    threading.Thread(target=laco_tempo_real, args=(aprendizado.passo, DT_APRENDER), daemon=True).start()
    print(f"API ao vivo em http://127.0.0.1:{PORTA} (duplo: REDE_NEURAL · LQR · PD_EVOLUTIVO · SEM_CONTROLE | didático: P·PI·PD·PID)")
    try:
        ThreadingHTTPServer(("127.0.0.1", PORTA), HandlerApi).serve_forever()
    except OSError as erro:
        raise SystemExit(
            f"porta {PORTA} já ocupada — provavelmente um servidor ANTIGO ficou rodando. "
            "Encerre-o (ou reinicie `node dev.mjs`) e tente de novo."
        ) from erro


if __name__ == "__main__":
    main()
