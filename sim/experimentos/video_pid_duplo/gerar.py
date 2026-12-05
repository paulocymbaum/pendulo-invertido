"""Gera o vídeo horizontal 1920×1080 (voice-over pt-BR) — versão para computador.

Pipeline: simula TODAS as políticas do vídeo ao mesmo tempo (4 clássicos P·PI·PD·PID
+ LQR · PD_EVOLUTIVO · REDE_NEURAL do estudo — mesma física, mesmo impulso para
todos) → voz neural por cena (`edge-tts`, sem credencial) → um PNG por frame
(matplotlib, backend Agg via MPLBACKEND) → segmentos + concat via ffmpeg.

Uso (fora do venv do projeto — precisa de matplotlib/edge-tts, ver roteiro do vídeo):
  cd sim && MPLBACKEND=Agg python -m experimentos.video_pid_duplo.gerar --saida /tmp/video_pid
Flags: --sem-voz (teste rápido de render). DUAS perturbações do usuário (frações
FRACOES_IMPULSO do vídeo) animam as cenas do estudo inteiras.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from controle.lqr_duplo import LqrDuploPolicy
from experimentos.video_pid_duplo import politicas, render, roteiro
from fisica.duplo import DT, passo_rk4
from treino.evolucao_duplo import PD_EVOLUIDO_DUPLO, avaliar_politica_duplo
from treino.evolucao_rede_duplo import (
    CUSTO_MELHOR_REDE_DUPLO,
    CUSTO_SEMENTE_REDE_DUPLO,
    politica_publicada,
)

VOZ = "pt-BR-AntonioNeural"
VOZ_RATE = "+22%"
FPS = 25
GAP_CENA = 0.5
IMPULSO = 2.0
PALETA = roteiro.CORES
CLASSICOS = ["P", "PI", "PD", "PID"]
ESTUDO = ["LQR · Riccati", "PD_EVOLUTIVO · GA", "REDE_NEURAL · MLP"]
# Dois chutes do usuário: âncoras por CENA (não frações globais — o roteiro de 7
# cenas mudou a duração total e as frações antigas (0.48, 0.82) jogavam o chute 1
# na cena do GA e o chute 2 DENTRO da cena resumo, onde não há painéis). Alvo:
# chute 1 no meio da cena LQR (~34 s) e chute 2 no começo da cena chute (~68.8 s).
FRACOES_IMPULSO = (0.345, 0.698)
LEGENDAS = {
    "P": "proporcional — sem freio",
    "PI": "proporcional + integral",
    "PD": "proporcional + derivativo",
    "PID": "completo: P + I + D",
    "LQR · Riccati": "transformadas: álgebra de matrizes",
    "PD_EVOLUTIVO · GA": "evolutivo: algoritmo genético",
    "REDE_NEURAL · MLP": "rede neural: 257 pesos contínuos",
}


def _rodar(comando):
    resultado = subprocess.run(comando, capture_output=True, text=True)
    if resultado.returncode != 0:
        raise RuntimeError(f"comando falhou: {' '.join(comando)}\n{resultado.stderr[-500:]}")


def _politicas_do_video():
    """Os 7 controladores, na ordem: clássicos primeiro, depois os do estudo."""
    classicos = politicas.quarteto()
    estudo = [
        LqrDuploPolicy(),
        LqrDuploPolicy(ganhos_k=np.array(PD_EVOLUIDO_DUPLO)),
        politica_publicada(),
    ]
    return CLASSICOS + ESTUDO, classicos + estudo


def _tabela_resumo():
    """Linhas da tabela final — custos AO VIVO na régua honesta (determinísticos).

    LQR e PD saem da MESMA `avaliar_politica_duplo` do estudo; a REDE_NEURAL usa
    as constantes canônicas com guard-rail de teste (semente → ES em 2 estágios)."""
    linhas = [
        {
            "nome": "LQR · Riccati",
            "cor": PALETA["LQR · Riccati"],
            "treino": "sem treino — analítico",
            "custo": avaliar_politica_duplo(LqrDuploPolicy()),
            "destaque": False,
        },
        {
            "nome": "PD_EVOLUTIVO · GA",
            "cor": PALETA["PD_EVOLUTIVO · GA"],
            "treino": "GA · 35 gerações",
            "custo": avaliar_politica_duplo(LqrDuploPolicy(ganhos_k=np.array(PD_EVOLUIDO_DUPLO))),
            "destaque": False,
        },
        {
            "nome": "REDE_NEURAL · semente",
            "cor": PALETA["REDE_NEURAL · MLP"],
            "treino": "PD embutido nos pesos",
            "custo": CUSTO_SEMENTE_REDE_DUPLO,
            "destaque": False,
        },
        {
            "nome": "REDE_NEURAL · MLP",
            "cor": PALETA["REDE_NEURAL · MLP"],
            "treino": "ES (1+λ) · 2 estágios · 80 ger.",
            "custo": CUSTO_MELHOR_REDE_DUPLO,
            "destaque": True,
        },
    ]
    razao = CUSTO_SEMENTE_REDE_DUPLO / CUSTO_MELHOR_REDE_DUPLO
    rodape = f"menor é melhor · a rede cai {razao:.1f}× abaixo da própria semente"
    return {"linhas": sorted(linhas, key=lambda linha: linha["custo"]), "rodape": rodape}


def gerar_voz(indice, texto, pasta):
    destino = pasta / f"voz_{indice}.mp3"
    _rodar(
        [
            sys.executable,
            "-m",
            "edge_tts",
            "--voice",
            VOZ,
            "--rate",
            VOZ_RATE,
            "--text",
            texto,
            "--write-media",
            str(destino),
        ]
    )
    return destino


def duracao_audio(caminho):
    consulta = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", str(caminho)],
        capture_output=True,
        text=True,
    )
    return float(consulta.stdout.strip())


def duracoes_cenas(pasta, sem_voz):
    if sem_voz:
        return [4.0] * len(roteiro.CENAS)
    duracoes = []
    for indice, cena in enumerate(roteiro.CENAS):
        mp3 = gerar_voz(indice, cena["voz"], pasta)
        duracoes.append(duracao_audio(mp3) + GAP_CENA)
    return duracoes


def simular(nomes, controladores, total, impulsos_s):
    """Roda TODAS as políticas em paralelo; devolve (trilhas, passos dos impulsos).

    `impulsos_s` = tempos (s) dos chutes do usuário — DUAS perturbações para o
    vídeo (o fluxo real da visão: o usuário chuta a qualquer momento)."""
    estados = [np.array([0.0, 0.0, 0.12, -0.04, -0.08, 0.0]) for _ in controladores]
    passos_total = int(total / DT) + 1
    passos_impulso = [int(t / DT) for t in impulsos_s]
    trilhas_estado = [[] for _ in controladores]
    trilhas_theta1 = [[] for _ in controladores]
    for passo in range(passos_total):
        if passo in passos_impulso:
            for estado in estados:
                estado[1] += IMPULSO
        for indice, controlador in enumerate(controladores):
            forca = controlador.acao(estados[indice])
            estados[indice] = passo_rk4(estados[indice], forca, DT)
            trilhas_estado[indice].append(estados[indice].copy())
            trilhas_theta1[indice].append(float(estados[indice][2]))
    trilhas = dict(zip(nomes, zip(trilhas_estado, trilhas_theta1)))
    return trilhas, passos_impulso


def montar_paineis(cena, trilhas, passos_frame):
    """Snapshot dos painéis DA CENA no passo dado (estado, cor, legenda, caiu, θ1)."""
    paineis = []
    for nome in cena["politicas"]:
        trilha_estado, trilha_theta1 = trilhas[nome]
        passo = min(passos_frame, len(trilha_estado) - 1)
        estado = trilha_estado[passo]
        paineis.append(
            {
                "nome": nome,
                "cor": PALETA[nome],
                "legenda": LEGENDAS[nome],
                "estado": estado,
                "x_abs": float(estado[0]),
                "caiu": abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0,
                "trajetoria_theta1": np.array(trilha_theta1),
            }
        )
    return paineis


def renderizar(pasta, duracoes, trilhas, passos_impulso, tabela):
    """Um PNG por frame (numeração global); cada cena mostra as suas políticas."""
    impulsos_s = [passo * DT for passo in passos_impulso]
    total = sum(duracoes)
    inicio_cena = 0.0
    numero_frame = 0
    for indice, duracao in enumerate(duracoes):
        cena = roteiro.CENAS[indice]
        for local in range(int(round(duracao * FPS))):
            # relógio LOCAL da cena: `numero_frame` é global (nomeia o PNG);
            # somá-lo aqui avançava t_sim ~2× a cada cena e congelava os painéis.
            t_sim = inicio_cena + local / FPS
            paineis = montar_paineis(cena, trilhas, int(t_sim / DT))
            contexto = {
                "t_sim": t_sim,
                "t_cena": t_sim - inicio_cena,
                "total": total,
                "t_impulso": impulsos_s,
                "tabela": tabela,
            }
            render.frame(pasta / f"frame_{numero_frame:05d}.png", paineis, cena, contexto)
            numero_frame += 1
        inicio_cena += duracao
    return numero_frame


def _segmento_cena(pasta, indice, duracao, primeiro_frame):
    """Vídeo+áudio de UMA cena em mp4 (frames da cena + voz com apad)."""
    segmento = pasta / f"cena_{indice}.mp4"
    _rodar(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-start_number",
            str(primeiro_frame),
            "-i",
            str(pasta / "frame_%05d.png"),
            "-i",
            str(pasta / f"voz_{indice}.mp3"),
            "-af",
            "apad",
            "-t",
            f"{duracao:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-r",
            str(FPS),
            str(segmento),
        ]
    )
    return segmento


def montar_video(pasta, duracoes):
    """Segmentos por cena + concat sem recodificação → vídeo final."""
    segmentos = []
    primeiro_frame = 0
    for indice, duracao in enumerate(duracoes):
        segmentos.append(_segmento_cena(pasta, indice, duracao, primeiro_frame))
        primeiro_frame += int(round(duracao * FPS))
    lista = pasta / "lista.txt"
    lista.write_text("".join(f"file '{s.name}'\n" for s in segmentos), encoding="utf-8")
    final = pasta / "video_pid_duplo.mp4"
    _rodar(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lista), "-c", "copy", str(final)])
    return final


def _mostrar_tabela(tabela):
    """Imprime os custos da régua honesta que a tabela final vai exibir."""
    print("tabela final:", {linha["nome"]: round(linha["custo"], 2) for linha in tabela["linhas"]})


def _montar_final(pasta, duracoes, passos_impulso, tabela, nomes):
    """Segmentos por cena + concat + meta.json (com os custos da tabela)."""
    final = montar_video(pasta, duracoes)
    meta = {
        "duracoes": duracoes,
        "fps": FPS,
        "impulso_s": [p * DT for p in passos_impulso],
        "politicas": nomes,
        "tabela": {linha["nome"]: round(linha["custo"], 3) for linha in tabela["linhas"]},
    }
    (pasta / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", default="/tmp/video_pid")
    parser.add_argument("--sem-voz", action="store_true", help="teste rápido: 4 s por cena, sem áudio")
    argumentos = parser.parse_args()
    pasta = Path(argumentos.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    duracoes = duracoes_cenas(pasta, argumentos.sem_voz)
    total = sum(duracoes)
    impulsos_s = [total * fracao for fracao in FRACOES_IMPULSO]
    print(f"cenas: {[round(d, 2) for d in duracoes]} | total {total:.1f}s | impulsos em {[round(t, 1) for t in impulsos_s]}s")
    nomes, controladores = _politicas_do_video()
    trilhas, passos_impulso = simular(nomes, controladores, total, impulsos_s)
    tabela = _tabela_resumo()
    _mostrar_tabela(tabela)
    total_frames = renderizar(pasta, duracoes, trilhas, passos_impulso, tabela)
    print(f"frames: {total_frames}")
    if not argumentos.sem_voz:
        final = _montar_final(pasta, duracoes, passos_impulso, tabela, nomes)
        print("vídeo:", final)
    print("ok")


if __name__ == "__main__":
    main()
