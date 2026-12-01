"""Gera o vídeo de divulgação (vertical 1080×1920, voice-over pt-BR).

Pipeline: simula P·PI·PD·PID no duplo (física real do estudo, mesmo impulso para
todos) → voz neural por cena (`edge-tts`, sem credencial) → um PNG por frame
(matplotlib, backend Agg via MPLBACKEND) → segmentos + concat via ffmpeg.

Uso (fora do venv do projeto — precisa de matplotlib/edge-tts, ver roteiro do vídeo):
  python -m experimentos.video_pid_duplo.gerar --saida /tmp/video_pid
Flags: --sem-voz (teste rápido de render), --fps 25.
O impulso do mouse entra no início da ÚLTIMA cena (o "chutão" do roteiro).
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

from experimentos.video_pid_duplo import politicas, render, roteiro
from fisica.duplo import DT, passo_rk4

VOZ = "pt-BR-AntonioNeural"
FPS = 25
GAP_CENA = 0.7
IMPULSO = 2.0
PALETA = ["#e74c3c", "#e67e22", "#3498db", "#2ecc71"]
NOMES = ["P", "PI", "PD", "PID"]
LEGENDAS = {
    "P": "proporcional — sem freio",
    "PI": "proporcional + integral",
    "PD": "proporcional + derivativo",
    "PID": "completo: P + I + D",
}


def _rodar(comando):
    resultado = subprocess.run(comando, capture_output=True, text=True)
    if resultado.returncode != 0:
        raise RuntimeError(f"comando falhou: {' '.join(comando)}\n{resultado.stderr[-500:]}")


def gerar_voz(indice, texto, pasta):
    destino = pasta / f"voz_{indice}.mp3"
    _rodar(
        [
            sys.executable,
            "-m",
            "edge_tts",
            "--voice",
            VOZ,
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


def simular(total):
    """Roda os 4 controladores no duplo; devolve (estados, θ1 por política, passo do impulso)."""
    controladores = politicas.quarteto()
    estados = [np.array([0.0, 0.0, 0.12, -0.04, -0.08, 0.0]) for _ in controladores]
    passos_total = int(total / DT) + 1
    passo_impulso = int(passos_total * 0.82)
    trilhas_estado = [[] for _ in controladores]
    trilhas_theta1 = [[] for _ in controladores]
    for passo in range(passos_total):
        if passo == passo_impulso:
            for estado in estados:
                estado[1] += IMPULSO
        for indice, controlador in enumerate(controladores):
            forca = controlador.acao(estados[indice])
            estados[indice] = passo_rk4(estados[indice], forca, DT)
            trilhas_estado[indice].append(estados[indice].copy())
            trilhas_theta1[indice].append(float(estados[indice][2]))
    return trilhas_estado, trilhas_theta1, passo_impulso


def montar_paineis(trilhas_estado, trilhas_theta1, passos_frame):
    """Snapshot dos 4 painéis no passo dado (estado, cor, legenda, caiu, curva θ1)."""
    paineis = []
    for indice, nome in enumerate(NOMES):
        passo = min(passos_frame, len(trilhas_estado[indice]) - 1)
        estado = trilhas_estado[indice][passo]
        paineis.append(
            {
                "nome": nome,
                "cor": PALETA[indice],
                "legenda": LEGENDAS[nome],
                "estado": estado,
                "caiu": abs(float(estado[2])) > 1.0 or abs(float(estado[4])) > 1.0,
                "trajetoria_theta1": np.array(trilhas_theta1[indice]),
            }
        )
    return paineis


def renderizar(pasta, duracoes, trilhas_estado, trilhas_theta1, passo_impulso):
    """Um PNG por frame (numeração global); cada cena consome a sua duração."""
    inicio_cena = 0.0
    numero_frame = 0
    for indice, duracao in enumerate(duracoes):
        for _ in range(int(round(duracao * FPS))):
            t_sim = inicio_cena + numero_frame / FPS
            paineis = montar_paineis(trilhas_estado, trilhas_theta1, int(t_sim / DT))
            contexto = {"t_sim": t_sim, "total": sum(duracoes), "t_impulso": passo_impulso * DT}
            render.frame(pasta / f"frame_{numero_frame:05d}.png", paineis, roteiro.CENAS[indice], contexto)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", default="/tmp/video_pid")
    parser.add_argument("--sem-voz", action="store_true", help="teste rápido: 4 s por cena, sem áudio")
    argumentos = parser.parse_args()
    pasta = Path(argumentos.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    duracoes = duracoes_cenas(pasta, argumentos.sem_voz)
    total = sum(duracoes)
    print(f"cenas: {[round(d, 2) for d in duracoes]} | total {total:.1f}s")
    trilhas_estado, trilhas_theta1, passo_impulso = simular(total)
    total_frames = renderizar(pasta, duracoes, trilhas_estado, trilhas_theta1, passo_impulso)
    print(f"frames: {total_frames}")
    if not argumentos.sem_voz:
        final = montar_video(pasta, duracoes)
        meta = {"duracoes": duracoes, "fps": FPS, "impulso_s": passo_impulso * DT}
        (pasta / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print("vídeo:", final)
    print("ok")


if __name__ == "__main__":
    main()
