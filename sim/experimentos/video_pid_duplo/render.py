"""Renderiza um FRAME do vídeo vertical 1080×1920: 4 painéis 2×2 + curvas θ1(t).

Convenção do desenho é a MESMA da visão web (`web/src/app/desenho/duplo.ts`):
θ1 e θ2 são ABSOLUTOS a partir do eixo vertical, a haste 2 nasce na junta da
haste 1. O backend Agg é ativado por `MPLBACKEND` no `gerar.py`.
"""

import matplotlib.pyplot as plt
import numpy as np

COMPRIMENTO = 0.42
MEIA_LARGURA_CARRINHO = 0.09
ALTURA_CARRINHO = 0.10
REGUA = 1.0
FIGSIZE = (10.8, 19.2)
DPI = 100
FUNDOS = "#0f1220"
TINTA = "#e8eaf6"
DT_VIDEO = 0.02
TITULO = "PID no PÊNDULO DUPLO"
SUBTITULO = "mesma física · mesmo chute · 4 cérebros"


def _pontos_hastes(estado):
    x, _, th1, _, th2, _ = (float(v) for v in estado)
    j0 = (x, 0.0)
    j1 = (x + COMPRIMENTO * np.sin(th1), COMPRIMENTO * np.cos(th1))
    j2 = (j1[0] + COMPRIMENTO * np.sin(th2), j1[1] + COMPRIMENTO * np.cos(th2))
    return j0, j1, j2


def _desenhar_hastes(ax, estado, cor):
    j0, j1, j2 = _pontos_hastes(estado)
    ax.plot([j0[0], j1[0]], [j0[1], j1[1]], lw=4, color=cor, solid_capstyle="round")
    ax.plot([j1[0], j2[0]], [j1[1], j2[1]], lw=3, color=cor, alpha=0.85)
    ax.scatter([j0[0], j1[0], j2[0]], [j0[1], j1[1], j2[1]], s=[90, 50, 50], color=TINTA, zorder=5)
    carrinho = plt.Rectangle(
        (j0[0] - MEIA_LARGURA_CARRINHO, -ALTURA_CARRINHO),
        2 * MEIA_LARGURA_CARRINHO,
        ALTURA_CARRINHO,
        color=TINTA,
    )
    ax.add_patch(carrinho)
    ax.plot([-1.0, 1.0], [-ALTURA_CARRINHO, -ALTURA_CARRINHO], lw=2, color="#4a5178")


def _desenhar_painel(ax, painel):
    ax.set_facecolor("#171b2e")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.25, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    for borda in ax.spines.values():
        borda.set_color(painel["cor"])
        borda.set_linewidth(2.5)
    _desenhar_hastes(ax, painel["estado"], painel["cor"])
    ax.set_title(painel["nome"], fontsize=30, color=painel["cor"], fontweight="bold", pad=8)
    ax.text(0.0, -0.19, painel["legenda"], fontsize=11, color="#9aa3c7", ha="center")
    if painel["caiu"]:
        ax.text(0.0, 0.45, "CAIU", fontsize=44, color="#ff5252", ha="center", fontweight="bold", alpha=0.9)


def _regua_e_impulso(ax, t_sim, t_impulso):
    ax.axhline(REGUA, ls="--", lw=1, color="#5a6290")
    ax.axhline(-REGUA, ls="--", lw=1, color="#5a6290")
    if t_impulso is not None and t_sim >= t_impulso:
        ax.axvline(t_impulso, lw=2, color="#ffd54f")
        ax.text(t_impulso + 0.15, 0.9, "IMPULSO", fontsize=13, color="#ffd54f")


def _desenhar_curvas(ax, paineis, t_sim, t_impulso):
    ax.set_facecolor("#171b2e")
    for painel in paineis:
        th1 = painel["trajetoria_theta1"]
        cortado = th1[: max(1, int(round(t_sim / DT_VIDEO)))]
        ax.plot(np.arange(len(cortado)) * DT_VIDEO, cortado, lw=2.5, color=painel["cor"])
    _regua_e_impulso(ax, t_sim, t_impulso)
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xticks([])
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.tick_params(colors="#9aa3c7", labelsize=12)
    ax.set_title("θ1 (rad) — régua de queda ±1", fontsize=16, color=TINTA, pad=6)
    for borda in ax.spines.values():
        borda.set_color("#3a4270")


def _chrome(fig, cena, t_sim, total):
    fig.patch.set_facecolor(FUNDOS)
    fig.text(0.5, 0.965, TITULO, fontsize=34, color=TINTA, ha="center", fontweight="bold")
    fig.text(0.5, 0.938, SUBTITULO, fontsize=16, color="#9aa3c7", ha="center")
    fig.text(0.5, 0.045, cena["legenda"], fontsize=17, color="#c3cae6", ha="center")
    cheio = int(38 * min(1.0, t_sim / max(total, 1e-9)))
    fig.text(0.5, 0.022, "█" * cheio + "░" * (38 - cheio), fontsize=13, color="#5a6290", ha="center")


def frame(caminho, paineis, cena, contexto):
    """Salva um frame: um painel por controlador + curvas θ1 + chrome do vídeo.

    `contexto` = {t_sim, total, t_impulso}."""
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    _chrome(fig, cena, contexto["t_sim"], contexto["total"])
    posicoes = [(0.05, 0.665), (0.53, 0.665), (0.05, 0.385), (0.53, 0.385)]
    for painel, pos in zip(paineis, posicoes):
        ax = fig.add_axes([pos[0], pos[1], 0.42, 0.21])
        _desenhar_painel(ax, painel)
    ax_curvas = fig.add_axes([0.07, 0.08, 0.86, 0.24])
    _desenhar_curvas(ax_curvas, paineis, contexto["t_sim"], contexto["t_impulso"])
    fig.savefig(caminho, facecolor=FUNDOS)
    plt.close(fig)

