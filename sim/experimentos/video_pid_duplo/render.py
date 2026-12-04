"""Renderiza um FRAME do vídeo horizontal 1920×1080 (tela de computador).

Dois layouts: "estudo" (3 modelos em linha: LQR · PD_EVOLUTIVO · REDE_NEURAL) e
"classicos" (grade 2×2 da família P·PI·PD·PID) — mais as curvas θ1(t) com a
régua de queda. Convenção do desenho é a MESMA da visão web
(`web/src/app/desenho/duplo.ts`): θ1 e θ2 ABSOLUTOS, haste 2 nasce na junta da
haste 1. O backend Agg é ativado por `MPLBACKEND` no `gerar.py`.
"""

import matplotlib.pyplot as plt
import numpy as np

COMPRIMENTO = 0.42
MEIA_LARGURA_CARRINHO = 0.09
ALTURA_CARRINHO = 0.10
REGUA = 1.0
FIGSIZE = (19.2, 10.8)
DPI = 100
DT_VIDEO = 0.02
FUNDOS = "#0f1220"
TINTA = "#e8eaf6"
TITULO = "Pêndulo DUPLO: LQR (Riccati) · PD evolutivo (GA) · rede neural"
SUBTITULO = "mesma física · mesmo chute · comparação honesta no cenário real"
POSICOES = {
    "estudo": [(0.02, 0.40), (0.345, 0.40), (0.67, 0.40)],
    "classicos": [(0.05, 0.555), (0.515, 0.555), (0.05, 0.255), (0.515, 0.255)],
}
TAMANHO_PAINEL = {"estudo": (0.31, 0.34), "classicos": (0.43, 0.26)}
EIXO_CURVAS = {"estudo": [0.05, 0.05, 0.90, 0.28], "classicos": [0.06, 0.055, 0.88, 0.16]}
# Cena "resumo": zoom da curva θ1(t) no chute/recuperação e a tabela surge ao lado.
ZOOM_SEGUNDOS = 2.0
TABELA_EM_SEGUNDOS = 2.2
TABELA_FADE = 0.6
RECT_CURVA_RESUMO = [0.05, 0.14, 0.50, 0.70]
RECT_TABELA_RESUMO = [0.60, 0.14, 0.36, 0.70]
JANELA_ZOOM = (2.0, 6.0)  # segundos antes/depois do último impulso no zoom final


def _pontos_hastes(estado):
    """Pêndulo com o carrinho SEMPRE no centro (câmera segue): a posição absoluta
    vai como texto no painel — sem isso, os caídos (P/PI) voam do quadro e o
    painel fica vazio por dezenas de segundos."""
    _, _, th1, _, th2, _ = (float(v) for v in estado)
    j0 = (0.0, 0.0)
    j1 = (COMPRIMENTO * np.sin(th1), COMPRIMENTO * np.cos(th1))
    j2 = (j1[0] + COMPRIMENTO * np.sin(th2), j1[1] + COMPRIMENTO * np.cos(th2))
    return j0, j1, j2


def _desenhar_trilho(ax, x_abs):
    """Trilho com marcas deslocando por −x_abs: dá a sensação de movimento."""
    y = -ALTURA_CARRINHO
    ax.plot([-1.0, 1.0], [y, y], lw=2, color="#4a5178")
    passo = 0.25
    base = np.floor(x_abs / passo) * passo
    for k in range(-6, 7):
        marca = base + k * passo - x_abs
        if -1.0 <= marca <= 1.0:
            ax.plot([marca, marca], [y, y - 0.06], lw=1.5, color="#5a6290")


def _desenhar_hastes(ax, estado, cor, x_abs):
    j0, j1, j2 = _pontos_hastes(estado)
    _desenhar_trilho(ax, x_abs)
    ax.plot([j0[0], j1[0]], [j0[1], j1[1]], lw=4, color=cor, solid_capstyle="round")
    ax.plot([j1[0], j2[0]], [j1[1], j2[1]], lw=3, color=cor, alpha=0.85)
    ax.scatter([j0[0], j1[0], j2[0]], [j0[1], j1[1], j2[1]], s=[110, 60, 60], color=TINTA, zorder=5)
    carrinho = plt.Rectangle(
        (j0[0] - MEIA_LARGURA_CARRINHO, -ALTURA_CARRINHO),
        2 * MEIA_LARGURA_CARRINHO,
        ALTURA_CARRINHO,
        color=TINTA,
    )
    ax.add_patch(carrinho)


def _texto_posicao(x_abs):
    if abs(x_abs) >= 1000.0:
        return f"x = {x_abs / 1000.0:.1f} km"
    return f"x = {x_abs:.2f} m"


def _desenhar_painel(ax, painel):
    ax.set_facecolor("#171b2e")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.25, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    for borda in ax.spines.values():
        borda.set_color(painel["cor"])
        borda.set_linewidth(2.5)
    _desenhar_hastes(ax, painel["estado"], painel["cor"], painel["x_abs"])
    ax.set_title(painel["nome"], fontsize=24, color=painel["cor"], fontweight="bold", pad=6)
    ax.text(0.0, -0.19, painel["legenda"], fontsize=12, color="#9aa3c7", ha="center")
    ax.text(0.94, 0.95, _texto_posicao(painel["x_abs"]), fontsize=11, color="#9aa3c7", ha="right")
    if painel["caiu"]:
        ax.text(0.0, 0.45, "CAIU", fontsize=40, color="#ff5252", ha="center", fontweight="bold", alpha=0.9)


def _regua_e_impulso(ax, t_sim, impulsos):
    ax.axhline(REGUA, ls="--", lw=1, color="#5a6290")
    ax.axhline(-REGUA, ls="--", lw=1, color="#5a6290")
    for t_impulso in impulsos:
        if t_sim >= t_impulso:
            ax.axvline(t_impulso, lw=2, color="#ffd54f")
            ax.text(t_impulso + 0.15, 0.85, "IMPULSO", fontsize=14, color="#ffd54f")


def _tracar_curvas(ax, paineis, t_sim):
    """Curvas θ1(t) cortadas no instante atual (consumida pelos 2 layouts de curva)."""
    ax.set_facecolor("#171b2e")
    for painel in paineis:
        th1 = painel["trajetoria_theta1"]
        cortado = th1[: max(1, int(round(t_sim / DT_VIDEO)))]
        ax.plot(np.arange(len(cortado)) * DT_VIDEO, cortado, lw=2.8, color=painel["cor"])


def _desenhar_curvas(ax, paineis, t_sim, t_impulso, total=80.0):
    _tracar_curvas(ax, paineis, t_sim)
    _regua_e_impulso(ax, t_sim, t_impulso)
    ax.set_xlim(0.0, max(80.0, float(total)))
    ax.set_ylim(-1.25, 1.25)
    ax.set_xticks([])
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.tick_params(colors="#9aa3c7", labelsize=12)
    ax.set_title("θ1 (rad) por política — régua de queda ±1", fontsize=17, color=TINTA, pad=6)
    for borda in ax.spines.values():
        borda.set_color("#3a4270")


def _suavizar(p):
    """Smoothstep: easing do zoom (0→1) sem solavanco no primeiro/último frame."""
    p = min(1.0, max(0.0, p))
    return p * p * (3.0 - 2.0 * p)


def _cabecalho_tabela(ax, alpha):
    """Título e linha de colunas da tabela de resultados."""
    ax.text(0.5, 0.97, "Resultados na régua honesta", fontsize=21, color=TINTA, ha="center", weight="bold", alpha=alpha)
    ax.text(0.02, 0.88, "modelo", fontsize=13, color="#9aa3c7", alpha=alpha)
    ax.text(0.98, 0.88, "custo", fontsize=13, color="#9aa3c7", ha="right", alpha=alpha)
    ax.plot([0.02, 0.98], [0.85, 0.85], lw=1.5, color="#3a4270", alpha=alpha)


def _linha_tabela(ax, linha, y, alpha):
    """Uma linha da tabela: modelo (na cor), treino e custo alinhado à direita."""
    peso = "bold" if linha.get("destaque") else "normal"
    ax.text(0.02, y, linha["nome"], fontsize=15, color=linha["cor"], weight=peso, alpha=alpha)
    ax.text(0.34, y, linha["treino"], fontsize=11, color="#9aa3c7", alpha=alpha)
    ax.text(0.98, y, linha["custo"], fontsize=17, color=linha["cor"], ha="right", weight=peso, alpha=alpha)


def _desenhar_tabela(ax, tabela, alpha):
    """Tabela de custos da régua honesta (linhas calculadas ao vivo pelo gerar.py)."""
    ax.set_facecolor("#171b2e")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for borda in ax.spines.values():
        borda.set_color("#3a4270")
    _cabecalho_tabela(ax, alpha)
    linhas = tabela["linhas"]
    for i, linha in enumerate(linhas):
        y = 0.74 - (0.74 - 0.18) * i / max(1, len(linhas) - 1)
        _linha_tabela(ax, linha, y, alpha)
    if tabela.get("rodape"):
        ax.text(0.5, 0.04, tabela["rodape"], fontsize=12, color="#c3cae6", ha="center", alpha=alpha)


def _janela_zoom(contexto, suave):
    """xlim interpolando da visão cheia para a janela do último impulso."""
    total = contexto["total"]
    impulsos = contexto["t_impulso"]
    t_imp = impulsos[-1] if impulsos else total
    x0 = max(0.0, t_imp - JANELA_ZOOM[0])
    x1 = min(total, t_imp + JANELA_ZOOM[1])
    return 0.0 + x0 * suave, total + (x1 - total) * suave


def _eixo_zoom_curva(fig, paineis, contexto, suave):
    """Eixo da curva θ1(t) com retângulo e limites interpolados pelo zoom."""
    rect = [a + (b - a) * suave for a, b in zip(EIXO_CURVAS["estudo"], RECT_CURVA_RESUMO)]
    ax = fig.add_axes(rect)
    _tracar_curvas(ax, paineis, contexto["t_sim"])
    ax.set_xlim(*_janela_zoom(contexto, suave))
    ax.set_ylim(-1.25, 1.25)
    ax.set_xticks([])
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.tick_params(colors="#9aa3c7", labelsize=12)
    ax.set_title("θ1 (rad) — zoom no chute e na recuperação", fontsize=17, color=TINTA, pad=6)
    for borda in ax.spines.values():
        borda.set_color("#3a4270")
    return ax


def _desenhar_resumo(fig, paineis, contexto):
    """Cena final: a curva θ1(t) dá zoom no chute/recuperação e a tabela surge ao lado."""
    suave = _suavizar(contexto["t_cena"] / ZOOM_SEGUNDOS)
    _eixo_zoom_curva(fig, paineis, contexto, suave)
    alpha = min(1.0, max(0.0, (contexto["t_cena"] - TABELA_EM_SEGUNDOS) / TABELA_FADE))
    if alpha > 0.0:
        ax_tabela = fig.add_axes(RECT_TABELA_RESUMO)
        _desenhar_tabela(ax_tabela, contexto["tabela"], alpha)


def _chrome(fig, cena, t_sim, total):
    fig.patch.set_facecolor(FUNDOS)
    fig.text(0.5, 0.955, TITULO, fontsize=30, color=TINTA, ha="center", fontweight="bold")
    fig.text(0.5, 0.912, SUBTITULO, fontsize=15, color="#9aa3c7", ha="center")
    fig.text(0.5, 0.032, cena["legenda"], fontsize=16, color="#c3cae6", ha="center")
    cheio = int(64 * min(1.0, t_sim / max(total, 1e-9)))
    fig.text(0.5, 0.012, "█" * cheio + "░" * (64 - cheio), fontsize=11, color="#5a6290", ha="center")


def frame(caminho, paineis, cena, contexto):
    """Salva um frame no layout da cena ("estudo" 3 painéis | "classicos" 2×2).

    `contexto` = {t_sim, total, t_impulso}."""
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    _chrome(fig, cena, contexto["t_sim"], contexto["total"])
    if cena["layout"] == "resumo":
        _desenhar_resumo(fig, paineis, contexto)
        fig.savefig(caminho, facecolor=FUNDOS)
        plt.close(fig)
        return
    posicoes = POSICOES[cena["layout"]]
    largura, altura = TAMANHO_PAINEL[cena["layout"]]
    for painel, pos in zip(paineis, posicoes):
        ax = fig.add_axes([pos[0], pos[1], largura, altura])
        _desenhar_painel(ax, painel)
    ax_curvas = fig.add_axes(EIXO_CURVAS[cena["layout"]])
    _desenhar_curvas(ax_curvas, paineis, contexto["t_sim"], contexto["t_impulso"])
    fig.savefig(caminho, facecolor=FUNDOS)
    plt.close(fig)
