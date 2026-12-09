import json
import re
import unicodedata
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = Path("DadosExel")
OUT_DIR = Path("saida")
UF = "PR"
ANO_PRINCIPAL = 2025
ANO_COMPARACAO = 2024
K_FINAL = 3
SEED = 42

ARQUIVOS = {
    "rend": "tx_rend_municipios_{ano}.xlsx",
    "tdi": "TDI_MUNICIPIOS_{ano}.xlsx",
}

VARIAVEIS = {
    "reprov_ai": "Reprovação - anos iniciais (%)",
    "reprov_af": "Reprovação - anos finais (%)",
    "reprov_med": "Reprovação - ensino médio (%)",
    "aband_med": "Abandono - ensino médio (%)",
    "dist_ai": "Distorção idade-série - anos iniciais (%)",
    "dist_af": "Distorção idade-série - anos finais (%)",
    "dist_med": "Distorção idade-série - ensino médio (%)",
}
COLS = list(VARIAVEIS)

PERSONAS = {
    0: "Fluxo regular",
    1: "Defasagem de idade",
    2: "Reprovação e abandono no fim da trajetória",
}
DESCRICAO_PERSONAS = {
    0: "Menor reprovação e menor distorção idade-série em todas as etapas.",
    1: "Maior distorção idade-série (muitos alunos com idade acima da esperada para a série); reprovação baixa nos anos finais e no médio.",
    2: "Maiores reprovações nos anos finais e no ensino médio e maior abandono no médio; distorção intermediária.",
}
ROTULOS_CURTOS = {
    "reprov_ai": "Reprovação\nanos iniciais", "reprov_af": "Reprovação\nanos finais", "reprov_med": "Reprovação\nensino médio",
    "aband_med": "Abandono\nensino médio", "dist_ai": "Distorção\nanos iniciais", "dist_af": "Distorção\nanos finais",
    "dist_med": "Distorção\nensino médio",
}
ASSINATURAS = {
    0: (-1, COLS),
    1: (+1, ["dist_ai", "dist_af", "dist_med"]),
    2: (+1, ["reprov_af", "reprov_med", "aband_med"]),
}
LIMIAR_FRONTEIRA = 0.15
MODELO_JSON = "modelo_kmeans.json"
GERAR_FIGURAS = True


def _salvar_fig(fig, nome):
    if GERAR_FIGURAS:
        PASTA_FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(PASTA_FIG / nome, dpi=170, facecolor=SUPERFICIE)
    plt.close(fig)


TEMAS = {
    "escuro": dict(COR_GRUPO=["#338ced", "#e76624", "#00a888"], SUPERFICIE="#0f0f0f", TINTA="#efefef", TINTA2="#9c9c9c",
                   GRADE="#242424", EIXO="#3a3a3a", DIVERGENTE=("#2370cd", "#2e2e2e", "#dc3c3d")),
    "claro": dict(COR_GRUPO=["#257de0", "#f47230", "#00b894"], SUPERFICIE="#ffffff", TINTA="#191919", TINTA2="#666666",
                  GRADE="#e7e7e7", EIXO="#c2c2c2", DIVERGENTE=("#2370cd", "#f0f0f0", "#dc3c3d")),
}
FONTE_DADOS = "Fonte: INEP, Indicadores Educacionais (rede pública, urbana + rural)."
ROTULO_SETA = {"reprov_ai": "Reprov. iniciais", "reprov_af": "Reprov. finais", "reprov_med": "Reprov. médio",
               "aband_med": "Abandono médio", "dist_ai": "Distorção iniciais", "dist_af": "Distorção finais",
               "dist_med": "Distorção médio"}
PASTA_FIG = OUT_DIR


def usar_tema(nome: str, pasta: Path):
    global COR_GRUPO, SUPERFICIE, TINTA, TINTA2, GRADE, EIXO, DIVERGENTE, PASTA_FIG
    t = TEMAS[nome]
    COR_GRUPO, SUPERFICIE, TINTA, TINTA2 = t["COR_GRUPO"], t["SUPERFICIE"], t["TINTA"], t["TINTA2"]
    GRADE, EIXO, DIVERGENTE, PASTA_FIG = t["GRADE"], t["EIXO"], t["DIVERGENTE"], pasta
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "axes.edgecolor": EIXO, "axes.labelcolor": TINTA2, "axes.linewidth": 1,
        "xtick.color": TINTA2, "ytick.color": TINTA2, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 8, "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
    })


usar_tema("escuro", OUT_DIR)


def _br(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",")


def _cabecalho(fig, titulo, subtitulo, rodape, x0=0.055):
    fig.text(x0, 0.965, titulo, fontsize=16, fontweight="bold", color=TINTA, va="top")
    fig.text(x0, 0.905, subtitulo, fontsize=10.5, color=TINTA2, va="top", linespacing=1.45)
    fig.text(x0, 0.022, rodape, fontsize=8.5, color=TINTA2, va="bottom", linespacing=1.45)


def _eixo_limpo(ax, grade="y"):
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    if grade:
        ax.grid(axis=grade, color=GRADE, linewidth=1)
        ax.set_axisbelow(True)


def _legenda_topo(fig, itens, y, x0=0.055, ncol=None):
    from matplotlib.lines import Line2D
    alcas = []
    for c, _, m in itens:
        vazado = m == "vazado"
        alcas.append(Line2D([], [], ls="none", marker="o", ms=10 if not vazado else 9, mfc="none" if vazado else c,
                            mec=c if vazado else SUPERFICIE, mew=1.6 if vazado else 1.5))
    fig.legend(alcas, [t for _, t, _ in itens], loc="upper left", bbox_to_anchor=(x0 - 0.008, y), ncol=ncol or len(itens),
               frameon=False, fontsize=10, labelcolor=TINTA, handletextpad=0.4, columnspacing=1.8, borderaxespad=0)


def _cor_texto_sobre(cor) -> str:
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(cor)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#0b0b0b" if lum > 0.5 else "#ffffff"


def grafico_metricas_k(met: pd.DataFrame):
    paineis = [("silhueta", "Silhueta", "maior é melhor", True),
               ("davies_bouldin", "Davies-Bouldin", "menor é melhor", False),
               ("estabilidade", "Estabilidade (ARI no bootstrap)", "maior é melhor", True)]
    ks = met["K"].tolist()
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.4))
    fig.subplots_adjust(left=0.055, right=0.975, top=0.72, bottom=0.2, wspace=0.28)
    vence = 0
    for ax, (col, nome, sentido, maior) in zip(axs, paineis):
        _eixo_limpo(ax)
        v = met[col].values
        melhor = ks[int(np.argmax(v) if maior else np.argmin(v))]
        vence += melhor == K_FINAL
        amp = v.max() - v.min()
        lo, hi = v.min() - 0.4 * amp, v.max() + 0.4 * amp
        if col == "silhueta" and lo < 0.3 < hi:
            ax.axhline(0.3, color=TINTA2, lw=1, alpha=0.5, zorder=1)
            ax.text(ks[-1] + 0.3, 0.3, "0,3", ha="right", va="bottom", fontsize=8.5, color=TINTA2)
        ax.plot(ks, v, color=TINTA2, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(ks, v, s=40, color=TINTA2, edgecolor=SUPERFICIE, linewidth=2, zorder=3)
        iK = ks.index(K_FINAL)
        ax.scatter([K_FINAL], [v[iK]], s=150, color=TINTA, edgecolor=SUPERFICIE, linewidth=2.5, zorder=5)
        dy = -16 if (maior and melhor != K_FINAL) else 14
        ax.annotate(f"K = {K_FINAL}\n{_br(v[iK])}", (K_FINAL, v[iK]), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="top" if dy < 0 else "bottom", fontsize=9.5, fontweight="bold", color=TINTA, zorder=6)
        if melhor != K_FINAL:
            iM = ks.index(melhor)
            dy = 14 if maior else -16
            ax.scatter([melhor], [v[iM]], s=150, facecolor="none", edgecolor=TINTA, linewidth=1.5, zorder=4)
            ax.annotate(f"melhor: K = {melhor}\n{_br(v[iM])}", (melhor, v[iM]), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="bottom" if dy > 0 else "top", fontsize=9, color=TINTA2, zorder=6)
        ax.set_xlim(ks[0] - 0.5, ks[-1] + 0.5); ax.set_ylim(lo, hi)
        ax.set_xticks(ks)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: _br(x, 2)))
        ax.set_xlabel("Número de grupos (K)", fontsize=9.5, labelpad=6)
        ax.set_title(nome, loc="left", fontsize=11, fontweight="bold", color=TINTA, pad=26)
        ax.text(0, 1.03, sentido, transform=ax.transAxes, fontsize=9, color=TINTA2, va="bottom")
    if vence == 0:
        titulo = f"Nenhuma métrica aponta K = {K_FINAL}: a escolha é por interpretação"
    elif vence == len(paineis):
        titulo = f"As três métricas apontam K = {K_FINAL}"
    else:
        titulo = f"K = {K_FINAL} vence em {vence} de {len(paineis)} métricas"
    motivo = ("Com K = 3, 'defasagem de idade' e 'reprovação e abandono no fim' viram grupos separados; com K = 2 ficam juntos "
              "num único grupo 'pior'." if K_FINAL == 3 else f"K = {K_FINAL} definido em K_FINAL.")
    sil_k = met.set_index("K").loc[K_FINAL, "silhueta"]
    _cabecalho(fig, titulo, motivo,
               f"Silhueta {_br(sil_k)} com K = {K_FINAL}" + (" (abaixo de 0,3): os municípios formam um contínuo de perfis, "
               "não grupos bem separados." if sil_k < 0.3 else ".") + f"  {FONTE_DADOS} {UF}, {ANO_PRINCIPAL}.")
    _salvar_fig(fig, "fig1_escolha_de_k.png")


def _elipse(ax, pts, cor, cobertura=0.7):
    from matplotlib.patches import Ellipse
    mu = pts.mean(axis=0); cov = np.cov(pts.T)
    inv = np.linalg.inv(cov)
    d = np.sqrt(np.einsum("ij,jk,ik->i", pts - mu, inv, pts - mu))
    r = np.quantile(d, cobertura)
    val, vec = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    w, h = 2 * r * np.sqrt(val[1]), 2 * r * np.sqrt(val[0])
    ax.add_patch(Ellipse(mu, w, h, angle=ang, facecolor=cor, alpha=0.10, edgecolor="none", zorder=1))
    ax.add_patch(Ellipse(mu, w, h, angle=ang, facecolor="none", edgecolor=cor, lw=1.3, alpha=0.9, zorder=1))


def _posicionar_rotulos(fig, ax, ancoras, textos, pts_xy, **kw):
    import matplotlib.patheffects as pe
    ren = fig.canvas.get_renderer()
    pts_disp = ax.transData.transform(pts_xy)
    candidatos = [(0, 20), (0, -20), (26, 0), (-26, 0), (0, 46), (0, -46), (60, 30), (-60, 30), (60, -30), (-60, -30),
                  (0, 75), (0, -75), (90, 0), (-90, 0)]
    usados = []
    for (x, y), txt in zip(ancoras, textos):
        melhor = None
        for dx, dy in candidatos:
            ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
            va = "center" if dy == 0 else ("bottom" if dy > 0 else "top")
            a = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)
            bb = a.get_window_extent(ren).expanded(1.08, 1.3)
            dentro = int(((pts_disp[:, 0] > bb.x0) & (pts_disp[:, 0] < bb.x1) &
                          (pts_disp[:, 1] > bb.y0) & (pts_disp[:, 1] < bb.y1)).sum())
            choque = sum(bb.overlaps(u) for u in usados)
            axbb = ax.get_window_extent(ren)
            fora = not (axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1)
            custo = dentro + 1000 * choque + 1000 * fora + 0.02 * np.hypot(dx, dy)
            a.remove()
            if melhor is None or custo < melhor[0]:
                melhor = (custo, dx, dy, ha, va, bb)
        _, dx, dy, ha, va, bb = melhor
        longe = np.hypot(dx, dy) > 30
        ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    path_effects=[pe.withStroke(linewidth=4, foreground=SUPERFICIE)],
                    arrowprops=dict(arrowstyle="-", color=TINTA2, lw=1, shrinkA=3, shrinkB=9) if longe else None, **kw)
        usados.append(bb)


def _painel_cargas(ax, componentes):
    import matplotlib.patheffects as pe
    ax.set_aspect("equal")
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.axhline(0, color=GRADE, lw=1, zorder=0); ax.axvline(0, color=GRADE, lw=1, zorder=0)
    pontas = componentes.T
    for (x, y) in pontas:
        ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=TINTA2, lw=1.4, mutation_scale=11,
                                                        shrinkA=0, shrinkB=0))
    grupos_setas = [[i] for i in range(len(COLS))]
    while True:
        par = next(((a, b) for a in range(len(grupos_setas)) for b in range(a + 1, len(grupos_setas))
                    if min(np.hypot(*(pontas[i] - pontas[j])) for i in grupos_setas[a] for j in grupos_setas[b]) < 0.2), None)
        if par is None:
            break
        grupos_setas[par[0]] += grupos_setas.pop(par[1])
    for juntos in grupos_setas:
        x, y = pontas[juntos].mean(axis=0)
        por_prefixo = {}
        for j in juntos:
            pre, suf = ROTULO_SETA[COLS[j]].split(" ", 1)
            por_prefixo.setdefault(pre, []).append(suf)
        txt = "\n".join(f"{pre} {' · '.join(sufs)}" for pre, sufs in por_prefixo.items())
        ux, uy = np.array([x, y]) / (np.hypot(x, y) or 1)
        ax.annotate(txt, (x, y), xytext=(ux * 10, uy * 10), textcoords="offset points", fontsize=8.5, color=TINTA,
                    ha="left" if ux >= 0 else "right", va="bottom" if uy >= 0 else "top",
                    path_effects=[pe.withStroke(linewidth=3, foreground=SUPERFICIE)])
    lim = np.abs(pontas).max() * 1.15
    ax.set_xlim(-lim * 0.45, lim * 1.9); ax.set_ylim(-lim * 0.9, lim * 1.15)
    ax.set_title("O que cada eixo mede", loc="left", fontsize=11, fontweight="bold", color=TINTA, pad=22)
    ax.text(0, 1.02, "cada seta = peso de um indicador", transform=ax.transAxes, fontsize=9, color=TINTA2, va="bottom")
    ax.text(1, 0.5, "eixo 1 →", transform=ax.transAxes, fontsize=8.5, color=TINTA2, ha="right", va="bottom")
    ax.text(0.2, 1, "↑ eixo 2", transform=ax.transAxes, fontsize=8.5, color=TINTA2, ha="left", va="top")


def grafico_mapa(P, grupos, centros_P, componentes, var, sil_final, frac_fronteira):
    fig = plt.figure(figsize=(13, 7.8))
    ax = fig.add_axes([0.07, 0.1, 0.62, 0.67])
    axc = fig.add_axes([0.735, 0.2, 0.24, 0.47])
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    lo, hi = np.quantile(P, 0.01, axis=0), np.quantile(P, 0.99, axis=0)
    folga = (hi - lo) * 0.06
    lo, hi = lo - folga, hi + folga
    fora = ((P < lo) | (P > hi)).any(axis=1)
    Pc = np.clip(P, lo, hi)
    for g in range(K_FINAL):
        m = grupos == g
        _elipse(ax, P[m], COR_GRUPO[g])
        ax.scatter(Pc[m & ~fora, 0], Pc[m & ~fora, 1], s=30, color=COR_GRUPO[g], alpha=0.85, edgecolor=SUPERFICIE,
                   linewidth=0.7, zorder=2, clip_on=False)
        ax.scatter(Pc[m & fora, 0], Pc[m & fora, 1], s=34, facecolor="none", edgecolor=COR_GRUPO[g], linewidth=1.5, zorder=2,
                   clip_on=False)
    for g in range(K_FINAL):
        cx, cy = centros_P[g]
        ax.scatter(cx, cy, s=300, color=COR_GRUPO[g], edgecolor=SUPERFICIE, linewidth=3, zorder=4)
        ax.scatter(cx, cy, s=300, facecolor="none", edgecolor=TINTA, linewidth=1, zorder=5)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    fig.canvas.draw()
    _posicionar_rotulos(fig, ax, centros_P, [PERSONAS[g] for g in range(K_FINAL)], Pc,
                        fontsize=10.5, fontweight="bold", color=TINTA, zorder=6)

    pad = dict(fontsize=9.5, color=TINTA2, transform=ax.transAxes)
    ax.text(1, -0.03, "indicadores piores em geral  →", ha="right", va="top", **pad)
    ax.text(0, -0.03, "←  indicadores melhores em geral", ha="left", va="top", **pad)
    ax.text(-0.025, 1, "↑ mais reprovação e abandono no fim", ha="right", va="top", rotation=90, **pad)
    ax.text(-0.025, 0, "↓ mais distorção idade-série", ha="right", va="bottom", rotation=90, **pad)
    _painel_cargas(axc, componentes)

    n = [int((grupos == g).sum()) for g in range(K_FINAL)]
    _cabecalho(fig, f"Perfis com fronteiras difusas: {_br(frac_fronteira * 100, 0)}% dos municípios ficam entre dois grupos",
               "Cada ponto é um município. A elipse cobre 70% dos municípios do grupo; o círculo grande é o perfil médio.",
               f"Eixos: os 7 indicadores resumidos em 2 (PCA, {var[:2].sum():.0%} da informação). "
               f"Silhueta {_br(sil_final)}. {FONTE_DADOS} {UF}, {ANO_PRINCIPAL}.")
    _legenda_topo(fig, [(COR_GRUPO[g], f"{PERSONAS[g]} ({n[g]})", "o") for g in range(K_FINAL)]
                  + [(TINTA2, f"fora da escala, na borda ({int(fora.sum())})", "vazado")], y=0.865)
    _salvar_fig(fig, "fig2_pca_grupos.png")


def grafico_perfil(base: pd.DataFrame, centros_z: np.ndarray):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import FancyBboxPatch
    medias = base.groupby("grupo")[COLS].mean()
    media_uf = base[COLS].mean()
    n = base["grupo"].value_counts().sort_index()
    cmap = LinearSegmentedColormap.from_list("div", DIVERGENTE)
    lim = max(1.5, np.ceil(np.abs(centros_z).max() * 2) / 2)
    norm = Normalize(-lim, lim)

    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_axes([0.27, 0.17, 0.7, 0.57])
    ax.set_xlim(0, len(COLS)); ax.set_ylim(K_FINAL + 1.25, 0)
    ax.axis("off")

    def celula(i, y, cor, txt, cor_txt, negrito=False):
        ax.add_patch(FancyBboxPatch((i + 0.035, y + 0.06), 0.93, 0.88, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=cor, edgecolor="none", mutation_aspect=1))
        ax.text(i + 0.5, y + 0.5, txt, ha="center", va="center", fontsize=11, color=cor_txt,
                fontweight="bold" if negrito else "normal")

    for g in range(K_FINAL):
        for i, c in enumerate(COLS):
            cor = cmap(norm(centros_z[g, i]))
            celula(i, g, cor, _br(medias.loc[g, c], 1) + "%", _cor_texto_sobre(cor), negrito=True)
        ax.scatter(-0.06, g + 0.5, s=110, color=COR_GRUPO[g], edgecolor=SUPERFICIE, linewidth=1.5, clip_on=False,
                   transform=ax.transData)
        ax.text(-0.14, g + 0.5, f"{PERSONAS[g]}", ha="right", va="bottom", fontsize=10.5, color=TINTA, fontweight="bold")
        ax.text(-0.14, g + 0.52, f"{n[g]} municípios", ha="right", va="top", fontsize=9, color=TINTA2)
    y_uf = K_FINAL + 0.25
    for i, c in enumerate(COLS):
        celula(i, y_uf, GRADE, _br(media_uf[c], 1) + "%", TINTA)
    ax.text(-0.14, y_uf + 0.5, f"Média do {UF}", ha="right", va="center", fontsize=10.5, color=TINTA2)
    for i, c in enumerate(COLS):
        ax.text(i + 0.5, -0.12, ROTULOS_CURTOS[c], ha="center", va="bottom", fontsize=9.5, color=TINTA, linespacing=1.3)

    axl = fig.add_axes([0.62, 0.065, 0.35, 0.025])
    axl.imshow(np.linspace(-lim, lim, 256)[None, :], cmap=cmap, norm=norm, aspect="auto", extent=(-lim, lim, 0, 1))
    axl.set_yticks([]); axl.set_xticks([-lim, 0, lim])
    axl.set_xticklabels([f"{_br(-lim, 1)} DP", "média", f"+{_br(lim, 1)} DP"], fontsize=8.5)
    for lado in axl.spines.values():
        lado.set_visible(False)
    axl.text(0, 1.25, "← melhor que a média do " + UF, transform=axl.transAxes, fontsize=9, color=TINTA2, ha="left", va="bottom")
    axl.text(1, 1.25, "pior →", transform=axl.transAxes, fontsize=9, color=TINTA2, ha="right", va="bottom")

    titulo = ("Defasagem de idade e reprovação no fim atingem municípios diferentes" if K_FINAL == 3
              else "O que caracteriza cada grupo")
    _cabecalho(fig, titulo,
               f"Número = média do grupo (% de alunos). Cor = o quanto o grupo se afasta da média do {UF}, "
               "na escala de cada indicador.",
               "DP = desvio padrão entre municípios. Distorção idade-série: % de alunos com 2 anos ou mais de atraso.\n"
               + FONTE_DADOS + f" {ANO_PRINCIPAL}.")
    _salvar_fig(fig, "fig3_perfil_grupos.png")


def gerar_figuras(met, P, grupos, centros_P, componentes, var, sil_final, frac_fronteira, base, centros_z):
    for tema, pasta in (("claro", OUT_DIR / "claro"), ("escuro", OUT_DIR)):
        usar_tema(tema, pasta)
        grafico_metricas_k(met)
        grafico_mapa(P, grupos, centros_P, componentes, var, sil_final, frac_fronteira)
        grafico_perfil(base, centros_z)


def _achar(nome_modelo: str, ano: int) -> Path:
    nome = nome_modelo.format(ano=ano)
    achados = list(DATA_DIR.rglob(nome))
    if not achados:
        raise FileNotFoundError(f"Arquivo não encontrado: {nome} (procurado em {DATA_DIR.resolve()})")
    return achados[0]


def _ler_inep(caminho: Path) -> pd.DataFrame:
    df = pd.read_excel(caminho, header=8)
    df = df[pd.to_numeric(df["NU_ANO_CENSO"], errors="coerce").notna()].copy()
    return df


def montar_base(ano: int) -> pd.DataFrame:
    rend = _ler_inep(_achar(ARQUIVOS["rend"], ano))
    tdi = _ler_inep(_achar(ARQUIVOS["tdi"], ano))

    def filtro(d):
        return d[(d["SG_UF"] == UF) & (d["NO_CATEGORIA"] == "Total") & (d["NO_DEPENDENCIA"] == "Pública")]

    rend, tdi = filtro(rend), filtro(tdi).set_index("CO_MUNICIPIO")
    num = lambda s: pd.to_numeric(s, errors="coerce")

    base = rend[["CO_MUNICIPIO", "NO_MUNICIPIO"]].copy()
    base["reprov_ai"] = num(rend["2_CAT_FUN_AI"]).values
    base["reprov_af"] = num(rend["2_CAT_FUN_AF"]).values
    base["reprov_med"] = num(rend["2_CAT_MED"]).values
    base["aband_med"] = num(rend["3_CAT_MED"]).values
    base["dist_ai"] = base["CO_MUNICIPIO"].map(num(tdi["FUN_AI_CAT_0"]))
    base["dist_af"] = base["CO_MUNICIPIO"].map(num(tdi["FUN_AF_CAT_0"]))
    base["dist_med"] = base["CO_MUNICIPIO"].map(num(tdi["MED_CAT_0"]))
    base = base.set_index("CO_MUNICIPIO")
    base.index = base.index.astype("int64")
    base["ano"] = ano
    return base


def metricas_por_k(Z, ks=range(2, 9)) -> pd.DataFrame:
    linhas = []
    for k in ks:
        rot = KMeans(k, n_init=50, random_state=SEED).fit_predict(Z)
        est, est_dp = estabilidade_bootstrap(Z, k)
        linhas.append(dict(K=k, silhueta=silhouette_score(Z, rot), davies_bouldin=davies_bouldin_score(Z, rot),
                           calinski_harabasz=calinski_harabasz_score(Z, rot), estabilidade=est, estabilidade_dp=est_dp,
                           menor_grupo=int(np.bincount(rot).min())))
    return pd.DataFrame(linhas)


def estabilidade_bootstrap(Z, k, n=50):
    rng = np.random.RandomState(SEED)
    ref = KMeans(k, n_init=50, random_state=SEED).fit(Z).labels_
    aris = []
    for _ in range(n):
        idx = rng.choice(len(Z), len(Z), replace=True)
        km = KMeans(k, n_init=10, random_state=int(rng.randint(1_000_000))).fit(Z[idx])
        aris.append(adjusted_rand_score(ref, km.predict(Z)))
    return float(np.mean(aris)), float(np.std(aris))


def ordenar_por_persona(centros_z: np.ndarray) -> np.ndarray:
    if len(centros_z) != len(PERSONAS):
        print(f"AVISO: K={len(centros_z)} mas há {len(PERSONAS)} personas definidas; "
              "grupos ordenados pela média dos indicadores e os nomes precisam ser revistos.")
        return np.argsort(centros_z.mean(axis=1))
    idx = {c: i for i, c in enumerate(COLS)}
    S = np.array([[sinal * centros_z[g, [idx[c] for c in cols]].mean() for sinal, cols in ASSINATURAS.values()]
                  for g in range(len(centros_z))])
    grupos, personas = linear_sum_assignment(-S)
    ordem = np.empty(len(PERSONAS), dtype=int)
    ordem[personas] = grupos
    for p, g in enumerate(ordem):
        if S[g].argmax() != p:
            print(f"AVISO: o grupo associado a '{PERSONAS[p]}' combina mais com '{PERSONAS[int(S[g].argmax())]}'. "
                  "Revise PERSONAS/DESCRICAO_PERSONAS (veja fig3_perfil_grupos.png).")
    return ordem


def main():
    OUT_DIR.mkdir(exist_ok=True)
    resultados = []

    base = montar_base(ANO_PRINCIPAL)
    comp = montar_base(ANO_COMPARACAO)
    base.to_csv(OUT_DIR / f"base_{UF}_{ANO_PRINCIPAL}.csv", encoding="utf-8-sig")
    print(f"Base {ANO_PRINCIPAL}: {base.shape[0]} municípios; valores ausentes: {int(base[COLS].isna().sum().sum())}")

    scaler = StandardScaler().fit(base[COLS])
    Z = scaler.transform(base[COLS])
    pca = PCA().fit(Z)
    var = pca.explained_variance_ratio_
    print("Variância explicada PC1..PC3:", np.round(var[:3], 3), "| acumulada PC1+PC2:", round(var[:2].sum(), 3))
    pca2 = PCA(n_components=2).fit(Z)
    sinais = np.sign([pca2.components_[0].sum(), pca2.components_[1][COLS.index("reprov_med")]])
    pca2.components_ *= np.where(sinais == 0, 1, sinais)[:, None]
    P = pca2.transform(Z)
    cargas = pd.DataFrame(pca2.components_.T, index=COLS, columns=["PC1", "PC2"]).round(2)
    cargas.to_csv(OUT_DIR / "pca_cargas.csv", encoding="utf-8-sig")

    met = metricas_por_k(Z)
    sil = dict(zip(met["K"], met["silhueta"]))
    print("Métricas por K:\n" + met.round(3).to_string(index=False))
    for _, r in met.iterrows():
        k = int(r["K"])
        resultados += [
            ("Escolha de K", f"Silhueta K={k}", round(r["silhueta"], 3), "Quanto maior, melhor (máx. 1)"),
            ("Escolha de K", f"Davies-Bouldin K={k}", round(r["davies_bouldin"], 3), "Quanto menor, melhor"),
            ("Escolha de K", f"Calinski-Harabasz K={k}", round(r["calinski_harabasz"], 1), "Quanto maior, melhor"),
            ("Escolha de K", f"Estabilidade bootstrap (ARI) K={k}", round(r["estabilidade"], 2), f"desvio {r['estabilidade_dp']:.2f}; quanto maior, melhor"),
        ]

    km = KMeans(K_FINAL, n_init=100, random_state=SEED).fit(Z)

    ordem = ordenar_por_persona(km.cluster_centers_)
    mapa = {antigo: novo for novo, antigo in enumerate(ordem)}
    base["grupo"] = [mapa[l] for l in km.labels_]
    centros = km.cluster_centers_[ordem]
    sil_final = silhouette_score(Z, base["grupo"])
    print(f"K={K_FINAL}: silhueta {sil_final:.3f}; tamanhos {base['grupo'].value_counts().sort_index().tolist()}")

    perfil = base.groupby("grupo")[COLS].mean().round(2)
    perfil.insert(0, "n_municipios", base["grupo"].value_counts().sort_index())
    desvio = base.groupby("grupo")[COLS].std().round(2)
    perfil.to_csv(OUT_DIR / "perfil_grupos_medias.csv", encoding="utf-8-sig")
    desvio.to_csv(OUT_DIR / "perfil_grupos_desvios.csv", encoding="utf-8-sig")
    print(perfil.to_string())


    dist_tr = np.sqrt(((Z[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2))
    d_ass = dist_tr[np.arange(len(Z)), base["grupo"].values]
    modelo = {
        "ano": ANO_PRINCIPAL, "uf": UF, "colunas": COLS,
        "media": scaler.mean_.tolist(), "desvio": scaler.scale_.tolist(),
        "centros_z": centros.tolist(), "personas": {str(k): v for k, v in PERSONAS.items()},
        "perfil_medias": base.groupby("grupo")[COLS].mean().round(4).values.tolist(),
        "media_uf": base[COLS].mean().round(4).tolist(),
        "n_por_grupo": base["grupo"].value_counts().sort_index().tolist(),
        "limiar_fronteira": LIMIAR_FRONTEIRA, "dist_p95": float(np.quantile(d_ass, 0.95)),
        "ano_comparacao": ANO_COMPARACAO,
    }



    met.round(4).to_csv(OUT_DIR / "dados_grafico_metricas_por_k.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"NO_MUNICIPIO": base["NO_MUNICIPIO"].values, "PC1": P[:, 0].round(4), "PC2": P[:, 1].round(4),
                  "grupo": base["grupo"].values, "persona": base["grupo"].map(PERSONAS).values}, index=base.index).to_csv(
        OUT_DIR / "dados_grafico_mapa_pca_municipios.csv", encoding="utf-8-sig")
    pd.DataFrame(pca2.transform(centros), columns=["PC1", "PC2"]).round(4).assign(
        grupo=range(K_FINAL), persona=[PERSONAS[g] for g in range(K_FINAL)]).to_csv(
        OUT_DIR / "dados_grafico_mapa_pca_centros.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(centros, columns=COLS).round(4).assign(grupo=range(K_FINAL), persona=[PERSONAS[g] for g in range(K_FINAL)]).to_csv(
        OUT_DIR / "dados_grafico_perfil_grupos_zscore.csv", index=False, encoding="utf-8-sig")
    resultados.append(("Modelo final", f"Silhueta K={K_FINAL} (todos os municípios)", round(sil_final, 3), "Separação moderada/baixa: perfis se sobrepõem"))
    resultados.append(("Modelo final", "Variância explicada PC1+PC2", round(var[:2].sum(), 3), "Parte da informação fica fora do gráfico 2D"))

    rng = np.random.RandomState(7)
    idx = rng.permutation(len(base)); n_tr = int(0.8 * len(base))
    tr, te = idx[:n_tr], idx[n_tr:]
    sc_tr = StandardScaler().fit(base.iloc[tr][COLS])
    Ztr, Zte = sc_tr.transform(base.iloc[tr][COLS]), sc_tr.transform(base.iloc[te][COLS])
    km_tr = KMeans(K_FINAL, n_init=100, random_state=SEED).fit(Ztr)
    km_all = KMeans(K_FINAL, n_init=100, random_state=SEED).fit(sc_tr.transform(base[COLS]))
    sil_tr = silhouette_score(Ztr, km_tr.labels_)
    sil_te = silhouette_score(Zte, km_tr.predict(Zte))
    ari_te = adjusted_rand_score(km_tr.predict(Zte), km_all.predict(Zte))
    print(f"Holdout 80/20: silhueta treino {sil_tr:.3f} | teste {sil_te:.3f} | concordância (ARI) {ari_te:.2f}")
    ct = pd.crosstab(km_tr.labels_, base["grupo"].values[tr]).reindex(index=range(K_FINAL), columns=range(K_FINAL), fill_value=0)
    lin, col = linear_sum_assignment(-ct.values)
    mapa_tr = dict(zip(lin, col))
    prev_te = np.array([mapa_tr[l] for l in km_tr.predict(Zte)])
    casos = base.iloc[te][["NO_MUNICIPIO"] + COLS].copy()
    casos["grupo_previsto_modelo_80"] = prev_te
    casos["grupo_modelo_completo"] = base["grupo"].values[te]
    casos.to_csv(OUT_DIR / "casos_teste_holdout.csv", encoding="utf-8-sig")
    igual_te = float((prev_te == base["grupo"].values[te]).mean())
    print(f"  casos de teste que caem no mesmo grupo do modelo completo: {igual_te:.1%}")
    resultados.append(("Teste 1 - holdout 80/20", "% dos municípios de teste no mesmo grupo do modelo completo", round(igual_te, 3), "Cada caso está em casos_teste_holdout.csv"))
    resultados += [
        ("Teste 1 - holdout 80/20", f"Silhueta no treino (n={len(tr)})", round(sil_tr, 3), "Municípios usados para formar os grupos"),
        ("Teste 1 - holdout 80/20", f"Silhueta no teste (n={len(te)})", round(sil_te, 3), "Municípios novos atribuídos ao grupo mais próximo"),
        ("Teste 1 - holdout 80/20", "Concordância (ARI) teste vs modelo completo", round(ari_te, 2), "1 = idêntico"),
    ]

    linha_k = met.set_index("K").loc[K_FINAL]
    m_ari, s_ari = float(linha_k["estabilidade"]), float(linha_k["estabilidade_dp"])
    print(f"Bootstrap: ARI médio {m_ari:.2f} (+/- {s_ari:.2f})")
    resultados.append(("Teste 2 - bootstrap (50 reamostragens)", "ARI médio vs modelo original", round(m_ari, 2), f"desvio {s_ari:.2f}; 1 = grupos idênticos"))

    ward = AgglomerativeClustering(K_FINAL, linkage="ward").fit_predict(Z)
    ari_w = adjusted_rand_score(base["grupo"], ward)
    sil_w = silhouette_score(Z, ward)
    print(f"Ward: silhueta {sil_w:.3f} | ARI vs K-Means {ari_w:.2f}")
    resultados += [
        ("Teste 3 - algoritmo alternativo", "Silhueta agrupamento hierárquico (Ward)", round(sil_w, 3), "Comparar com a silhueta do K-Means"),
        ("Teste 3 - algoritmo alternativo", "ARI K-Means vs Ward", round(ari_w, 2), "Concordância entre os dois métodos"),
    ]

    Zc = StandardScaler().fit_transform(comp[COLS])
    dist = ((Zc[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2)
    grupo_comp = dist.argmin(axis=1)
    comp["grupo"] = grupo_comp
    mesmo = (comp.loc[base.index, "grupo"].values == base["grupo"].values).mean()
    sil_comp = silhouette_score(Zc, grupo_comp)
    print(f"Outro ano ({ANO_COMPARACAO}): {mesmo:.1%} dos municípios caem no mesmo grupo de {ANO_PRINCIPAL}; silhueta {sil_comp:.3f}")
    resultados += [
        (f"Teste 4 - outro ano ({ANO_COMPARACAO})", "% de municípios no mesmo grupo nos dois anos", round(mesmo, 3), "Perfis mudam de um ano para o outro"),
        (f"Teste 4 - outro ano ({ANO_COMPARACAO})", "Silhueta dos municípios de outro ano nos grupos", round(sil_comp, 3), "Padronização feita dentro de cada ano"),
    ]
    ds = np.sort(dist_tr, axis=1)
    margem_tr = (ds[:, 1] - ds[:, 0]) / ds[:, 1]
    fronteira = margem_tr < LIMIAR_FRONTEIRA
    mesmo_ano = comp.loc[base.index, "grupo"].values == base["grupo"].values
    p_front, p_resto = float(mesmo_ano[fronteira].mean()), float(mesmo_ano[~fronteira].mean())
    print(f"Alerta de fronteira (margem < {LIMIAR_FRONTEIRA:.0%}): {fronteira.sum()} municípios; "
          f"permanecem no mesmo grupo em {ANO_COMPARACAO}: {p_front:.1%} (fronteira) x {p_resto:.1%} (demais)")
    resultados += [
        ("Teste 5 - alerta de fronteira", f"Municípios sinalizados como fronteira (margem < {LIMIAR_FRONTEIRA:.0%})", int(fronteira.sum()), f"{fronteira.mean():.1%} dos municípios"),
        ("Teste 5 - alerta de fronteira", f"% no mesmo grupo em {ANO_COMPARACAO}: casos de fronteira", round(p_front, 3), "Menos estáveis: o alerta faz sentido"),
        ("Teste 5 - alerta de fronteira", f"% no mesmo grupo em {ANO_COMPARACAO}: demais casos", round(p_resto, 3), "Comparar com a linha acima"),
    ]
    modelo["evidencia_fronteira"] = {"fronteira": p_front, "demais": p_resto, "n_fronteira": int(fronteira.sum())}

    aris_sem = [adjusted_rand_score(base["grupo"], KMeans(K_FINAL, n_init=100, random_state=s).fit_predict(Z))
                for s in range(20)]
    print(f"Sementes: ARI médio {np.mean(aris_sem):.3f} | mínimo {np.min(aris_sem):.3f} (20 sementes)")
    resultados += [
        ("Teste 6 - sementes aleatórias (20)", "ARI médio vs modelo final", round(float(np.mean(aris_sem)), 3), "1 = sempre os mesmos grupos"),
        ("Teste 6 - sementes aleatórias (20)", "ARI mínimo vs modelo final", round(float(np.min(aris_sem)), 3), "Pior caso entre as 20 sementes"),
    ]

    gerar_figuras(met, P, base["grupo"].values, pca2.transform(centros), pca2.components_, var, sil_final,
                  float(fronteira.mean()), base, centros)
    (OUT_DIR / MODELO_JSON).write_text(json.dumps(modelo, ensure_ascii=False, indent=1), encoding="utf-8")

    pd.DataFrame({"NO_MUNICIPIO": base["NO_MUNICIPIO"], f"grupo_{ANO_PRINCIPAL}": base["grupo"],
                  f"grupo_{ANO_COMPARACAO}": comp.loc[base.index, "grupo"]}).to_csv(
        OUT_DIR / "comparacao_anos.csv", encoding="utf-8-sig")
    resumo_ano = pd.DataFrame({ANO_COMPARACAO: comp[COLS].mean(), ANO_PRINCIPAL: base[COLS].mean()}).round(2)
    resumo_ano.to_csv(OUT_DIR / "medias_por_ano.csv", encoding="utf-8-sig")

    base["persona"] = base["grupo"].map(PERSONAS)
    base.to_csv(OUT_DIR / f"municipios_{UF}_{ANO_PRINCIPAL}_com_grupo.csv", encoding="utf-8-sig")
    pd.DataFrame(resultados, columns=["Teste", "Medida", "Resultado", "Observação"]).to_csv(
        OUT_DIR / "resultados_testes.csv", index=False, encoding="utf-8-sig")
    escrever_leia_me(var_pc12=float(var[:2].sum()), sil_final=float(sil_final))
    print("\nArquivos salvos em:", OUT_DIR.resolve())
    print("Leia primeiro: saida/LEIA-ME.txt (explica cada arquivo e cada termo)")


def _sem_acento(txt: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", str(txt)) if unicodedata.category(c) != "Mn").lower().strip()


def consultar(nome: str):
    df = pd.read_csv(OUT_DIR / f"municipios_{UF}_{ANO_PRINCIPAL}_com_grupo.csv", index_col=0)
    achados = df[df["NO_MUNICIPIO"].map(_sem_acento).str.contains(_sem_acento(nome), regex=False)]
    if achados.empty:
        print(f"Município '{nome}' não encontrado no {UF}."); return
    for _, r in achados.iterrows():
        g = int(r["grupo"])
        med_grupo = df[df["grupo"] == g][COLS].mean()
        med_uf = df[COLS].mean()
        print(f"\n{r['NO_MUNICIPIO']} ({UF}, {ANO_PRINCIPAL})  ->  Grupo {g}: {r['persona']}")
        print(f"{'Indicador':<46}{'Município':>10}{'Média grupo':>13}{'Média PR':>10}")
        for c in COLS:
            print(f"{VARIAVEIS[c]:<46}{r[c]:>10.1f}{med_grupo[c]:>13.1f}{med_uf[c]:>10.1f}")


def escrever_leia_me(var_pc12: float, sil_final: float):
    import textwrap
    L = 88

    def br(x, casas=2):
        return f"{x:.{casas}f}".replace(".", ",")

    def caixa(*linhas):
        topo = "╔" + "═" * (L - 2) + "╗"
        base = "╚" + "═" * (L - 2) + "╝"
        meio = ["║" + t.center(L - 2) + "║" for t in linhas]
        return "\n".join([topo, *meio, base])

    def secao(num, titulo):
        return f"\n\n{num}. {titulo}\n" + "─" * L

    def sub(titulo):
        return f"\n  ▸ {titulo}\n"

    def item(nome, desc, larg=40):
        pref = f"    {nome:<{larg}}"
        return textwrap.fill(desc, L, initial_indent=pref, subsequent_indent=" " * len(pref))

    def termo(nome, desc):
        return f"    {nome}\n" + textwrap.fill(desc, L, initial_indent=" " * 8, subsequent_indent=" " * 8)

    def paragrafo(txt, recuo=4):
        return textwrap.fill(txt, L, initial_indent=" " * recuo, subsequent_indent=" " * recuo)

    qualidade_sil = "grupos bem separados" if sil_final >= 0.5 else "separação razoável" if sil_final >= 0.3 else "grupos que se sobrepõem"
    p = []
    p.append(caixa("", "LEIA-ME", f"Perfis de fluxo escolar dos municípios do {UF}", f"Dados do INEP · ano {ANO_PRINCIPAL} · comparação com {ANO_COMPARACAO}", ""))
    p.append("\n" + paragrafo("Este arquivo explica cada arquivo gerado nesta pasta e cada termo técnico usado no projeto.", 0))

    p.append(secao(1, "COMO USAR"))
    p.append(sub("Instalar as bibliotecas"))
    p.append("    python -m pip install pandas numpy scikit-learn matplotlib openpyxl")
    p.append(sub("Treinar o modelo e gerar todos os arquivos"))
    p.append("    python projeto_av3_clusterizacao.py")
    p.append(sub("Consultar o grupo de um município"))
    p.append('    python projeto_av3_clusterizacao.py --consultar "Londrina"')
    p.append(sub("Classificar municípios novos"))
    p.append("    python projeto_av3_clusterizacao.py --classificar DadosExel/novos_municipios_exemplo.xlsx\n")
    p.append(paragrafo("Lê um arquivo com municípios novos (nome + os 7 indicadores), classifica cada um e gera "
                       "a planilha saida/classificacao_novos_municipios.xlsx, com as abas Resultado, Legenda e Perfil dos grupos."))

    p.append(secao(2, "ARQUIVOS GERADOS"))
    if GERAR_FIGURAS:
        p.append(sub("Figuras"))
        p.append("\n".join([
            item("fig1_escolha_de_k.png", "Três métricas (silhueta, Davies-Bouldin, estabilidade) para cada número de grupos K."),
            item("fig2_pca_grupos.png", "Mapa dos municípios nos 2 eixos do PCA, coloridos por grupo, com elipses (70% do grupo) "
                                         "e, ao lado, as setas que mostram o peso de cada indicador nos eixos."),
            item("fig3_perfil_grupos.png", f"Tabela colorida: número = média do grupo (%); cor = afastamento da média do {UF}."),
        ]))
        p.append("\n" + paragrafo("As figuras saem em tema escuro nesta pasta e em tema claro (para relatório e impressão) na pasta claro/."))
        p.append(sub("Dados das figuras (para montar seus próprios gráficos)"))
    else:
        p.append(sub("Dados para montar seus próprios gráficos"))
        p.append(paragrafo("As imagens não foram geradas porque GERAR_FIGURAS = False no topo do script.") + "\n")
    p.append("\n".join([
        item("dados_grafico_metricas_por_k.csv", "Para cada K: silhueta, Davies-Bouldin, Calinski-Harabasz, estabilidade e tamanho do menor grupo."),
        item("dados_grafico_mapa_pca_municipios.csv", "PC1, PC2, grupo e persona de cada município (o mapa da fig2)."),
        item("dados_grafico_mapa_pca_centros.csv", "PC1 e PC2 do centro de cada grupo (os círculos grandes do mapa)."),
        item("dados_grafico_perfil_grupos_zscore.csv", "Desvio de cada indicador em relação à média do estado, por grupo "
                                                       "(acima de 0 = mais alto que a média). São as cores da fig3."),
    ]))
    p.append(sub("Resultados do modelo"))
    p.append("\n".join([
        item(f"municipios_{UF}_{ANO_PRINCIPAL}_com_grupo.csv", "Lista dos municípios com os 7 indicadores, o número do grupo e o nome (persona)."),
        item("perfil_grupos_medias.csv", "Média dos 7 indicadores em cada grupo (em %), com o número de municípios."),
        item("perfil_grupos_desvios.csv", "Desvio padrão dos indicadores em cada grupo (quanto os municípios do grupo variam entre si)."),
        item("resultados_testes.csv", "Todas as medidas de qualidade e de teste do modelo (veja o glossário)."),
        item("casos_teste_holdout.csv", "Os municípios usados no teste 80/20 e o grupo atribuído a cada um."),
        item("comparacao_anos.csv", f"Grupo de cada município em {ANO_PRINCIPAL} e em {ANO_COMPARACAO}."),
        item("medias_por_ano.csv", "Média de cada indicador nos dois anos."),
        item("pca_cargas.csv", "Quanto cada indicador pesa nos dois eixos do mapa (fig2)."),
        item(f"base_{UF}_{ANO_PRINCIPAL}.csv", "A base limpa usada pelo modelo (antes dos grupos)."),
        item("modelo_kmeans.json", "O modelo treinado, usado no modo --classificar."),
    ]))

    p.append(secao(3, "OS 7 INDICADORES"))
    p.append(paragrafo("Todos em %, rede pública, urbana + rural.") + "\n")
    p.append("\n".join([
        item("Reprovação", "% de alunos reprovados no fim do ano (anos iniciais, anos finais e ensino médio).", 26),
        item("Abandono (ensino médio)", "% de alunos que abandonaram a escola durante o ano.", 26),
        item("Distorção idade-série", "% de alunos com 2 anos ou mais de atraso em relação à idade esperada para a série.", 26),
    ]))

    p.append(secao(4, f"OS {K_FINAL} GRUPOS (PERSONAS)"))
    p.append("\n\n".join(termo(f"Grupo {g} · {PERSONAS[g]}", DESCRICAO_PERSONAS[g]) for g in range(K_FINAL)))

    p.append(secao(5, "GLOSSÁRIO"))
    p.append("\n\n".join([
        termo("Clusterização / agrupamento", "Técnica de IA que junta itens parecidos em grupos, sem que ninguém diga antes a resposta certa (aprendizado não supervisionado)."),
        termo("K-Means", 'O algoritmo usado. Ele escolhe K "centros" e coloca cada município no grupo do centro mais próximo, ajustando os centros até estabilizar.'),
        termo("K", f"Número de grupos. Aqui, K = {K_FINAL}."),
        termo("Centro (centroide)", "O perfil médio de um grupo. É o círculo grande do gráfico fig2."),
        termo("Padronização (z-score)", "Transformar cada indicador para média 0 e desvio padrão 1, para que indicadores com valores grandes (distorção) não pesem mais que os pequenos (abandono)."),
        termo("PCA (análise de componentes principais)", "Resume os 7 indicadores em 2 eixos para dar para desenhar o mapa. Não muda os grupos, só a visualização."),
        termo("Variância explicada", f"Quanto da informação original os 2 eixos do mapa guardam. Aqui, {var_pc12:.0%}."),
        termo("Coeficiente de silhueta", f"De -1 a 1, mede se os municípios estão bem encaixados em seu grupo e longe dos outros. Perto de 1 = grupos bem separados; abaixo de 0,3 = grupos que se sobrepõem. Aqui, {br(sil_final)} ({qualidade_sil})."),
        termo("Holdout 80/20", "O modelo é treinado com 80% dos municípios e testado nos 20% que ele nunca viu."),
        termo("Bootstrap (reamostragem)", "Repetir o treino 50 vezes com amostras sorteadas, para ver se os grupos mudam muito por acaso."),
        termo("ARI (índice de Rand ajustado)", "Mede se dois agrupamentos formam os mesmos grupos. 1 = idênticos; perto de 0 = sem relação."),
        termo("Agrupamento hierárquico (Ward)", "Outro algoritmo, usado só para comparar com o K-Means."),
        termo("Davies-Bouldin", "Compara o tamanho dos grupos com a distância entre eles. Quanto menor, melhor."),
        termo("Calinski-Harabasz", "Razão entre a separação dos grupos e a dispersão dentro deles. Quanto maior, melhor."),
        termo("Sementes aleatórias", "O K-Means começa de pontos sorteados; repetir com 20 sementes mostra se o resultado depende do sorteio."),
        termo("Margem / caso de fronteira", f"Diferença entre a distância ao grupo mais próximo e ao segundo mais próximo. Margem menor que {LIMIAR_FRONTEIRA:.0%} significa que o município está entre dois grupos (menos estável)."),
        termo("Atípico", f"Município muito distante do centro do seu grupo (mais que 95% dos municípios do {UF}); a classificação é menos confiável."),
    ]))

    p.append(secao(6, "LIMITAÇÕES"))
    p.append("\n\n".join([
        termo("Escolha de K", f"As métricas (silhueta, Calinski-Harabasz, estabilidade) favorecem K = 2. K = {K_FINAL} foi escolhido por separar perfis de problema diferentes; veja fig1_escolha_de_k.png e resultados_testes.csv."),
        termo("Estrutura fraca", "Com silhueta abaixo de 0,3, os grupos são faixas de um contínuo, não grupos bem separados."),
        termo("Municípios pequenos", "Com poucos alunos, uma única reprovação muda muito o percentual. Os arquivos usados só trazem taxas (sem número de matrículas), então o modelo trata todos os municípios com o mesmo peso. Para ponderar seria preciso juntar as matrículas do Censo Escolar."),
    ]))

    p.append(secao(7, "AVISO"))
    p.append(paragrafo("Os grupos servem para explorar e organizar a análise. Não devem ser usados para ranquear, punir ou distribuir recursos automaticamente."))

    texto = "\n".join(p) + "\n"
    (OUT_DIR / "LEIA-ME.txt").write_text(texto, encoding="utf-8-sig")


def _norm(txt) -> str:
    t = "".join(c for c in unicodedata.normalize("NFD", str(txt)) if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[^a-z0-9]", "", t)


def _ler_entrada(caminho: Path) -> pd.DataFrame:
    if caminho.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(caminho, sheet_name=0)
    df = pd.read_csv(caminho, sep=";", decimal=",", encoding="utf-8-sig")
    if df.shape[1] < 2:
        df = pd.read_csv(caminho, sep=",", decimal=".", encoding="utf-8-sig")
    return df


def classificar(entrada: str):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    caminho_modelo = OUT_DIR / MODELO_JSON
    if not caminho_modelo.exists():
        print(f"Modelo não encontrado em {caminho_modelo}. Rode antes: python projeto_av3_clusterizacao.py"); return
    mod = json.loads(caminho_modelo.read_text(encoding="utf-8"))
    cols = mod["colunas"]; centros = np.array(mod["centros_z"]); media = np.array(mod["media"]); desvio = np.array(mod["desvio"])
    personas = {int(k): v for k, v in mod["personas"].items()}
    lim, p95 = mod["limiar_fronteira"], mod["dist_p95"]

    df = _ler_entrada(Path(entrada))
    alvo = {}
    for c in cols:
        alvo[_norm(c)] = c; alvo[_norm(VARIAVEIS[c])] = c
    renomear, col_nome = {}, None
    for c in df.columns:
        n = _norm(c)
        if n in alvo: renomear[c] = alvo[n]
        elif n in ("municipio", "nomemunicipio", "nomedomunicipio", "nome", "cidade") and col_nome is None: col_nome = c
    faltam = [c for c in cols if c not in renomear.values()]
    if faltam:
        print("Faltam colunas no arquivo de entrada:", ", ".join(VARIAVEIS[c] for c in faltam))
        print("Colunas encontradas:", ", ".join(map(str, df.columns))); return
    if col_nome is None: col_nome = df.columns[0]
    X = df.rename(columns=renomear)[cols].copy()
    for c in cols:
        X[c] = pd.to_numeric(X[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    nomes = df[col_nome].astype(str).values

    invalido = X.isna().any(axis=1) | (X < 0).any(axis=1) | (X > 100).any(axis=1)
    motivo = np.where(X.isna().any(axis=1), "Dado ausente ou não numérico", np.where(invalido, "Valor fora do intervalo de 0 a 100", ""))

    Z = (X.fillna(0).values - media) / desvio
    D = np.sqrt(((Z[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2))
    ordem = np.argsort(D, axis=1)
    g1, g2 = ordem[:, 0], ordem[:, 1]
    d1, d2 = D[np.arange(len(D)), g1], D[np.arange(len(D)), g2]
    margem = (d2 - d1) / d2

    linhas = []
    for i in range(len(X)):
        if invalido.iloc[i]:
            linhas.append(dict(grupo="", persona="Não classificado", dist="", seg="", margem="", alerta="Dado inválido", obs=motivo[i])); continue
        fr, at = margem[i] < lim, d1[i] > p95
        alerta = "Fronteira + Atípico" if (fr and at) else "Fronteira" if fr else "Atípico" if at else "Sem alerta"
        obs = personas[g1[i]] + ": " + DESCRICAO_PERSONAS[g1[i]]
        if fr: obs += f" Perfil entre dois grupos (também parecido com '{personas[g2[i]]}'); classificação menos estável."
        if at: obs += " Valores fora do padrão dos municípios do estado; classificação menos confiável."
        linhas.append(dict(grupo=int(g1[i]), persona=personas[g1[i]], dist=round(float(d1[i]), 2), seg=f"{g2[i]} · {personas[g2[i]]}",
                           margem=round(float(margem[i]), 3), alerta=alerta, obs=obs))
    res = pd.DataFrame(linhas)

    print(f"\nClassificação de {len(X)} municípios novos (modelo {mod['uf']} {mod['ano']}):\n")
    resumo = pd.DataFrame({"Município": nomes, "Grupo": res["grupo"], "Persona": res["persona"], "Margem": res["margem"], "Distancia": res["dist"], "Alerta": res["alerta"]})
    print(resumo.to_string(index=False))

    F = "Arial"; hf = Font(name=F, bold=True, color="FFFFFF", size=10); hfill = PatternFill("solid", fgColor="1F4E5F")
    bf = Font(name=F, size=10); thin = Side(style="thin", color="BFBFBF"); brd = Border(left=thin, right=thin, top=thin, bottom=thin)
    cores_alerta = {"Fronteira": "FFF2CC", "Atípico": "FCE4D6", "Fronteira + Atípico": "F8CBAD", "Dado inválido": "D9D9D9"}

    def cab(ws, row, vals):
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=row, column=j, value=v); c.font = hf; c.fill = hfill; c.border = brd
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    wb = Workbook(); ws = wb.active; ws.title = "Resultado"
    ws["A1"] = "Classificação de municípios novos"; ws["A1"].font = Font(name=F, size=14, bold=True, color="1F4E5F")
    ws["A2"] = f"Modelo: K-Means com K={len(centros)}, formado com {mod['n_por_grupo'] and sum(mod['n_por_grupo'])} municípios do {mod['uf']} ({mod['ano']}). Veja a aba 'Legenda' para entender cada coluna."
    ws["A2"].font = Font(name=F, size=9, italic=True)
    cab(ws, 4, ["Município"] + [VARIAVEIS[c] for c in cols] + ["Grupo", "Persona (nome do grupo)", "Distância ao centro do grupo", "2º grupo mais próximo", "Margem", "Alerta", "Como interpretar"])
    for i in range(len(X)):
        r = 5 + i
        vals = [nomes[i]] + [None if pd.isna(v) else float(v) for v in X.iloc[i].values] + [res.loc[i, k] for k in ("grupo", "persona", "dist", "seg", "margem", "alerta", "obs")]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=r, column=j, value=v); c.font = bf; c.border = brd; c.alignment = Alignment(vertical="top", wrap_text=(j >= 10))
            if 2 <= j <= 8: c.number_format = "0.0"
            if j == 13: c.number_format = "0.0%"
        a = res.loc[i, "alerta"]
        if a in cores_alerta: ws.cell(row=r, column=14).fill = PatternFill("solid", fgColor=cores_alerta[a])
    for j, w in enumerate([30] + [13] * 7 + [8, 38, 14, 40, 10, 18, 90], 1): ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[4].height = 58; ws.freeze_panes = "B5"

    wl = wb.create_sheet("Legenda")
    wl["A1"] = "Como ler a aba Resultado"; wl["A1"].font = Font(name=F, size=14, bold=True, color="1F4E5F")
    ev = mod.get("evidencia_fronteira")
    itens = [
        ("Município", "Nome informado no arquivo de entrada."),
        ("7 indicadores (%)", "Valores informados: reprovação (anos iniciais, anos finais, ensino médio), abandono (ensino médio) e distorção idade-série (anos iniciais, anos finais, ensino médio). Distorção idade-série = % de alunos com 2 anos ou mais de atraso em relação à idade esperada para a série."),
        ("Grupo", "Número do grupo em que o município foi colocado: aquele cujo perfil médio (centro) é mais parecido com o do município."),
        ("Persona (nome do grupo)", "Nome que demos ao grupo para facilitar a leitura. É um nome descritivo, não um julgamento."),
        ("Distância ao centro do grupo", f"Quão longe o município está do perfil médio do seu grupo, em desvios padrão (todos os indicadores combinados). Quanto menor, mais típico do grupo. Acima do limite do modelo ({p95:.2f}), o município é Atípico."),
        ("2º grupo mais próximo", "O segundo grupo mais parecido com o município. Importante quando o município está entre dois grupos."),
        ("Margem", f"Diferença relativa entre a distância ao 2º grupo e ao 1º. Perto de 0% = o município está na fronteira entre dois grupos; valores altos = pertence com clareza ao seu grupo."),
        ("Alerta: Fronteira", f"Margem abaixo de {lim:.0%}. O município está entre dois grupos e a classificação é menos estável." + (f" Entre os municípios reais do {mod['uf']} com esse alerta, só {ev['fronteira']:.0%} ficaram no mesmo grupo em {mod.get('ano_comparacao', 'outro ano')}, contra {ev['demais']:.0%} dos demais." if ev else "")),
        ("Alerta: Atípico", f"Distância ao centro maior que {p95:.1f} (valor que 95% dos municípios do {mod['uf']} não ultrapassam). Os valores do município fogem do padrão e a classificação é menos confiável."),
        ("Alerta: Dado inválido", "O município tem dado ausente, não numérico, negativo ou acima de 100% e não foi classificado."),
        ("Sem alerta", "Classificação com margem confortável e valores dentro do padrão."),
        ("Uso", "Os grupos servem para explorar e organizar a análise. Não devem ser usados para ranquear, punir ou distribuir recursos automaticamente."),
    ]
    cab(wl, 3, ["Termo", "O que significa"])
    for i, (a, b) in enumerate(itens, start=4):
        wl.cell(row=i, column=1, value=a).font = Font(name=F, size=10, bold=True)
        c = wl.cell(row=i, column=2, value=b); c.font = bf; c.alignment = Alignment(wrap_text=True, vertical="top")
        wl.cell(row=i, column=1).alignment = Alignment(vertical="top"); wl.cell(row=i, column=1).border = brd; c.border = brd
    wl.column_dimensions["A"].width = 32; wl.column_dimensions["B"].width = 120

    wp = wb.create_sheet("Perfil dos grupos")
    wp["A1"] = f"Perfil médio de cada grupo ({mod['uf']}, {mod['ano']}, rede pública), em %"; wp["A1"].font = Font(name=F, size=14, bold=True, color="1F4E5F")
    cab(wp, 3, ["Grupo", "Persona", "Nº de municípios"] + [VARIAVEIS[c] for c in cols])
    for g in range(len(centros)):
        for j, v in enumerate([g, personas[g], mod["n_por_grupo"][g]] + mod["perfil_medias"][g], 1):
            c = wp.cell(row=4 + g, column=j, value=v); c.font = bf; c.border = brd
            if j > 3: c.number_format = "0.00"
    r = 4 + len(centros)
    for j, v in enumerate(["", "Média do estado", sum(mod["n_por_grupo"])] + mod["media_uf"], 1):
        c = wp.cell(row=r, column=j, value=v); c.font = Font(name=F, size=10, bold=True); c.border = brd
        if j > 3: c.number_format = "0.00"
    for j, w in enumerate([8, 44, 14] + [14] * 7, 1): wp.column_dimensions[get_column_letter(j)].width = w
    wp.row_dimensions[3].height = 58

    saida = OUT_DIR / "classificacao_novos_municipios.xlsx"
    wb.save(saida)
    print(f"\nPlanilha gerada: {saida.resolve()}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "--consultar":
        consultar(" ".join(sys.argv[2:]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "--classificar":
        classificar(" ".join(sys.argv[2:]))
    else:
        main()
