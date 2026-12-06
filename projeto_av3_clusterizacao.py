"""

python -m pip install pandas numpy scikit-learn matplotlib openpyxl

python projeto_av3_clusterizacao.py

python projeto_av3_clusterizacao.py --consultar "Londrina"

python projeto_av3_clusterizacao.py --classificar novos_municipios_exemplo.xlsx

"""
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
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = Path(".")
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
# "Assinatura" de cada persona: quais indicadores (padronizados) a caracterizam.
# sinal +1 = a persona tem esses indicadores ALTOS; -1 = BAIXOS.
# Os grupos do K-Means são associados às personas pela melhor combinação dessas assinaturas,
# então o nome acompanha o perfil do grupo mesmo que os dados (ou a ordem dos grupos) mudem.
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
        fig.savefig(OUT_DIR / nome, dpi=170, facecolor=SUPERFICIE)
    plt.close(fig)


# ---------------------------------------------------------------- estilo dos gráficos
# Tema escuro. Cores dos grupos validadas para daltonismo e contraste sobre o fundo preto.
COR_GRUPO = ["#338ced", "#e76624", "#00a888"]
SUPERFICIE, TINTA, TINTA2 = "#0f0f0f", "#efefef", "#9c9c9c"
GRADE, EIXO = "#242424", "#3a3a3a"
FONTE_DADOS = "Fonte: INEP, Indicadores Educacionais (rede pública, urbana + rural)."
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": EIXO, "axes.labelcolor": TINTA2, "axes.linewidth": 1,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 8, "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
})


def _br(x, casas=2):
    """Número com vírgula decimal (padrão brasileiro)."""
    return f"{x:.{casas}f}".replace(".", ",")


def _cabecalho(fig, titulo, subtitulo, rodape, x0=0.055):
    fig.text(x0, 0.965, titulo, fontsize=16, fontweight="semibold", color=TINTA, va="top")
    fig.text(x0, 0.905, subtitulo, fontsize=10.5, color=TINTA2, va="top", linespacing=1.45)
    fig.text(x0, 0.022, rodape, fontsize=8.5, color=TINTA2, va="bottom", linespacing=1.45)


def _eixo_limpo(ax, grade="y"):
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    if grade:
        ax.grid(axis=grade, color=GRADE, linewidth=1)
        ax.set_axisbelow(True)


def _legenda_topo(fig, itens, y, x0=0.055, ncol=None):
    """itens: lista de (cor, texto, marcador). Legenda horizontal logo abaixo do subtítulo."""
    from matplotlib.lines import Line2D
    alcas = [Line2D([], [], ls="none", marker=m, ms=(11 if m == "o" else 15), mfc=c, mec=(SUPERFICIE if m == "o" else c),
                    mew=(1.5 if m == "o" else 2.2)) for c, _, m in itens]
    fig.legend(alcas, [t for _, t, _ in itens], loc="upper left", bbox_to_anchor=(x0 - 0.008, y), ncol=ncol or len(itens),
               frameon=False, fontsize=10, labelcolor=TINTA, handletextpad=0.4, columnspacing=1.8, borderaxespad=0)


def grafico_silhueta(sil: dict):
    ks, vs = list(sil), list(sil.values())
    k_melhor = max(sil, key=sil.get)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.07, right=0.965, top=0.8, bottom=0.17)
    _eixo_limpo(ax)
    teto = max(0.4, max(vs) + 0.08)
    ax.axhline(0.3, color=TINTA2, lw=1, alpha=0.6, zorder=1)
    ax.text(ks[-1] + 0.35, 0.305, "abaixo de 0,3 os grupos se sobrepõem", ha="right", va="bottom", fontsize=9, color=TINTA2)
    ax.plot(ks, vs, color=COR_GRUPO[0], lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(ks, vs, s=64, color=COR_GRUPO[0], edgecolor=SUPERFICIE, linewidth=2, zorder=3)
    ax.scatter([K_FINAL], [sil[K_FINAL]], s=190, color=COR_GRUPO[0], edgecolor=SUPERFICIE, linewidth=2.5, zorder=4)
    ax.annotate(f"K = {K_FINAL}: escolhido\nsilhueta {_br(sil[K_FINAL])}", xy=(K_FINAL, sil[K_FINAL]), xytext=(14, 22),
                textcoords="offset points", fontsize=10, fontweight="semibold", color=TINTA,
                arrowprops=dict(arrowstyle="-", color=TINTA2, lw=1, shrinkA=2, shrinkB=8))
    if k_melhor != K_FINAL:
        ax.annotate(f"Maior silhueta\nK = {k_melhor}: {_br(sil[k_melhor])}", xy=(k_melhor, sil[k_melhor]), xytext=(0, -26),
                    textcoords="offset points", ha="center", va="top", fontsize=9.5, color=TINTA2,
                    arrowprops=dict(arrowstyle="-", color=TINTA2, lw=1, shrinkA=2, shrinkB=6))
    ax.set_xlim(ks[0] - 0.6, ks[-1] + 0.4); ax.set_ylim(0, teto)
    ax.set_xticks(ks)
    ax.set_yticks(np.arange(0, teto + 1e-9, 0.1))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _br(v, 1)))
    ax.set_xlabel("Número de grupos (K)", fontsize=10, labelpad=8)
    _cabecalho(fig, "Quantos grupos usar?",
               f"Silhueta (0 a 1) de cada número de grupos testado: quanto mais alto, mais separados. {UF}, {ANO_PRINCIPAL}.",
               FONTE_DADOS)
    _salvar_fig(fig, "fig1_silhueta_por_k.png")


def grafico_mapa(P, grupos, centros_P, var, sil_final):
    fig, ax = plt.subplots(figsize=(10, 7.6))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.8, bottom=0.1)
    for lado in ("top", "right", "left", "bottom"):
        ax.spines[lado].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    import matplotlib.patheffects as pe
    for g in range(K_FINAL):
        m = grupos == g
        ax.scatter(P[m, 0], P[m, 1], s=34, color=COR_GRUPO[g], alpha=0.85, edgecolor=SUPERFICIE, linewidth=0.7, zorder=2)
    for g in range(K_FINAL):
        cx, cy = centros_P[g]
        ax.scatter(cx, cy, s=330, color=COR_GRUPO[g], edgecolor=SUPERFICIE, linewidth=3, zorder=4)
        ax.scatter(cx, cy, s=330, facecolor="none", edgecolor=TINTA, linewidth=1, zorder=5)
        ax.annotate(PERSONAS[g], (cx, cy), xytext=(0, 17), textcoords="offset points", ha="center", va="bottom",
                    fontsize=10.5, fontweight="semibold", color=TINTA, zorder=6,
                    path_effects=[pe.withStroke(linewidth=4, foreground=SUPERFICIE)])
    # Setas que explicam os eixos em linguagem simples
    pad = dict(fontsize=9.5, color=TINTA2, transform=ax.transAxes)
    ax.text(1, -0.035, "indicadores piores em geral  →", ha="right", va="top", **pad)
    ax.text(0, -0.035, "←  indicadores melhores em geral", ha="left", va="top", **pad)
    ax.text(-0.035, 1, "↑ mais reprovação e abandono\nnos anos finais e no médio", ha="right", va="top", rotation=90, **pad)
    ax.text(-0.035, 0, "↓ mais distorção idade-série", ha="right", va="bottom", rotation=90, **pad)
    n = [int((grupos == g).sum()) for g in range(K_FINAL)]
    _cabecalho(fig, f"Os {len(grupos)} municípios do {UF} em {K_FINAL} perfis de fluxo escolar",
               "Cada ponto é um município; pontos próximos têm indicadores parecidos. Círculo grande = perfil médio do grupo.",
               f"7 indicadores resumidos em 2 eixos (PCA, {var[:2].sum():.0%} da informação). Silhueta {_br(sil_final)}. "
               f"{FONTE_DADOS} {ANO_PRINCIPAL}.")
    _legenda_topo(fig, [(COR_GRUPO[g], f"{PERSONAS[g]} ({n[g]})", "o") for g in range(K_FINAL)], y=0.865)
    _salvar_fig(fig, "fig2_pca_grupos.png")


def grafico_perfil(base: pd.DataFrame):
    """Dot plot: média real (%) de cada indicador por grupo, comparada com a média do estado."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    blocos = [("Reprovação e abandono", ["reprov_ai", "reprov_af", "reprov_med", "aband_med"]),
              ("Distorção idade-série", ["dist_ai", "dist_af", "dist_med"])]
    rotulo = {"reprov_ai": "Reprovação · anos iniciais", "reprov_af": "Reprovação · anos finais",
              "reprov_med": "Reprovação · ensino médio", "aband_med": "Abandono · ensino médio",
              "dist_ai": "Distorção · anos iniciais", "dist_af": "Distorção · anos finais", "dist_med": "Distorção · ensino médio"}
    medias = base.groupby("grupo")[COLS].mean()
    media_uf = base[COLS].mean()
    desloc = np.linspace(0.22, -0.22, K_FINAL)  # grupo 0 em cima, na mesma ordem da legenda

    fig, axs = plt.subplots(2, 1, figsize=(10.5, 8.4), gridspec_kw=dict(height_ratios=[4, 3], hspace=0.42))
    fig.subplots_adjust(left=0.24, right=0.955, top=0.79, bottom=0.09)
    for ax, (nome_bloco, cols) in zip(axs, blocos):
        _eixo_limpo(ax, grade="x")
        ax.spines["bottom"].set_visible(False)
        xmax = max(medias[cols].values.max(), media_uf[cols].max()) * 1.15
        for i, c in enumerate(cols):
            y = -i
            ax.plot([media_uf[c]] * 2, [y - 0.38, y + 0.38], color=TINTA, lw=2.2, solid_capstyle="round", zorder=3)
            for g in range(K_FINAL):
                ax.scatter(medias.loc[g, c], y + desloc[g], s=105, color=COR_GRUPO[g], edgecolor=SUPERFICIE, linewidth=2, zorder=4)
            g_max = int(medias[c].idxmax())
            ax.text(medias.loc[g_max, c] + xmax * 0.018, y + desloc[g_max], _br(medias.loc[g_max, c], 1) + "%",
                    va="center", fontsize=9, color=TINTA, fontweight="semibold", zorder=5)
        ax.set_yticks([-i for i in range(len(cols))])
        ax.set_yticklabels([rotulo[c] for c in cols], fontsize=10, color=TINTA)
        ax.set_ylim(-len(cols) + 0.5, 0.5)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{_br(v, 0 if v == int(v) else 1)}%"))
        ax.set_title(nome_bloco, loc="left", fontsize=11.5, fontweight="semibold", color=TINTA, pad=10)
    _cabecalho(fig, "O que caracteriza cada grupo",
               f"Média de cada indicador por grupo (% de alunos). Mais à direita = pior. Traço = média do {UF}.",
               "Distorção idade-série: % de alunos com 2 anos ou mais de atraso para a série.  "
               + FONTE_DADOS + f" {ANO_PRINCIPAL}.")
    _legenda_topo(fig, [(COR_GRUPO[g], PERSONAS[g], "o") for g in range(K_FINAL)] + [(TINTA, f"Média do {UF}", "|")], y=0.87)
    _salvar_fig(fig, "fig3_perfil_grupos.png")


def _achar(nome_modelo: str, ano: int) -> Path:
    nome = nome_modelo.format(ano=ano)
    achados = list(DATA_DIR.rglob(nome))
    if not achados:
        raise FileNotFoundError(f"Arquivo não encontrado: {nome} (procurado em {DATA_DIR.resolve()})")
    return achados[0]


def _ler_inep(caminho: Path) -> pd.DataFrame:
    """Os arquivos do INEP têm título nas linhas iniciais; os nomes técnicos das colunas estão na linha 9."""
    df = pd.read_excel(caminho, header=8)
    df = df[pd.to_numeric(df["NU_ANO_CENSO"], errors="coerce").notna()].copy()
    return df


def montar_base(ano: int) -> pd.DataFrame:
    """Uma linha por município do UF escolhido, rede pública, localização total."""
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


def silhueta_por_k(Z, ks=range(2, 9)):
    return {k: silhouette_score(Z, KMeans(k, n_init=50, random_state=SEED).fit_predict(Z)) for k in ks}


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
    """Devolve, para cada persona (0..K-1), o índice do grupo do K-Means que melhor corresponde a ela.
    Usa as ASSINATURAS e o algoritmo húngaro (cada persona recebe um grupo diferente).
    Se K não bater com o número de personas, ordena pela média dos centros e avisa."""
    if len(centros_z) != len(PERSONAS):
        print(f"AVISO: K={len(centros_z)} mas há {len(PERSONAS)} personas definidas; "
              "grupos ordenados pela média dos indicadores e os nomes precisam ser revistos.")
        return np.argsort(centros_z.mean(axis=1))
    idx = {c: i for i, c in enumerate(COLS)}
    S = np.array([[sinal * centros_z[g, [idx[c] for c in cols]].mean() for sinal, cols in ASSINATURAS.values()]
                  for g in range(len(centros_z))])  # S[grupo, persona]
    grupos, personas = linear_sum_assignment(-S)
    ordem = np.empty(len(PERSONAS), dtype=int)
    ordem[personas] = grupos
    # Confere se a persona escolhida é de fato a que mais combina com cada grupo; se não, o perfil mudou.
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
    # O sinal de cada eixo do PCA é arbitrário; fixamos para o gráfico ler sempre igual:
    # eixo 1 cresce com "indicadores piores", eixo 2 cresce com reprovação no ensino médio.
    sinais = np.sign([pca2.components_[0].sum(), pca2.components_[1][COLS.index("reprov_med")]])
    pca2.components_ *= np.where(sinais == 0, 1, sinais)[:, None]
    P = pca2.transform(Z)
    cargas = pd.DataFrame(pca2.components_.T, index=COLS, columns=["PC1", "PC2"]).round(2)
    cargas.to_csv(OUT_DIR / "pca_cargas.csv", encoding="utf-8-sig")

    sil = silhueta_por_k(Z)
    print("Silhueta por K:", {k: round(v, 3) for k, v in sil.items()})
    grafico_silhueta(sil)
    for k, v in sil.items():
        resultados.append(("Escolha de K", f"Silhueta K={k}", round(v, 3), "Quanto maior, melhor (máx. 1)"))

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


    grafico_mapa(P, base["grupo"].values, pca2.transform(centros), var, sil_final)
    grafico_perfil(base)

    pd.DataFrame({"K": list(sil), "silhueta": [round(v, 4) for v in sil.values()]}).to_csv(
        OUT_DIR / "dados_grafico_silhueta_por_k.csv", index=False, encoding="utf-8-sig")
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

    m_ari, s_ari = estabilidade_bootstrap(Z, K_FINAL)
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
    """Demonstração: mostra o grupo (persona) de um município e compara com a média do grupo e do estado.
    Uso: python projeto_av3_clusterizacao.py --consultar "Londrina"
    (rode o script sem argumentos antes, para gerar a pasta 'saida')"""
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
    """Gera saida/LEIA-ME.txt explicando cada arquivo e cada termo técnico.
    var_pc12 e sil_final vêm da execução atual, para o texto não ficar desatualizado."""
    def br(x, casas=2):  # número com vírgula decimal
        return f"{x:.{casas}f}".replace(".", ",")

    if GERAR_FIGURAS:
        figuras = f"""FIGURAS (geradas porque GERAR_FIGURAS = True no topo do script)
fig1_silhueta_por_k.png ... silhueta para cada número de grupos K (quanto maior, mais separados os grupos).
fig2_pca_grupos.png ....... mapa dos municípios nos 2 eixos do PCA, coloridos por grupo; o "X" é o centro de cada grupo.
fig3_perfil_grupos.png .... média (%) de cada indicador em cada grupo, comparada com a média do {UF} (traço preto).

DADOS DAS FIGURAS (para montar seus próprios gráficos)"""
    else:
        figuras = """DADOS PARA MONTAR SEUS PRÓPRIOS GRÁFICOS (as imagens não foram geradas porque GERAR_FIGURAS = False no topo do script)"""
    qualidade_sil = "grupos bem separados" if sil_final >= 0.5 else "separação razoável" if sil_final >= 0.3 else "grupos que se sobrepõem"

    texto = f"""LEIA-ME - O QUE É CADA ARQUIVO E CADA TERMO
==========================================
Projeto: perfis de fluxo escolar dos municípios do {UF} (dados do INEP, ano {ANO_PRINCIPAL}).

ARQUIVOS GERADOS (nesta pasta)
------------------------------
{figuras}
dados_grafico_silhueta_por_k.csv ........ K e silhueta: gráfico de linha "quantos grupos?" (quanto maior a silhueta, mais separados os grupos).
dados_grafico_mapa_pca_municipios.csv ... PC1, PC2, grupo e persona de cada município: gráfico de dispersão (mapa dos municípios).
dados_grafico_mapa_pca_centros.csv ...... PC1 e PC2 do centro de cada grupo: os "X" do mapa.
dados_grafico_perfil_grupos_zscore.csv .. desvio de cada indicador em relação à média do estado, por grupo (acima de 0 = mais alto que a média): gráfico de barras.

municipios_{UF}_{ANO_PRINCIPAL}_com_grupo.csv ... a lista dos municípios com os 7 indicadores, o número do grupo e o nome (persona).
perfil_grupos_medias.csv ....... média dos 7 indicadores em cada grupo (em %), com o número de municípios.
perfil_grupos_desvios.csv ...... desvio padrão dos indicadores em cada grupo (quanto os municípios do grupo variam entre si).
resultados_testes.csv .......... todas as medidas de qualidade e de teste do modelo (ver glossário abaixo).
casos_teste_holdout.csv ........ os municípios usados no teste 80/20 e o grupo atribuído a cada um.
comparacao_anos.csv ............ grupo de cada município em {ANO_PRINCIPAL} e em {ANO_COMPARACAO}.
medias_por_ano.csv ............. média de cada indicador nos dois anos.
pca_cargas.csv ................. quanto cada indicador pesa nos dois eixos do mapa (fig2).
base_{UF}_{ANO_PRINCIPAL}.csv ................ a base limpa usada pelo modelo (antes dos grupos).
modelo_kmeans.json ............. o modelo treinado (usado no modo --classificar).

OS 7 INDICADORES (todos em %, rede pública, urbana + rural)
-----------------------------------------------------------
Reprovação: % de alunos reprovados no fim do ano (anos iniciais, anos finais e ensino médio).
Abandono (ensino médio): % de alunos que abandonaram a escola durante o ano.
Distorção idade-série: % de alunos com 2 anos ou mais de atraso em relação à idade esperada para a série.

OS 3 GRUPOS (PERSONAS)
----------------------
""" + "\n".join(f"Grupo {g}: {PERSONAS[g]}\n    {DESCRICAO_PERSONAS[g]}" for g in range(K_FINAL)) + f"""

GLOSSÁRIO
---------
Clusterização / agrupamento: técnica de IA que junta itens parecidos em grupos, sem que ninguém diga antes a resposta certa
    (aprendizado não supervisionado).
K-Means: o algoritmo usado. Ele escolhe K "centros" e coloca cada município no grupo do centro mais próximo, ajustando os centros até estabilizar.
K: número de grupos. Aqui, K = {K_FINAL}.
Centro (centroide): o perfil médio de um grupo. É o "X" do gráfico fig2.
Padronização (z-score): transformar cada indicador para média 0 e desvio padrão 1, para que indicadores com valores grandes (distorção)
    não pesem mais que os pequenos (abandono).
PCA (análise de componentes principais): resume os 7 indicadores em 2 eixos para dar para desenhar o mapa. Não muda os grupos, só a visualização.
Variância explicada: quanto da informação original os 2 eixos do mapa guardam (aqui, {var_pc12:.0%}).
Coeficiente de silhueta: de -1 a 1, mede se os municípios estão bem encaixados em seu grupo e longe dos outros.
    Perto de 1 = grupos bem separados. Abaixo de 0,3 = grupos que se sobrepõem. Aqui, {br(sil_final)} ({qualidade_sil}).
Holdout 80/20: o modelo é treinado com 80% dos municípios e testado nos 20% que ele nunca viu.
Bootstrap (reamostragem): repetir o treino 50 vezes com amostras sorteadas, para ver se os grupos mudam muito por acaso.
ARI (índice de Rand ajustado): mede se dois agrupamentos formam os mesmos grupos. 1 = idênticos; perto de 0 = sem relação.
Agrupamento hierárquico (Ward): outro algoritmo, usado só para comparar com o K-Means.
Margem / caso de fronteira: diferença entre a distância ao grupo mais próximo e ao segundo mais próximo. Margem menor que {LIMIAR_FRONTEIRA:.0%}
    significa que o município está entre dois grupos (menos estável).
Atípico: município muito distante do centro do seu grupo (mais que 95% dos municípios do {UF}); a classificação é menos confiável.

MODO "CLASSIFICAR NA HORA"
-------------------------
python projeto_av3_clusterizacao.py --classificar novos_municipios_exemplo.xlsx
Lê um arquivo com municípios novos (nome + os 7 indicadores), classifica cada um e gera a planilha
saida/classificacao_novos_municipios.xlsx (abas: Resultado, Legenda, Perfil dos grupos).

AVISO
-----
Os grupos servem para explorar e organizar a análise. Não devem ser usados para ranquear, punir ou distribuir recursos automaticamente.
"""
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
    """Classifica municípios NOVOS com o modelo salvo e gera saida/classificacao_novos_municipios.xlsx."""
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
    resumo = pd.DataFrame({"Município": nomes, "Grupo": res["grupo"], "Persona": res["persona"], "Margem": res["margem"], "Alerta": res["alerta"]})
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
        ("Distância ao centro do grupo", "Quão longe o município está do perfil médio do seu grupo, em desvios padrão (todos os indicadores combinados). Quanto menor, mais típico do grupo."),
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
