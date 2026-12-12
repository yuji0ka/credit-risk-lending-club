"""
EDA_utils.py

Funções auxiliares de formatação, análise e visualização usadas no notebook 01_EDA.ipynb.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

AZUL, LARANJA, CINZA, TEXTO = "#257de0", "#f47230", "#c2c2c2", "#191919"
AZUIS = LinearSegmentedColormap.from_list("azuis", ["#cce3fd", "#519ced", "#0e3d7e"])
DIVERGENTE = LinearSegmentedColormap.from_list("divergente", ["#257de0", "#efefef", "#ec4647"])


def configurar_estilo():
    plt.rcParams.update({
        "figure.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": CINZA,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "text.color": TEXTO, "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


# ---------- Formatação ----------
def br(n):
    """1234567 -> 1.234.567"""
    return f"{n:,.0f}".replace(",", ".")


def dec(n, casas=1):
    """1234.5 -> 1.234,5"""
    return f"{n:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(p):
    """0.1319 -> 13,2%"""
    return f"{p:.1%}".replace(".", ",")


# ---------- Análise ----------
def contar_outliers(df, colunas):
    """Conta outliers pela regra do intervalo interquartil (1,5 x IQR)."""
    linhas = []
    for col in colunas:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        qtd = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        linhas.append({"coluna": col, "qtd_outliers": qtd, "percentual": qtd / len(df)})
    return pd.DataFrame(linhas).sort_values("percentual", ascending=False)


def faixas(serie, referencia, n=10):
    """Divide a série em até n faixas, com cortes calculados na referência (treino)."""
    cortes = np.unique(np.nanquantile(referencia, np.linspace(0, 1, n + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    if len(cortes) < 4:                    # variável concentrada em zero: 0, 1, 2, 3+
        return serie.clip(upper=3)
    return pd.cut(serie, cortes, labels=False)


def calcular_iv(grupo, alvo):
    """Information Value de uma variável já agrupada."""
    g = pd.crosstab(grupo, alvo) + 0.5     # evita divisão por zero
    bons, maus = g[0] / g[0].sum(), g[1] / g[1].sum()
    return ((bons - maus) * np.log(bons / maus)).sum()


def calcular_psi(referencia, atual):
    """Population Stability Index entre duas séries já agrupadas."""
    a, b = referencia.value_counts(normalize=True).align(atual.value_counts(normalize=True), fill_value=1e-4)
    return ((b - a) * np.log(b / a)).sum()


# ---------- Gráficos ----------
def _mil(v, _):
    return f"{v / 1000:.0f} mil" if v else "0"


def plot_numericas(df, colunas, nomes, ncols=3):
    """Boxplot e histograma de cada variável. O 1% mais alto é omitido apenas no gráfico."""
    nl = int(np.ceil(len(colunas) / ncols))
    fig = plt.figure(figsize=(13, 3.6 * nl))
    grade = fig.add_gridspec(nl, ncols, hspace=0.4, wspace=0.22)
    for i, col in enumerate(colunas):
        sub = grade[i // ncols, i % ncols].subgridspec(2, 1, height_ratios=[1, 5], hspace=0.05)
        box, hist = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        s = df[col].dropna()
        s = s[s <= s.quantile(0.99)]
        hist.hist(s, bins=25, color=AZUL, edgecolor="white", linewidth=0.8)
        box.boxplot(s, vert=False, widths=0.6, patch_artist=True,
                    flierprops={"marker": ".", "ms": 2, "mec": CINZA},
                    boxprops={"fc": "#cce3fd", "ec": AZUL}, medianprops={"color": TEXTO, "lw": 1.5},
                    whiskerprops={"color": AZUL}, capprops={"color": AZUL})
        box.set_xlim(hist.get_xlim())
        box.axis("off")
        box.set_title(nomes[col])
        hist.grid(axis="x", visible=False)
        hist.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        hist.yaxis.set_major_formatter(FuncFormatter(_mil))
        if s.max() > 10_000:
            hist.xaxis.set_major_locator(MaxNLocator(5))
            hist.xaxis.set_major_formatter(FuncFormatter(_mil))
    plt.show()


def plot_categoricas(df, colunas, nomes, ordens=None):
    """Proporção de clientes em cada categoria. ordens = {coluna: lista de categorias, de cima para baixo}."""
    fig, axs = plt.subplots(1, len(colunas), figsize=(16, 4.8), gridspec_kw={"wspace": 0.6})
    for ax, col in zip(axs, colunas):
        f = df[col].value_counts(normalize=True).sort_values()
        if ordens and col in ordens:
            f = f.reindex(ordens[col][::-1])
        b = ax.barh(f.index, f, color=AZUL, height=0.6)
        ax.bar_label(b, labels=[pct(v) for v in f], padding=4, fontsize=9)
        ax.set_title(nomes[col])
        ax.set_xlim(0, f.max() * 1.3)
        ax.set_xticks([])
        ax.grid(False)
    plt.show()


def plot_numericas_por_alvo(df, colunas, nomes, alvo="alvo"):
    """Histograma de quatro variáveis, normalizado dentro de cada grupo."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, col in zip(axs.flat, colunas):
        s = df[[col, alvo]].dropna()
        s = s[s[col] <= s[col].quantile(0.99)]
        for v, cor, nome in [(0, AZUL, "Bom pagador"), (1, LARANJA, "Inadimplente")]:
            sns.histplot(s.loc[s[alvo] == v, col], bins=14, binrange=(s[col].min(), s[col].max()), stat="density",
                         element="step", alpha=0.18, color=cor, lw=2, label=nome, ax=ax)
        ax.set_title(nomes[col])
        ax.set(xlabel="", ylabel="", yticks=[])
        ax.grid(False)
        if s[col].max() > 10_000:
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_formatter(FuncFormatter(_mil))
    axs[0, 0].legend(frameon=False)
    fig.tight_layout()
    plt.show()


def plot_taxa_por_faixa(df, colunas, nomes, alvo="alvo", ncols=3):
    """Taxa de inadimplência por faixa, do menor para o maior valor da variável."""
    media = df[alvo].mean()
    nl = int(np.ceil(len(colunas) / ncols))
    fig, axs = plt.subplots(nl, ncols, figsize=(13, 3.1 * nl), sharey=True)
    for ax, col in zip(axs.flat, colunas):
        t = df.groupby(faixas(df[col], df[col]))[alvo].mean()
        ax.plot(range(1, len(t) + 1), t.values, color=LARANJA, lw=2, marker="o", ms=6)
        ax.axhline(media, color="#8a8a8a", lw=1, ls="--")
        for x, v in [(1, t.iloc[0]), (len(t), t.iloc[-1])]:
            ax.annotate(pct(v), (x, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(nomes[col])
        ax.set_ylim(0, 0.23)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks([1, len(t)], ["menor", "maior"])
        ax.set_xlim(0.3, len(t) + 0.7)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Taxa de inadimplência por faixa (tracejado = média, {pct(media)})", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    plt.show()


def plot_taxa_por_categoria(df, colunas, nomes, alvo="alvo", minimo=100, ordens=None):
    """Taxa de inadimplência por categoria, com intervalo de confiança de 95%."""
    fig, axs = plt.subplots(1, len(colunas), figsize=(16, 4.8), gridspec_kw={"wspace": 0.6})
    for ax, col in zip(axs, colunas):
        g = df.groupby(col)[alvo].agg(["mean", "size"]).query("size >= @minimo").sort_values("mean")
        if ordens and col in ordens:
            g = g.reindex(ordens[col][::-1])
        erro = 1.96 * np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
        cores = [LARANJA if m == g["mean"].max() else AZUL for m in g["mean"]]
        ax.barh(g.index, g["mean"], xerr=erro, color=cores, height=0.6, error_kw={"lw": 1.2, "ecolor": TEXTO})
        for i, (m, e) in enumerate(zip(g["mean"], erro)):
            ax.text(m + e + 0.005, i, pct(m), va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1), zorder=5)
        ax.axvline(df[alvo].mean(), color="#8a8a8a", lw=1, ls="--")
        ax.set_title(nomes[col])
        ax.set_xlim(0, g["mean"].max() * 1.3)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", visible=False)
    plt.show()
