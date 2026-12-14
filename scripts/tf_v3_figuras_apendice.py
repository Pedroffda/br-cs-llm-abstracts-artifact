"""Trabalho final v3 -- Re-renderiza as 4 figuras exploratórias do Apêndice com rótulos em inglês
no padrão visual v3 (Okabe-Ito, STIXGeneral, PDF vetorial + PNG) diretamente a partir dos dados.

Figuras geradas em artigo-acl/figures/v3/ (não altera nenhuma figura original):
  1. figA1_corpus_by_year.{pdf,png}      (substitui fig1_corpus_por_ano.pdf)
  2. figA2_topic_clusters.{pdf,png}      (substitui fig12b_areas.pdf)
  3. figA3_openalex_subfields.{pdf,png}  (substitui fig23_subareas_openalex.pdf)
  4. figA4_drop_2026.{pdf,png}           (substitui fig15_queda2026.pdf)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TF = ROOT / "resultados/trabalho_final"
FIG_DIR = ROOT / "artigo-acl/figures/v3"

EN_COL = "#0072B2"
PT_COL = "#D55E00"
GRAY = "#707070"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {FIG_DIR / (stem + '.pdf')}")


def make_corpus_by_year() -> None:
    c = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz", usecols=["ano", "idioma"])
    counts = c.groupby(["ano", "idioma"]).size().unstack(fill_value=0).sort_index()

    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    for lang, col, mk, name in [
        ("en", EN_COL, "o", f"English ({int(counts['en'].sum()):,})"),
        ("pt", PT_COL, "s", f"Portuguese ({int(counts['pt'].sum()):,})"),
    ]:
        ax.plot(counts.index, counts[lang].values, color=col, marker=mk, ms=3.8, lw=1.4,
                mec="white", mew=0.5, label=name)
    ax.axvline(2022.9, color=GRAY, ls=":", lw=0.85)
    ax.text(2022.75, counts.values.max() * 0.96, "ChatGPT\n(Nov 2022)", fontsize=6.8,
            color=GRAY, ha="right", va="top")
    ax.annotate("Partial\n(Nov)", (2026, counts.loc[2026, "en"]), xytext=(-24, -18),
                textcoords="offset points", fontsize=6.6, color=GRAY,
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.6))
    ax.set_xlabel("Year")
    ax.set_ylabel("Abstracts per year")
    ax.set_ylim(0, counts.values.max() * 1.12)
    ax.set_xticks(range(2015, 2027, 2))
    ax.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "figA1_corpus_by_year")


def make_topic_clusters() -> None:
    c = pd.read_csv(TF / "clusters_resumo.csv")
    area_map = {
        "Dados / pesquisa (geral)": "Applied computing",
        "Software / engenharia": "Software engineering",
        "Educação": "Education",
        "LLMs / linguagem": "AI / LLMs",
        "IA / LLMs": "AI / LLMs",
        "Jogos": "Games / design",
        "Jogos / design": "Games / design",
        "Redes / IoT": "Networks / IoT",
        "Imagens / visão": "Images / vision",
        "Imagens / classificação": "Images / vision",
        "Aprendizado de máquina": "Machine learning",
        "Desempenho / sistemas": "Performance / systems",
        "Algoritmos / teoria": "Algorithms / theory",
    }
    c = c[c.rotulo.isin(area_map)].assign(area=lambda d: d.rotulo.map(area_map))
    p1, p0 = c.pct_recente / 100.0, c.pct_base / 100.0
    c["exc"] = 100.0 * (p1 - p0)
    c["ic"] = 100.0 * 1.96 * np.sqrt(p1 * (1.0 - p1) / c.n_recente + p0 * (1.0 - p0) / c.n_base)

    t = c.pivot_table(index="area", columns="idioma", values="exc")
    ic = c.pivot_table(index="area", columns="idioma", values="ic")
    ordem = t.mean(axis=1).sort_values().index
    t, ic = t.loc[ordem], ic.loc[ordem]

    fig, ax = plt.subplots(figsize=(4.4, 2.75))
    y = np.arange(len(t))
    dy = 0.17
    for lang, d, mk, col, name in [
        ("en", dy, "o", EN_COL, "English"),
        ("pt", -dy, "s", PT_COL, "Portuguese"),
    ]:
        ok = t[lang].notna().values
        ax.errorbar(t[lang][ok], y[ok] + d, xerr=ic[lang][ok], fmt=mk, ms=4.8, color=col,
                    mec="white", mew=0.6, ecolor=col, elinewidth=1.0, capsize=0, zorder=3, label=name)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_yticks(y, t.index, fontsize=7.8)
    ax.set_xlim(-0.5, 22.0)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xticks([0, 5, 10, 15, 20], ["0", "+5", "+10", "+15", "+20"])
    ax.set_xlabel("Increase in abstracts with marker, 2021–22 to 2025–26 (pp)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E5E7EB", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save_fig(fig, "figA2_topic_clusters")


def make_openalex_subfields() -> None:
    df = pd.read_csv(TF / "clusters_alternativas.csv")
    s = df[df.metodo == "Subárea OpenAlex"].copy()
    short_names = {
        "Computer Vision and Pattern Recognition": "Computer Vision & Pattern Rec.",
        "Computer Networks and Communications": "Computer Networks & Comm.",
        "Computational Theory and Mathematics": "Computational Theory & Math",
        "Computer Science Applications": "CS Applications",
        "Human-Computer Interaction": "Human-Computer Interaction",
        "Hardware and Architecture": "Hardware & Architecture",
        "Information Systems": "Information Systems",
        "Artificial Intelligence": "Artificial Intelligence",
        "Signal Processing": "Signal Processing",
        "Software": "Software",
    }
    s["subfield"] = s.grupo.map(short_names).fillna(s.grupo)
    p1, p0 = s.pct_rec / 100.0, s.pct_base / 100.0
    s["ic"] = 100.0 * 1.96 * np.sqrt(p1 * (1.0 - p1) / s.n_rec + p0 * (1.0 - p0) / s.n_base)

    t = s.pivot_table(index="subfield", columns="idioma", values="aumento")
    ic = s.pivot_table(index="subfield", columns="idioma", values="ic")
    ordem = t.mean(axis=1).sort_values().index
    t, ic = t.loc[ordem], ic.loc[ordem]

    fig, ax = plt.subplots(figsize=(4.6, 2.75))
    y = np.arange(len(t))
    dy = 0.17
    for lang, d, mk, col, name in [
        ("en", dy, "o", EN_COL, "English"),
        ("pt", -dy, "s", PT_COL, "Portuguese"),
    ]:
        if lang not in t:
            continue
        ok = t[lang].notna().values
        ax.errorbar(t[lang][ok], y[ok] + d, xerr=ic[lang][ok], fmt=mk, ms=4.8, color=col,
                    mec="white", mew=0.6, ecolor=col, elinewidth=1.0, capsize=0, zorder=3, label=name)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_yticks(y, t.index, fontsize=7.6)
    ax.set_xlim(-0.5, 21.0)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xticks([0, 5, 10, 15, 20], ["0", "+5", "+10", "+15", "+20"])
    ax.set_xlabel("Increase in abstracts with marker, 2021–22 to 2025–26 (pp)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E5E7EB", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save_fig(fig, "figA3_openalex_subfields")


def make_drop_2026() -> None:
    d = pd.read_csv(TF / "queda2026_decomposicao.csv")
    d = d.set_index("idioma").loc[["en", "pt"]].reset_index()

    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    x = np.arange(2)
    w = 0.32
    b1 = ax.bar(x - w / 2 - 0.02, d.efeito_composicao_pp, w, color="#A8A8A8", edgecolor="black", lw=0.6,
                label="Venue composition")
    b2 = ax.bar(x + w / 2 + 0.02, d.efeito_dentro_evento_pp, w, color=EN_COL, edgecolor="black", lw=0.6,
                label="Within-venue turnover")
    ax.axhline(0, color="black", lw=0.8)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v - 0.25, f"{v:.1f}",
                    ha="center", va="top", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x, ["English\n(31 venues)", "Portuguese\n(19 venues)"])
    ax.set_ylabel("2025 to 2026 change (pp)")
    ax.set_ylim(-8.4, 0.5)
    ax.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=7.1)
    fig.tight_layout()
    save_fig(fig, "figA4_drop_2026")


def main() -> None:
    apply_style()
    make_corpus_by_year()
    make_topic_clusters()
    make_openalex_subfields()
    make_drop_2026()


if __name__ == "__main__":
    main()
