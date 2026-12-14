"""ACL paper v3 figures (CPU-only, read-only over v3 results).

Visual design follows reference papers in the literature:
  - Liang et al. (Nature Human Behaviour 2025; arXiv:2404.01268): small-multiple time series,
    shaded uncertainty bands, ChatGPT release line, direct line labels.
  - Kobak et al. (Science Advances 2025; arXiv:2406.07016): marker frequency over time with
    dashed counterfactual + highlighted excess gap, and log-log excess vocabulary scatter.
  - RAID (Dugan et al., ACL 2024; arXiv:2405.07940): clean annotated generator x mode heatmaps.
  - Binoculars (Hans et al., ICML 2024; arXiv:2401.12070) & Fast-DetectGPT (Bao et al., ICLR 2024;
    arXiv:2310.05130): overlapping human vs. machine score histograms and log-FPR ROC curves
    with the 5% FPR operating point marked.

Outputs:
  - Vector PDF + 200-dpi PNG in `artigo-acl/figures/v3/`
  - Combined `artigo-acl/figures/v3/preview.pdf` with one-line visual reference note per figure.

Usage:
    .venv/bin/python scripts/tf_v3_figuras.py                      # all ready figures + preview.pdf
    .venv/bin/python scripts/tf_v3_figuras.py --list               # list figure names
    .venv/bin/python scripts/tf_v3_figuras.py fig1_real_sinalizacao fig7_marcadores_ano
    .venv/bin/python scripts/tf_v3_figuras.py fig8_baselines --preview  # after FILA_C_CONCLUIDA exists
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "resultados" / "trabalho_final"
V3 = RES / "v3"
BASE_DIR = V3 / "baselines"
FILA_C_FLAG = V3 / "FILA_C_CONCLUIDA"
OUT_DIR = ROOT / "artigo-acl" / "figures" / "v3"

# ACL column widths (inches)
COL1 = 3.25
COL2 = 6.6

# Restrained colorblind-safe Okabe-Ito palette shared across all figures
C_EN = "#0072B2"       # English (always Blue)
C_PT = "#D55E00"       # Portuguese (always Vermilion)
C_TEAL = "#007A5E"     # Dark Teal (high luminance contrast in B&W)
C_GOLD = "#E6A82E"     # Light Warm Gold (lightest in B&W)
C_WINE = "#882255"     # Highlight accent for convergence failures
C_SKY = "#56B4E9"      # Secondary accent (baselines ROC)
C_PURPLE = "#CC79A7"   # Secondary accent (baselines ROC)
C_SLATE = "#333333"    # Dark neutral
C_MID = "#707070"      # Mid gray (reference lines, secondary series)
C_LGRAY = "#CFCFCF"    # Light gray (background points, shading)

LANG_COLOR = {"en": C_EN, "pt": C_PT}
LANG_MARKER = {"en": "o", "pt": "s"}
LANG_LABEL = {"en": "English", "pt": "Portuguese"}

GEN_ORDER = ["gemini", "opus", "gpt54", "gpt", "gpt4o", "qwen"]
GEN_LABEL = {
    "gemini": "Gemini",
    "opus": "Claude Opus (ref.)",
    "gpt54": "GPT-5.4",
    "gpt": "GPT-5.4-mini",
    "gpt4o": "GPT-4o-mini",
    "qwen": "Qwen2.5-7B",
}
GEN_SHORT = {
    "gemini": "Gemini",
    "opus": "Claude Opus",
    "gpt54": "GPT-5.4",
    "gpt": "GPT-5.4-mini",
    "gpt4o": "GPT-4o-mini",
    "qwen": "Qwen2.5-7B",
}

MODE_ORDER = ["polir", "reescrever", "formal", "traduzir"]
MODE_LABEL = {
    "polir": "Polish",
    "reescrever": "Rewrite",
    "formal": "Journal",
    "traduzir": "Translate",
}

PREVIEW_REFS: dict[str, str] = {
    "fig1_real_sinalizacao": "Ref. model: Liang et al. (NHB 2025, Fig. 1) — small multiples, uncertainty bands, ChatGPT release line, direct labels",
    "fig2_transferencia_geradores": "Ref. model: RAID (Dugan et al., ACL 2024) — cross-generator transfer at 5% FPR with 95% CI & LOGO retraining",
    "fig3_modos_edicao": "Ref. model: RAID (Dugan et al., ACL 2024, Fig. 6) — borderless annotated generator × mode heatmap (B&W-safe luminance)",
    "fig4_controle_mt": "Ref. model: Binoculars (ICML 2024, Fig. 1) — controlled comparison across regimes with 95% CIs & 5% FPR line",
    "fig5_xlmr_estabilidade": "Ref. model: Kobak et al. (2025) / Liang et al. (2025) — minimalist despined small-multiple strip plots with direct callouts",
    "fig6_xlmr_distribuicao": "Ref. model: Fast-DetectGPT (ICLR 2024, Fig. 1) — overlapping pre-LLM vs. 2025 score histograms with threshold & direct labels",
    "fig7_marcadores_ano": "Ref. model: Kobak et al. (Science Advances 2025, Figs. 2a & 5a) — counterfactual excess gap + log-log excess vocabulary scatter",
    "fig8_baselines": "Ref. model: Binoculars (ICML 2024, Fig. 3) & Fast-DetectGPT (ICLR 2024, Fig. 3) — log-FPR ROC curves with 5% FPR point",
}

TOK = re.compile(r"[a-zà-öø-ÿ]+(?:-[a-zà-öø-ÿ]+)*")


def aplicar_estilo() -> None:
    """Minimalist Times-compatible ACL typography (8-9 pt, 1-1.5 pt lines, no top/right spines)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.7,
        "text.color": "#111111",
        "axes.labelcolor": "#111111",
        "axes.edgecolor": "#222222",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "lines.linewidth": 1.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def tpr_at_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def panel_header(ax: plt.Axes, text: str, color: str = "#111111") -> None:
    """Clean left-aligned panel identifier above axes (not a figure title)."""
    ax.set_title(text, loc="left", fontsize=9.0, fontweight="bold", color=color, pad=6)


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1: Flagged real abstracts by year (2018-2026), EN x PT
# Visual model: Liang et al. (NHB 2025, Fig. 1)
# ──────────────────────────────────────────────────────────────────────────────
def fig1_real_sinalizacao() -> plt.Figure:
    """Flagged fraction of real abstracts (2018-2026): TF-IDF-w vs XLM-R fix (5 seeds)."""
    tf = pd.read_csv(RES / "detector_real_xlmr.csv")
    xa = pd.read_csv(V3 / "xlmr_sementes_real_ano.csv")
    xf = (
        xa[xa.variante == "fix"]
        .groupby(["idioma", "ano"])["sinal_Lreal"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    df = tf[["idioma", "ano", "n", "tfidf_w"]].merge(xf, on=["idioma", "ano"]).sort_values("ano")

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.55), sharey=True)
    for ax, lang, tag in zip(axes, ("en", "pt"), ("(a) English", "(b) Portuguese")):
        g = df[df.idioma == lang]
        col = LANG_COLOR[lang]
        mk = LANG_MARKER[lang]

        # XLM-R fix: 5-seed min-max band + solid line
        ax.fill_between(
            g.ano, g["min"] * 100, g["max"] * 100,
            color=col, alpha=0.20, lw=0, zorder=2,
        )
        ax.plot(
            g.ano, g["mean"] * 100, color=col, ls="-", lw=1.45,
            marker=mk, ms=4.2, mfc=col, mec="white", mew=0.45, zorder=4,
        )

        # TF-IDF word: dashed line + thin 95% Wilson CI error bars (n=800/year)
        tf_pct = g["tfidf_w"].values * 100.0
        tf_lo, tf_hi = [], []
        for p, n in zip(g["tfidf_w"].values, g["n"].values):
            lo, hi = wilson_ci(p * n, int(n))
            tf_lo.append(max(0.0, (p - lo) * 100.0))
            tf_hi.append(max(0.0, (hi - p) * 100.0))
        ax.errorbar(
            g.ano, tf_pct, yerr=[tf_lo, tf_hi],
            fmt="none", ecolor=C_MID, elinewidth=0.7, capsize=1.6, zorder=2.5,
        )
        ax.plot(
            g.ano, tf_pct, color=C_SLATE, ls="--", lw=1.15,
            marker=mk, ms=4.0, mfc="white", mec=C_SLATE, mew=0.95, zorder=3,
        )

        # Gray reference lines & short on-chart annotations
        ax.axhline(5.0, color=C_MID, ls=":", lw=0.85, zorder=1)
        ax.axvline(2022.9, color=C_MID, ls="--", lw=0.85, zorder=1)
        ax.text(2017.85, 7.2, "expected FPR 5%", fontsize=8.0, color=C_MID, va="bottom")
        ax.text(2022.75, 77.5, "ChatGPT release\n(Nov 2022)", fontsize=8.0, color=C_MID,
                ha="right", va="top", linespacing=1.1)

        # Direct line labels (no legend box!)
        r25 = g[g.ano == 2025].iloc[0]
        r26 = g[g.ano == 2026].iloc[0]
        if lang == "en":
            ax.annotate(f"XLM-R\n({r25['mean']*100:.1f}% in '25)",
                        (2024.35, 47.0), xytext=(2022.5, 50.5),
                        ha="right", va="center", fontsize=8.0, fontweight="bold", color=col,
                        linespacing=1.08,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1, shrinkB=2))
            ax.annotate(f"TF-IDF-w\n({r25['tfidf_w']*100:.1f}% in '25)",
                        (2024.45, 36.5), xytext=(2025.15, 25.0),
                        ha="center", va="top", fontsize=8.0, color=C_SLATE,
                        linespacing=1.08,
                        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.65, shrinkA=1, shrinkB=2))
            ax.text(2026.18, r26["tfidf_w"] * 100, f"{r26['tfidf_w']*100:.1f}%",
                    va="center", ha="left", fontsize=8.0, color=C_SLATE)
            ax.text(2026.18, r26["mean"] * 100, f"{r26['mean']*100:.1f}%",
                    va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)
        else:
            ax.annotate(f"XLM-R\n({r25['mean']*100:.1f}% in '25)",
                        (2024.5, 35.0), xytext=(2022.5, 45.5),
                        ha="right", va="center", fontsize=8.0, fontweight="bold", color=col,
                        linespacing=1.08,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1, shrinkB=2))
            ax.annotate(f"TF-IDF-w\n({r25['tfidf_w']*100:.1f}% in '25)",
                        (2024.75, 31.0), xytext=(2025.35, 19.5),
                        ha="center", va="top", fontsize=8.0, color=C_SLATE,
                        linespacing=1.08,
                        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.65, shrinkA=1, shrinkB=2))
            ax.text(2026.18, r26["mean"] * 100 + 2.2, f"{r26['mean']*100:.1f}%",
                    va="bottom", ha="left", fontsize=8.0, fontweight="bold", color=col)
            ax.text(2026.18, r26["tfidf_w"] * 100 - 2.0, f"{r26['tfidf_w']*100:.1f}%",
                    va="top", ha="left", fontsize=8.0, color=C_SLATE)

        ax.set_xticks(range(2018, 2027))
        ax.set_xticklabels([str(y) if y % 2 == 0 else f"'{str(y)[2:]}" for y in range(2018, 2027)])
        ax.set_xlim(2017.65, 2027.35)
        ax.set_ylim(0, 82)
        ax.set_yticks(range(0, 81, 20))
        ax.set_xlabel("Publication year")
        ax.grid(axis="x", visible=False)
        panel_header(ax, tag, color=col)

    axes[0].set_ylabel("Flagged real abstracts (%)")
    fig.tight_layout(w_pad=1.3)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2: Cross-generator transfer (Claude-only + LOGO retraining)
# Visual model: RAID (ACL 2024) — transfer at fixed 5% FPR
# ──────────────────────────────────────────────────────────────────────────────
def fig2_transferencia_geradores() -> plt.Figure:
    """TPR at 5% FPR across 6 generators x language (saved Claude-only & LOGO retraining)."""
    tj = pd.read_csv(V3 / "transfer_joblib.csv")
    tj = tj[(tj.detector == "media") & (tj.gerador.isin(GEN_ORDER))]
    lg = pd.read_csv(V3 / "logo.csv")
    lg = lg[(lg.detector == "media") & (lg.gerador.isin(GEN_ORDER))]

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.15), sharey=True,
                             gridspec_kw={"width_ratios": [1.08, 1.04]})
    y = np.arange(len(GEN_ORDER))

    # Panel (a): Saved Claude-only detector (dumbbell dot plot + thin 95% Wilson CI)
    ax = axes[0]
    for i, gen in enumerate(GEN_ORDER):
        r_en = tj[(tj.idioma == "en") & (tj.gerador == gen)].iloc[0]
        r_pt = tj[(tj.idioma == "pt") & (tj.gerador == gen)].iloc[0]
        v_en, n_en = float(r_en["tpr_fpr5"]) * 100, int(r_en["n_pos"])
        v_pt, n_pt = float(r_pt["tpr_fpr5"]) * 100, int(r_pt["n_pos"])
        lo_en, hi_en = wilson_ci(r_en["tpr_fpr5"] * n_en, n_en)
        lo_pt, hi_pt = wilson_ci(r_pt["tpr_fpr5"] * n_pt, n_pt)

        # Connecting bar
        ax.plot([v_en, v_pt], [i, i], color="#BDBDBD", lw=1.4, zorder=2)

        # Thin 95% Wilson CI bars slightly offset vertically if points are very close
        dy_en, dy_pt = (-0.11, 0.11) if abs(v_en - v_pt) < 8 else (0.0, 0.0)
        ax.errorbar(v_en, i + dy_en,
                    xerr=[[max(0.0, v_en - lo_en * 100)], [max(0.0, hi_en * 100 - v_en)]],
                    fmt="none", ecolor=C_EN, elinewidth=0.75, capsize=1.5, alpha=0.75, zorder=3)
        ax.errorbar(v_pt, i + dy_pt,
                    xerr=[[max(0.0, v_pt - lo_pt * 100)], [max(0.0, hi_pt * 100 - v_pt)]],
                    fmt="none", ecolor=C_PT, elinewidth=0.75, capsize=1.5, alpha=0.75, zorder=3)

        ax.scatter(v_en, i + dy_en, color=C_EN, marker="o", s=38, edgecolor="white", lw=0.5, zorder=4)
        ax.scatter(v_pt, i + dy_pt, color=C_PT, marker="s", s=36, edgecolor="white", lw=0.5, zorder=4)

        # Direct percentage labels outside CIs
        if v_en <= v_pt:
            ax.text(lo_en * 100 - 2.0, i + dy_en, f"{v_en:.0f}%", ha="right", va="center", fontsize=8.0, color=C_EN)
            ax.text(hi_pt * 100 + 2.0, i + dy_pt, f"{v_pt:.0f}%", ha="left", va="center", fontsize=8.0, color=C_PT)
        else:
            ax.text(lo_pt * 100 - 2.0, i + dy_pt, f"{v_pt:.0f}%", ha="right", va="center", fontsize=8.0, color=C_PT)
            ax.text(hi_en * 100 + 2.0, i + dy_en, f"{v_en:.0f}%", ha="left", va="center", fontsize=8.0, color=C_EN)

    # Direct language callouts on bottom row (widest EN-PT gap: Qwen2.5-7B)
    ax.text(24.3, 4.55, "Portuguese", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PT)
    ax.text(71.0, 4.55, "English", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_EN)

    ax.set_yticks(y, [GEN_LABEL[g] for g in GEN_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(5, 111)
    ax.set_xticks(range(20, 101, 20))
    ax.set_xlabel("TPR at 5% FPR (%)")
    ax.grid(axis="y", visible=False)
    panel_header(ax, "(a) Claude-only saved detector")

    # Panel (b): Document-disjoint LOGO (claude -> claude+outros -> todos)
    ax = axes[1]
    arm_style = [
        ("claude", "o", "white", 1.1, 32, 3),
        ("claude+outros", "^", None, 0.45, 34, 4),
        ("todos", "D", None, 0.45, 30, 5),
    ]
    for i, gen in enumerate(GEN_ORDER):
        for lang, dy in (("en", -0.17), ("pt", 0.17)):
            col = LANG_COLOR[lang]
            sub = lg[(lg.idioma == lang) & (lg.gerador == gen)].set_index("treino")["tpr_fpr5"] * 100
            vals = [float(sub[a]) for a in ("claude", "claude+outros", "todos")]
            ax.plot([min(vals), max(vals)], [i + dy, i + dy], color=col, alpha=0.42, lw=1.35, zorder=2)
            for arm, mk, mfc, lw, sz, zo in arm_style:
                ax.scatter(
                    float(sub[arm]), i + dy,
                    marker=mk, s=sz,
                    facecolor=(mfc if mfc is not None else col),
                    edgecolor=(col if mfc is not None else "white"),
                    linewidth=lw, zorder=zo,
                )
            # Show numeric ceiling value for both EN and PT on every generator
            bold = (lang == "pt" and gen in ("gpt4o", "qwen"))
            ax.text(max(vals) + 2.8, i + dy, f"{vals[2]:.0f}%",
                    ha="left", va="center", fontsize=8.0,
                    fontweight="bold" if bold else "normal", color=col)

    ax.set_xlim(5, 104)
    ax.set_xticks(range(20, 101, 20))
    ax.set_xlabel("TPR at 5% FPR, doc-disjoint CV (%)")
    ax.grid(axis="y", visible=False)
    panel_header(ax, "(b) Multi-generator retraining (LOGO)")

    # Frameless minimal shape key at bottom for Panel (b) regimes
    handles = [
        Line2D([], [], color=C_EN, marker="o", ls="", ms=5.0, label="English"),
        Line2D([], [], color=C_PT, marker="s", ls="", ms=4.8, label="Portuguese"),
        Line2D([], [], color=C_SLATE, marker="o", ls="", ms=5.0, mfc="white", mec=C_SLATE, mew=1.1, label="Claude-only"),
        Line2D([], [], color=C_SLATE, marker="^", ls="", ms=5.2, mfc=C_SLATE, mec="white", label="+ other families"),
        Line2D([], [], color=C_SLATE, marker="D", ls="", ms=4.6, mfc=C_SLATE, mec="white", label="All (ceiling)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.53, -0.02),
               columnspacing=0.95, handletextpad=0.35)
    fig.tight_layout(w_pad=1.0, rect=(0.0, 0.08, 1.0, 1.0))
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3: Detection by editing mode x generator x language (doc-disjoint)
# Visual model: RAID (Dugan et al., ACL 2024, Fig. 6)
# ──────────────────────────────────────────────────────────────────────────────
def fig3_modos_edicao() -> plt.Figure:
    """Borderless annotated heatmap of doc-disjoint TPR at 5% FPR by mode x generator x language."""
    S = pd.read_csv(V3 / "logo_scores.csv.gz")

    mats = {}
    for lang in ("en", "pt"):
        mat = np.full((len(GEN_ORDER), len(MODE_ORDER)), np.nan, dtype=float)
        for i, gen in enumerate(GEN_ORDER):
            arm = "claude-sem-opus" if gen == "opus" else "claude"
            q = S[(S.idioma == lang) & (S.braco == arm)]
            qm = q.groupby(["doc_id", "y", "gerador", "modo", "papel", "fold"],
                           dropna=False, as_index=False)["score"].mean()
            d = qm[(qm.y == 0) | (qm.gerador == gen)]
            for j, modo in enumerate(MODE_ORDER):
                dm = d[(d.y == 0) | (d.modo == modo)]
                if (dm.y == 1).sum() == 0:
                    continue
                mat[i, j] = tpr_at_fpr(dm.y.values, dm.score.values, 0.05) * 100.0
        mats[lang] = mat

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.85), sharey=True)
    # Monotonic luminance colormap (100% legible in B&W print)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#F2F2F2")

    im = None
    for ax, lang, tag in zip(axes, ("en", "pt"), ("(a) English", "(b) Portuguese")):
        mat = mats[lang]
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isnan(val):
                    ax.text(j, i, "—", ha="center", va="center", fontsize=8.5, color="#888888")
                else:
                    txt_col = "white" if val >= 57 else "#111111"
                    ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                            fontsize=8.2, fontweight="bold" if val < 25 else "normal",
                            color=txt_col)

        ax.set_xticks(np.arange(len(MODE_ORDER)), [MODE_LABEL[m] for m in MODE_ORDER])
        ax.set_yticks(np.arange(len(GEN_ORDER)), [GEN_SHORT[g] for g in GEN_ORDER])
        ax.set_xticks(np.arange(-0.5, len(MODE_ORDER), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(GEN_ORDER), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(which="major", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        panel_header(ax, tag, color=LANG_COLOR[lang])

    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.13, top=0.88, wspace=0.07)
    cbar_ax = fig.add_axes([0.90, 0.13, 0.018, 0.75])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.outline.set_visible(False)
    cbar.set_label("TPR at 5% FPR (%)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0, width=0.6)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 4: Machine-translation control vs LLM translate & Real 2025
# Visual model: Binoculars (ICML 2024, Fig. 1) — clean multi-condition bars + CIs
# ──────────────────────────────────────────────────────────────────────────────
def fig4_controle_mt() -> plt.Figure:
    """Flagged fraction on Human orig., classical MT (NLLB, Opus-MT), LLM translate, Real 2025."""
    mt = pd.read_csv(V3 / "mt_tabela.csv")
    dm = pd.read_csv(RES / "detector_metricas.csv")
    re_tf = pd.read_csv(RES / "detector_real_xlmr.csv")
    est_m = pd.read_csv(RES / "estimativa_excesso_marcadores.csv")
    xm = pd.read_csv(V3 / "xlmr_sementes_metricas.csv")
    x45 = pd.read_csv(V3 / "xlmr_fix_s45.csv.gz")
    dt = pd.read_csv(PROC / "detector_textos.csv.gz", usecols=["idioma", "papel", "y"])

    # Exact 5% FPR TPR for XLM-R fix_s45 on sm_traduzir (apples-to-apples 5% FPR)
    xlmr_llm_trad = {}
    for lang in ("en", "pt"):
        m = (dt.idioma == lang) & (~x45.sm_traduzir.isna())
        val = tpr_at_fpr(dt.y[m].values, x45.sm_traduzir[m].values, 0.05)
        n_pos = int(((dt.y == 1) & m).sum())
        lo, hi = wilson_ci(val * n_pos, n_pos)
        xlmr_llm_trad[lang] = (val, lo, hi)

    def get_mt_row(direcao: str, sistema: str, det: str, lim: str) -> pd.Series:
        return mt[(mt.direcao == direcao) & (mt.sistema_mt == sistema) &
                  (mt.detector == det) & (mt.limiar == lim)].iloc[0]

    panel_data = {}
    for tgt_lang, src_dir in (("en", "pt->en"), ("pt", "en->pt")):
        orig_dir = "en->pt" if tgt_lang == "en" else "pt->en"
        items = []

        d_orig = {}
        for det, lim in (("xlmr", "Lreal"), ("tfidf-w", "Lreal"), ("marcadores", "regra")):
            r = get_mt_row(orig_dir, "nllb", det, lim)
            v = float(r["sinal_original"])
            lo, hi = wilson_ci(v * int(r["n"]), int(r["n"]))
            d_orig[det] = (v, lo, hi)
        items.append(("Human orig.\n(pre-2022)", d_orig))

        d_nllb = {}
        for det, lim in (("xlmr", "Lreal"), ("tfidf-w", "Lreal"), ("marcadores", "regra")):
            r = get_mt_row(src_dir, "nllb", det, lim)
            d_nllb[det] = (float(r["sinal_traduzido"]), float(r["trad_ic95_inf"]), float(r["trad_ic95_sup"]))
        items.append((f"NLLB-200\n({src_dir.upper().replace('->', '→')})", d_nllb))

        d_opus = {}
        for det, lim in (("xlmr", "Lreal"), ("tfidf-w", "Lreal"), ("marcadores", "regra")):
            r = get_mt_row(src_dir, "opus", det, lim)
            d_opus[det] = (float(r["sinal_traduzido"]), float(r["trad_ic95_inf"]), float(r["trad_ic95_sup"]))
        items.append((f"Opus-MT\n({src_dir.upper().replace('->', '→')})", d_opus))

        d_llm = {"xlmr": xlmr_llm_trad[tgt_lang]}
        for det, dm_mod in (("tfidf-w", "tfidf-w"), ("marcadores", "regra")):
            v = float(dm[(dm.idioma == tgt_lang) & (dm.teste == "sem-modo:traduzir") &
                         (dm.modelo == dm_mod)]["revocacao"].iloc[0])
            lo, hi = wilson_ci(v * 600, 600)
            d_llm[det] = (v, lo, hi)
        items.append((f"LLM translate\n({src_dir.upper().replace('->', '→')})", d_llm))

        v_x25 = float(xm[(xm.variante == "fix") & (xm.seed == 45) & (xm.idioma == tgt_lang)]["real2025_Lreal"].iloc[0])
        v_t25 = float(re_tf[(re_tf.idioma == tgt_lang) & (re_tf.ano == 2025)]["tfidf_w"].iloc[0])
        v_m25 = float(est_m[(est_m.idioma == tgt_lang) & (est_m.ano == 2025)]["observado"].iloc[0]) / 100.0
        n_m25 = 8463 if tgt_lang == "en" else 4418
        d_r25 = {
            "xlmr": (v_x25, *wilson_ci(v_x25 * 800, 800)),
            "tfidf-w": (v_t25, *wilson_ci(v_t25 * 800, 800)),
            "marcadores": (v_m25, *wilson_ci(v_m25 * n_m25, n_m25)),
        }
        items.append((f"Real 2025\n({tgt_lang.upper()})", d_r25))
        panel_data[tgt_lang] = items

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.65), sharey=False)
    # Luminance-ordered palette (dark -> mid -> light) + edge for effortless B&W printing
    det_cfg = [
        ("xlmr", "XLM-R (fix, s45)", C_TEAL, "#005A45"),
        ("tfidf-w", "TF-IDF (word)", "#7A7A7A", "#444444"),
        ("marcadores", "Lexical markers", "#F2C96B", "#9A7420"),
    ]
    bar_h = 0.25

    for ax, lang, tag in zip(axes, ("en", "pt"),
                             ("(a) Evaluated in English (PT→EN)", "(b) Evaluated in Portuguese (EN→PT)")):
        items = panel_data[lang]
        y_pos = np.arange(len(items))
        for k, (det, _, col, ec) in enumerate(det_cfg):
            offset = (k - 1) * bar_h
            vals = [it[1][det][0] * 100 for it in items]
            err_lo = [max(0.0, (it[1][det][0] - it[1][det][1]) * 100) for it in items]
            err_hi = [max(0.0, (it[1][det][2] - it[1][det][0]) * 100) for it in items]
            ax.barh(
                y_pos + offset, vals, height=bar_h * 0.84,
                color=col, edgecolor=ec, lw=0.45, zorder=3,
            )
            ax.errorbar(
                vals, y_pos + offset, xerr=[err_lo, err_hi],
                fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.5, zorder=4,
            )
            for yi, v, hi in zip(y_pos + offset, vals, err_hi):
                # Place label cleanly past the error bar (and past the 5% FPR line if tiny)
                # with a crisp white background so it never collides with the dotted 5% line
                x_txt = v + hi + 1.4
                if x_txt < 6.4:
                    x_txt = 6.4
                ax.text(
                    x_txt, yi, f"{v:.1f}%", va="center", ha="left",
                    fontsize=8.0, color="#222222", zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.45, alpha=0.92),
                )

        ax.axhline(2.5, color="#999999", ls="--", lw=0.7, zorder=2)
        ax.axvline(5.0, color=C_MID, ls=":", lw=0.85, zorder=2)
        ax.text(6.4, -0.58, "expected FPR 5%", fontsize=8.0, color=C_MID, va="bottom", ha="left")

        ax.set_yticks(y_pos, [it[0] for it in items])
        ax.set_ylim(4.65, -0.84)
        ax.set_xlim(0, 80)
        ax.set_xticks(range(0, 71, 20))
        ax.set_xlabel("Abstracts flagged (%)")
        ax.grid(axis="y", visible=False)
        panel_header(ax, tag, color=LANG_COLOR[lang])

    handles = [Patch(facecolor=col, edgecolor=ec, lw=0.5, label=lab) for _, lab, col, ec in det_cfg]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.52, -0.01),
               columnspacing=1.3)
    fig.tight_layout(w_pad=1.4, rect=(0.0, 0.07, 1.0, 1.0))
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 5: XLM-R stability (base vs fix across 5 seeds and 5 folds)
# Visual model: Minimalist small-multiple strip plots with direct annotations
# ──────────────────────────────────────────────────────────────────────────────
def fig5_xlmr_estabilidade() -> plt.Figure:
    """Strip plot of XLM-R stability: CV folds (25 per variant) and held-out Opus (5 seeds x lang)."""
    fold_rows = []
    for var in ("base", "fix"):
        for s in range(42, 47):
            d = json.load(open(V3 / f"xlmr_{var}_s{s}_diag.json"))
            for t in d["treinos"]:
                if t["tag"].startswith("fold"):
                    fold_rows.append(dict(
                        variante=var, seed=s, fold=t["tag"],
                        auc=float(t["auc_teste_fold"]),
                        convergiu=bool(t.get("convergiu", True)),
                        reinicios=len(t["tentativas"]) - 1,
                    ))
    df_f = pd.DataFrame(fold_rows)
    df_m = pd.read_csv(V3 / "xlmr_sementes_metricas.csv")
    df_m = df_m[df_m.variante.isin(["base", "fix"])]

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.75), sharey=True)
    seed_dx = {42: -0.16, 43: -0.08, 44: 0.0, 45: 0.08, 46: 0.16}
    fold_dx = {"fold1": -0.025, "fold2": -0.012, "fold3": 0.0, "fold4": 0.012, "fold5": 0.025}

    # Panel (a): 5-fold CV (25 folds per variant)
    ax = axes[0]
    ax.axhspan(0.34, 0.70, color="#F3F3F3", zorder=0)
    ax.axhline(0.50, color=C_MID, ls=":", lw=0.85, zorder=1)
    ax.axhline(0.70, color=C_MID, ls="--", lw=0.75, zorder=1)
    ax.text(1.44, 0.508, "chance", fontsize=8.0, color=C_MID, ha="right", va="bottom")
    ax.text(1.44, 0.686, "convergence cutoff (0.70)", fontsize=8.0, color=C_MID, ha="right", va="top")

    for xi, var in enumerate(("base", "fix")):
        sub = df_f[df_f.variante == var]
        for _, r in sub.iterrows():
            x = xi + seed_dx[int(r.seed)] + fold_dx[r.fold]
            if not r.convergiu:
                ax.scatter(x, r.auc, marker="X", s=44, color=C_WINE, edgecolor="white", lw=0.45, zorder=4)
            elif r.reinicios > 0:
                ax.scatter(x, r.auc, marker="D", s=38, color=C_GOLD, edgecolor="#222222", lw=0.6, zorder=5)
            else:
                ax.scatter(x, r.auc, marker="o", s=24, color=C_SLATE, alpha=0.82, edgecolor="white", lw=0.4, zorder=3)
        med = sub.auc.median()
        ax.hlines(med, xi - 0.24, xi + 0.24, color="#111111", lw=1.35, zorder=5)

    ax.text(0, 0.40, "5/25 folds failed", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_WINE)
    ax.annotate("auto-restarted\n(s43 f2 → 0.955)",
                (1 + seed_dx[43] + fold_dx["fold2"], 0.955),
                xytext=(1.0, 0.81), ha="center", va="center", fontsize=8.0, color="#444444",
                linespacing=1.1,
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65, shrinkA=2, shrinkB=4))
    ax.set_xticks([0, 1], ["Base\n(LR 2e-5, no val.)", "Fix\n(LR 1e-5, val. + restart)"])
    ax.set_xlim(-0.48, 1.48)
    ax.set_ylim(0.34, 1.02)
    ax.set_ylabel("ROC AUC")
    ax.grid(axis="x", visible=False)
    panel_header(ax, "(a) 5-fold CV (25 folds per variant)")

    # Panel (b): Held-out Opus AUC (5 seeds x EN/PT)
    ax = axes[1]
    ax.axhspan(0.34, 0.70, color="#F3F3F3", zorder=0)
    ax.axhline(0.50, color=C_MID, ls=":", lw=0.85, zorder=1)
    ax.axhline(0.70, color=C_MID, ls="--", lw=0.75, zorder=1)

    for xi, var in enumerate(("base", "fix")):
        sub = df_m[df_m.variante == var]
        for s in range(42, 47):
            x = xi + seed_dx[s]
            v_en = float(sub[(sub.seed == s) & (sub.idioma == "en")]["opus_auc"].iloc[0])
            v_pt = float(sub[(sub.seed == s) & (sub.idioma == "pt")]["opus_auc"].iloc[0])
            ax.plot([x, x], [v_en, v_pt], color="#999999", lw=0.9, zorder=2)
            ax.scatter(x, v_en, color=C_EN, marker="o", s=34, edgecolor="white", lw=0.4, zorder=4)
            ax.scatter(x, v_pt, color=C_PT, marker="s", s=32, edgecolor="white", lw=0.4, zorder=4)
            if var == "base" and s in (43, 44):
                ax.text(x + 0.06, 0.5 * (v_en + v_pt), f"s{s}",
                        ha="left", va="center", fontsize=8.0, color="#333333")

    ax.text(0, 0.87, "2/5 final\nmodels failed", ha="center", va="center", fontsize=8.0,
            fontweight="bold", color=C_WINE, linespacing=1.1)
    ax.text(1, 0.84, "0/5 failed\nEN 0.967±0.007\nPT 0.972±0.005", ha="center", va="center",
            fontsize=8.0, color="#333333", linespacing=1.15)
    ax.set_xticks([0, 1], ["Base\n(5 seeds)", "Fix\n(5 seeds)"])
    ax.set_xlim(-0.48, 1.48)
    ax.grid(axis="x", visible=False)
    panel_header(ax, "(b) Held-out Opus generator")

    handles = [
        Line2D([], [], color=C_SLATE, marker="o", ls="", ms=4.8, label="Converged fold"),
        Line2D([], [], color=C_WINE, marker="X", ls="", ms=5.8, mec="white", mew=0.4, label="Failed fold"),
        Line2D([], [], color=C_GOLD, marker="D", ls="", ms=4.8, mec="#222222", mew=0.5, label="Auto-restarted"),
        Line2D([], [], color=C_EN, marker="o", ls="", ms=5.0, label="Opus EN"),
        Line2D([], [], color=C_PT, marker="s", ls="", ms=4.8, label="Opus PT"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.51, -0.02),
               columnspacing=0.85, handletextpad=0.3)
    fig.tight_layout(w_pad=1.2, rect=(0.0, 0.08, 1.0, 1.0))
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 6: XLM-R score distribution (real 2018-2021 vs real 2025)
# Visual model: Fast-DetectGPT (ICLR 2024, Fig. 1) — overlapping histograms, direct labels
# ──────────────────────────────────────────────────────────────────────────────
def fig6_xlmr_distribuicao() -> plt.Figure:
    """Distribution of XLM-R fix_s45 fp32 logit margins: real 2018-2021 vs real 2025."""
    dt = pd.read_csv(PROC / "detector_textos.csv.gz", usecols=["idioma", "papel", "ano"])
    x45 = pd.read_csv(V3 / "xlmr_fix_s45.csv.gz", usecols=["fin"])

    bins = np.linspace(-6.2, 5.2, 47)
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.45), sharey=True, sharex=True)

    for ax, lang, tag in zip(axes, ("en", "pt"), ("(a) English", "(b) Portuguese")):
        m_pre = (dt.idioma == lang) & (dt.papel == "real") & (dt.ano <= 2021)
        m_25 = (dt.idioma == lang) & (dt.papel == "real") & (dt.ano == 2025)
        s_pre = x45.loc[m_pre, "fin"].values
        s_25 = x45.loc[m_25, "fin"].values
        L = float(np.quantile(s_pre, 0.95))
        frac_25 = float((s_25 > L).mean()) * 100.0
        col = LANG_COLOR[lang]

        # Pre-LLM human baseline (neutral gray)
        ax.hist(s_pre, bins=bins, density=True, histtype="stepfilled",
                color="#C2C2C2", alpha=0.60, edgecolor="none", zorder=2)
        ax.hist(s_pre, bins=bins, density=True, histtype="step",
                color="#555555", lw=1.0, zorder=3)
        # Real 2025 (language color)
        ax.hist(s_25, bins=bins, density=True, histtype="stepfilled",
                color=col, alpha=0.40, edgecolor="none", zorder=4)
        ax.hist(s_25, bins=bins, density=True, histtype="step",
                color=col, lw=1.3, zorder=5)

        ax.axvline(L, color="#222222", ls="--", lw=1.0, zorder=6)
        ax.axvspan(L, 5.4, color=col, alpha=0.06, zorder=1)

        # Direct peak labels (no legend box!)
        ax.annotate("Real 2018–21\n(pre-LLM)",
                    (-5.45, 0.65), xytext=(-4.2, 1.05),
                    ha="left", va="center", fontsize=8.0, color="#444444", linespacing=1.1,
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65, shrinkA=1, shrinkB=2))
        ax.text(L - 0.22, 1.48, f"$L_{{\\mathrm{{real}}}} = {L:.2f}$\n(5% pre-2022 FPR)",
                ha="right", va="top", fontsize=8.0, color="#222222", linespacing=1.1)
        ax.text(L - 0.22, 0.72, f"Real 2025\n({frac_25:.1f}% $> L_{{\\mathrm{{real}}}}$)",
                ha="right", va="center", fontsize=8.2, fontweight="bold", color=col, linespacing=1.12)

        ax.set_xlim(-6.3, 5.4)
        ax.set_ylim(0, 1.56)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5])
        ax.set_xlabel(r"XLM-R logit margin ($\ell_1 - \ell_0$, fp32)")
        ax.grid(axis="x", visible=False)
        panel_header(ax, tag, color=col)

    axes[0].set_ylabel("Probability density")
    fig.tight_layout(w_pad=1.2)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 7: Lexical markers by year + 2024 excess vocabulary scatter
# Visual model: Kobak et al. (Science Advances 2025, Figs. 2a & 5a)
# ──────────────────────────────────────────────────────────────────────────────
def fig7_marcadores_ano() -> plt.Figure:
    """Kobak-style 2-panel marker figure: (a) time series with excess gap; (b) log-log excess scatter."""
    corpus = pd.read_csv(PROC / "corpus_resumos.csv.gz", usecols=["ano", "idioma", "resumo"])
    marcs = pd.read_csv(RES / "marcadores.csv")

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.75), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # ── Panel (a): Abstracts with >=1 marker (2015-2026) + shaded excess & 2025 gap ──
    ax = axes[0]
    s_maps = {}
    for lang in ("en", "pt"):
        conj = set(marcs[lang].dropna())
        d = corpus[corpus.idioma == lang]
        tem = d.resumo.map(lambda s: bool(set(TOK.findall(str(s).lower())) & conj))
        g = tem.groupby(d.ano).agg(["sum", "count", "mean"]).reset_index()
        col = LANG_COLOR[lang]
        mk = LANG_MARKER[lang]

        lo = [wilson_ci(k, n)[0] * 100 for k, n in zip(g["sum"], g["count"])]
        hi = [wilson_ci(k, n)[1] * 100 for k, n in zip(g["sum"], g["count"])]
        pct = g["mean"].values * 100.0
        anos = g["ano"].values
        s_map = dict(zip(anos, pct))
        s_maps[lang] = s_map

        # Counterfactual (2021-22 trend)
        fut = np.array([y for y in anos if y >= 2022])
        slope = max(0.0, s_map[2022] - s_map[2021])
        esp = np.array([s_map[2022] + slope * (y - 2022) for y in fut])
        obs_fut = np.array([s_map[y] for y in fut])

        # Highlight excess area above counterfactual (Kobak style)
        ax.fill_between(fut, esp, obs_fut, color=col, alpha=0.10, lw=0, zorder=1)
        ax.fill_between(anos, lo, hi, color=col, alpha=0.22, lw=0, zorder=2)
        ax.plot(fut, esp, color=col, ls="--", lw=0.95, alpha=0.85, zorder=3)
        ax.plot(anos, pct, color=col, ls="-", lw=1.45, marker=mk, ms=3.8,
                mfc=col, mec="white", mew=0.4, zorder=4)

    # Vertical excess gap bracket in 2025 (Kobak Fig. 5a motif)
    ax.annotate("", xy=(2025.0, s_maps["pt"][2025]), xytext=(2025.0, s_maps["pt"][2022]),
                arrowprops=dict(arrowstyle="<->", color=C_MID, lw=0.75, shrinkA=3, shrinkB=2), zorder=3)
    ax.text(2024.75, 21.8, "PT: 19.0% (+17.0 pp)", ha="right", va="bottom",
            fontsize=8.0, fontweight="bold", color=C_PT)
    ax.text(2024.75, 19.7, "EN: 18.3% (+16.8 pp)", ha="right", va="bottom",
            fontsize=8.0, fontweight="bold", color=C_EN)

    # Direct line labels with zero overlap against curves or excess arrow
    ax.annotate(
        "Portuguese (20 markers)", (2015.8, s_maps["pt"][2016]),
        xytext=(2014.9, 9.4), ha="left", va="bottom",
        fontsize=8.0, fontweight="bold", color=C_PT,
        arrowprops=dict(arrowstyle="-", color=C_PT, lw=0.6, shrinkA=2, shrinkB=3,
                        relpos=(0.14, 0.0)),
    )
    ax.annotate(
        "English (20 markers)", (2019.8, s_maps["en"][2020]),
        xytext=(2017.5, 6.2), ha="left", va="bottom",
        fontsize=8.0, fontweight="bold", color=C_EN,
        arrowprops=dict(arrowstyle="-", color=C_EN, lw=0.6, shrinkA=2, shrinkB=3,
                        relpos=(0.45, 0.0)),
    )
    ax.annotate(
        "counter-\nfactual", (2024.2, s_maps["pt"][2022]),
        xytext=(2024.80, 3.3), ha="right", va="bottom",
        fontsize=7.8, color=C_MID, linespacing=1.0,
        arrowprops=dict(arrowstyle="-", color=C_MID, lw=0.55, shrinkA=1, shrinkB=2),
    )

    ax.axvline(2022.9, color=C_MID, ls="--", lw=0.85, zorder=1)
    ax.text(2022.72, 16.2, "ChatGPT\nrelease", fontsize=8.0, color=C_MID,
            ha="right", va="top", linespacing=1.08)

    ax.set_xlabel("Publication year")
    ax.set_ylabel("Abstracts with ≥1 marker (%)")
    ax.set_xlim(2014.6, 2026.5)
    ax.set_ylim(0, 24.0)
    ax.set_xticks(range(2015, 2027, 2))
    ax.grid(axis="x", visible=False)
    panel_header(ax, "(a) Prevalence and excess over time")

    # ── Panel (b): Kobak Fig. 2a log-log scatter of 2024 excess vocabulary ──
    ax = axes[1]
    ex_en = pd.read_csv(RES / "excesso_en_2024.csv", index_col=0)
    ex_pt = pd.read_csv(RES / "excesso_pt_2024.csv", index_col=0)
    m_en = set(marcs["en"].dropna())
    m_pt = set(marcs["pt"].dropna())

    # Background words (both languages, muted light gray)
    bg_en = ex_en[~ex_en.index.isin(m_en)]
    bg_pt = ex_pt[~ex_pt.index.isin(m_pt)]
    bg_x = np.concatenate([bg_en["freq_obs"].values, bg_pt["freq_obs"].values])
    bg_y = np.concatenate([bg_en["razao"].values, bg_pt["razao"].values])
    # Clip extreme topic outliers (e.g. chatgpt/llm) to keep focus on style markers
    mask_bg = (bg_y >= 0.45) & (bg_y <= 35.0)
    ax.scatter(bg_x[mask_bg], bg_y[mask_bg], s=5, color="#D0D0D0", alpha=0.55, lw=0, zorder=1, rasterized=True)

    # Selected 20 EN and 20 PT style markers
    sub_en = ex_en.loc[ex_en.index.isin(m_en)]
    sub_pt = ex_pt.loc[ex_pt.index.isin(m_pt)]
    ax.scatter(sub_en["freq_obs"], sub_en["razao"], s=24, color=C_EN, marker="o",
               edgecolor="white", lw=0.4, zorder=4)
    ax.scatter(sub_pt["freq_obs"], sub_pt["razao"], s=22, color=C_PT, marker="s",
               edgecolor="white", lw=0.4, zorder=4)

    ax.axhline(1.0, color=C_MID, ls="--", lw=0.8, zorder=2)
    ax.text(0.75, 1.07, "no excess (r = 1)", ha="right", va="bottom", fontsize=7.8, color=C_MID)

    # Carefully placed direct italic labels for signature markers (zero overlap)
    callouts = [
        # (df, word, color, xytext_offset_pts, ha, va)
        (sub_pt, "examina", C_PT, (7, 4), "left", "bottom"),
        (sub_en, "underscore", C_EN, (-8, 7), "right", "bottom"),
        (sub_en, "examines", C_EN, (8, 2), "left", "center"),
        (sub_pt, "envolvente", C_PT, (9, -3), "left", "center"),
        (sub_pt, "ressaltando", C_PT, (-8, 4), "right", "bottom"),
        (sub_en, "transformative", C_EN, (-8, -1), "right", "center"),
        (sub_en, "enhancing", C_EN, (8, 7), "left", "bottom"),
        (sub_pt, "destacando", C_PT, (8, -4), "left", "top"),
        (sub_pt, "promovendo", C_PT, (-5, -13), "center", "top"),
        (sub_en, "delves", C_EN, (-6, -8), "right", "top"),
    ]
    for df_sub, w, col, offset, ha, va in callouts:
        if w not in df_sub.index:
            continue
        xv, yv = float(df_sub.loc[w, "freq_obs"]), float(df_sub.loc[w, "razao"])
        ax.annotate(
            w, (xv, yv), xytext=offset, textcoords="offset points",
            ha=ha, va=va, fontsize=8.0, fontstyle="italic", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.5, alpha=0.75, shrinkA=1, shrinkB=2),
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e-3, 0.95)
    ax.set_ylim(0.55, 36.0)
    ax.set_xlabel("Abstract frequency in 2024 (log scale)")
    ax.set_ylabel("Excess ratio $r$ (obs. / exp.)")
    ax.grid(which="major", color="#EDEDED", lw=0.5)
    ax.grid(which="minor", visible=False)
    panel_header(ax, "(b) Excess vocabulary in 2024 (n=20/lang)")

    fig.tight_layout(w_pad=1.4)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Figure 8: Public baselines comparison (gated on FILA_C_CONCLUIDA)
# Visual model: Binoculars (ICML 2024, Fig. 3) & Fast-DetectGPT (ICLR 2024, Fig. 3)
# ──────────────────────────────────────────────────────────────────────────────
def _pretty_detector_name(raw: str) -> str:
    if raw.startswith("xlmr_fix"):
        return "XLM-R (fix)"
    if raw == "tfidf-w":
        return "TF-IDF-w"
    if raw == "tfidf-c":
        return "TF-IDF-c"
    if raw.startswith("bino_"):
        return f"Binoculars ({raw[len('bino_'):]})"
    if raw.startswith("fdgpt_pair_"):
        return f"Fast-DetectGPT ({raw[len('fdgpt_pair_'):]})"
    if raw.startswith("fdgpt_"):
        return f"Fast-DetectGPT ({raw[len('fdgpt_'):]})"
    if raw.startswith("radar"):
        return "RADAR"
    if raw.startswith("negppl_"):
        return f"Neg. PPL ({raw[len('negppl_'):]})"
    return raw


def _is_primary_baseline(det: str) -> bool:
    return not det.startswith(("fdgpt_obs_", "fdgpt_perf_", "negppl_"))


def _load_roc_scores_for_baselines() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Load raw per-text scores on Opus positives + real 2018-2021 negatives for log-FPR ROC."""
    ent = PROC / "detector_textos_v3.csv.gz"
    if not ent.exists():
        ent = PROC / "detector_textos.csv.gz"
    df = pd.read_csv(ent, usecols=["idioma", "papel", "ano", "y"], low_memory=False)
    n_tot = len(df)

    scores: dict[str, np.ndarray] = {}
    # XLM-R fix_s45 (representative selected checkpoint)
    x45 = pd.read_csv(V3 / "xlmr_fix_s45.csv.gz", usecols=["fin"])
    arr_x = np.full(n_tot, np.nan, dtype=float)
    arr_x[:len(x45)] = x45["fin"].values
    scores["xlmr_fix"] = arr_x

    # TF-IDF-w and TF-IDF-c
    sc = pd.read_csv(PROC / "detector_scores.csv.gz", usecols=["fin_tfidf-w", "fin_tfidf-c"])
    for key, col in (("tfidf-w", "fin_tfidf-w"), ("tfidf-c", "fin_tfidf-c")):
        arr = np.full(n_tot, np.nan, dtype=float)
        arr[:len(sc)] = sc[col].values
        scores[key] = arr

    # Public baselines from Queue C (scores_*.csv.gz)
    for f in sorted(BASE_DIR.glob("scores_*.csv.gz")):
        if f.name.endswith(".partial.csv.gz"):
            continue
        tag = f.name[len("scores_"):-len(".csv.gz")]
        s = pd.read_csv(f)
        if "row_idx" not in s.columns:
            continue
        ridx = s["row_idx"].astype(int).values
        for col, prefix in (("bino", f"bino_{tag}"), ("fdgpt_pair", f"fdgpt_pair_{tag}"),
                            ("fdgpt", f"fdgpt_{tag}"), ("score", tag)):
            if col in s.columns:
                arr = np.full(n_tot, np.nan, dtype=float)
                arr[ridx] = s[col].astype(float).values
                scores[prefix] = arr
    return df, scores


def fig8_baselines(force: bool = False) -> plt.Figure | None:
    """Log-FPR ROC curves (Opus vs. pre-2022 real humans) + real 2025 flagged fraction at 5% FPR.

    Only generated when `resultados/trabalho_final/v3/FILA_C_CONCLUIDA` exists
    (unless `force=True` is explicitly passed for testing).
    """
    if not force and not FILA_C_FLAG.exists():
        print(f"[SKIP] fig8_baselines: {FILA_C_FLAG} does not exist yet (Queue C still running).")
        return None

    df, raw_scores = _load_roc_scores_for_baselines()
    ma = pd.read_csv(BASE_DIR / "metricas_real_ano.csv")
    mg = pd.read_csv(BASE_DIR / "metricas_gerador.csv")

    # Canonical detector order
    def sort_key(d: str) -> tuple[int, str]:
        if d.startswith("xlmr_fix"):
            return (0, d)
        if d == "tfidf-w":
            return (1, d)
        if d == "tfidf-c":
            return (2, d)
        if d.startswith("bino_"):
            return (3, d)
        if d.startswith("fdgpt"):
            return (4, d)
        if "radar" in d.lower():
            return (5, d)
        return (6, d)

    roc_dets = sorted([d for d in raw_scores if _is_primary_baseline(d)], key=sort_key)
    csv_dets = sorted([d for d in dict.fromkeys(mg["detector"].tolist()) if _is_primary_baseline(d)], key=sort_key)

    # Palette & line styles distinct in both color and B&W (keeping C_EN/C_PT strictly for languages)
    style_cycle = [
        (C_TEAL, "-", 1.55, "o"),
        (C_SLATE, "--", 1.35, "s"),
        (C_MID, ":", 1.25, "^"),
        (C_WINE, "-", 1.45, "D"),
        (C_GOLD, "-.", 1.35, "v"),
        ("#332288", "--", 1.3, "P"),
        (C_PURPLE, ":", 1.3, "*"),
    ]
    det_style = {d: style_cycle[i % len(style_cycle)] for i, d in enumerate(roc_dets)}

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.75), gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})

    # Panels (a) & (b): Log-scale FPR ROC curves (Binoculars Fig. 3 / Fast-DetectGPT Fig. 3)
    for ax, lang, tag in zip(axes[:2], ("en", "pt"), ("(a) ROC — English", "(b) ROC — Portuguese")):
        m_pos = (df.idioma == lang) & (df.papel == "opus") & (df.y == 1)
        m_neg = (df.idioma == lang) & (df.papel == "real") & (df.ano <= 2021)
        for det in roc_dets:
            sc = raw_scores[det]
            ok_pos = m_pos.values & (~np.isnan(sc))
            ok_neg = m_neg.values & (~np.isnan(sc))
            if not ok_pos.any() or not ok_neg.any():
                continue
            y_true = np.concatenate([np.ones(ok_pos.sum()), np.zeros(ok_neg.sum())])
            y_sc = np.concatenate([sc[ok_pos], sc[ok_neg]])
            fpr, tpr, _ = roc_curve(y_true, y_sc)
            col, ls, lw, mk = det_style[det]
            # Clip zero FPR to 5e-4 for clean log display
            fpr_plot = np.clip(fpr, 5e-4, 1.0)
            ax.plot(fpr_plot, tpr * 100.0, color=col, ls=ls, lw=lw, label=_pretty_detector_name(det), zorder=3)
            # Mark 5% FPR operating point
            t5 = float(np.interp(0.05, fpr, tpr)) * 100.0
            ax.scatter(0.05, t5, color=col, marker=mk, s=26, edgecolor="white", lw=0.45, zorder=5)

        # Chance curve in log-FPR space
        xs = np.logspace(-3, 0, 100)
        ax.plot(xs, xs * 100.0, color="#CCCCCC", ls="--", lw=0.8, zorder=1)
        ax.axvline(0.05, color=C_MID, ls=":", lw=0.9, zorder=2)
        ax.text(0.056, 6.0, "5% FPR", fontsize=7.8, color=C_MID, ha="left", va="bottom")

        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1.0)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
        ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
        ax.set_ylim(0, 103)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("False positive rate (log)")
        ax.grid(which="major", color="#EBEBEB", lw=0.5)
        ax.grid(which="minor", visible=False)
        panel_header(ax, tag, color=LANG_COLOR[lang])

    axes[0].set_ylabel("True positive rate (%)")
    axes[1].tick_params(labelleft=False)

    # Panel (c): Flagged fraction on real 2025 abstracts at 5% pre-2022 FPR
    ax = axes[2]
    sub_25 = ma[ma.ano == 2025]
    y_pos = np.arange(len(csv_dets))
    for i, det in enumerate(csv_dets):
        r_en = sub_25[(sub_25.detector == det) & (sub_25.idioma == "en")]
        r_pt = sub_25[(sub_25.detector == det) & (sub_25.idioma == "pt")]
        v_en = float(r_en["sinal_Lreal"].iloc[0]) * 100 if not r_en.empty else np.nan
        v_pt = float(r_pt["sinal_Lreal"].iloc[0]) * 100 if not r_pt.empty else np.nan
        if not np.isnan(v_en) and not np.isnan(v_pt):
            ax.plot([v_en, v_pt], [i, i], color="#BDBDBD", lw=1.35, zorder=2)
        if not np.isnan(v_en):
            ax.scatter(v_en, i, color=C_EN, marker="o", s=34, edgecolor="white", lw=0.45, zorder=4)
        if not np.isnan(v_pt):
            ax.scatter(v_pt, i, color=C_PT, marker="s", s=32, edgecolor="white", lw=0.45, zorder=4)
        if not np.isnan(v_en) and not np.isnan(v_pt):
            if abs(v_en - v_pt) < 8.0:
                ax.text(max(v_en, v_pt) + 5.0, i, f"{v_en:.0f}/{v_pt:.0f}%",
                        va="center", ha="left", fontsize=7.8, color="#222222")
            elif v_en < v_pt:
                ax.text(v_en - 3.5, i, f"{v_en:.0f}%", va="center", ha="right", fontsize=7.8, color=C_EN)
                ax.text(v_pt + 3.5, i, f"{v_pt:.0f}%", va="center", ha="left", fontsize=7.8, color=C_PT)
            else:
                ax.text(v_pt - 3.5, i, f"{v_pt:.0f}%", va="center", ha="right", fontsize=7.8, color=C_PT)
                ax.text(v_en + 3.5, i, f"{v_en:.0f}%", va="center", ha="left", fontsize=7.8, color=C_EN)

    ax.axvline(5.0, color=C_MID, ls=":", lw=0.85, zorder=1)
    ax.text(6.5, -0.45, "5% FPR", fontsize=7.8, color=C_MID, va="bottom", ha="left")
    ax.set_yticks(y_pos, [_pretty_detector_name(d) for d in csv_dets])
    ax.set_ylim(len(csv_dets) - 0.45, -0.68)
    ax.set_xlim(0, 84)
    ax.set_xticks(range(0, 76, 25))
    ax.set_xlabel("Real 2025 flagged (%)")
    ax.grid(axis="y", visible=False)
    panel_header(ax, "(c) Real 2025 (5% FPR)")

    # Shared frameless legend for ROC lines + EN/PT dots
    handles = [
        Line2D([], [], color=det_style[d][0], ls=det_style[d][1], lw=det_style[d][2],
               marker=det_style[d][3], ms=4.5, mec="white", label=_pretty_detector_name(d))
        for d in roc_dets
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5),
               bbox_to_anchor=(0.48, -0.04), columnspacing=1.0, handlelength=2.0)
    fig.tight_layout(w_pad=1.0, rect=(0.0, 0.09, 1.0, 1.0))
    return fig


FIGURAS: dict[str, Callable[..., plt.Figure | None]] = {
    "fig1_real_sinalizacao": fig1_real_sinalizacao,
    "fig2_transferencia_geradores": fig2_transferencia_geradores,
    "fig3_modos_edicao": fig3_modos_edicao,
    "fig4_controle_mt": fig4_controle_mt,
    "fig5_xlmr_estabilidade": fig5_xlmr_estabilidade,
    "fig6_xlmr_distribuicao": fig6_xlmr_distribuicao,
    "fig7_marcadores_ano": fig7_marcadores_ano,
    "fig8_baselines": fig8_baselines,
}


def salvar_figura(fig: plt.Figure, nome: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{nome}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_dir / f"{nome}.png", dpi=200, bbox_inches="tight", pad_inches=0.04)


def gerar_preview(nomes_e_figs: list[tuple[str, plt.Figure]], out_dir: Path) -> None:
    """Save a multi-page vector preview.pdf with a one-line reference note per figure."""
    preview_path = out_dir / "preview.pdf"
    with PdfPages(preview_path) as pdf:
        for nome, fig in nomes_e_figs:
            ref_line = PREVIEW_REFS.get(nome, "")
            header = f"{nome}   |   {ref_line}" if ref_line else nome
            # Place subtle one-line reference strip above figure only in preview.pdf
            txt = fig.text(
                0.0, 1.025, header, fontsize=7.0, color="#555555",
                ha="left", va="bottom", family="sans-serif",
            )
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.14)
            txt.remove()
    print(f"[OK] Preview saved to {preview_path} ({len(nomes_e_figs)} pages)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate v3 ACL figures (PDF + 200 dpi PNG).")
    ap.add_argument("figuras", nargs="*", help="Figure names to generate (default: all).")
    ap.add_argument("--list", action="store_true", help="List available figure names and exit.")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="Output directory.")
    ap.add_argument("--preview", action="store_true",
                    help="Also rebuild preview.pdf with all ready figures.")
    ap.add_argument("--no-preview", action="store_true",
                    help="Do not build preview.pdf.")
    ap.add_argument("--force-baselines", action="store_true",
                    help="Generate fig8_baselines even without FILA_C_CONCLUIDA (for testing).")
    args = ap.parse_args(argv)

    if args.list:
        for name in FIGURAS:
            print(name)
        return 0

    aplicar_estilo()

    alvos = args.figuras if args.figuras else list(FIGURAS.keys())
    unknown = [n for n in alvos if n not in FIGURAS]
    if unknown:
        print(f"Unknown figure(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"Available: {', '.join(FIGURAS.keys())}", file=sys.stderr)
        return 2

    build_preview = (not args.no_preview) and (args.preview or not args.figuras)

    generated: dict[str, plt.Figure] = {}
    for nome in alvos:
        fn = FIGURAS[nome]
        fig = fn(force=args.force_baselines) if nome == "fig8_baselines" else fn()
        if fig is None:
            continue
        salvar_figura(fig, nome, args.out)
        print(f"[OK] {nome} -> {args.out / (nome + '.pdf')} & .png")
        generated[nome] = fig

    if build_preview:
        preview_list: list[tuple[str, plt.Figure]] = []
        for nome in FIGURAS:
            if nome in generated:
                preview_list.append((nome, generated[nome]))
            else:
                fn = FIGURAS[nome]
                fig = fn(force=args.force_baselines) if nome == "fig8_baselines" else fn()
                if fig is not None:
                    preview_list.append((nome, fig))
                    generated[nome] = fig
        if preview_list:
            gerar_preview(preview_list, args.out)

    for fig in generated.values():
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
