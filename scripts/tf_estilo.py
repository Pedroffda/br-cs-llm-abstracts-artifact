"""Estilo de figura "de artigo" para o trabalho final.

Fonte serifada (STIX, vem com o matplotlib), fundo branco, moldura completa, linhas finas,
grade pontilhada discreta, paleta Okabe-Ito (segura para daltônicos e legível em tons de cinza),
sem título dentro da figura (o título vai na legenda do artigo) e largura de 1 ou 2 colunas.
"""

import matplotlib.pyplot as plt

COL1, COL2 = 3.4, 7.0           # largura em polegadas (1 coluna / 2 colunas)
AZUL, LARANJA = "#0072B2", "#D55E00"   # Okabe-Ito
COR = {"en": AZUL, "pt": LARANJA}
MARC = {"en": "o", "pt": "s"}
NOME = {"en": "Inglês", "pt": "Português"}
CINZA = "#7f7f7f"


def aplicar() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.titlesize": 9, "axes.linewidth": 0.8, "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black",
        "xtick.color": "black", "ytick.color": "black", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.top": True, "ytick.right": True,
        "axes.grid": True, "grid.color": "#cccccc", "grid.linestyle": ":", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": True, "axes.spines.right": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 300, "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
        "legend.framealpha": 1.0, "lines.linewidth": 1.2,
    })


def rotulo_painel(ax, letra: str) -> None:
    """(a), (b)... no canto superior esquerdo, fora da área de dados."""
    ax.text(0.0, 1.03, f"({letra})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
