"""Trabalho final -- Excesso de vocabulário pós-LLM (método de Kobak et al., 2025).

Para cada idioma (pt/en) e palavra w:
  p_t(w) = fração dos resumos do ano t que contêm w
  esperado para o ano T: q_T = p_2022 + max(0, p_2022 - p_2021) * (T - 2022)
  razão de excesso r = p_T / q_T ; lacuna de excesso d = p_T - q_T

Palavras-marcadoras de LLM são SELECIONADAS em 2024 e AVALIADAS em 2025--2026
(evita circularidade). Palavras de conteúdo sobre IA (llm, chatgpt...) são
excluídas da seleção, pois refletem o tema e não o estilo.

Saídas: resultados/trabalho_final/*.csv e *.png
"""

import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tf_estilo as E  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "resultados" / "trabalho_final"
OUT.mkdir(parents=True, exist_ok=True)

ANO_SEL, ANOS_BASE = 2024, (2021, 2022)
MIN_DOCS = 15          # ocorrências mínimas no ano de seleção
N_MARCADORES = 20

# Termos de conteúdo (tema IA/LLM), não estilo -> fora da seleção de marcadores
CONTEUDO = set("""llm llms chatgpt gpt generative prompt prompts prompting gemini llama transformer transformers
bert rag agents agentic copilot openai genai generativa generativo generativas generativos llama2 claude
language linguagem modelos models model modelo large grandes ai ia iag inteligência artificial deepseek
reasoning chatbots chatbot""".split())
# Anotação manual (como em Kobak et al.): palavras com excesso que são TEMA, não estilo.
CONTEUDO |= set("""indígenas indígena étnico-raciais étnico-racial manejo figma magnética user-centered
quilombolas antirracista""".split())

# ─── Paleta (dataviz skill, referência; modo claro) ───────────────────────────
COR = {"en": "#2a78d6", "pt": "#eb6834"}
NOME = {"en": "Inglês", "pt": "Português"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "savefig.dpi": 200,
})

TOK = re.compile(r"[a-zà-öø-ÿ]+(?:-[a-zà-öø-ÿ]+)*")


def tokens(txt: str) -> set[str]:
    return set(TOK.findall(txt.lower()))


def frequencias(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Matriz palavra x ano com a fração de resumos que contêm a palavra."""
    n_ano = df.groupby("ano").size()
    cont = {a: Counter() for a in n_ano.index}
    for ano, txt in zip(df.ano, df.resumo):
        cont[ano].update(tokens(txt))
    contagem = pd.DataFrame(cont).fillna(0)
    return contagem / n_ano, contagem


def esperado(p: pd.DataFrame, ano: int) -> pd.Series:
    a, b = ANOS_BASE
    return p[b] + np.maximum(0, p[b] - p[a]) * (ano - b)


def tabela_excesso(p, cont, ano):
    q = esperado(p, ano)
    t = pd.DataFrame({"freq_obs": p[ano], "freq_esp": q, "n_docs": cont[ano],
                      "freq_2021": p[ANOS_BASE[0]], "freq_2022": p[ANOS_BASE[1]]})
    piso = 1 / 2000  # evita razões infinitas para palavras quase ausentes antes
    t["razao"] = t.freq_obs / np.maximum(t.freq_esp, piso)
    t["lacuna"] = t.freq_obs - t.freq_esp
    return t[(t.n_docs >= MIN_DOCS) & (t.index.str.len() >= 4)].sort_values("razao", ascending=False)


def main() -> None:
    corpus = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz")
    res = {}
    for lang in ("en", "pt"):
        d = corpus[corpus.idioma == lang]
        p, cont = frequencias(d)
        tab = tabela_excesso(p, cont, ANO_SEL)
        tab.to_csv(OUT / f"excesso_{lang}_{ANO_SEL}.csv")
        estilo = tab[~tab.index.isin(CONTEUDO) & (tab.lacuna > 0)]
        marc = list(estilo.head(N_MARCADORES).index)
        # fração de resumos com >=1 marcador, por ano
        conj = set(marc)
        tem = d.resumo.map(lambda s: bool(tokens(s) & conj))
        serie = tem.groupby(d.ano).mean()
        res[lang] = dict(p=p, tab=tab, estilo=estilo, marc=marc, serie=serie, n=d.groupby("ano").size())
        print(f"\n=== {lang} === resumos: {len(d)}")
        print(estilo.head(N_MARCADORES)[["freq_2022", "freq_obs", "freq_esp", "razao", "n_docs"]].round(4).to_string())

    E.aplicar()
    def salva(fig, nome):
        fig.savefig(OUT / f"{nome}.png"); fig.savefig(OUT / f"{nome}.pdf"); plt.close(fig)

    # ── Fig 1: corpus por ano ──
    fig, ax = plt.subplots(figsize=(E.COL1 + 0.4, 2.7))
    for lang in ("en", "pt"):
        n = res[lang]["n"]
        ax.plot(n.index, n.values, color=E.COR[lang], marker=E.MARC[lang], ms=4, mec="black", mew=0.5,
                label=f"{E.NOME[lang]} ({n.sum():,} resumos)".replace(",", "."))
    ax.axvline(2022.9, color="black", ls=":", lw=0.9)
    ax.text(2022.8, ax.get_ylim()[1] * 0.97, "ChatGPT", fontsize=7.5, ha="right", va="top", rotation=90)
    ax.set_xlabel("Ano"); ax.set_ylabel("Resumos por ano"); ax.set_ylim(0)
    ax.set_xticks(range(2015, 2027, 2)); ax.legend(loc="upper left")
    fig.tight_layout(); salva(fig, "fig1_corpus_por_ano")

    # ── Fig 2: palavras de estilo com maior excesso em 2024 ──
    fig, axes = plt.subplots(1, 2, figsize=(E.COL2, 3.3))
    for ax, lang, letra in zip(axes, ("en", "pt"), "ab"):
        top = res[lang]["estilo"].head(12)[::-1]
        ax.barh(range(len(top)), top.razao, height=0.65, color=E.COR[lang], edgecolor="black", linewidth=0.7)
        for y, v in enumerate(top.razao):
            ax.text(v + 0.3, y, f"{v:.1f}×", va="center", fontsize=7.5)
        ax.axvline(1, color="black", lw=0.8, ls="--")
        ax.set_yticks(range(len(top)), top.index)
        ax.set_xlabel(f"Frequência observada ÷ esperada ({ANO_SEL})")
        ax.set_xlim(0, top.razao.max() * 1.25); ax.grid(axis="y", visible=False)
        ax.set_title(E.NOME[lang], fontsize=9, pad=14); E.rotulo_painel(ax, letra)
    fig.tight_layout(w_pad=1.5); salva(fig, "fig2_top_excesso")

    # ── Fig 3: trajetória das palavras-marcadoras ──
    fig, axes = plt.subplots(2, 4, figsize=(E.COL2, 3.6), sharex=True)
    for row, lang in enumerate(("en", "pt")):
        for ax, w in zip(axes[row], res[lang]["marc"][:4]):
            s_ = res[lang]["p"].loc[w].sort_index() * 1000
            ax.plot(s_.index, s_.values, color=E.COR[lang], marker=E.MARC[lang], ms=3, mec="black", mew=0.4)
            ax.axvline(2022.9, color="black", ls=":", lw=0.8)
            ax.set_title(f"“{w}”", fontsize=8.5); ax.set_ylim(0)
            ax.set_xticks([2015, 2019, 2023]); ax.tick_params(labelsize=7)
        axes[row][0].set_ylabel(f"{E.NOME[lang]}\npor 1.000 resumos", fontsize=8)
    fig.tight_layout(h_pad=0.8, w_pad=0.6); salva(fig, "fig3_trajetorias")

    # ── Fig 4: fração de resumos com >=1 marcador (seleção em 2024, avaliação 2025-26) ──
    fig, ax = plt.subplots(figsize=(E.COL1 + 0.8, 2.9))
    linhas = []
    for lang in ("en", "pt"):
        s_ = res[lang]["serie"] * 100
        a_, b_ = ANOS_BASE
        anos_fut = [y for y in s_.index if y >= b_]
        esp = [s_[b_] + max(0, s_[b_] - s_[a_]) * (y - b_) for y in anos_fut]
        ax.plot(s_.index, s_.values, color=E.COR[lang], marker=E.MARC[lang], ms=4, mec="black", mew=0.5, label=E.NOME[lang])
        ax.plot(anos_fut, esp, color=E.COR[lang], lw=1.0, ls="--")
        for y, e in zip(anos_fut, esp):
            linhas.append(dict(idioma=lang, ano=y, observado=s_[y], esperado=e, excesso_pp=s_[y] - e))
    ax.axvline(2022.9, color="black", ls=":", lw=0.9)
    ax.plot([], [], color="black", ls="--", lw=1.0, label="esperado sem LLM (tendência 2021–22)")
    ax.set_xlabel("Ano"); ax.set_ylabel(f"Resumos com ≥1 dos {N_MARCADORES} marcadores (%)")
    ax.set_ylim(0); ax.set_xticks(range(2015, 2027, 2)); ax.legend(loc="upper left")
    fig.tight_layout(); salva(fig, "fig4_fracao_marcadores")

    est = pd.DataFrame(linhas)
    est.to_csv(OUT / "estimativa_excesso_marcadores.csv", index=False)
    pd.DataFrame({l: pd.Series(res[l]["marc"]) for l in res}).to_csv(OUT / "marcadores.csv", index=False)
    print("\nEstimativa (pontos percentuais acima do esperado):")
    print(est.round(2).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
