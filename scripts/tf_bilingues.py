"""Trabalho final -- Mesmo artigo, dois idiomas.

Nos artigos bilíngues do SOL (resumo em português E abstract em inglês), o autor, o tema e o evento
são os mesmos; só o idioma muda. Para cada artigo, marca-se se o resumo PT tem >=1 marcador PT e se
o abstract EN tem >=1 marcador EN, e compara-se com o que se esperaria se os dois fossem independentes.

  * só EN  -> sugere polimento/tradução do abstract; só PT -> o contrário;
  * ambos  -> mais que o acaso indica uso nos dois textos (ou escrita/revisão comum).

Marcadores: resultados/trabalho_final/marcadores.csv (escolhidos em 2024; avaliação em 2025--2026).
Saídas: resultados/trabalho_final/bilingues_*.csv, fig14_bilingues.{png,pdf}, log_bilingues.txt
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tf_estilo as E  # noqa: E402
from tf_excesso_vocabulario import tokens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "resultados" / "trabalho_final"
rng = np.random.default_rng(0)


def main() -> None:
    marc = pd.read_csv(OUT / "marcadores.csv")
    M = {l: set(marc[l].dropna()) for l in ("en", "pt")}
    c = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz",
                    usecols=["doc_id", "fonte", "ano", "idioma", "resumo", "bilingue", "evento_ou_veiculo"])
    b = c[c.bilingue & (c.fonte == "sol")]
    w = b.pivot(index="doc_id", columns="idioma", values="resumo").dropna()
    meta = b.drop_duplicates("doc_id").set_index("doc_id")[["ano", "evento_ou_veiculo"]]
    w = w.join(meta)
    w["en_m"] = w["en"].map(lambda s: bool(tokens(s) & M["en"]))
    w["pt_m"] = w["pt"].map(lambda s: bool(tokens(s) & M["pt"]))
    print(f"artigos bilíngues com os dois textos: {len(w)}")

    linhas = []
    for ano, g in w.groupby("ano"):
        pe, pp = g.en_m.mean(), g.pt_m.mean()
        ambos, so_en, so_pt = (g.en_m & g.pt_m).mean(), (g.en_m & ~g.pt_m).mean(), (~g.en_m & g.pt_m).mean()
        esp = pe * pp
        phi = np.corrcoef(g.en_m, g.pt_m)[0, 1] if g.en_m.nunique() > 1 and g.pt_m.nunique() > 1 else np.nan
        # IC bootstrap (95%) para a razão ambos / esperado sob independência
        idx = rng.integers(0, len(g), (1000, len(g)))
        e, p_ = g.en_m.to_numpy()[idx], g.pt_m.to_numpy()[idx]
        raz = (e & p_).mean(1) / np.maximum(e.mean(1) * p_.mean(1), 1e-9)
        linhas.append(dict(ano=ano, n=len(g), pct_en=100 * pe, pct_pt=100 * pp, pct_ambos=100 * ambos,
                           pct_so_en=100 * so_en, pct_so_pt=100 * so_pt, pct_ambos_esperado=100 * esp,
                           razao_ambos_esperado=ambos / esp if esp else np.nan,
                           razao_ic_inf=np.percentile(raz, 2.5), razao_ic_sup=np.percentile(raz, 97.5), phi=phi))
    t = pd.DataFrame(linhas)
    t.to_csv(OUT / "bilingues_por_ano.csv", index=False)
    print(t.round(2).to_string(index=False))

    # por evento, 2025--2026 (eventos com >=150 artigos)
    r = w[w.ano >= 2025]
    ev = []
    for e_, g in r.groupby("evento_ou_veiculo"):
        if len(g) >= 150:
            ev.append(dict(evento=e_, n=len(g), pct_en=100 * g.en_m.mean(), pct_pt=100 * g.pt_m.mean(),
                           pct_so_en=100 * (g.en_m & ~g.pt_m).mean(), pct_so_pt=100 * (~g.en_m & g.pt_m).mean(),
                           pct_ambos=100 * (g.en_m & g.pt_m).mean()))
    ev = pd.DataFrame(ev).sort_values("n", ascending=False)
    ev.to_csv(OUT / "bilingues_por_evento_2025_26.csv", index=False)
    print("\npor evento 2025-26:\n", ev.round(1).to_string(index=False))

    # figura: composição (só EN / só PT / ambos) por ano, 2022--2026
    E.aplicar()
    s = t[t.ano >= 2022]
    fig, ax = plt.subplots(figsize=(E.COL1 + 0.6, 2.8))
    base = np.zeros(len(s))
    for col, cor, nome in (("pct_so_en", E.AZUL, "Só inglês"), ("pct_so_pt", E.LARANJA, "Só português"),
                           ("pct_ambos", "#444444", "Nos dois")):
        ax.bar(s.ano, s[col], bottom=base, color=cor, edgecolor="black", linewidth=0.6, width=0.65, label=nome)
        base += s[col].to_numpy()
    ax.plot(s.ano, s.pct_ambos_esperado + s.pct_so_en * 0, "k--", lw=0)  # espaço p/ legenda estável
    ax.set_xlabel("Ano"); ax.set_ylabel("% dos artigos bilíngues com marcador")
    ax.set_xticks(s.ano); ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig14_bilingues.png"); fig.savefig(OUT / "fig14_bilingues.pdf")


if __name__ == "__main__":
    main()
