"""Trabalho final -- Investiga a queda da fração de resumos com marcador em 2026 (por evento).

Hipóteses: (a) composição -- em 2026 o corpus tem outros eventos/fontes (eventos de fim de ano ainda
não publicados); (b) queda real dentro dos mesmos eventos (autores evitando as palavras, modelos novos).

Método: decomposição shift-share de 2025 -> 2026, por idioma:
  fração_t = sum_e w_{e,t} p_{e,t};  delta = sum_e (w26-w25) * p_medio  [composição]
                                              + sum_e w_medio * (p26-p25) [dentro do evento]
Eventos com >= MIN resumos em AMBOS os anos entram individualmente; o resto vai para "outros".
Saídas: resultados/trabalho_final/queda2026_*.csv, fig15_queda2026.{png,pdf}, log_queda2026.txt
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
MIN = 40


def main() -> None:
    marc = pd.read_csv(OUT / "marcadores.csv")
    M = {l: set(marc[l].dropna()) for l in ("en", "pt")}
    c = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz",
                    usecols=["doc_id", "fonte", "ano", "idioma", "resumo", "evento_ou_veiculo"])
    c = c[c.ano.between(2024, 2026)].copy()
    c["m"] = [bool(tokens(t) & M[l]) for t, l in zip(c.resumo, c.idioma)]
    c["ev"] = c.evento_ou_veiculo.fillna("?").str.lower()

    linhas, dec = [], []
    for lang in ("en", "pt"):
        d = c[c.idioma == lang]
        # 1) fonte
        print(f"\n===== {lang} =====")
        print("por fonte (n, % com marcador):")
        print(d.pivot_table(index="fonte", columns="ano", values="m", aggfunc=["size", "mean"]).round(3).to_string())

        n = d.groupby(["ev", "ano"]).size().unstack(fill_value=0)
        grandes = n.index[(n[2025] >= MIN) & (n[2026] >= MIN)]
        d = d.assign(grp=np.where(d.ev.isin(grandes), d.ev, "(outros)"))
        t = d[d.ano.isin([2025, 2026])].groupby(["grp", "ano"]).agg(n=("m", "size"), p=("m", "mean")).unstack()
        t.columns = [f"{a}_{b}" for a, b in t.columns]
        t = t.fillna(0)
        w25, w26 = t.n_2025 / t.n_2025.sum(), t.n_2026 / t.n_2026.sum()
        p25, p26 = t.p_2025, t.p_2026
        total25, total26 = (w25 * p25).sum(), (w26 * p26).sum()
        comp = ((w26 - w25) * (p25 + p26) / 2).sum()
        dentro = (((w25 + w26) / 2) * (p26 - p25)).sum()
        # contrafactual: mesma composição de 2025 com as taxas de 2026
        cf = (w25 * p26).sum()
        dec.append(dict(idioma=lang, pct_2025=100 * total25, pct_2026=100 * total26, delta_pp=100 * (total26 - total25),
                        efeito_composicao_pp=100 * comp, efeito_dentro_evento_pp=100 * dentro,
                        pct_2026_com_composicao_2025=100 * cf, n_eventos=len(grandes)))
        print(f"\n2025 {100*total25:.1f}% -> 2026 {100*total26:.1f}%  (delta {100*(total26-total25):+.1f} p.p.)"
              f"\n  composição {100*comp:+.1f} p.p. | dentro dos eventos {100*dentro:+.1f} p.p."
              f"\n  2026 com a composição de 2025: {100*cf:.1f}%  ({len(grandes)} eventos com >= {MIN} resumos nos 2 anos)")

        t["delta_pp"] = 100 * (p26 - p25)
        t["contrib_dentro_pp"] = 100 * ((w25 + w26) / 2) * (p26 - p25)
        t["contrib_comp_pp"] = 100 * (w26 - w25) * (p25 + p26) / 2
        t["idioma"] = lang
        linhas.append(t.reset_index())
        # 2024 também, p/ ver se o evento já vinha caindo
        p24 = d[d.ano == 2024].groupby("grp").m.mean()
        print("\nmaiores eventos (% com marcador 2024 | 2025 | 2026; n 2025/2026):")
        top = t.sort_values("n_2026", ascending=False).head(12)
        for g, r in top.iterrows():
            print(f"  {g[:34]:34s} {100*p24.get(g, np.nan):5.1f} | {100*r.p_2025:5.1f} | {100*r.p_2026:5.1f}   "
                  f"n={int(r.n_2025)}/{int(r.n_2026)}")

    pd.concat(linhas).to_csv(OUT / "queda2026_por_evento.csv", index=False)
    D = pd.DataFrame(dec)
    D.to_csv(OUT / "queda2026_decomposicao.csv", index=False)

    # figura: dentro vs composição, por idioma
    E.aplicar()
    fig, ax = plt.subplots(figsize=(E.COL1 + 0.6, 2.6))
    x = np.arange(2)
    ax.bar(x - 0.18, D.efeito_composicao_pp, 0.34, color="#999999", edgecolor="black", lw=0.6, label="Composição de eventos")
    ax.bar(x + 0.18, D.efeito_dentro_evento_pp, 0.34, color=E.AZUL, edgecolor="black", lw=0.6, label="Dentro dos eventos")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [E.NOME[l] for l in D.idioma]); ax.set_ylabel("Variação 2025→2026 (p.p.)")
    ax.set_ylim(-9.2, 0); ax.legend(fontsize=7, loc="lower center", ncol=2); fig.tight_layout()
    fig.savefig(OUT / "fig15_queda2026.png"); fig.savefig(OUT / "fig15_queda2026.pdf")


if __name__ == "__main__":
    main()
