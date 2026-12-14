"""Trabalho final -- O padrão por área depende do método de agrupamento?

Compara o K-Means (k = 10, o do slide) com:
  * NMF (10 tópicos) sobre o mesmo TF-IDF: cada resumo vai para o tópico de maior peso;
  * Mistura Gaussiana (10 componentes, covariância diagonal) sobre o mesmo SVD de 50 dimensões;
  * Subárea do OpenAlex: rótulo EXTERNO, atribuído pelo OpenAlex, sem nenhum agrupamento nosso
    (existe para todos os artigos do OpenAlex e ~40% dos do SOL).

Para cada grupo: aumento = % com >= 1 marcador em 2025--26 menos em 2021--22 (pontos), só grupos com >= 200
resumos em 2025--26. Para os agrupamentos, também a concordância resumo a resumo com o K-Means
(Spearman entre o aumento do grupo de cada resumo de 2025--26 nos dois métodos) e o ARI.
Saídas: resultados/trabalho_final/clusters_alternativas.csv, log_clusterizacao_alternativas.txt, fig23_subareas_openalex.*
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tf_excesso_vocabulario import OUT, ROOT, tokens  # noqa: E402

K, SVD_DIM, SEED, MIN_REC = 10, 50, 0, 200
BASE, RECENTE = (2021, 2022), (2025, 2026)
NOME_SUB = {"Artificial Intelligence": "Inteligência artificial", "Information Systems": "Sistemas de informação",
            "Computer Vision and Pattern Recognition": "Visão computacional", "Computer Networks and Communications": "Redes",
            "Computer Science Applications": "Aplicações", "Computational Theory and Mathematics": "Teoria e matemática",
            "Human-Computer Interaction": "Interação humano-computador", "Software": "Software",
            "Hardware and Architecture": "Hardware e arquitetura", "Signal Processing": "Processamento de sinais",
            "Computer Graphics and Computer-Aided Design": "Computação gráfica"}


def por_grupo(d, lab, termos=None, X=None):
    base, rec = d.ano.isin(BASE).values, d.ano.isin(RECENTE).values
    out = []
    for c in pd.unique(lab[~pd.isna(lab)]):
        m = (lab == c)
        if (m & rec).sum() < MIN_REC or (m & base).sum() < 50:
            continue
        top = ""
        if termos is not None:
            top = " ".join(termos[np.argsort(-np.asarray(X[m].mean(axis=0)).ravel())[:6]])
        out.append(dict(grupo=c, n_rec=int((m & rec).sum()), n_base=int((m & base).sum()),
                        pct_base=100 * d.tem[m & base].mean(), pct_rec=100 * d.tem[m & rec].mean(),
                        aumento=100 * (d.tem[m & rec].mean() - d.tem[m & base].mean()), termos=top))
    return pd.DataFrame(out).sort_values("aumento", ascending=False).reset_index(drop=True)


def main() -> None:
    corpus = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz")
    marc = pd.read_csv(OUT / "marcadores.csv")
    linhas, log, subs = [], [], []
    for lang in ("en", "pt"):
        d = corpus[corpus.idioma == lang].reset_index(drop=True)
        conj = set(marc[lang].dropna())
        d["tem"] = d.resumo.map(lambda s: bool(tokens(s) & conj))
        rec = d.ano.isin(RECENTE).values
        tf = TfidfVectorizer(min_df=20, max_df=0.5, sublinear_tf=True)
        X = tf.fit_transform(d.resumo)
        termos = np.array(tf.get_feature_names_out())
        Z = normalize(TruncatedSVD(SVD_DIM, random_state=SEED).fit_transform(X))

        labs = {"K-Means": KMeans(K, n_init=5, random_state=SEED).fit_predict(Z),
                "NMF": NMF(K, init="nndsvda", random_state=SEED, max_iter=400).fit_transform(X).argmax(axis=1),
                "Mistura Gaussiana": GaussianMixture(K, covariance_type="diag", random_state=SEED, n_init=2).fit(Z).predict(Z)}
        log.append(f"===== {lang}: {len(d)} resumos")
        grupos = {}
        for nome, lab in labs.items():
            g = por_grupo(d, lab, termos, X)
            grupos[nome] = g
            log.append(f"--- {nome}: {len(g)} grupos válidos | aumento {g.aumento.min():.1f}–{g.aumento.max():.1f} p.p.")
            for _, r in g.iterrows():
                log.append(f"   {r.aumento:5.1f}  n={r.n_rec:5d}  [{r.termos}]")
            for _, r in g.iterrows():
                linhas.append(dict(idioma=lang, metodo=nome, **r.to_dict()))
        # concordância com o K-Means
        km = grupos["K-Means"].set_index("grupo").aumento
        for nome in ("NMF", "Mistura Gaussiana"):
            a = grupos[nome].set_index("grupo").aumento
            v1 = pd.Series(labs["K-Means"]).map(km).values[rec]
            v2 = pd.Series(labs[nome]).map(a).values[rec]
            ok = ~np.isnan(v1) & ~np.isnan(v2)
            rho = spearmanr(v1[ok], v2[ok]).statistic
            ari = adjusted_rand_score(labs["K-Means"], labs[nome])
            log.append(f"concordância com K-Means — {nome}: Spearman {rho:.2f} | ARI {ari:.2f}")
            for l in linhas:
                if l["idioma"] == lang and l["metodo"] == nome:
                    l["spearman_vs_kmeans"], l["ari_vs_kmeans"] = rho, ari

        # rótulo externo: subárea do OpenAlex
        g = por_grupo(d, d.subarea.values)
        g["nome"] = g.grupo.map(NOME_SUB).fillna(g.grupo)
        log.append(f"--- Subárea OpenAlex: {len(g)} subáreas válidas | aumento {g.aumento.min():.1f}–{g.aumento.max():.1f} p.p.")
        for _, r in g.iterrows():
            log.append(f"   {r.aumento:5.1f}  n={r.n_rec:5d}  base {r.pct_base:4.1f}% -> {r.pct_rec:4.1f}%  {r.nome}")
            linhas.append(dict(idioma=lang, metodo="Subárea OpenAlex", **r.drop(["nome", "termos"]).to_dict(), termos=r.nome))
        subs.append(g.assign(idioma=lang))
        log.append("")

    pd.DataFrame(linhas).to_csv(OUT / "clusters_alternativas.csv", index=False)
    (OUT / "log_clusterizacao_alternativas.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))

    # ── figura: aumento por subárea do OpenAlex (mesmo estilo de fig12b) ──
    S = pd.concat(subs)
    t = S.pivot_table(index="nome", columns="idioma", values="aumento")
    n = S.pivot_table(index="nome", columns="idioma", values="n_rec")
    p1 = S.pivot_table(index="nome", columns="idioma", values="pct_rec") / 100
    p0 = S.pivot_table(index="nome", columns="idioma", values="pct_base") / 100
    nb = S.pivot_table(index="nome", columns="idioma", values="n_base")
    ic = 100 * 1.96 * np.sqrt(p1 * (1 - p1) / n + p0 * (1 - p0) / nb)
    ordem = t.mean(axis=1).sort_values().index
    t, ic = t.loc[ordem], ic.loc[ordem]
    for f in ("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-regular.otf",
              "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-bold.otf"):
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "DejaVu Sans"],
                         "font.size": 12, "savefig.dpi": 300, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white", "axes.grid": False})
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    y = np.arange(len(t)); dy = 0.17
    for l, dd, m, cor, nome in (("en", dy, "o", "#0072B2", "Inglês"), ("pt", -dy, "s", "#D55E00", "Português")):
        if l not in t:
            continue
        ok = t[l].notna().values
        ax.errorbar(t[l][ok], y[ok] + dd, xerr=ic[l][ok], fmt=m, ms=8.5, color=cor, mec="white", mew=1.2,
                    ecolor=cor, elinewidth=1.4, capsize=0, zorder=3, label=nome)
    ax.axvline(0, color="#6B7280", lw=1)
    ax.set_yticks(y, t.index, fontsize=12.5)
    ax.set_xlim(-1, 22); ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xticks([0, 5, 10, 15, 20], ["0", "+5", "+10", "+15", "+20"], fontsize=12)
    ax.set_xlabel("Aumento de resumos com marcador, 2021–22 → 2025–26 (pontos percentuais)", fontsize=11.5, color="#444444")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E5E7EB", lw=0.8); ax.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=12, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig23_subareas_openalex.png"); fig.savefig(OUT / "fig23_subareas_openalex.pdf")


if __name__ == "__main__":
    main()
