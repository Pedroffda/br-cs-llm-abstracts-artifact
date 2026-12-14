"""Trabalho final -- Quem carrega o sinal de LLM? Agrupamento temático dos resumos.

Pergunta: o excesso de marcadores é uniforme ou se concentra em certas áreas?

Método (por idioma):
  1. TF-IDF dos resumos -> SVD (50 dim.) -> K-Means (k=10) = "áreas temáticas";
  2. rótulo de cada grupo pelos termos mais pesados do centroide;
  3. para cada grupo: % de resumos com >=1 marcador em 2021--22 (base) e em 2025--26,
     e o excesso (pontos percentuais). Marcadores = marcadores.csv (escolhidos em 2024);
  4. estabilidade: ARI entre sementes diferentes; teste de associação (qui-quadrado).

Também testado e descartado: agrupar pelo vocabulário dos marcadores (binário);
silhouette ~0,1 -> sem estrutura, o que é um resultado negativo.

Saídas: resultados/trabalho_final/clusters_*.csv, fig12_clusters_excesso.png, log_clusterizacao.txt
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tf_estilo as E  # noqa: E402
from tf_excesso_vocabulario import OUT, ROOT, tokens  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

K, SVD_DIM = 10, 50
BASE, RECENTE = (2021, 2022), (2025, 2026)

# Rótulo = regra com mais termos em comum com os 10 termos mais pesados do centroide.
ROTULOS = {
    "en": [
        ("Imagens / visão", {"image", "images", "segmentation", "detection", "neural", "convolutional", "cnn"}),
        ("Educação", {"students", "teaching", "education", "educational", "school", "programming", "course"}),
        ("Redes / IoT", {"network", "networks", "iot", "devices", "internet", "wireless", "sensor"}),
        ("LLMs / linguagem", {"language", "llms", "llm", "text", "portuguese", "nlp"}),
        ("Desempenho / sistemas", {"performance", "energy", "execution", "applications", "time", "parallel"}),
        ("Dados / pesquisa (geral)", {"research", "information", "data", "study", "social"}),
        ("Software / engenharia", {"software", "code", "projects", "engineering", "development"}),
        ("Aprendizado de máquina", {"learning", "machine", "classification", "model", "models"}),
        ("Jogos", {"game", "games", "digital"}),
        ("Algoritmos / teoria", {"algorithm", "algorithms", "problem", "proposed", "graph"}),
    ],
    "pt": [
        ("IA / LLMs", {"ia", "artificial", "inteligência", "uso", "llms"}),
        ("Imagens / classificação", {"imagens", "classificação", "detecção", "modelo", "modelos"}),
        ("Educação", {"ensino", "aprendizagem", "alunos", "estudantes", "educação", "programação"}),
        ("Redes / IoT", {"rede", "redes", "iot", "dispositivos", "internet"}),
        ("Algoritmos / teoria", {"algoritmo", "algoritmos", "problema", "grafos"}),
        ("Software / engenharia", {"software", "desenvolvimento", "projeto", "sistema"}),
        ("Dados / pesquisa (geral)", {"pesquisa", "informação", "análise", "estudo", "dados"}),
        ("Jogos / design", {"jogo", "jogos", "digitais", "design"}),
        ("Espanhol (ruído)", {"la", "en", "el", "los", "un", "del"}),
        ("Desempenho / sistemas", {"desempenho", "aplicações", "execução", "recursos"}),
    ],
}


def rotular(termos: list[str], lang: str, usados: set[str]) -> str:
    pont = sorted(((len(set(termos) & palavras), nome) for nome, palavras in ROTULOS[lang] if nome not in usados),
                  reverse=True)
    return pont[0][1] if pont and pont[0][0] > 0 else f"Outro ({termos[0]})"


def agrupar(d: pd.DataFrame, semente: int = 0):
    tf = TfidfVectorizer(min_df=20, max_df=0.5, sublinear_tf=True)
    X = tf.fit_transform(d.resumo)
    Z = normalize(TruncatedSVD(SVD_DIM, random_state=semente).fit_transform(X))
    km = KMeans(K, n_init=5, random_state=semente).fit(Z)
    return tf, X, Z, km.labels_


def main() -> None:
    corpus = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz")
    marc = pd.read_csv(OUT / "marcadores.csv")
    log, todas = [], []

    for lang in ("en", "pt"):
        d = corpus[corpus.idioma == lang].reset_index(drop=True)
        conj = set(marc[lang])
        d["tem"] = d.resumo.map(lambda s: bool(tokens(s) & conj))
        tf, X, Z, lab = agrupar(d)
        d["cl"] = lab
        termos = np.array(tf.get_feature_names_out())

        # estabilidade e qualidade
        sil = silhouette_score(Z, lab, sample_size=8000, random_state=0)
        outras = [agrupar(d, s)[3] for s in (1, 2)]
        ari = [adjusted_rand_score(lab, o) for o in outras]
        log.append(f"[{lang}] n={len(d)} silhouette={sil:.3f} ARI(sementes 1,2)={ari[0]:.2f}, {ari[1]:.2f}")

        linhas, usados = [], set()
        for i in range(K):
            m = (d.cl == i).values
            cen = np.asarray(X[m].mean(axis=0)).ravel()
            top = list(termos[np.argsort(-cen)[:10]])
            rot = rotular(top, lang, usados); usados.add(rot)
            b = d[m & d.ano.isin(BASE)]
            r = d[m & d.ano.isin(RECENTE)]
            linhas.append(dict(idioma=lang, cluster=i, rotulo=rot, n=int(m.sum()), n_base=len(b), n_recente=len(r),
                               pct_base=100 * b.tem.mean(), pct_recente=100 * r.tem.mean(),
                               excesso_pp=100 * (r.tem.mean() - b.tem.mean()),
                               termos=" ".join(top[:8])))
        t = pd.DataFrame(linhas).sort_values("excesso_pp", ascending=False)
        todas.append(t)

        rec = d[d.ano.isin(RECENTE)]
        chi2, p, *_ = chi2_contingency(pd.crosstab(rec.cl, rec.tem))
        log.append(f"[{lang}] 2025-26: associação grupo x marcador  qui2={chi2:.0f}  p={p:.1e}")
        log.append(t[["rotulo", "n_recente", "pct_base", "pct_recente", "excesso_pp", "termos"]].round(1).to_string(index=False))
        log.append("")
        d[["doc_id", "idioma", "ano", "cl", "tem"]].to_csv(OUT / f"clusters_{lang}_docs.csv.gz", index=False)

    res = pd.concat(todas)
    res.to_csv(OUT / "clusters_resumo.csv", index=False)

    # ── Figura (estilo de artigo): % com marcador por área, IC 95% de Wilson ──
    E.aplicar()
    fig, axes = plt.subplots(1, 2, figsize=(E.COL2, 3.3), sharex=True)
    for ax, lang, letra in zip(axes, ("en", "pt"), "ab"):
        t = res[(res.idioma == lang) & (res.n_recente >= 200)].sort_values("pct_recente").reset_index(drop=True)
        y = t.index.values
        ci = np.array([proportion_confint(round(p / 100 * n), n, method="wilson")
                       for p, n in zip(t.pct_recente, t.n_recente)]) * 100
        ax.errorbar(t.pct_recente, y, xerr=[t.pct_recente - ci[:, 0], ci[:, 1] - t.pct_recente], fmt="none",
                    ecolor="black", elinewidth=0.9, capsize=2, zorder=2)
        ax.scatter(t.pct_base, y, marker="s", s=22, facecolor="white", edgecolor="black", lw=0.9, zorder=3,
                   label="2021–22")
        ax.scatter(t.pct_recente, y, marker="o", s=26, color=E.COR[lang], edgecolor="black", lw=0.6, zorder=4,
                   label="2025–26")
        ax.set_yticks(y); ax.set_yticklabels(t.rotulo)
        ax.set_xlim(0, 29); ax.set_ylim(-0.7, len(t) - 0.3)
        ax.set_xlabel("Resumos com ≥1 marcador (%)")
        ax.grid(axis="y", visible=False)
        ax.set_title(E.NOME[lang], fontsize=9, pad=14, loc="center")
        E.rotulo_painel(ax, letra)
    axes[0].legend(loc="lower right", handletextpad=0.3, borderpad=0.4)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig12_clusters_excesso.png"); fig.savefig(OUT / "fig12_clusters_excesso.pdf"); plt.close(fig)

    texto = "\n".join(log)
    (OUT / "log_clusterizacao.txt").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    sys.exit(main())
