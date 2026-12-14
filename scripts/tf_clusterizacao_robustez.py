"""Trabalho final -- Robustez da clusterização ao número de grupos k.

O k = 10 de tf_clusterizacao.py foi escolhido (não otimizado). Aqui repetimos o mesmo pipeline
(TF-IDF -> SVD 50 -> K-Means) com k em {6, 8, 10, 12, 15, 20}, por idioma, e verificamos se a conclusão
"o sinal sobe muito na pesquisa aplicada e pouco na teórica" depende de k:

  1. Grupo "teoria": o grupo cujos 10 termos mais pesados têm mais palavras de teoria (lista fixa abaixo,
     definida ANTES de rodar). Mede o aumento dele e a posição entre os grupos (1 = menor aumento).
  2. Amplitude: maior e menor aumento entre grupos com >= 200 resumos recentes; desvio-padrão ponderado.
  3. Concordância sem rótulos: cada resumo de 2025--26 recebe o aumento do seu grupo; correlação de
     Spearman entre o valor com k = 10 e com outro k (o resumo continua em grupo de muito/pouco sinal?).
  4. Silhouette (amostra de 8.000) para cada k, para mostrar que nenhum k separa bem.

Aumento = % com >= 1 marcador em 2025--26 menos em 2021--22 (pontos percentuais), como no slide.
Saídas: resultados/trabalho_final/clusters_robustez_k.csv, log_clusterizacao_robustez.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tf_excesso_vocabulario import OUT, ROOT, tokens  # noqa: E402

KS = [6, 8, 10, 12, 15, 20]
SVD_DIM, SEED = 50, 0
BASE, RECENTE = (2021, 2022), (2025, 2026)
MIN_REC = 200
TEORIA = {"en": {"algorithm", "algorithms", "problem", "problems", "graph", "graphs", "complexity", "bound", "bounds",
                 "optimal", "optimization", "polynomial", "theorem", "np-hard", "approximation", "proposed"},
          "pt": {"algoritmo", "algoritmos", "problema", "problemas", "grafo", "grafos", "complexidade", "otimização",
                 "ótima", "ótimo", "polinomial", "aproximação", "heurística", "método", "proposto"}}


def main() -> None:
    corpus = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz")
    marc = pd.read_csv(OUT / "marcadores.csv")
    linhas, log = [], []
    for lang in ("en", "pt"):
        d = corpus[corpus.idioma == lang].reset_index(drop=True)
        conj = set(marc[lang].dropna())
        d["tem"] = d.resumo.map(lambda s: bool(tokens(s) & conj))
        tf = TfidfVectorizer(min_df=20, max_df=0.5, sublinear_tf=True)
        X = tf.fit_transform(d.resumo)
        termos = np.array(tf.get_feature_names_out())
        Z = normalize(TruncatedSVD(SVD_DIM, random_state=SEED).fit_transform(X))
        base, rec = d.ano.isin(BASE).values, d.ano.isin(RECENTE).values
        log.append(f"===== {lang}: {len(d)} resumos, vocabulário {len(termos)}")
        val_doc = {}
        for k in KS:
            lab = KMeans(k, n_init=5, random_state=SEED).fit_predict(Z)
            sil = silhouette_score(Z, lab, sample_size=8000, random_state=0)
            g = []
            for c in range(k):
                m = lab == c
                top = list(termos[np.argsort(-np.asarray(X[m].mean(axis=0)).ravel())[:10]])
                pb, pr = d.tem[m & base].mean(), d.tem[m & rec].mean()
                g.append(dict(c=c, n_rec=int((m & rec).sum()), aumento=100 * (pr - pb), teoria=len(set(top) & TEORIA[lang]),
                              termos=" ".join(top[:6])))
            g = pd.DataFrame(g)
            gg = g[g.n_rec >= MIN_REC].sort_values("aumento").reset_index(drop=True)
            t = gg.loc[gg.teoria.idxmax()]
            posicao = int(gg.index[gg.c == t.c][0]) + 1
            dp = np.sqrt(np.average((gg.aumento - np.average(gg.aumento, weights=gg.n_rec)) ** 2, weights=gg.n_rec))
            val_doc[k] = g.set_index("c").aumento.reindex(lab).values
            linhas.append(dict(idioma=lang, k=k, silhouette=sil, grupos_validos=len(gg), aumento_min=gg.aumento.min(),
                               aumento_max=gg.aumento.max(), dp_ponderado=dp, teoria_aumento=t.aumento,
                               teoria_posicao=posicao, teoria_termos=t.termos, menor_termos=gg.termos.iloc[0],
                               maior_termos=gg.termos.iloc[-1]))
            log.append(f"k={k:2d} silhouette {sil:.3f} | aumento {gg.aumento.min():4.1f}–{gg.aumento.max():4.1f} p.p. "
                       f"(dp {dp:.1f}) | grupo teoria: +{t.aumento:.1f} p.p., posição {posicao}/{len(gg)} [{t.termos}]"
                       f"\n      menor: [{gg.termos.iloc[0]}] | maior: [{gg.termos.iloc[-1]}]")
        for k in KS:
            r = spearmanr(val_doc[10][rec], val_doc[k][rec]).statistic
            [l for l in linhas if l["idioma"] == lang and l["k"] == k][0]["spearman_vs_k10"] = r
        log.append("Spearman (resumos 2025–26, aumento do grupo vs. k=10): " +
                   ", ".join(f"k={k}: {[l for l in linhas if l['idioma'] == lang and l['k'] == k][0]['spearman_vs_k10']:.2f}" for k in KS))
        log.append("")
    R = pd.DataFrame(linhas)
    R.to_csv(OUT / "clusters_robustez_k.csv", index=False)
    (OUT / "log_clusterizacao_robustez.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
