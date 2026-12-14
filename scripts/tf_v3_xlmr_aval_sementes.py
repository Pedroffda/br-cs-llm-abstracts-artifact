"""Trabalho final v3 -- A1: avalia o XLM-R por semente e variante (mesmas métricas do tf_detector_xlmr_aval.py).

Entrada: resultados/trabalho_final/v3/xlmr_{variante}_s{seed}.csv.gz (copiados do desktop; escore = margem de logit)
         + a rodada original do relatório (data/processed/xlmr_scores_final.csv.gz, probabilidade em bf16) como 'orig'.
Limiares (sempre 5% de FPR em humanos):
  Lcv   = 95o percentil dos humanos na CV (o do relatório para a CV e para o teste sem-traduzir);
  Lopus = 95o percentil dos humanos do conjunto Opus, no modelo final (o da tabela do relatório para o Opus);
  Lreal = 95o percentil dos resumos reais 2018-2021, no modelo final (o da figura dos reais).
Saídas em resultados/trabalho_final/v3/:
  xlmr_sementes_metricas.csv  (uma linha por variante x semente x idioma)
  xlmr_sementes_real_ano.csv  (fração sinalizada nos reais por ano, com Lcv e Lreal)
  xlmr_sementes_resumo.csv    (média ± desvio por variante x idioma, sem a 'orig')
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[1]; V = R / "resultados/trabalho_final/v3"
df = pd.read_csv(R / "data/processed/detector_textos.csv.gz").drop(columns="texto")

runs = {}
for f in sorted(V.glob("xlmr_*_s*.csv.gz")):
    var, s = f.name[len("xlmr_"):-len(".csv.gz")].rsplit("_s", 1)
    if not s.isdigit():
        continue
    X = pd.read_csv(f)
    runs[(var, int(s))] = (X.cv.values, X.fin.values, X.sm_traduzir.values)
O = pd.read_csv(R / "data/processed/xlmr_scores_final.csv.gz")
runs[("orig", 42)] = (O.cv_xlmr.values, O.fin_xlmr.values, O.sm_traduzir_xlmr.values)


def diag_info(var, s):
    p = V / f"xlmr_{var}_s{s}_diag.json"
    if not p.exists():
        return {}
    d = json.load(open(p)); tr = d["treinos"]
    folds = [t for t in tr if t["tag"].startswith("fold")]
    fin = [t for t in tr if t["tag"] == "final"]
    return dict(auc_folds=";".join(f"{t.get('auc_teste_fold', np.nan):.3f}" for t in folds),
                auc_fold_min=min(t.get("auc_teste_fold", np.nan) for t in folds),
                folds_nao_convergiram=sum(not t.get("convergiu", True) for t in folds),
                reinicios=sum(len(t["tentativas"]) - 1 for t in tr),
                final_perda=fin[0]["perda_final"] if fin else np.nan,
                final_melhor_epoca=fin[0].get("melhor_epoca") if fin else None)


rows, anos = [], []
for (var, s), (cv, fin, smt) in runs.items():
    info = diag_info(var, s)
    for lang in ("en", "pt"):
        L = (df.idioma == lang).values
        tr = L & (df.papel == "treino").values; op = L & (df.papel == "opus").values; re_ = L & (df.papel == "real").values
        h = tr & (df.y == 0).values
        Lcv = np.quantile(cv[h], .95)
        yo = df.y.values[op]; fo = fin[op]
        Lop = np.quantile(fo[yo == 0], .95)
        pre = re_ & (df.ano <= 2021).values
        Lre = np.quantile(fin[pre], .95)
        st = L & ~np.isnan(smt)
        r = dict(variante=var, seed=s, idioma=lang,
                 cv_auc=roc_auc_score(df.y[tr], cv[tr]), cv_rec5=(cv[tr & (df.y == 1).values] > Lcv).mean(), cv_fpr=(cv[h] > Lcv).mean(),
                 cv_valores_unicos=len(np.unique(cv[tr])) / tr.sum(), limiar_cv=Lcv,
                 opus_auc=roc_auc_score(yo, fo), opus_rec_Lopus=(fo[yo == 1] > Lop).mean(),
                 opus_rec_Lcv=(fo[yo == 1] > Lcv).mean(), opus_fpr_Lcv=(fo[yo == 0] > Lcv).mean(),
                 opus_rec_Lreal=(fo[yo == 1] > Lre).mean(), opus_fpr_Lreal=(fo[yo == 0] > Lre).mean(),
                 real_fpr1821_Lcv=(fin[pre] > Lcv).mean(), limiar_opus=Lop, limiar_real=Lre,
                 trad_auc=roc_auc_score(df.y[st], smt[st]) if st.any() else np.nan,
                 trad_rec_Lcv=(smt[st & (df.y == 1).values] > Lcv).mean() if st.any() else np.nan,
                 trad_fpr_Lcv=(smt[st & (df.y == 0).values] > Lcv).mean() if st.any() else np.nan, **info)
        for a in range(2018, 2027):
            m = re_ & (df.ano == a).values
            r[f"real{a}_Lreal"] = (fin[m] > Lre).mean()
            anos.append(dict(variante=var, seed=s, idioma=lang, ano=a, n=int(m.sum()),
                             sinal_Lcv=(fin[m] > Lcv).mean(), sinal_Lreal=(fin[m] > Lre).mean()))
        rows.append(r)
M = pd.DataFrame(rows).sort_values(["variante", "idioma", "seed"])
M.to_csv(V / "xlmr_sementes_metricas.csv", index=False)
A = pd.DataFrame(anos); A.to_csv(V / "xlmr_sementes_real_ano.csv", index=False)
num = [c for c in M.columns if M[c].dtype.kind == "f" and c not in ("seed",)]
G = M[M.variante != "orig"].groupby(["variante", "idioma"])
Rz = G[num].agg(["mean", "std"]); Rz.insert(0, ("n_sementes", ""), G.size())
Rz.columns = ["_".join(c).strip("_") for c in Rz.columns]
Rz.round(4).to_csv(V / "xlmr_sementes_resumo.csv")
pd.set_option("display.width", 250)
cols = ["variante", "seed", "idioma", "cv_auc", "cv_rec5", "auc_fold_min", "opus_auc", "opus_rec_Lopus", "opus_rec_Lcv", "opus_fpr_Lcv",
        "opus_rec_Lreal", "trad_auc", "trad_rec_Lcv", "real_fpr1821_Lcv", "real2024_Lreal", "real2025_Lreal", "real2026_Lreal"]
print(M[[c for c in cols if c in M]].round(3).to_string(index=False))
key = ["cv_auc", "cv_rec5", "opus_auc", "opus_rec_Lopus", "opus_rec_Lreal", "opus_rec_Lcv", "trad_auc", "trad_rec_Lcv",
       "real_fpr1821_Lcv", "real2023_Lreal", "real2024_Lreal", "real2025_Lreal", "real2026_Lreal"]
print("\nmédia ± desvio:")
for (v, l), g in G:
    print(v, l, f"n={len(g)}", " | ".join(f"{k} {g[k].mean():.3f}±{g[k].std():.3f}" for k in key))
