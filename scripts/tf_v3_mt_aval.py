"""Trabalho final v3 -- A2: tradução automática comum (sem LLM) faz texto humano ser sinalizado?

Entradas: data/processed/v3_mt_traducoes.csv.gz (tf_v3_traduzir_mt.py, desktop)
          resultados/trabalho_final/v3/mt_xlmr_<nome>.csv.gz (tf_v3_mt_xlmr_pontua.py, desktop)
          modelos/tfidf_{pt,en}.joblib; resultados/trabalho_final/v3/xlmr_sementes_metricas.csv (limiares do XLM-R)
Detectores, cada texto pontuado pelo detector do SEU idioma (tradução EN->PT vai para o detector PT):
  tfidf-w, tfidf-c : limiar Lcv (5% FPR na CV, o salvo no joblib) e Lreal (5% nos reais 2018-21, modelo final);
  xlmr             : idem, limiares do modelo escolhido (xlmr_sementes_metricas.csv);
  marcadores       : regra '>=1 dos marcadores' do idioma (a usada na comparação bilíngue).
Os originais são da mesma população usada para calibrar Lreal (reais 2018-21): ~5% por construção.
Saídas: resultados/trabalho_final/v3/mt_escores.csv.gz, mt_tabela.csv
Uso: python scripts/tf_v3_mt_aval.py --xlmr fix_s44
"""
import argparse, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]; V = R / "resultados/trabalho_final/v3"
sys.path.insert(0, str(R / "scripts"))
from tf_excesso_vocabulario import tokens  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--xlmr", required=True, help="ex.: fix_s44 (variante_semente)")
a = ap.parse_args()
var, s = a.xlmr.rsplit("_s", 1)
T = pd.read_csv(R / "data/processed/v3_mt_traducoes.csv.gz")
X = pd.read_csv(V / f"mt_xlmr_{a.xlmr}.csv.gz")
assert (X.doc_id.values == T.doc_id.values).all() and (X.sistema.values == T.sistema.values).all()
T["xlmr_orig"], T["xlmr_trad"] = X.xlmr_orig.values, X.xlmr_trad.values
Mx = pd.read_csv(V / "xlmr_sementes_metricas.csv")
Mx = Mx[(Mx.variante == var) & (Mx.seed == int(s))].set_index("idioma")
S = pd.read_csv(R / "data/processed/detector_scores.csv.gz")
marc = pd.read_csv(R / "resultados/trabalho_final/marcadores.csv"); MK = {l: set(marc[l].dropna()) for l in ("en", "pt")}

TF = {l: joblib.load(R / "modelos" / f"tfidf_{l}.joblib") for l in ("pt", "en")}
lim = {}
for l in ("pt", "en"):
    pre = S[(S.papel == "real") & (S.idioma == l) & (S.ano <= 2021)]
    for k in ("tfidf-w", "tfidf-c"):
        lim[(k, l, "Lcv")] = TF[l]["limiar"][k]; lim[(k, l, "Lreal")] = np.quantile(pre[f"fin_{k}"], .95)
    lim[("xlmr", l, "Lcv")] = Mx.loc[l, "limiar_cv"]; lim[("xlmr", l, "Lreal")] = Mx.loc[l, "limiar_real"]


def tfidf(textos, l, k):
    v, m = TF[l][k]; return m.predict_proba(v.transform(textos))[:, 1]


# conferência: o joblib reproduz o fin_tfidf-w do detector_scores nos originais?
D = pd.read_csv(R / "data/processed/detector_textos.csv.gz")
chk = D.reset_index().merge(T.drop_duplicates("doc_id")[["doc_id", "idioma_orig"]], on="doc_id")
chk = chk[(chk.papel == "real") & (chk.idioma == chk.idioma_orig)].head(200)
for l, g in chk.groupby("idioma"):
    print(l, "max |joblib - fin_tfidf-w| =", np.abs(tfidf(g.texto.tolist(), l, "tfidf-w") - S.loc[g["index"], "fin_tfidf-w"].values).max().round(6))

for k in ("tfidf-w", "tfidf-c"):
    T[f"{k}_orig"] = np.nan; T[f"{k}_trad"] = np.nan
    for l in ("pt", "en"):
        m = T.idioma_orig == l; T.loc[m, f"{k}_orig"] = tfidf(T.texto_orig[m].tolist(), l, k)
        m = T.idioma_trad == l; T.loc[m, f"{k}_trad"] = tfidf(T.texto_trad[m].fillna("").tolist(), l, k)
T["marcadores_orig"] = [float(bool(tokens(t) & MK[l])) for t, l in zip(T.texto_orig, T.idioma_orig)]
T["marcadores_trad"] = [float(bool(tokens(t) & MK[l])) for t, l in zip(T.texto_trad.fillna(""), T.idioma_trad)]
T.drop(columns=["texto_orig", "texto_trad"]).to_csv(V / "mt_escores.csv.gz", index=False, compression="gzip")

rng = np.random.default_rng(0)
rows = []
for (sis, lo, lt), g in T.groupby(["sistema", "idioma_orig", "idioma_trad"]):
    for det in ("tfidf-w", "tfidf-c", "xlmr", "marcadores"):
        for L in (("Lcv", "Lreal") if det != "marcadores" else ("regra",)):
            if det == "marcadores":
                fo, ft = g.marcadores_orig.values > .5, g.marcadores_trad.values > .5
            else:
                fo = g[f"{det}_orig"].values > lim[(det, lo, L)]; ft = g[f"{det}_trad"].values > lim[(det, lt, L)]
            b = rng.integers(0, len(g), (2000, len(g)))
            rows.append(dict(idioma_origem=lo, direcao=f"{lo}->{lt}", sistema_mt=sis, detector=det, limiar=L, n=len(g),
                             sinal_original=fo.mean(), sinal_traduzido=ft.mean(),
                             trad_ic95_inf=np.percentile(ft[b].mean(1), 2.5), trad_ic95_sup=np.percentile(ft[b].mean(1), 97.5),
                             diferenca=ft.mean() - fo.mean(), so_traduzido=(ft & ~fo).mean(), so_original=(fo & ~ft).mean()))
Tb = pd.DataFrame(rows); Tb.to_csv(V / "mt_tabela.csv", index=False)
pd.set_option("display.width", 220)
print(Tb.round(3).to_string(index=False))
