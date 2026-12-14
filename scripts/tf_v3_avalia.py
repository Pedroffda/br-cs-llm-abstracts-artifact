"""Trabalho final v3 -- transferência do detector TF-IDF entre geradores (Claude -> GPT, Gemini, Qwen).

Parte 1 (modelos salvos, treinados só com Haiku/Sonnet: modelos/tfidf_{pt,en}.joblib):
  positivos = textos de cada gerador (opus, gpt, gpt4o, gemini, qwen); negativos = os 150 humanos inéditos por
  idioma do conjunto Opus (os mesmos do teste Opus original). Métricas: AUC, revocação e FPR no limiar salvo
  (5% de FPR na CV do treino) e TPR@5%FPR (ponto da curva ROC com FPR = 5% nesses negativos).
  Detalhe por modo. Ressalva: formal/traduzir usam documentos do treino (o humano pareado de "formal" e as
  reescritas Haiku/Sonnet do mesmo documento estão no treino) -- a comparação limpa é polir/reescrever.

Parte 2 (re-treino, deixa-um-gerador-de-fora, folds por documento):
  Documentos D = os 300 por idioma reescritos pelos novos geradores, em 5 folds (KFold por doc_id).
  Em cada fold, nada do documento de teste entra no treino (nem humano, nem reescrita de nenhum gerador).
  Braços de treino (TF-IDF palavras e caracteres, mesma configuração do tf_detector.py):
    claude        : Haiku/Sonnet (treino) + Opus + humanos            [Opus sai quando ele é o testado]
    claude+outros : claude + todos os outros geradores novos, MENOS a família testada (gpt e gpt4o são uma família)
    todos         : claude + todos os geradores novos, inclusive o testado (teto: gerador visto, docs disjuntos)
  Teste: textos do gerador G nos docs do fold + humanos desses docs (Opus-humanos e humanos pareados de "formal").
  Métricas agregadas nos 5 folds: AUC e TPR@5%FPR.

Textos `corrompido` (artefato do gpt-5.4-mini em PT) ficam fora de tudo; na Parte 1 aparecem à parte como
"gpt+corrompidos" (só os corrompidos), para medir o quanto o artefato facilita a detecção.
Geradores: opus (Claude), gpt54 = gpt-5.4, gpt = gpt-5.4-mini, gpt4o = gpt-4o-mini, gemini, qwen.

Saídas: resultados/trabalho_final/v3/transfer_joblib.csv, transfer_joblib_modo.csv, logo.csv, logo_modo.csv, log_avalia.txt
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tf_detector import TOK  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "resultados" / "trabalho_final" / "v3"
OUT.mkdir(parents=True, exist_ok=True)
GERS = ["opus", "gpt54", "gpt", "gpt4o", "gemini", "qwen", "gpt+corrompidos"]
FAMILIA = {"opus": "claude", "gpt54": "openai", "gpt": "openai", "gpt4o": "openai", "gemini": "google", "qwen": "qwen",
           "gpt+corrompidos": "openai"}
SEED = 42
log = open(OUT / "log_avalia.txt", "w", encoding="utf-8")


def p(*a):
    print(*a, flush=True); print(*a, file=log, flush=True)


def tpr_at(y, s, fpr_alvo=0.05):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_alvo, fpr, tpr))


def met(y, s, lim=None):
    r = dict(n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()), auc=roc_auc_score(y, s), tpr_fpr5=tpr_at(y, s))
    if lim is not None:
        r.update(rev_limiar=float((s[y == 1] > lim).mean()), fpr_limiar=float((s[y == 0] > lim).mean()))
    return r


def parte1(df):
    res, res_m = [], []
    for lang in ("pt", "en"):
        M = joblib.load(ROOT / "modelos" / f"tfidf_{lang}.joblib")
        neg = df[(df.idioma == lang) & (df.papel == "opus") & (df.y == 0)]
        for ger in GERS:
            pos = df[(df.idioma == lang) & (df.y == 1) & (df.gerador == ger) & df.papel.isin(["opus", "outros"])]
            if pos.empty:
                continue
            d = pd.concat([pos, neg])
            sc = {}
            for k in ("tfidf-w", "tfidf-c"):
                v, m = M[k]
                sc[k] = m.predict_proba(v.transform(d.texto))[:, 1]
                res.append(dict(idioma=lang, gerador=ger, detector=k, **met(d.y.values, sc[k], M["limiar"][k])))
            sc["media"] = (sc["tfidf-w"] + sc["tfidf-c"]) / 2
            res.append(dict(idioma=lang, gerador=ger, detector="media", **met(d.y.values, sc["media"])))
            for modo in pos.modo.unique():
                mk = ((d.y == 0) | (d.modo == modo)).values
                for k in ("tfidf-w", "tfidf-c"):
                    res_m.append(dict(idioma=lang, gerador=ger, modo=modo, detector=k,
                                      **met(d.y.values[mk], sc[k][mk], M["limiar"][k])))
    r, rm = pd.DataFrame(res), pd.DataFrame(res_m)
    r.to_csv(OUT / "transfer_joblib.csv", index=False); rm.to_csv(OUT / "transfer_joblib_modo.csv", index=False)
    p("\n=== Parte 1: detectores salvos (treino só Haiku/Sonnet) ===")
    p(r.pivot_table(index="gerador", columns=["idioma", "detector"], values="auc").round(3).reindex(GERS).to_string())
    p("\nTPR@5%FPR:")
    p(r.pivot_table(index="gerador", columns=["idioma", "detector"], values="tpr_fpr5").round(3).reindex(GERS).to_string())
    p("\nRevocação no limiar salvo (FPR nos humanos inéditos em fpr_limiar):")
    p(r[r.detector != "media"].pivot_table(index="gerador", columns=["idioma", "detector"],
                                            values=["rev_limiar", "fpr_limiar"]).round(3).reindex(GERS).to_string())
    p("\nAUC por modo (tfidf-c):")
    p(rm[rm.detector == "tfidf-c"].pivot_table(index="gerador", columns=["idioma", "modo"], values="auc").round(3).to_string())
    p("\nTPR@5%FPR por modo (tfidf-c):")
    p(rm[rm.detector == "tfidf-c"].pivot_table(index="gerador", columns=["idioma", "modo"], values="tpr_fpr5").round(3).to_string())


def ajusta_pontua(nome, tr_txt, tr_y, te_txt):
    if nome == "tfidf-w":
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000, token_pattern=TOK.pattern)
    else:
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=300000)
    m = LogisticRegression(C=10, max_iter=2000).fit(v.fit_transform(tr_txt), tr_y)
    return m.predict_proba(v.transform(te_txt))[:, 1]


def parte2(df):
    tarefas, meta = [], []
    for lang in ("pt", "en"):
        dl = df[df.idioma == lang].reset_index(drop=True)
        novos = dl[dl.papel == "outros"]
        docs = np.array(sorted(novos.doc_id.unique()))
        kf = KFold(5, shuffle=True, random_state=SEED)
        for k, (_, te_i) in enumerate(kf.split(docs)):
            T = set(docs[te_i])
            fora = ~dl.doc_id.isin(T)
            base = dl[fora & (dl.papel == "treino")]
            op_h = dl[fora & (dl.papel == "opus") & (dl.y == 0)]
            op_p = dl[fora & (dl.papel == "opus") & (dl.y == 1)]
            nv = dl[fora & (dl.papel == "outros")]
            # teste: humanos dos docs do fold + textos de cada gerador nesses docs
            neg_te = dl[dl.doc_id.isin(T) & (dl.y == 0) & dl.papel.isin(["opus", "treino"])]
            pos_te = dl[dl.doc_id.isin(T) & (dl.y == 1) & (((dl.papel == "opus")) | (dl.papel == "outros"))]
            te = pd.concat([neg_te, pos_te])
            bracos = {"claude": pd.concat([base, op_h, op_p]),
                      "claude-sem-opus": pd.concat([base, op_h]),
                      "todos": pd.concat([base, op_h, op_p, nv])}
            for fam in sorted(set(FAMILIA.values())):
                inc_op = fam != "claude"
                bracos[f"claude+outros-sem-{fam}"] = pd.concat([base, op_h] + ([op_p] if inc_op else [])
                                                               + [nv[nv.gerador.map(FAMILIA) != fam]])
            for b, tr in bracos.items():
                for nome in ("tfidf-w", "tfidf-c"):
                    tarefas.append(delayed(ajusta_pontua)(nome, tr.texto.values, tr.y.values, te.texto.values))
                    meta.append((lang, k, b, nome, te))
    p(f"\n=== Parte 2: {len(tarefas)} ajustes ===")
    scores = Parallel(n_jobs=6, verbose=5)(tarefas)
    linhas = []
    for (lang, k, b, nome, te), s in zip(meta, scores):
        t = te[["doc_id", "y", "gerador", "modo", "papel"]].assign(idioma=lang, fold=k, braco=b, detector=nome, score=s)
        linhas.append(t)
    S = pd.concat(linhas, ignore_index=True)
    S.to_csv(OUT / "logo_scores.csv.gz", index=False, compression="gzip")
    res, res_m = [], []
    for lang in ("pt", "en"):
        for ger in GERS:
            fam = FAMILIA[ger]
            esc = {"claude": "claude-sem-opus" if ger == "opus" else "claude",
                   "claude+outros": f"claude+outros-sem-{fam}", "todos": "todos"}
            for rot, b in esc.items():
                for nome in ("tfidf-w", "tfidf-c", "media"):
                    q = S[(S.idioma == lang) & (S.braco == b)]
                    if nome == "media":
                        q = q.groupby(["doc_id", "y", "gerador", "modo", "papel", "fold"], dropna=False, as_index=False).score.mean()
                    else:
                        q = q[q.detector == nome]
                    d = q[(q.y == 0) | (q.gerador == ger)]
                    if (d.y == 1).sum() == 0:
                        continue
                    res.append(dict(idioma=lang, gerador=ger, treino=rot, detector=nome, **met(d.y.values, d.score.values)))
                    if nome == "tfidf-c":
                        for modo in d[d.y == 1].modo.unique():
                            dm = d[(d.y == 0) | (d.modo == modo)]
                            res_m.append(dict(idioma=lang, gerador=ger, treino=rot, modo=modo, **met(dm.y.values, dm.score.values)))
    r, rm = pd.DataFrame(res), pd.DataFrame(res_m)
    r.to_csv(OUT / "logo.csv", index=False); rm.to_csv(OUT / "logo_modo.csv", index=False)
    for v in ("auc", "tpr_fpr5"):
        p(f"\n{v} (re-treino, docs de teste fora do treino):")
        p(r.pivot_table(index=["detector", "gerador"], columns=["idioma", "treino"], values=v).round(3).to_string())
    p("\nTPR@5%FPR por modo (tfidf-c):")
    p(rm.pivot_table(index=["gerador", "treino"], columns=["idioma", "modo"], values="tpr_fpr5").round(3).to_string())


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "detector_textos_v3.csv.gz", low_memory=False)
    df = df[df.papel != "real"]
    df["corrompido"] = df.corrompido.fillna(False).astype(bool)
    corr = df[df.corrompido].assign(gerador="gpt+corrompidos")   # só para o achado do artefato (Parte 1)
    df = df[~df.corrompido]
    p(df[df.y == 1].groupby(["idioma", "papel", "gerador"]).size().unstack(0).to_string())
    if "--so-parte2" not in sys.argv:
        parte1(pd.concat([df, corr]))
    if "--so-parte1" not in sys.argv:
        parte2(df)


if __name__ == "__main__":
    main()
