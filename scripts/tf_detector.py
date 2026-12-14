"""Trabalho final -- Detector v2, passo 2: treina e avalia detectores de texto gerado por LLM.

Modelos (por idioma):
  regra     : "tem >= 1 dos 20 marcadores" (método de excesso de vocabulário)
  bow-rf    : bolsa de palavras binária + Random Forest (o detector da v1)
  tfidf-w   : TF-IDF de palavras (1-2 gramas) + regressão logística
  tfidf-c   : TF-IDF de caracteres (3-5) + regressão logística
  estilo    : 18 medidas de estilometria + gradient boosting
  emb       : embeddings multilíngues + regressão logística
  conjunto  : média das probabilidades de tfidf-w, tfidf-c, estilo e emb

Validação (tudo fora da amostra; folds agrupados por documento):
  1. CV 5-fold nos textos de Haiku/Sonnet  -> acurácia, precisão, revocação, F1, AUC, Brier, matriz de confusão
  2. Deixa-um-modo-de-fora (polir/reescrever/formal/traduzir): treina nos outros e testa no excluído
  3. Teste no OPUS (gerador nunca visto no treino)
Limiar de decisão: o que dá 5% de falso positivo nos humanos fora-da-amostra do treino.

Saídas: resultados/trabalho_final/detector_*.csv, log_detector.txt e data/processed/detector_scores.csv.gz
"""

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "resultados" / "trabalho_final"
PROC = ROOT / "data" / "processed"
SEED, FPR_ALVO = 42, 0.05
TOK = re.compile(r"[a-zà-öø-ÿ]+(?:-[a-zà-öø-ÿ]+)*")
SENT = re.compile(r"(?<=[.!?])\s+")


# ───────────────────────── features ─────────────────────────
def estilo(textos) -> np.ndarray:
    F = []
    for t in textos:
        pal = TOK.findall(t.lower()); n = max(len(pal), 1)
        fr = [s for s in SENT.split(t) if s.strip()]; ls = np.array([len(s.split()) for s in fr] or [0])
        cont = pd.Series(pal).value_counts()
        c = max(len(t), 1)
        F.append([n, np.mean([len(p) for p in pal]) if pal else 0, len(fr), ls.mean(), ls.std(), len(cont) / n,
                  (cont == 1).sum() / n, np.mean([len(p) >= 9 for p in pal]) if pal else 0,
                  t.count(",") / n, t.count(";") / n, t.count(":") / n, (t.count("(") + t.count(")")) / n,
                  sum(ch.isdigit() for ch in t) / c, sum(ch.isupper() for ch in t) / c, t.count("-") / n,
                  (t.count("—") + t.count("–")) / n, t.count('"') / n, t.count("%") / n])
    return np.array(F, dtype=float)


def pontua(nome, tr, te, d, M, emb):
    """Treina em d.iloc[tr] e devolve escores (prob. de ser LLM) para d.iloc[te]."""
    ytr = d.y.values[tr]
    if nome == "regra":
        return np.array([float(bool(set(TOK.findall(t.lower())) & M)) for t in d.texto.values[te]])
    if nome == "bow-rf":
        v = CountVectorizer(binary=True, min_df=5, token_pattern=TOK.pattern)
        m = RandomForestClassifier(300, min_samples_leaf=2, n_jobs=8, random_state=SEED).fit(v.fit_transform(d.texto.values[tr]), ytr)
        return m.predict_proba(v.transform(d.texto.values[te]))[:, 1]
    if nome == "tfidf-w":
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200000, token_pattern=TOK.pattern)
        m = LogisticRegression(C=10, max_iter=2000).fit(v.fit_transform(d.texto.values[tr]), ytr)
        return m.predict_proba(v.transform(d.texto.values[te]))[:, 1]
    if nome == "tfidf-c":
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=300000)
        m = LogisticRegression(C=10, max_iter=2000).fit(v.fit_transform(d.texto.values[tr]), ytr)
        return m.predict_proba(v.transform(d.texto.values[te]))[:, 1]
    if nome == "estilo":
        X = estilo(d.texto.values) if not hasattr(pontua, "_E") or pontua._E[0] is not d else pontua._E[1]
        pontua._E = (d, X)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED).fit(X[tr], ytr)
        return m.predict_proba(X[te])[:, 1]
    if nome == "emb":
        m = LogisticRegression(C=2, max_iter=3000).fit(emb[tr], ytr)
        return m.predict_proba(emb[te])[:, 1]
    raise ValueError(nome)


MODELOS = ["regra", "bow-rf", "tfidf-w", "tfidf-c", "estilo", "emb"]


def metricas(y, s, lim):
    p = (s > lim).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(n=len(y), acuracia=accuracy_score(y, p), precisao=precision_score(y, p, zero_division=0),
                revocacao=recall_score(y, p), f1=f1_score(y, p), auc=roc_auc_score(y, s), brier=brier_score_loss(y, np.clip(s, 0, 1)),
                fpr=fp / max(fp + tn, 1), tp=tp, fp=fp, fn=fn, tn=tn)


def main() -> None:
    sem_emb = "--sem-emb" in sys.argv
    df = pd.read_csv(PROC / "detector_textos.csv.gz")
    E = np.load(PROC / "detector_emb.npy") if not sem_emb else np.zeros((len(df), 2), dtype=np.float32)
    marc = pd.read_csv(OUT / "marcadores.csv")
    modelos = [m for m in MODELOS if not (sem_emb and m == "emb")]
    res, conf, scores = [], [], []
    log = open(OUT / "log_detector.txt", "w", encoding="utf-8")

    def p(*a):
        print(*a, flush=True); print(*a, file=log, flush=True)

    for lang in ("en", "pt"):
        M = set(marc[lang].dropna())
        idx = np.flatnonzero((df.idioma == lang).values)
        d = df.iloc[idx].reset_index(drop=True); emb = E[idx]
        tr_mask = (d.papel == "treino").values
        op_mask = (d.papel == "opus").values
        re_mask = (d.papel == "real").values
        d["sc_cv"] = np.nan
        p(f"\n===== {lang}: treino {tr_mask.sum()} (LLM {int((d.y[tr_mask] == 1).sum())}) | opus {op_mask.sum()} | real {re_mask.sum()}")

        T = np.flatnonzero(tr_mask)
        dt = d.iloc[T].reset_index(drop=True); embt = emb[T]
        # ── 1. CV agrupada ──
        oof = {m: np.zeros(len(dt)) for m in modelos}
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        for k, (tr, te) in enumerate(cv.split(dt.texto, dt.y, dt.doc_id)):
            for m in modelos:
                oof[m][te] = pontua(m, tr, te, dt, M, embt)
            p(f"  fold {k + 1}/5 ok")
        oof["conjunto"] = np.mean([oof[m] for m in ("tfidf-w", "tfidf-c", "estilo", "emb") if m in oof], axis=0)
        y = dt.y.values; lim = {}
        for m, s in oof.items():
            lim[m] = 0.5 if m == "regra" else np.quantile(s[y == 0], 1 - FPR_ALVO)
            if m == "regra":
                lim[m] = 0.5
            res.append(dict(idioma=lang, teste="cv", modelo=m, limiar=lim[m], **metricas(y, s, lim[m])))
        p(pd.DataFrame([r for r in res if r["idioma"] == lang and r["teste"] == "cv"])
          [["modelo", "acuracia", "precisao", "revocacao", "f1", "auc", "fpr"]].round(3).to_string(index=False))

        # ── 2. deixa-um-modo-de-fora ──
        for modo in ("polir", "reescrever", "formal", "traduzir"):
            te = np.flatnonzero(((dt.modo == modo) | ((modo == "traduzir") & (dt.modo == "humano"))).values)
            tr = np.setdiff1d(np.arange(len(dt)), te)
            # remove do treino os documentos do modo excluído (negativos pareados) -> sem vazamento
            if len(te) < 50 or dt.y.values[te].min() == dt.y.values[te].max():
                continue
            ssc = {m: pontua(m, tr, te, dt, M, embt) for m in modelos}
            ssc["conjunto"] = np.mean([ssc[m] for m in ("tfidf-w", "tfidf-c", "estilo", "emb") if m in ssc], axis=0)
            for m, s in ssc.items():
                res.append(dict(idioma=lang, teste=f"sem-modo:{modo}", modelo=m, limiar=lim[m], **metricas(dt.y.values[te], s, lim[m])))
        # ── 3. Opus (gerador inédito); modelo final treinado em todo o treino ──
        O = np.flatnonzero(op_mask)
        # treina com TODO o treino e pontua opus + real
        d_all = pd.concat([dt, d.iloc[O], d.iloc[np.flatnonzero(re_mask)]], ignore_index=True)
        emb_all = np.vstack([embt, emb[O], emb[np.flatnonzero(re_mask)]])
        tr = np.arange(len(dt)); to = np.arange(len(dt), len(dt) + len(O)); tre = np.arange(len(dt) + len(O), len(d_all))
        fin = {}
        for m in modelos:
            fin[m] = pontua(m, tr, np.concatenate([to, tre]), d_all, M, emb_all)
        fin["conjunto"] = np.mean([fin[m] for m in ("tfidf-w", "tfidf-c", "estilo", "emb") if m in fin], axis=0)
        for m, s in (fin.items() if len(to) else []):
            res.append(dict(idioma=lang, teste="opus", modelo=m, limiar=lim[m], **metricas(d_all.y.values[to], s[:len(to)], lim[m])))
        # ── guarda escores ──
        sc = pd.DataFrame({f"cv_{m}": pd.Series(oof[m], index=T) for m in oof}).reindex(range(len(d)))
        for m in fin:
            sc[f"fin_{m}"] = np.nan
            sc.loc[np.concatenate([O, np.flatnonzero(re_mask)]), f"fin_{m}"] = fin[m]
        sc.index = idx
        scores.append(sc)
        if len(to):
            p("\nOpus (gerador inédito):")
            p(pd.DataFrame([r for r in res if r["idioma"] == lang and r["teste"] == "opus"])
              [["modelo", "acuracia", "precisao", "revocacao", "f1", "auc", "fpr"]].round(3).to_string(index=False))
        p("\nDeixa-um-modo-de-fora (AUC / revocação):")
        sm = pd.DataFrame([r for r in res if r["idioma"] == lang and r["teste"].startswith("sem-modo")])
        p(sm.pivot(index="modelo", columns="teste", values="auc").round(3).to_string())
        p(sm.pivot(index="modelo", columns="teste", values="revocacao").round(3).to_string())

    pd.DataFrame(res).to_csv(OUT / "detector_metricas.csv", index=False)
    S = pd.concat(scores).sort_index()
    pd.concat([df[["doc_id", "y", "idioma", "modo", "gerador", "papel", "ano", "fonte"]], S], axis=1).to_csv(
        PROC / "detector_scores.csv.gz", index=False, compression="gzip")
    p("\nmétricas em", OUT / "detector_metricas.csv")


if __name__ == "__main__":
    main()
