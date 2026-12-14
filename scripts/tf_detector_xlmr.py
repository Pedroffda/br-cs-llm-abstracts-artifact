"""Trabalho final -- Detector v2, passo 4 (GPU): ajuste fino do XLM-RoBERTa para detectar texto de LLM.

Roda no desktop (RTX 5060). Usa EXATAMENTE as mesmas partições do tf_detector.py:
  * CV 5-fold agrupada por documento, por idioma (mesma semente) -> escores fora-da-amostra de todo o treino
  * deixa-o-modo-"traduzir"-de-fora (o ponto fraco do TF-IDF)
  * modelo final (todo o treino) pontua Opus (gerador inédito) e os resumos reais
Um único modelo multilíngue é treinado com PT+EN juntos em cada rodada.

Saída: xlmr_scores.csv.gz  (linha_original, cv_xlmr, fin_xlmr, sm_traduzir_xlmr)
Uso:   python scripts/tf_detector_xlmr.py [--modelo xlm-roberta-base] [--epocas 3] [--teste]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
SEED, MAXLEN, BS, LR = 42, 256, 16, 2e-5
TRAIN_SEED = 42
dev = "cuda"


def treina_e_pontua(nome, tok, textos, y, tr_idx, pred_sets, epocas, tag):
    """Treina em textos[tr_idx]; devolve uma lista de arrays de prob. para cada índice em pred_sets."""
    torch.manual_seed(TRAIN_SEED)
    model = AutoModelForSequenceClassification.from_pretrained(nome, num_labels=2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    passos = epocas * int(np.ceil(len(tr_idx) / BS))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * passos), passos)
    rng = np.random.default_rng(TRAIN_SEED)
    model.train()
    t0 = time.time(); k = 0
    for ep in range(epocas):
        ordem = rng.permutation(tr_idx)
        for i in range(0, len(ordem), BS):
            b = ordem[i:i + BS]
            enc = tok([textos[j] for j in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc, labels=torch.tensor(y[b], device=dev))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            k += 1
            if k % 100 == 0:
                print(f"  [{tag}] ép {ep + 1}/{epocas} passo {k}/{passos} loss {out.loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    res = []
    with torch.no_grad():
        for idx in pred_sets:
            p = np.zeros(len(idx))
            ordem = np.argsort([len(textos[j]) for j in idx])      # lotes de tamanho parecido
            for i in range(0, len(idx), 64):
                o = ordem[i:i + 64]
                enc = tok([textos[idx[j]] for j in o], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**enc).logits.float()
                p[o] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
            res.append(p)
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="xlm-roberta-base")
    ap.add_argument("--epocas", type=int, default=3)
    ap.add_argument("--so-fold", type=int, default=0, help="repete só este fold (1-5)")
    ap.add_argument("--seed", type=int, default=42, help="semente do TREINO (partições seguem fixas)")
    ap.add_argument("--teste", action="store_true", help="roda só 1 fold com poucos dados, para medir tempo")
    a = ap.parse_args()

    global TRAIN_SEED
    TRAIN_SEED = a.seed
    df = pd.read_csv(ROOT / "data" / "detector_textos.csv.gz")
    textos = df.texto.tolist(); y = df.y.values.astype(int)
    tok = AutoTokenizer.from_pretrained(a.modelo)

    # partições idênticas às do tf_detector.py (por idioma, sobre as linhas de treino em ordem)
    treino = np.flatnonzero((df.papel == "treino").values)
    folds = np.full(len(df), -1)
    for lang in ("en", "pt"):
        T = np.flatnonzero(((df.papel == "treino") & (df.idioma == lang)).values)
        dt = df.iloc[T].reset_index(drop=True)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        for k, (_, te) in enumerate(cv.split(dt.texto, dt.y, dt.doc_id)):
            folds[T[te]] = k
    outs = pd.DataFrame({"linha": np.arange(len(df)), "cv_xlmr": np.nan, "fin_xlmr": np.nan, "sm_traduzir_xlmr": np.nan})
    alvo = outs.linha.values

    def salva():
        if a.so_fold: return
        outs.to_csv(ROOT / "data" / "xlmr_scores.csv.gz", index=False, compression="gzip")

    nfold = 1 if a.teste else 5
    for k in ([a.so_fold - 1] if a.so_fold else range(nfold)):
        te = treino[folds[treino] == k]; tr = treino[folds[treino] != k]
        if a.teste:
            tr = np.random.default_rng(0).choice(tr, 800, replace=False); te = np.random.default_rng(1).choice(te, 300, replace=False)
        p, = treina_e_pontua(a.modelo, tok, textos, y, tr, [te], a.epocas, f"fold{k + 1}")
        outs.loc[te, "cv_xlmr"] = p
        print(f"fold {k + 1}: acc {((p > .5) == y[te]).mean():.3f}", flush=True)
        salva()
    if a.teste:
        return
    if a.so_fold:
        outs.to_csv(ROOT / "data" / f"xlmr_fold{a.so_fold}_s{a.seed}.csv.gz", index=False, compression="gzip")
        print("pronto", flush=True); return

    # deixa-o-modo-traduzir-de-fora
    d = df
    te = np.flatnonzero(((d.papel == "treino") & ((d.modo == "traduzir") | (d.modo == "humano"))).values)
    tr = np.setdiff1d(treino, te)
    p, = treina_e_pontua(a.modelo, tok, textos, y, tr, [te], a.epocas, "sem-traduzir")
    outs.loc[te, "sm_traduzir_xlmr"] = p
    salva()

    # modelo final: todo o treino -> opus + real
    alvo_idx = np.flatnonzero(df.papel.isin(["opus", "real"]).values)
    p, = treina_e_pontua(a.modelo, tok, textos, y, treino, [alvo_idx], a.epocas, "final")
    outs.loc[alvo_idx, "fin_xlmr"] = p
    salva()
    print("pronto", flush=True)


if __name__ == "__main__":
    main()
