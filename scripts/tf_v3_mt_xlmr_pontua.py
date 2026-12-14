"""Trabalho final v3 -- A2: pontua com um XLM-R salvo os originais e as traduções automáticas (roda no desktop).

Entrada: data/v3_mt_traducoes.csv.gz (tf_v3_traduzir_mt.py) e um diretório de modelo (save_pretrained).
Escore = margem de logit l1-l0 em fp32 (mesma escala de tf_v3_xlmr_sementes.py).
Saída: data/v3/mt_xlmr_<nome>.csv.gz (doc_id, sistema, idioma_orig, idioma_trad, xlmr_orig, xlmr_trad)
Uso:   python scripts/tf_v3_mt_xlmr_pontua.py modelos/xlmr_v3_fix_s44 [--nome fix_s44]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def margem(model, tok, textos, dev):
    m = np.zeros(len(textos)); ordem = np.argsort([len(t) for t in textos])
    with torch.no_grad():
        for i in range(0, len(textos), 64):
            o = ordem[i:i + 64]
            enc = tok([textos[j] for j in o], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
            lg = model(**enc).logits.float(); m[o] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
    return m


ap = argparse.ArgumentParser(); ap.add_argument("modelo"); ap.add_argument("--nome", default=None)
a = ap.parse_args()
P = ROOT / a.modelo; nome = a.nome or P.name
dev = "cuda"
tok = AutoTokenizer.from_pretrained(P); model = AutoModelForSequenceClassification.from_pretrained(P).to(dev).eval()
T = pd.read_csv(ROOT / "data" / "v3_mt_traducoes.csv.gz")
T["xlmr_orig"] = margem(model, tok, T.texto_orig.tolist(), dev)
T["xlmr_trad"] = margem(model, tok, T.texto_trad.fillna("").tolist(), dev)
(ROOT / "data" / "v3").mkdir(exist_ok=True)
T[["doc_id", "sistema", "idioma_orig", "idioma_trad", "xlmr_orig", "xlmr_trad"]].to_csv(
    ROOT / "data" / "v3" / f"mt_xlmr_{nome}.csv.gz", index=False, compression="gzip")
print(T.groupby(["sistema", "idioma_orig"])[["xlmr_orig", "xlmr_trad"]].median().round(3)); print("pronto")
