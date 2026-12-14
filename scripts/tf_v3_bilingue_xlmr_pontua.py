"""Trabalho final v3 -- Pontua os textos bilíngues (SOL, 35.370 resumos) e os geradores v3 ('outros', 3.000 textos)
com as 5 sementes do XLM-R estabilizado (fix_s42..fix_s46) na GPU do desktop.

Entradas no desktop (<GPU_WORK_DIR>\\):
  - data/v3/v3_bilingues_textos.csv.gz
  - data/v3/v3_outros_textos.csv.gz
  - modelos_v3tmp/fix_s{42,43,44,46} e modelos/xlmr_v3_fix_s45
Saídas no desktop (<GPU_WORK_DIR>\\data\\v3\\):
  - bilingues_xlmr_fix_s{42..46}.csv.gz (checkpoint por semente)
  - outros_xlmr_fix_s{42..46}.csv.gz    (checkpoint por semente)
  - bilingues_xlmr_fix_todas.csv.gz     (consolidado com as 5 colunas xlmr_s42..xlmr_s46)
  - outros_xlmr_fix_todas.csv.gz        (consolidado com as 5 colunas xlmr_s42..xlmr_s46)

Escore: margem de logit (l1 - l0) em fp32, max_length=256, idêntico a tf_v3_xlmr_sementes.py e tf_v3_mt_xlmr_pontua.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

MODELOS = [
    (42, "modelos_v3tmp/fix_s42"),
    (43, "modelos_v3tmp/fix_s43"),
    (44, "modelos_v3tmp/fix_s44"),
    (45, "modelos/xlmr_v3_fix_s45"),
    (46, "modelos_v3tmp/fix_s46"),
]


def margem(model, tok, textos, dev, bs=64):
    m = np.zeros(len(textos), dtype=np.float32)
    ordem = np.argsort([len(t) for t in textos])
    with torch.no_grad():
        for i in range(0, len(textos), bs):
            o = ordem[i : i + bs]
            enc = tok(
                [textos[j] for j in o],
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            ).to(dev)
            lg = model(**enc).logits.float()
            m[o] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
    return m


def sanity_check(model, tok, dev):
    det_path = ROOT / "data/detector_textos.csv.gz"
    ref_path = ROOT / "data/v3/xlmr_fix_s45.csv.gz"
    if not (det_path.exists() and ref_path.exists()):
        print("Sanity check pulado (arquivos de referência ausentes)")
        return
    D = pd.read_csv(det_path)
    R = pd.read_csv(ref_path)
    idx = D.index[D.papel == "opus"][:64].tolist()
    pred = margem(model, tok, D.loc[idx, "texto"].tolist(), dev, bs=64)
    diff = float(np.abs(pred - R.loc[idx, "fin"].values).max())
    print(f"[sanity fix_s45 vs xlmr_fix_s45.csv.gz] max |diff| = {diff:.6f}")
    assert diff < 1e-3, f"Divergência inesperada no sanity check: {diff}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} | GPU: {torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'}")

    v3dir = ROOT / "data/v3"
    v3dir.mkdir(parents=True, exist_ok=True)
    bil = pd.read_csv(v3dir / "v3_bilingues_textos.csv.gz")
    out = pd.read_csv(v3dir / "v3_outros_textos.csv.gz")
    bil_textos = bil.texto.fillna("").tolist()
    out_textos = out.texto.fillna("").tolist()
    print(f"Carregados: bilíngues={len(bil_textos)}, outros_v3={len(out_textos)}")

    bil_res = bil[["doc_id", "idioma", "ano", "evento_ou_veiculo"]].copy()
    out_res = out[["linha_v3", "doc_id", "idioma", "gerador", "modo", "fonte_par", "corrompido"]].copy()

    t0_all = time.time()
    for seed, rel_path in MODELOS:
        if seed not in args.seeds:
            continue
        p_bil = v3dir / f"bilingues_xlmr_fix_s{seed}.csv.gz"
        p_out = v3dir / f"outros_xlmr_fix_s{seed}.csv.gz"
        if p_bil.exists() and p_out.exists():
            print(f"[seed {seed}] já existe checkpoint; carregando...")
            bil_res[f"xlmr_s{seed}"] = pd.read_csv(p_bil)[f"xlmr_s{seed}"].values
            out_res[f"xlmr_s{seed}"] = pd.read_csv(p_out)[f"xlmr_s{seed}"].values
            continue

        mdir = ROOT / rel_path
        t0 = time.time()
        print(f"[seed {seed}] carregando {mdir}...")
        tok = AutoTokenizer.from_pretrained(mdir)
        model = AutoModelForSequenceClassification.from_pretrained(mdir).to(dev).eval()
        if seed == 45:
            sanity_check(model, tok, dev)

        s_out = margem(model, tok, out_textos, dev, bs=args.bs)
        t1 = time.time()
        print(f"[seed {seed}] outros_v3 ({len(out_textos)}) concluído em {t1 - t0:.1f}s")

        s_bil = margem(model, tok, bil_textos, dev, bs=args.bs)
        t2 = time.time()
        print(f"[seed {seed}] bilíngues ({len(bil_textos)}) concluído em {t2 - t1:.1f}s (total {t2 - t0:.1f}s)")

        bil_s = bil[["doc_id", "idioma", "ano"]].copy()
        bil_s[f"xlmr_s{seed}"] = s_bil
        bil_s.to_csv(p_bil, index=False, compression="gzip")

        out_s = out[["linha_v3", "doc_id", "idioma", "gerador", "modo"]].copy()
        out_s[f"xlmr_s{seed}"] = s_out
        out_s.to_csv(p_out, index=False, compression="gzip")

        bil_res[f"xlmr_s{seed}"] = s_bil
        out_res[f"xlmr_s{seed}"] = s_out

        del model, tok
        if dev == "cuda":
            torch.cuda.empty_cache()

    bil_res.to_csv(v3dir / "bilingues_xlmr_fix_todas.csv.gz", index=False, compression="gzip")
    out_res.to_csv(v3dir / "outros_xlmr_fix_todas.csv.gz", index=False, compression="gzip")
    print(f"TUDO PRONTO em {(time.time() - t0_all) / 60:.2f} min")


if __name__ == "__main__":
    main()
