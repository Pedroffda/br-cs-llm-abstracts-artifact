"""Trabalho final v3 -- Baselines públicos: prepara subset de textos para inferência na GPU.

Filtra data/processed/detector_textos_v3.csv.gz (ou detector_textos.csv.gz como fallback)
para os papéis avaliados pelos detectores zero-shot:
  - papel == 'opus'   (150 humanos + 150 Opus por idioma)
  - papel == 'outros' (geradores v3: gpt54, gpt, gpt4o, gemini, qwen; inclui corrompidos para relatório à parte)
  - papel == 'real'   (resumos reais 2018-2026, 800/ano/idioma; 2018-2021 calibra Lreal)

Preserva `row_idx` (índice original na tabela de entrada) para junção exata.
"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_DIR = ROOT / "resultados" / "trabalho_final" / "v3" / "baselines"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default=str(PROC / "detector_textos_v3.csv.gz"))
    ap.add_argument("--saida", default=str(OUT_DIR / "textos_eval.csv.gz"))
    args = ap.parse_args()

    ent = Path(args.entrada)
    if not ent.exists():
        ent = PROC / "detector_textos.csv.gz"
    df = pd.read_csv(ent, low_memory=False)
    df.insert(0, "row_idx", df.index)
    if "corrompido" not in df.columns:
        df["corrompido"] = False
    else:
        df["corrompido"] = df["corrompido"].fillna(False).astype(bool)

    sub = df[df.papel.isin(["opus", "outros", "real"])].copy()
    cols = ["row_idx", "doc_id", "idioma", "papel", "y", "gerador", "modo", "ano", "corrompido", "texto"]
    sub = sub[[c for c in cols if c in sub.columns]]

    out = Path(args.saida)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False, compression="gzip")

    print(f"Entrada: {ent} ({len(df)} linhas)")
    print(f"Saída:   {out} ({len(sub)} linhas)")
    print("Por papel e idioma:")
    print(sub.groupby(["papel", "idioma"]).size().unstack(fill_value=0).to_string())
    if (sub.papel == "outros").any():
        print("\nGeradores em 'outros' (total / corrompidos):")
        g = sub[sub.papel == "outros"].groupby(["gerador", "idioma"]).agg(
            n=("row_idx", "size"), corr=("corrompido", "sum")
        )
        print(g.to_string())


if __name__ == "__main__":
    main()
