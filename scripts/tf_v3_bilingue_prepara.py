"""Trabalho final v3 -- Prepara os textos bilíngues (SOL) e os textos v3 ('outros') para pontuação no XLM-R.

Entradas:
  - data/processed/corpus_resumos.csv.gz (17.685 artigos bilíngues do SOL com resumo PT e EN)
  - data/processed/detector_textos_v3.csv.gz (3.000 textos papel=='outros' dos 5 geradores v3)
Saídas (novas, sem alterar arquivos existentes):
  - data/processed/v3_bilingues_textos.csv.gz (35.370 linhas: doc_id, idioma, ano, evento_ou_veiculo, texto)
  - data/processed/v3_outros_textos.csv.gz (3.000 linhas: linha_v3, doc_id, idioma, gerador, modo, fonte_par, corrompido, texto)
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    c = pd.read_csv(
        ROOT / "data/processed/corpus_resumos.csv.gz",
        usecols=["doc_id", "fonte", "ano", "idioma", "resumo", "bilingue", "evento_ou_veiculo"],
    )
    b = c[c.bilingue & (c.fonte == "sol")].copy()
    w = b.pivot(index="doc_id", columns="idioma", values="resumo").dropna()
    valid_ids = set(w.index)
    b = b[b.doc_id.isin(valid_ids)].sort_values(["ano", "doc_id", "idioma"]).reset_index(drop=True)
    b = b.rename(columns={"resumo": "texto"})[
        ["doc_id", "idioma", "ano", "evento_ou_veiculo", "texto"]
    ]
    assert len(b) == 2 * len(w), f"Esperava {2*len(w)}, obtive {len(b)}"
    out_bil = ROOT / "data/processed/v3_bilingues_textos.csv.gz"
    b.to_csv(out_bil, index=False, compression="gzip")
    print(f"Salvo {out_bil}: {len(b)} linhas ({len(w)} artigos pareados)")

    v3 = pd.read_csv(ROOT / "data/processed/detector_textos_v3.csv.gz")
    v3["linha_v3"] = v3.index
    outros = v3[v3.papel == "outros"][
        ["linha_v3", "doc_id", "idioma", "gerador", "modo", "fonte_par", "corrompido", "texto"]
    ].reset_index(drop=True)
    out_v3 = ROOT / "data/processed/v3_outros_textos.csv.gz"
    outros.to_csv(out_v3, index=False, compression="gzip")
    print(f"Salvo {out_v3}: {len(outros)} linhas")


if __name__ == "__main__":
    main()
