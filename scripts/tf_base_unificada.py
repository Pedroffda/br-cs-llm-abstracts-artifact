"""Trabalho final -- Une SOL e OpenAlex num corpus de resumos (1 linha por resumo).

Regras:
  * período 2015--2026; resumos com >= 30 palavras e idioma detectado (pt/en);
  * artigo presente nas duas bases (mesmo DOI): usa os textos do SOL (que tem os
    dois idiomas) e herda citações/subárea do OpenAlex;
  * OpenAlex: descarta tipos que não são publicações (dataset, etc.) e repositórios
    (Zenodo) para evitar duplicatas de depósitos.

Saída: data/processed/corpus_resumos.csv.gz
  colunas: doc_id, fonte, ano, idioma, resumo, n_palavras, evento_ou_veiculo,
           subarea, citacoes, doi, bilingue (artigo tem resumo pt E en),
           n_autores, intl (coautoria internacional: 1/0, vazio se países desconhecidos)
"""

import glob
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tf_parse_sol_oai import detect_lang  # noqa: E402

TIPOS_OA = {"article", "conference-paper", "preprint", "review", "book-chapter", "dissertation", "letter"}


def intl(paises) -> float:
    """1 se algum autor tem instituição fora do Brasil; NaN se os países não são conhecidos."""
    if not isinstance(paises, (list, tuple)) or not paises:
        return float("nan")
    return float(any(p != "BR" for p in paises))


def main() -> None:
    sol = pd.read_csv(ROOT / "data/processed/sol_artigos.csv", low_memory=False)
    sol = sol[sol.ano.between(2015, 2026)].copy()
    sol["doi"] = sol.doi.fillna("").str.lower()

    oa = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(str(ROOT / "data/raw/openalex_br_cs/*.jsonl.gz")))
                       for l in gzip.open(f, "rt", encoding="utf-8")]).drop_duplicates("openalex_id")
    oa["doi"] = oa.doi.fillna("").str.lower()
    oa = oa[oa.tipo.isin(TIPOS_OA) & ~oa.veiculo.fillna("").str.contains("Zenodo")]
    oa = oa[oa.ano.between(2015, 2026)]

    meta_oa = oa[oa.doi != ""].drop_duplicates("doi").set_index("doi")[["citacoes", "subarea", "paises"]]
    sol = sol.join(meta_oa, on="doi")

    linhas = []
    for r in sol.itertuples():
        for lang in ("pt", "en"):
            txt = getattr(r, f"resumo_{lang}")
            if isinstance(txt, str) and len(txt.split()) >= 30:
                linhas.append(dict(doc_id=r.oai_id, fonte="sol", ano=int(r.ano), idioma=lang, resumo=txt,
                                   evento_ou_veiculo=r.evento, subarea=r.subarea, citacoes=r.citacoes,
                                   doi=r.doi, bilingue=bool(r.bilingue), n_autores=r.n_autores,
                                   intl=intl(r.paises)))

    dois_sol = set(sol.doi) - {""}
    oa = oa[~oa.doi.isin(dois_sol) | (oa.doi == "")]
    for r in oa.itertuples():
        txt = r.resumo or ""
        lang = detect_lang(txt)
        if lang in ("pt", "en") and len(txt.split()) >= 30:
            linhas.append(dict(doc_id=r.openalex_id, fonte="openalex", ano=int(r.ano), idioma=lang, resumo=txt,
                               evento_ou_veiculo=r.veiculo, subarea=r.subarea, citacoes=r.citacoes,
                               doi=r.doi, bilingue=False, n_autores=r.n_autores, intl=intl(r.paises)))

    df = pd.DataFrame(linhas)
    df["n_palavras"] = df.resumo.str.split().str.len()
    df.to_csv(ROOT / "data/processed/corpus_resumos.csv.gz", index=False, compression="gzip")

    print("resumos:", len(df), "| artigos únicos:", df.doc_id.nunique())
    print(pd.crosstab(df.ano, [df.fonte, df.idioma], margins=True).to_string())


if __name__ == "__main__":
    main()
