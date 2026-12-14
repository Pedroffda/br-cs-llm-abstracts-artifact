"""Trabalho final v3 -- monta data/processed/detector_textos_v3.csv.gz.

= detector_textos.csv.gz original (inalterado, mesmas linhas e colunas) + os textos dos geradores não-Claude
(data/raw/llm_reescritos/pares_v3.jsonl) como papel separado: papel="outros", y=1, gerador in {gpt, gpt4o, gemini, qwen}.
Colunas novas: `modelo` (id exato do modelo) e `fonte_par` ("opus" = documento do conjunto Opus, fora do treino;
"treino" = documento cujo humano/reescritas Haiku-Sonnet estão no treino). Os negativos pareados já existem no
arquivo original (humanos papel="opus" e papel="treino" com o mesmo doc_id), por isso não são duplicados.
Coluna `corrompido`: texto com caracteres de escritas não latinas/gregas (cirílico, armênio, hebraico, árabe,
devanágari, georgiano, CJK...) -- artefato do gpt-5.4-mini em português (palavras como "არსებência"); esses textos são
excluídos da avaliação principal. Só lotes completos/válidos entram; textos com < 20 palavras já foram descartados na geração.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CORROMPIDO = re.compile(r"[\u0400-\u1FFF\u3000-\u9FFF\uAC00-\uD7AF\uFB1D-\uFEFF]")


def main() -> None:
    base = pd.read_csv(PROC / "detector_textos.csv.gz")
    v3 = pd.read_json(ROOT / "data/raw/llm_reescritos/pares_v3.jsonl", lines=True)
    v3 = v3.drop_duplicates(["doc_id", "idioma", "gerador"], keep="last")
    opus_docs = set(base[base.papel == "opus"].doc_id)
    novos = v3.assign(texto=v3.llm, y=1, papel="outros",
                      fonte_par=lambda d: d.doc_id.map(lambda x: "opus" if x in opus_docs else "treino"))
    novos["corrompido"] = novos.texto.map(lambda t: bool(CORROMPIDO.search(t)))
    cols = list(base.columns) + ["modelo", "fonte_par", "corrompido"]
    out = pd.concat([base.assign(modelo="", fonte_par="", corrompido=False), novos[cols]], ignore_index=True)
    out["ano"] = out.ano.astype("Int64")
    out.to_csv(PROC / "detector_textos_v3.csv.gz", index=False, compression="gzip")
    print(out[out.papel == "outros"].groupby(["idioma", "gerador", "modelo", "modo"]).size().unstack().to_string())
    print("corrompidos:", novos.groupby(["gerador", "idioma"]).corrompido.sum().to_dict())
    print("linhas:", len(out), "| originais:", len(base))


if __name__ == "__main__":
    main()
