"""Trabalho final -- Detector v2, passo 1: monta os conjuntos e calcula embeddings.

Conjuntos (cada texto tem: texto, y, idioma, doc_id, modo, gerador, papel):
  * TREINO/CV  (papel="treino"): y=1 -> textos de LLM (Haiku/Sonnet; v1 + v2); y=0 -> resumos humanos
        de 2015--2021 (os mesmos resumos que originaram os pares + um pool extra sem par, para igualar as
        classes -- as traduções não têm "versão humana" no mesmo idioma).
  * TESTE-OPUS (papel="opus"): y=1 -> textos gerados pelo Opus (modelo nunca visto no treino);
        y=0 -> humanos inéditos (não usados em nada).
  * REAL: amostra dos resumos reais 2018--2026 (até N_REAL por ano x idioma), SEM nenhum documento usado
        acima, para aplicar o detector e estimar a prevalência por ano.
Embeddings: paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers), CPU, texto truncado a 192 tokens.

Saídas (data/processed/): detector_textos.csv.gz e detector_emb.npy (mesma ordem de linhas).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/llm_reescritos"
PROC = ROOT / "data/processed"
SEED = 11
N_REAL = 800
MODELO_EMB = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def le_pares() -> pd.DataFrame:
    v1 = pd.read_json(RAW / "pares.jsonl", lines=True).assign(origem_idioma=lambda d: d.idioma)
    partes = [v1]
    if (RAW / "pares_v2.jsonl").exists():
        partes.append(pd.read_json(RAW / "pares_v2.jsonl", lines=True))
    return pd.concat(partes, ignore_index=True)


def monta(max_real: int = N_REAL) -> pd.DataFrame:
    pares = le_pares()
    corpus = pd.read_csv(ROOT / "data/processed/corpus_resumos.csv.gz",
                         usecols=["doc_id", "fonte", "ano", "idioma", "resumo", "n_palavras"])
    rng = np.random.default_rng(SEED)
    usados = set(pares.doc_id)                       # documentos que originaram pares (humano ou fonte de tradução)

    # --- positivos ---
    pos = pares.assign(texto=pares.llm, y=1)
    pos["papel"] = np.where(pos.gerador == "opus", "opus", "treino")

    # --- negativos pareados (mesmo documento, mesmo idioma) ---
    neg_par = pares[pares.modo != "traduzir"].assign(texto=lambda d: d.humano, y=0)
    neg_par["papel"] = np.where(neg_par.gerador == "opus", "opus", "treino")

    # --- negativos extras (sem par) para igualar as classes ---
    humanos = corpus[corpus.ano.between(2015, 2021) & corpus.n_palavras.between(60, 250) & ~corpus.doc_id.isin(usados)]
    extras = []
    for lang in ("pt", "en"):
        for papel in ("treino", "opus"):
            falta = (pos[(pos.idioma == lang) & (pos.papel == papel)].shape[0]
                     - neg_par[(neg_par.idioma == lang) & (neg_par.papel == papel)].shape[0])
            if falta > 0:
                pool = humanos[(humanos.idioma == lang) & ~humanos.doc_id.isin({d for e in extras for d in e.doc_id})]
                e = pool.sample(falta, random_state=int(rng.integers(10**6)))
                extras.append(e.assign(papel=papel, y=0, modo="humano", gerador="", origem_idioma=lang)
                              .rename(columns={"resumo": "texto"}))
    neg_ex = pd.concat(extras, ignore_index=True) if extras else pd.DataFrame(columns=["doc_id", "texto", "y", "idioma", "modo", "gerador", "papel", "origem_idioma", "ano", "fonte"])
    usados |= set(neg_ex.doc_id)

    cols = ["doc_id", "texto", "y", "idioma", "modo", "gerador", "papel", "origem_idioma", "ano", "fonte"]
    base = pd.concat([pos[cols], neg_par[cols], neg_ex.assign(ano=neg_ex.ano)[cols]], ignore_index=True)

    # --- real: amostra por ano x idioma, fora de tudo que foi usado ---
    real = corpus[~corpus.doc_id.isin(usados) & (corpus.n_palavras >= 30) & (corpus.ano >= 2018)]
    real = real.sample(frac=1, random_state=SEED)
    real = real[real.groupby(["ano", "idioma"]).cumcount() < max_real]
    real = real.rename(columns={"resumo": "texto"}).assign(y=-1, modo="", gerador="", papel="real", origem_idioma="")
    out = pd.concat([base, real[cols]], ignore_index=True)
    out["ano"] = out.ano.astype("Int64")
    return out


def embeddings(textos: list[str]) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(10)
    m = SentenceTransformer(MODELO_EMB, device="cpu")
    m.max_seq_length = 192
    return m.encode(textos, batch_size=64, show_progress_bar=True, normalize_embeddings=True).astype(np.float32)


def main() -> None:
    df = monta()
    print(df.groupby(["papel", "idioma", "y"]).size().unstack().to_string(), flush=True)
    print(df[df.papel != "real"].groupby(["idioma", "modo", "y"]).size().unstack().to_string(), flush=True)
    if "--so-resumo" in sys.argv:
        return
    df.to_csv(PROC / "detector_textos.csv.gz", index=False, compression="gzip")
    if "--sem-emb" in sys.argv:
        return
    np.save(PROC / "detector_emb.npy", embeddings(df.texto.tolist()))
    print("pronto:", len(df), flush=True)


if __name__ == "__main__":
    main()
