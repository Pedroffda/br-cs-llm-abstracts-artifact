"""Trabalho final v3 -- A2: controle de tradução automática SEM LLM (roda no desktop, GPU).

Amostra resumos HUMANOS pré-ChatGPT (papel=='real', ano<=2021) em PT e EN de detector_textos.csv.gz
(n por idioma, semente fixa) e traduz PT->EN e EN->PT com modelos de tradução neural encoder-decoder abertos
(não são LLMs de instrução):
  * nllb : facebook/nllb-200-distilled-600M (ambas as direções)
  * opus : Helsinki-NLP/opus-mt-tc-big-en-pt (EN->PT) e Helsinki-NLP/opus-mt-ROMANCE-en (PT->EN)
Traduz frase a frase (os modelos foram treinados em frases; resumos inteiros passam do contexto) e junta.

Saída: data/v3_mt_traducoes.csv.gz (doc_id, ano, fonte, idioma_orig, texto_orig, sistema, idioma_trad, texto_trad)
Uso:   python scripts/tf_v3_traduzir_mt.py [--n 500] [--sistemas nllb,opus]
"""
import argparse, re, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
dev = "cuda"
SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9(\"“])")


def frases(t):
    return [f for f in SPLIT.split(re.sub(r"\s+", " ", t).strip()) if f]


def traduz(model, tok, sents, bs=24, max_pos=1024, **gen):
    out = [None] * len(sents)
    ordem = np.argsort([-len(s) for s in sents])
    for i in range(0, len(sents), bs):
        o = ordem[i:i + bs]
        enc = tok([sents[j] for j in o], return_tensors="pt", padding=True, truncation=True, max_length=400).to(dev)
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            g = model.generate(**enc, num_beams=4, max_new_tokens=min(int(n_in * 1.6) + 16, max_pos - 2), **gen)
        for j, s in zip(o, tok.batch_decode(g, skip_special_tokens=True)):
            out[j] = s.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--sistemas", default="nllb,opus")
    ap.add_argument("--direcoes", default="pt-en,en-pt")
    ap.add_argument("--acrescentar", action="store_true", help="acrescenta ao CSV existente (refazer uma direção)")
    a = ap.parse_args()
    df = pd.read_csv(ROOT / "data" / "detector_textos.csv.gz")
    base = df[(df.papel == "real") & (df.ano <= 2021)]
    amostra = pd.concat([g.sample(a.n, random_state=2027) for _, g in base.groupby("idioma")])
    print(amostra.groupby("idioma").size().to_dict(), flush=True)

    cfg = {
        "nllb": {("pt", "en"): ("facebook/nllb-200-distilled-600M", "por_Latn", "eng_Latn"),
                 ("en", "pt"): ("facebook/nllb-200-distilled-600M", "eng_Latn", "por_Latn")},
        "opus": {("en", "pt"): ("Helsinki-NLP/opus-mt-tc-big-en-pt", None, ">>por<<"),
                 ("pt", "en"): ("Helsinki-NLP/opus-mt-ROMANCE-en", None, None)},
    }
    linhas = []
    saida = ROOT / "data" / "v3_mt_traducoes.csv.gz"
    if a.acrescentar and saida.exists():
        linhas = pd.read_csv(saida).to_dict("records")
    for sis in a.sistemas.split(","):
        for (src, tgt), (nome, s_lang, t_lang) in cfg[sis].items():
            if f"{src}-{tgt}" not in a.direcoes.split(","):
                continue
            linhas = [r for r in linhas if not (r["sistema"] == sis and r["idioma_orig"] == src)]
            t0 = time.time()
            try:
                kw = {"src_lang": s_lang} if s_lang else {}
                tok = AutoTokenizer.from_pretrained(nome, **kw)
                model = AutoModelForSeq2SeqLM.from_pretrained(nome, dtype=torch.float16).to(dev).eval()
            except Exception as e:  # modelo indisponível: registra e segue
                print(f"[{sis} {src}->{tgt}] falhou ao carregar {nome}: {e}", flush=True); continue
            gen = {}
            if sis == "nllb":
                gen["forced_bos_token_id"] = tok.convert_tokens_to_ids(t_lang)
            d = amostra[amostra.idioma == src]
            docs = [frases(t) for t in d.texto]
            sents = [s for fs in docs for s in fs]
            if sis == "opus" and t_lang:
                sents_in = [f"{t_lang} {s}" for s in sents]
            else:
                sents_in = sents
            tr = traduz(model, tok, sents_in, max_pos=getattr(model.config, "max_position_embeddings", 512), **gen)
            k = 0
            for (_, r), fs in zip(d.iterrows(), docs):
                linhas.append(dict(doc_id=r.doc_id, ano=r.ano, fonte=r.fonte, idioma_orig=src, texto_orig=r.texto,
                                   sistema=sis, modelo_mt=nome, idioma_trad=tgt, texto_trad=" ".join(tr[k:k + len(fs)]),
                                   n_frases=len(fs)))
                k += len(fs)
            print(f"[{sis} {src}->{tgt}] {len(d)} resumos, {len(sents)} frases, {time.time() - t0:.0f}s", flush=True)
            print("   ex.:", linhas[-1]["texto_trad"][:300], flush=True)
            del model; torch.cuda.empty_cache()
            pd.DataFrame(linhas).to_csv(saida, index=False, compression="gzip")
    print("pronto", flush=True)


if __name__ == "__main__":
    main()
