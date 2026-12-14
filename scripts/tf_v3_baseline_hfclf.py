"""Trabalho final v3 -- Baselines públicos: classificador pronto do Hugging Face (ex.: RADAR-Vicuna-7B).

Pontua textos com um AutoModelForSequenceClassification público em fp32, salvando:
  - score   = margem de logit em fp32 (logit_ai - logit_human), maior = mais provável IA
  - prob_ai = softmax(logits)[:, ai_idx]

Atenção ao rótulo de IA por modelo:
  - TrustSafeAI/RADAR-Vicuna-7B (NeurIPS 2023, RoBERTa-large): ai_idx = 0 (LABEL_0 = AI, LABEL_1 = Human)
  - Hello-SimpleAI/chatgpt-detector-roberta: ai_idx = 1 (LABEL_0 = Human, LABEL_1 = ChatGPT)
  - fakespot-ai/roberta-base-ai-text-detection-v1: ai_idx = 1 (LABEL_0 = Human, LABEL_1 = AI)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def run_toy_self_test():
    from transformers import RobertaConfig, RobertaForSequenceClassification

    torch.manual_seed(42)
    cfg = RobertaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        num_labels=2,
    )
    model = RobertaForSequenceClassification(cfg).eval()
    ids = torch.randint(4, 250, (4, 16))
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=mask).logits.float()
    ai_idx = 0
    margin = logits[:, ai_idx] - logits[:, 1 - ai_idx]
    prob = F.softmax(logits, dim=-1)[:, ai_idx]
    # Conferir monotonicidade exata entre margem e prob
    assert torch.allclose(torch.sigmoid(margin), prob, atol=1e-6)
    print("HFCLF TOY SELF-TEST OK!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", help="CSV.GZ de entrada (com row_idx e texto)")
    ap.add_argument("--saida", help="CSV.GZ de saída")
    ap.add_argument("--modelo", default="TrustSafeAI/RADAR-Vicuna-7B")
    ap.add_argument("--ai-idx", type=int, default=0, help="Índice da classe IA nos logits (RADAR=0)")
    ap.add_argument("--tag", default="radar")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()

    if args.toy:
        run_toy_self_test()
        return

    assert args.entrada and args.saida, "Informe --entrada e --saida"
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{args.tag}] modelo={args.modelo} ai_idx={args.ai_idx} device={device} batch={args.batch}", flush=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    df = pd.read_csv(args.entrada, low_memory=False)
    if "row_idx" not in df.columns:
        df.insert(0, "row_idx", df.index)
    if args.limite > 0:
        df = df.iloc[: args.limite].copy()

    t_load0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.modelo)
    model = AutoModelForSequenceClassification.from_pretrained(args.modelo, dtype=torch.float32)
    model.to(device).eval()
    t_load = time.time() - t_load0
    print(f"[{args.tag}] Carregado em {t_load:.1f}s | id2label={model.config.id2label}", flush=True)

    # Ordena por tamanho para acelerar inferência com menos padding
    df["_charlen"] = df["texto"].astype(str).str.len()
    df_ord = df.sort_values("_charlen", kind="mergesort")
    rids = df_ord["row_idx"].tolist()
    texts = df_ord["texto"].astype(str).tolist()

    ai_idx = args.ai_idx
    hum_idx = 1 - ai_idx
    rows = []
    t_inf0 = time.time()
    n = len(texts)
    for i in range(0, n, args.batch):
        bt = texts[i : i + args.batch]
        br = rids[i : i + args.batch]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len)
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc).logits.float()
            margin = (logits[:, ai_idx] - logits[:, hum_idx]).cpu().numpy()
            prob = F.softmax(logits, dim=-1)[:, ai_idx].cpu().numpy()
        for rid, m, p in zip(br, margin, prob):
            rows.append(dict(row_idx=int(rid), score=float(m), prob_ai=float(p)))
        if (i + len(bt)) % 4000 < args.batch or (i + len(bt)) >= n:
            el = time.time() - t_inf0
            rate = (i + len(bt)) / max(el, 1e-6)
            print(f"[{args.tag}] {i + len(bt)}/{n} | {rate:.1f} txt/s", flush=True)

    out_path = Path(args.saida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows).sort_values("row_idx").reset_index(drop=True)
    res_df.to_csv(out_path, index=False, compression="gzip")

    t_total = time.time() - t0
    t_inf = time.time() - t_inf0
    vram_peak = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    meta = dict(
        tag=args.tag,
        modelo=args.modelo,
        id2label=model.config.id2label,
        ai_idx=ai_idx,
        batch=args.batch,
        max_len=args.max_len,
        device=device,
        gpu_name=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        n_textos=int(len(res_df)),
        tempo_carga_s=round(t_load, 2),
        tempo_inferencia_s=round(t_inf, 2),
        tempo_total_s=round(t_total, 2),
        peak_vram_mib=round(vram_peak, 1),
    )
    meta_path = Path(str(out_path).replace(".csv.gz", "_meta.json"))
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"[{args.tag}] CONCLUÍDO em {t_total/60:.2f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
