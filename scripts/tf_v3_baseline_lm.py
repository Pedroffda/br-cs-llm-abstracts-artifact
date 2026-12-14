"""Trabalho final v3 -- Baselines públicos (Binoculars + Fast-DetectGPT) com par de LMs causais.

Em uma única passada sobre os textos, calcula e salva:
  1. Binoculars (Hans et al., 2024; código de referência ahans30/Binoculars):
       ppl_perf  = NLL média do modelo performer (instruct) nos tokens 1..L-1
       x_ppl     = entropia cruzada média H(P_observer, P_performer) nos tokens 0..L-1
       bino_raw  = ppl_perf / x_ppl   (menor = mais provável IA)
       bino      = -bino_raw          (maior = mais provável IA, convenção do projeto)
  2. Fast-DetectGPT analítico (Bao et al., 2024; get_sampling_discrepancy_analytic):
       fdgpt_pair = curvatura condicional com ref=observer (base), score=performer (instruct)
       fdgpt_obs  = curvatura single-model com ref=score=observer
       fdgpt_perf = curvatura single-model com ref=score=performer
     (todos: maior = mais provável IA)
  3. Diagnósticos extras: ppl_obs (NLL média do observer) e n_tokens.

Todos os cálculos de softmax / log_softmax rodam em float32 fatia a fatia no comprimento real L
de cada texto (sem padding), garantindo invariância ao tamanho de lote e zero empates de bf16.
Suporta retomada automática via arquivo .partial.csv.gz.
"""
import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _fdgpt_analytic_1d(logits_ref: torch.Tensor, logits_score: torch.Tensor, labels: torch.Tensor) -> float:
    """Fast-DetectGPT analytic sampling discrepancy para uma sequência (L-1, V) em fp32."""
    lprobs_score = F.log_softmax(logits_score, dim=-1)
    probs_ref = F.softmax(logits_ref, dim=-1)
    ll = lprobs_score.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    mean_ref = (probs_ref * lprobs_score).sum(dim=-1)
    var_ref = (probs_ref * (lprobs_score - mean_ref.unsqueeze(-1)).square()).sum(dim=-1)
    denom = var_ref.sum().clamp(min=1e-12).sqrt()
    return float(((ll.sum() - mean_ref.sum()) / denom).item())


def score_sequence_pair(
    obs_logits: torch.Tensor,
    perf_logits: torch.Tensor,
    input_ids: torch.Tensor,
    chunk_tokens: int = 64,
) -> dict:
    """Calcula Binoculars e Fast-DetectGPT para uma sequência sem padding de comprimento L.

    Processa em fatias de `chunk_tokens` ao longo de L para manter o pico de VRAM em fp32
    abaixo de ~150 MiB (evitando spill para RAM compartilhada no WDDM do Windows) com
    resultado matematicamente idêntico.
    """
    L = int(input_ids.shape[0])
    if L < 2:
        return dict(
            n_tokens=L,
            ppl_obs=float("nan"),
            ppl_perf=float("nan"),
            x_ppl=float("nan"),
            bino_raw=float("nan"),
            bino=float("nan"),
            fdgpt_pair=float("nan"),
            fdgpt_obs=float("nan"),
            fdgpt_perf=float("nan"),
        )

    v = min(obs_logits.shape[-1], perf_logits.shape[-1])
    n_shift = L - 1

    ll_obs_sum = 0.0
    ll_perf_sum = 0.0
    xppl_sum = 0.0
    mu_pair_sum = 0.0
    var_pair_sum = 0.0
    mu_obs_sum = 0.0
    var_obs_sum = 0.0
    mu_perf_sum = 0.0
    var_perf_sum = 0.0

    for s0 in range(0, L, chunk_tokens):
        s1 = min(s0 + chunk_tokens, L)
        z_obs = obs_logits[s0:s1, :v].float()
        z_perf = perf_logits[s0:s1, :v].float()

        lp_obs = F.log_softmax(z_obs, dim=-1)
        p_obs = F.softmax(z_obs, dim=-1)
        lp_perf = F.log_softmax(z_perf, dim=-1)
        p_perf = F.softmax(z_perf, dim=-1)

        # Cross-perplexity Binoculars em todos os L tokens (0..L-1)
        xppl_sum += float((-(p_obs * lp_perf).sum(dim=-1)).sum().item())

        # Tokens deslocados (0..L-2 prevendo 1..L-1)
        t1 = min(s1, n_shift)
        if t1 > s0:
            k = t1 - s0
            lbl = input_ids[s0 + 1 : t1 + 1].unsqueeze(-1)
            lp_o = lp_obs[:k]
            p_o = p_obs[:k]
            lp_p = lp_perf[:k]
            p_p = p_perf[:k]

            ll_obs_sum += float(lp_o.gather(dim=-1, index=lbl).sum().item())
            ll_perf_sum += float(lp_p.gather(dim=-1, index=lbl).sum().item())

            mu_pair = (p_o * lp_p).sum(dim=-1)
            var_pair = (p_o * (lp_p - mu_pair.unsqueeze(-1)).square()).sum(dim=-1)
            mu_pair_sum += float(mu_pair.sum().item())
            var_pair_sum += float(var_pair.sum().item())

            mu_o = (p_o * lp_o).sum(dim=-1)
            var_o = (p_o * (lp_o - mu_o.unsqueeze(-1)).square()).sum(dim=-1)
            mu_obs_sum += float(mu_o.sum().item())
            var_obs_sum += float(var_o.sum().item())

            mu_p = (p_p * lp_p).sum(dim=-1)
            var_p = (p_p * (lp_p - mu_p.unsqueeze(-1)).square()).sum(dim=-1)
            mu_perf_sum += float(mu_p.sum().item())
            var_perf_sum += float(var_p.sum().item())

        del z_obs, z_perf, lp_obs, p_obs, lp_perf, p_perf

    ppl_obs = -ll_obs_sum / n_shift
    ppl_perf = -ll_perf_sum / n_shift
    x_ppl = xppl_sum / L
    bino_raw = ppl_perf / max(x_ppl, 1e-12)
    bino = -bino_raw

    fdgpt_pair = (ll_perf_sum - mu_pair_sum) / math.sqrt(max(var_pair_sum, 1e-12))
    fdgpt_obs = (ll_obs_sum - mu_obs_sum) / math.sqrt(max(var_obs_sum, 1e-12))
    fdgpt_perf = (ll_perf_sum - mu_perf_sum) / math.sqrt(max(var_perf_sum, 1e-12))

    return dict(
        n_tokens=L,
        ppl_obs=ppl_obs,
        ppl_perf=ppl_perf,
        x_ppl=x_ppl,
        bino_raw=bino_raw,
        bino=bino,
        fdgpt_pair=fdgpt_pair,
        fdgpt_obs=fdgpt_obs,
        fdgpt_perf=fdgpt_perf,
    )


def score_sequence_single(logits: torch.Tensor, input_ids: torch.Tensor, chunk_tokens: int = 64) -> dict:
    """Calcula Fast-DetectGPT single-model e NLL para um único LM em fatias de tokens."""
    L = int(input_ids.shape[0])
    if L < 2:
        return dict(n_tokens=L, ppl=float("nan"), fdgpt=float("nan"))
    n_shift = L - 1
    ll_sum = 0.0
    mu_sum = 0.0
    var_sum = 0.0
    for s0 in range(0, n_shift, chunk_tokens):
        s1 = min(s0 + chunk_tokens, n_shift)
        z = logits[s0:s1].float()
        lbl = input_ids[s0 + 1 : s1 + 1].unsqueeze(-1)
        lp = F.log_softmax(z, dim=-1)
        p = F.softmax(z, dim=-1)
        ll_sum += float(lp.gather(dim=-1, index=lbl).sum().item())
        mu = (p * lp).sum(dim=-1)
        var = (p * (lp - mu.unsqueeze(-1)).square()).sum(dim=-1)
        mu_sum += float(mu.sum().item())
        var_sum += float(var.sum().item())
        del z, lp, p, mu, var
    ppl = -ll_sum / n_shift
    fdgpt = (ll_sum - mu_sum) / math.sqrt(max(var_sum, 1e-12))
    return dict(n_tokens=L, ppl=ppl, fdgpt=fdgpt)


def load_causal_lm(model_id: str, quant: str, device: str):
    """Carrega um CausalLM respeitando quantização pré-existente (ex: unsloth/*-bnb-4bit)."""
    cfg = AutoConfig.from_pretrained(model_id)
    has_quant = hasattr(cfg, "quantization_config") and cfg.quantization_config is not None

    kwargs = dict(low_cpu_mem_usage=True)
    if device.startswith("cuda"):
        if has_quant:
            kwargs["device_map"] = {"": 0}
            kwargs["dtype"] = torch.bfloat16
        elif quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = {"": 0}
        elif quant == "bf16":
            kwargs["dtype"] = torch.bfloat16
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["dtype"] = torch.float32
            kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not device.startswith("cuda"):
        model.to(device)
    model.eval()
    return model


def run_toy_self_test():
    """Teste unitário offline em CPU: verifica equivalência batch=1 vs batch=4 e fórmulas de referência."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    obs = Qwen2ForCausalLM(cfg).eval()
    perf = Qwen2ForCausalLM(cfg).eval()

    seqs = [
        torch.tensor([5, 12, 33, 44, 55, 66, 77]),
        torch.tensor([9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]),
        torch.tensor([2, 88, 99, 101]),
        torch.tensor([7, 21, 22, 23, 24, 25, 26, 27, 28]),
    ]
    pad_id = 0

    # Batch = 1 (referência exata)
    ref_out = []
    with torch.inference_mode():
        for s in seqs:
            ids = s.unsqueeze(0)
            m = torch.ones_like(ids)
            lo = obs(input_ids=ids, attention_mask=m).logits[0]
            lp = perf(input_ids=ids, attention_mask=m).logits[0]
            r = score_sequence_pair(lo, lp, s)
            # Conferir diretamente contra _fdgpt_analytic_1d e F.cross_entropy (Binoculars)
            fd_check = _fdgpt_analytic_1d(lo[:-1].float(), lp[:-1].float(), s[1:])
            assert abs(r["fdgpt_pair"] - fd_check) < 1e-5, (r["fdgpt_pair"], fd_check)
            ce_ppl = F.cross_entropy(lp[:-1].float(), s[1:]).item()
            assert abs(r["ppl_perf"] - ce_ppl) < 1e-5, (r["ppl_perf"], ce_ppl)
            p_obs = F.softmax(lo.float(), dim=-1)
            ce_xppl = F.cross_entropy(lp.float(), p_obs).item()
            assert abs(r["x_ppl"] - ce_xppl) < 1e-5, (r["x_ppl"], ce_xppl)
            assert abs(r["bino"] - (-(ce_ppl / ce_xppl))) < 1e-5
            ref_out.append(r)

    # Batch = 4 com right-padding
    max_l = max(len(s) for s in seqs)
    ids_b = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
    mask_b = torch.zeros((len(seqs), max_l), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids_b[i, : len(s)] = s
        mask_b[i, : len(s)] = 1

    with torch.inference_mode():
        lo_b = obs(input_ids=ids_b, attention_mask=mask_b).logits
        lp_b = perf(input_ids=ids_b, attention_mask=mask_b).logits

    max_diff = 0.0
    for i, s in enumerate(seqs):
        L = int(mask_b[i].sum().item())
        r_b = score_sequence_pair(lo_b[i, :L], lp_b[i, :L], ids_b[i, :L])
        for k in ("ppl_obs", "ppl_perf", "x_ppl", "bino_raw", "bino", "fdgpt_pair", "fdgpt_obs", "fdgpt_perf"):
            d = abs(r_b[k] - ref_out[i][k])
            max_diff = max(max_diff, d)
            assert d < 1e-4, f"Mismatch em seq {i} campo {k}: {r_b[k]} vs {ref_out[i][k]}"

    # Caso limite L = 1
    r1 = score_sequence_pair(torch.zeros((1, 256)), torch.zeros((1, 256)), torch.tensor([5]))
    assert math.isnan(r1["bino"]) and math.isnan(r1["fdgpt_pair"])

    print(f"TOY SELF-TEST OK! max_abs_diff(batch=1 vs batch=4) = {max_diff:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", help="CSV.GZ de entrada (com colunas row_idx e texto)")
    ap.add_argument("--saida", help="CSV.GZ de saída com os escores")
    ap.add_argument("--observer", help="Modelo observer/sampling (base)")
    ap.add_argument("--performer", default=None, help="Modelo performer/scoring (instruct). Se omitido, roda single-model.")
    ap.add_argument("--tag", default="lm", help="Rótulo curto do experimento (logs/meta)")
    ap.add_argument("--quant", choices=["bf16", "4bit", "fp32"], default="bf16")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--limite", type=int, default=0, help="Se > 0, pontua apenas os primeiros N textos (teste)")
    ap.add_argument("--toy", action="store_true", help="Roda apenas o autoteste sintético offline em CPU")
    args = ap.parse_args()

    if args.toy:
        run_toy_self_test()
        return

    assert args.entrada and args.saida and args.observer, "Informe --entrada, --saida e --observer"
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{args.tag}] device={device} quant={args.quant} batch={args.batch} max_len={args.max_len}", flush=True)
    if device == "cuda":
        print(f"[{args.tag}] GPU: {torch.cuda.get_device_name(0)}", flush=True)
        torch.cuda.reset_peak_memory_stats()

    df = pd.read_csv(args.entrada, low_memory=False)
    if "row_idx" not in df.columns:
        df.insert(0, "row_idx", df.index)
    if args.limite > 0:
        df = df.iloc[: args.limite].copy()

    out_path = Path(args.saida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = Path(str(out_path) + ".partial.csv.gz")

    done_df = None
    done_ids = set()
    if part_path.exists():
        done_df = pd.read_csv(part_path)
        done_ids = set(done_df["row_idx"].tolist())
        print(f"[{args.tag}] Retomando de checkpoint: {len(done_ids)}/{len(df)} textos já pontuados", flush=True)

    todo = df[~df["row_idx"].isin(done_ids)].copy()
    print(f"[{args.tag}] Restantes para pontuar: {len(todo)} / {len(df)}", flush=True)

    single_mode = args.performer is None or args.performer == args.observer

    t_load0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.observer)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    obs_model = load_causal_lm(args.observer, args.quant, device)
    perf_model = None if single_mode else load_causal_lm(args.performer, args.quant, device)
    t_load = time.time() - t_load0
    vram_load = torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0.0
    print(f"[{args.tag}] Modelos carregados em {t_load:.1f}s | VRAM alocada={vram_load:.0f} MiB", flush=True)

    # Ordena por comprimento aproximado (caracteres) para minimizar padding no lote
    todo["_charlen"] = todo["texto"].astype(str).str.len()
    todo = todo.sort_values("_charlen", kind="mergesort")
    row_indices = todo["row_idx"].tolist()
    texts = todo["texto"].astype(str).tolist()

    results = [] if done_df is None else done_df.to_dict("records")
    new_since_ckpt = 0
    total_tokens = 0
    t_inf0 = time.time()

    i = 0
    n = len(texts)
    cur_bs = max(1, args.batch)

    def _run_batch(b_texts, b_rids):
        nonlocal total_tokens
        enc = tok(
            b_texts,
            return_tensors="pt",
            padding=True if len(b_texts) > 1 else False,
            truncation=True,
            max_length=args.max_len,
            return_token_type_ids=False,
        )
        ids = enc["input_ids"].to(device, non_blocking=True)
        mask = enc["attention_mask"].to(device, non_blocking=True)
        out_rows = []
        with torch.inference_mode():
            lo = obs_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            lp = None if single_mode else perf_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            for j, rid in enumerate(b_rids):
                L = int(mask[j].sum().item())
                total_tokens += L
                if single_mode:
                    sc = score_sequence_single(lo[j, :L], ids[j, :L])
                else:
                    sc = score_sequence_pair(lo[j, :L], lp[j, :L], ids[j, :L])
                sc["row_idx"] = int(rid)
                out_rows.append(sc)
            del lo, lp
        del ids, mask, enc
        return out_rows

    while i < n:
        bs = min(cur_bs, n - i)
        b_texts = texts[i : i + bs]
        b_rids = row_indices[i : i + bs]
        try:
            batch_res = _run_batch(b_texts, b_rids)
            results.extend(batch_res)
            i += bs
            new_since_ckpt += bs
            if device == "cuda" and (i % 100) < bs:
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            if bs > 1:
                print(f"[{args.tag}] OOM com batch={bs} no idx={i}; caindo para batch=1 neste bloco", flush=True)
                for k in range(bs):
                    batch_res = _run_batch([b_texts[k]], [b_rids[k]])
                    results.extend(batch_res)
                    i += 1
                    new_since_ckpt += 1
                    torch.cuda.empty_cache()
            else:
                raise

        done_n = len(results)
        if new_since_ckpt >= args.checkpoint_every or i >= n:
            elapsed = time.time() - t_inf0
            rate = (i / elapsed) if elapsed > 0 else 0.0
            tok_s = (total_tokens / elapsed) if elapsed > 0 else 0.0
            eta = ((n - i) / rate) if rate > 0 else 0.0
            vram_pk = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
            print(
                f"[{args.tag}] {done_n}/{len(df)} textos | {rate:.1f} txt/s | {tok_s:.0f} tok/s | "
                f"ETA {eta/60:.1f} min | peak VRAM {vram_pk:.0f} MiB",
                flush=True,
            )
            if i < n:
                pd.DataFrame(results).to_csv(part_path, index=False, compression="gzip")
            new_since_ckpt = 0

    res_df = pd.DataFrame(results).drop_duplicates("row_idx", keep="last").sort_values("row_idx").reset_index(drop=True)
    # Ordena colunas com row_idx primeiro
    cols = ["row_idx"] + [c for c in res_df.columns if c != "row_idx"]
    res_df = res_df[cols]
    res_df.to_csv(out_path, index=False, compression="gzip")
    if part_path.exists():
        part_path.unlink()

    t_total = time.time() - t0
    t_inf = time.time() - t_inf0
    vram_peak = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    meta = dict(
        tag=args.tag,
        observer=args.observer,
        performer=args.performer if not single_mode else args.observer,
        single_mode=single_mode,
        quant=args.quant,
        batch=args.batch,
        max_len=args.max_len,
        device=device,
        gpu_name=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        n_textos=int(len(res_df)),
        n_novos=int(n),
        total_tokens_novos=int(total_tokens),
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
