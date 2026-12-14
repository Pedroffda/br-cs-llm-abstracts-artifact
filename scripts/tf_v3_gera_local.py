"""Trabalho final v3 -- roda um LLM aberto localmente (GPU) sobre os prompts exportados por tf_v3_gera.py.

Roda no desktop (RTX 5060 8 GB): modelo quantizado em 4 bits (bitsandbytes NF4, cálculo em bf16), chat template
do próprio modelo, amostragem com a generation_config padrão do modelo (como um usuário faria num chat).
Entrada: lotes.jsonl ({"lote", "prompt"}); saída: respostas.jsonl ({"lote", "resposta", "uso"}), retomável.
Uso: python tf_v3_gera_local.py --modelo Qwen/Qwen2.5-7B-Instruct (ou o diretório de unsloth/Qwen2.5-7B-Instruct-bnb-4bit,
     os mesmos pesos já quantizados em NF4 -- usado aqui porque a rede baixa ~0,5 MB/s por conexão) --entrada lotes.jsonl --saida respostas.jsonl
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--modelo", required=True)
ap.add_argument("--entrada", required=True)
ap.add_argument("--saida", required=True)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--max-novos", type=int, default=4096)
a = ap.parse_args()

feitos = set()
if Path(a.saida).exists():
    feitos = {json.loads(l)["lote"] for l in open(a.saida, encoding="utf-8")}
jobs = [json.loads(l) for l in open(a.entrada, encoding="utf-8")]
jobs = [j for j in jobs if j["lote"] not in feitos]
print(f"{len(jobs)} lotes a gerar (feitos: {len(feitos)})", flush=True)

tok = AutoTokenizer.from_pretrained(a.modelo)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                       bnb_4bit_use_double_quant=True)
from transformers import AutoConfig
pre = getattr(AutoConfig.from_pretrained(a.modelo), "quantization_config", None) is not None   # já quantizado (ex.: unsloth *-bnb-4bit)
mod = AutoModelForCausalLM.from_pretrained(a.modelo, device_map="cuda:0", dtype=torch.bfloat16,
                                           **({} if pre else {"quantization_config": q}))
mod.eval()
print("modelo carregado; memória GPU (GB):", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)

with open(a.saida, "a", encoding="utf-8") as f:
    for i in range(0, len(jobs), a.batch):
        b = jobs[i:i + a.batch]
        txts = [tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], tokenize=False,
                                        add_generation_prompt=True) for j in b]
        enc = tok(txts, return_tensors="pt", padding=True).to("cuda:0")
        t0 = time.time()
        with torch.no_grad():
            out = mod.generate(**enc, max_new_tokens=a.max_novos, do_sample=True, pad_token_id=tok.pad_token_id)
        n_in = enc["input_ids"].shape[1]
        for j, o in zip(b, out):
            novos = o[n_in:]
            resp = tok.decode(novos, skip_special_tokens=True)
            n_out = int((novos != tok.pad_token_id).sum())
            f.write(json.dumps({"lote": j["lote"], "resposta": resp,
                                "uso": {"input_tokens": int(enc["attention_mask"][0].sum()), "output_tokens": n_out}},
                               ensure_ascii=False) + "\n")
        f.flush()
        print(f"  {i + len(b)}/{len(jobs)} lotes ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
