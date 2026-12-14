"""Trabalho final v3 -- A1: estabilidade do XLM-R entre sementes (roda no desktop, GPU).

Mesmo protocolo do tf_detector_xlmr.py (mesmas partições: CV 5-fold agrupada por documento, por idioma, semente 42;
deixa-o-modo-"traduzir"-de-fora; modelo final em todo o treino -> Opus + reais), com duas variantes de treino:

  base : idêntica à original (LR 2e-5, 3 épocas, warmup 10%, bf16 autocast, sem validação).
  fix  : LR 1e-5, até 4 épocas, warmup 10%, 10% dos DOCUMENTOS do treino separados como validação;
         avalia a AUC de validação ao fim de cada época e fica com a melhor época (early stopping);
         se a AUC de validação após a 1a época for < 0,70 (treino que não saiu do lugar), reinicia com
         semente+1000 (no máximo 2 vezes). Receita usual para a instabilidade do ajuste fino de
         transformers (Dodge et al., 2020; Mosbach et al., 2021).

Diferenças em relação ao script original, nas duas variantes (não mudam o treino):
  * a inferência é feita em fp32 (o original usava bf16 também na inferência: logits com ~3 dígitos,
    escores empatados e saturados perto de 1, o que deixa o limiar de 5% de FPR instável);
  * o escore salvo é a margem de logit (l1 - l0), monotônica na probabilidade, sem saturar em 1,0.
  * registra a curva de perda e diagnósticos por treino (JSON).

Saídas (desktop): data/v3/xlmr_{variante}_s{seed}.csv.gz  (linha, cv, fin, sm_traduzir, fold)
                  data/v3/xlmr_{variante}_s{seed}_diag.json
                  modelos_v3tmp/{variante}_s{seed}/  (modelo final, save_pretrained)
Uso: python scripts/tf_v3_xlmr_sementes.py --seed 42 --variante base
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
SEED_PART, MAXLEN, BS = 42, 256, 16
dev = "cuda"
NOME = "xlm-roberta-base"


def pontua(model, tok, textos, idx):
    """Margem de logit em fp32 (sem autocast)."""
    model.eval()
    m = np.zeros(len(idx))
    ordem = np.argsort([len(textos[j]) for j in idx])
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            o = ordem[i:i + 64]
            enc = tok([textos[idx[j]] for j in o], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            lg = model(**enc).logits.float()
            m[o] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
    model.train()
    return m


def treina(tok, textos, y, tr_idx, cfg, seed, tag, val_idx=None):
    """Treina um modelo; devolve (modelo, diagnóstico)."""
    diag = {"tag": tag, "seed_inicial": seed, "tentativas": []}
    for tentativa in range(3 if cfg["restart"] else 1):
        s = seed + 1000 * tentativa
        torch.manual_seed(s)
        model = AutoModelForSequenceClassification.from_pretrained(NOME, num_labels=2).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
        passos = cfg["epocas"] * int(np.ceil(len(tr_idx) / BS))
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * passos), passos)
        rng = np.random.default_rng(s)
        model.train()
        t0 = time.time(); k = 0; acc = []; curva = []; vals = []; melhor = (-1, None, 0)
        reiniciar = False
        for ep in range(cfg["epocas"]):
            ordem = rng.permutation(tr_idx)
            for i in range(0, len(ordem), BS):
                b = ordem[i:i + BS]
                enc = tok([textos[j] for j in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**enc, labels=torch.tensor(y[b], device=dev))
                out.loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                acc.append(out.loss.item()); k += 1
                if k % 50 == 0:
                    curva.append(dict(passo=k, loss=float(np.mean(acc)), gnorm=float(gn), lr=sch.get_last_lr()[0]))
                    acc = []
                if k % 200 == 0:
                    print(f"  [{tag} t{tentativa}] ép {ep + 1}/{cfg['epocas']} passo {k}/{passos} loss50 {curva[-1]['loss']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if val_idx is not None:
                auc = roc_auc_score(y[val_idx], pontua(model, tok, textos, val_idx))
                vals.append(float(auc))
                print(f"  [{tag} t{tentativa}] ép {ep + 1}: AUC val {auc:.4f}", flush=True)
                if auc > melhor[0]:
                    melhor = (auc, {kk: v.detach().to("cpu", copy=True) for kk, v in model.state_dict().items()}, ep + 1)
                if ep == 0 and cfg["restart"] and auc < 0.70 and tentativa < 2:
                    reiniciar = True
                    break
        perda_final = float(np.mean([c["loss"] for c in curva[-4:]])) if curva else float("nan")
        diag["tentativas"].append(dict(seed=s, curva=curva, auc_val_por_epoca=vals, perda_final=perda_final,
                                       reiniciado=reiniciar, segundos=time.time() - t0))
        if reiniciar:
            print(f"  [{tag}] AUC val após 1a época < 0,70: reinicia com semente {s + 1000}", flush=True)
            del model, opt; torch.cuda.empty_cache(); continue
        if melhor[1] is not None:
            model.load_state_dict(melhor[1]); diag["melhor_epoca"] = melhor[2]; diag["auc_val_melhor"] = float(melhor[0])
        diag["perda_final"] = perda_final
        diag["convergiu"] = bool(perda_final < 0.5)
        diag["seed_usada"] = s
        return model, diag
    return model, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--variante", choices=["base", "fix"], required=True)
    ap.add_argument("--sem-traduzir", type=int, default=1)
    ap.add_argument("--teste", action="store_true", help="fumaça: poucos dados, 1 época, 1 fold")
    a = ap.parse_args()
    cfg = {"base": dict(lr=2e-5, epocas=3, val=False, restart=False),
           "fix": dict(lr=1e-5, epocas=4, val=True, restart=True)}[a.variante]
    if a.teste:
        cfg["epocas"] = 1
    (ROOT / "data" / "v3").mkdir(exist_ok=True, parents=True)
    pref = ROOT / "data" / "v3" / f"xlmr_{a.variante}_s{a.seed}{'_teste' if a.teste else ''}"
    R = np.random.default_rng(0)
    sub = (lambda v, n: np.sort(R.choice(v, min(n, len(v)), replace=False))) if a.teste else (lambda v, n: v)

    df = pd.read_csv(ROOT / "data" / "detector_textos.csv.gz")
    textos = df.texto.tolist(); y = df.y.values.astype(int); doc = df.doc_id.values
    tok = AutoTokenizer.from_pretrained(NOME)
    treino = np.flatnonzero((df.papel == "treino").values)
    folds = np.full(len(df), -1)
    for lang in ("en", "pt"):
        T = np.flatnonzero(((df.papel == "treino") & (df.idioma == lang)).values)
        dt = df.iloc[T].reset_index(drop=True)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED_PART)
        for k, (_, te) in enumerate(cv.split(dt.texto, dt.y, dt.doc_id)):
            folds[T[te]] = k
    outs = pd.DataFrame({"linha": np.arange(len(df)), "fold": folds, "cv": np.nan, "fin": np.nan, "sm_traduzir": np.nan})
    diags = {"variante": a.variante, "seed": a.seed, "cfg": cfg, "treinos": []}

    def separa_val(tr, s):
        if not cfg["val"]:
            return tr, None
        gss = GroupShuffleSplit(1, test_size=0.1, random_state=s)
        a_, b_ = next(gss.split(tr, groups=doc[tr]))
        return tr[a_], tr[b_]

    def salva():
        outs.to_csv(f"{pref}.csv.gz", index=False, compression="gzip")
        json.dump(diags, open(f"{pref}_diag.json", "w"), indent=1)

    for k in range(1 if a.teste else 5):
        te = sub(treino[folds[treino] == k], 200); tr, va = separa_val(sub(treino[folds[treino] != k], 600), a.seed + k)
        model, d = treina(tok, textos, y, tr, cfg, a.seed, f"fold{k + 1}", va)
        p = pontua(model, tok, textos, te)
        outs.loc[te, "cv"] = p
        d["auc_teste_fold"] = float(roc_auc_score(y[te], p))
        diags["treinos"].append(d)
        print(f"fold {k + 1}: AUC {d['auc_teste_fold']:.4f} perda_final {d['perda_final']:.3f}", flush=True)
        del model; torch.cuda.empty_cache(); salva()

    if a.sem_traduzir and not a.teste:
        te = np.flatnonzero(((df.papel == "treino") & ((df.modo == "traduzir") | (df.modo == "humano"))).values)
        tr, va = separa_val(np.setdiff1d(treino, te), a.seed + 10)
        model, d = treina(tok, textos, y, tr, cfg, a.seed, "sem-traduzir", va)
        outs.loc[te, "sm_traduzir"] = pontua(model, tok, textos, te)
        diags["treinos"].append(d); del model; torch.cuda.empty_cache(); salva()

    alvo = sub(np.flatnonzero(df.papel.isin(["opus", "real"]).values), 300)
    tr, va = separa_val(sub(treino, 600), a.seed + 20)
    model, d = treina(tok, textos, y, tr, cfg, a.seed, "final", va)
    outs.loc[alvo, "fin"] = pontua(model, tok, textos, alvo)
    diags["treinos"].append(d); salva()
    if a.teste:
        print("pronto (teste)", flush=True); return
    dst = ROOT / "modelos_v3tmp" / f"{a.variante}_s{a.seed}"
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst); tok.save_pretrained(dst)
    json.dump(dict(base=NOME, variante=a.variante, seed=a.seed, seed_usada=d.get("seed_usada"), max_len=MAXLEN, bs=BS,
                   escore="margem de logit l1-l0 (fp32)", treinado_em=time.strftime("%Y-%m-%d %H:%M"), **cfg),
              open(dst / "treino_info.json", "w"), indent=1)
    print("pronto", flush=True)


if __name__ == "__main__":
    main()
