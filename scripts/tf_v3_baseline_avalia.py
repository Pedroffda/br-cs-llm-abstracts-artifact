"""Trabalho final v3 -- Baselines públicos: avaliação unificada e tabela comparativa.

Aplica o mesmo protocolo de avaliação do XLM-R fix (tf_v3_xlmr_aval_sementes.py) e do TF-IDF (tf_v3_avalia.py):
  - Limiar principal: Lreal = quantil 95% dos escores nos resumos humanos reais pré-2022 (2018-2021), por idioma.
  - Limiar secundário: Lopus = quantil 95% nos 150 humanos do conjunto Opus, por idioma (para comparação 1-a-1
    com opus_rec_Lopus e transfer_joblib.csv).
  - Negativos da curva ROC/AUC: os 150 humanos inéditos do conjunto Opus (também reporta auc_vs_real contra os
    3 200 humanos reais 2018-2021).
  - Positivos: opus (Claude) e cada gerador v3 (gpt54, gpt, gpt4o, gemini, qwen), limpos (corrompido == False),
    além de gpt+corrompidos à parte, e quebra por modo (polir, reescrever, formal, traduzir).
  - Reais por ano: fração sinalizada (score > Lreal) de 2018 a 2026 (destaque 2018-2025) por idioma.
  - Comparação lado a lado: TF-IDF-w, TF-IDF-c, XLM-R fix (média ± desvio das sementes em
    xlmr_sementes_metricas.csv / xlmr_sementes_real_ano.csv) e todos os baselines públicos encontrados em
    resultados/trabalho_final/v3/baselines/scores_*.csv.gz.

Saídas em resultados/trabalho_final/v3/baselines/:
  - metricas_gerador.csv
  - metricas_modo.csv
  - metricas_real_ano.csv
  - tabela_comparativa.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tf_detector import TOK  # noqa: E402,F401 (necessário para desserializar joblib do TF-IDF)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
V3 = ROOT / "resultados" / "trabalho_final" / "v3"
BASE_DIR = V3 / "baselines"

GERS_ORDEM = ["opus", "gpt54", "gpt", "gpt4o", "gemini", "qwen", "gpt+corrompidos"]
MODOS_ORDEM = ["polir", "reescrever", "formal", "traduzir"]


def tpr_roc5(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(0.05, fpr, tpr))


def carrega_tfidf_scores(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Carrega escores fin_tfidf-w e fin_tfidf-c para opus/real e pontua 'outros' com os joblibs salvos."""
    sc_base = pd.read_csv(PROC / "detector_scores.csv.gz")
    n = len(df)
    out = {"tfidf-w": np.full(n, np.nan, dtype=np.float64), "tfidf-c": np.full(n, np.nan, dtype=np.float64)}
    n_orig = len(sc_base)
    out["tfidf-w"][:n_orig] = sc_base["fin_tfidf-w"].values
    out["tfidf-c"][:n_orig] = sc_base["fin_tfidf-c"].values

    for lang in ("pt", "en"):
        M = joblib.load(ROOT / "modelos" / f"tfidf_{lang}.joblib")
        # Conferência de reprodutibilidade nos textos Opus
        m_chk = (df.index < n_orig) & (df.idioma == lang) & (df.papel == "opus")
        for k in ("tfidf-w", "tfidf-c"):
            v, clf = M[k]
            pred_chk = clf.predict_proba(v.transform(df.loc[m_chk, "texto"]))[:, 1]
            diff = float(np.max(np.abs(pred_chk - out[k][m_chk])))
            assert diff < 1e-6, f"Divergência TF-IDF {k} ({lang}): max_diff={diff}"
        # Pontuar 'outros' (linhas >= n_orig)
        m_out = (df.papel == "outros") & (df.idioma == lang)
        if m_out.any():
            for k in ("tfidf-w", "tfidf-c"):
                v, clf = M[k]
                out[k][m_out] = clf.predict_proba(v.transform(df.loc[m_out, "texto"]))[:, 1]
    return out


def carrega_baselines(n_total: int, base_dir: Path) -> dict[str, np.ndarray]:
    """Carrega todos os arquivos scores_*.csv.gz em base_dir e extrai as colunas de escore."""
    detectors: dict[str, np.ndarray] = {}
    for f in sorted(base_dir.glob("scores_*.csv.gz")):
        if f.name.endswith(".partial.csv.gz"):
            continue
        tag = f.name[len("scores_") : -len(".csv.gz")]
        s = pd.read_csv(f)
        if "row_idx" not in s.columns:
            raise ValueError(f"{f} não tem coluna row_idx")
        ridx = s["row_idx"].astype(int).values

        def _put(name: str, vals: np.ndarray):
            arr = np.full(n_total, np.nan, dtype=np.float64)
            arr[ridx] = vals.astype(np.float64)
            detectors[name] = arr

        if "bino" in s.columns:
            _put(f"bino_{tag}", s["bino"].values)
        if "fdgpt_pair" in s.columns:
            _put(f"fdgpt_pair_{tag}", s["fdgpt_pair"].values)
        if "fdgpt_perf" in s.columns:
            _put(f"fdgpt_perf_{tag}", s["fdgpt_perf"].values)
        if "fdgpt_obs" in s.columns:
            _put(f"fdgpt_obs_{tag}", s["fdgpt_obs"].values)
        if "ppl_perf" in s.columns:
            _put(f"negppl_perf_{tag}", -s["ppl_perf"].values)
        if "fdgpt" in s.columns:
            _put(f"fdgpt_{tag}", s["fdgpt"].values)
        if "ppl" in s.columns:
            _put(f"negppl_{tag}", -s["ppl"].values)
        if "score" in s.columns:
            _put(tag, s["score"].values)
    return detectors


def avalia_detector(nome: str, scores: np.ndarray, df: pd.DataFrame):
    """Calcula métricas por gerador, por modo e reais por ano para um detector."""
    rows_g, rows_m, rows_a = [], [], []
    valid = ~np.isnan(scores)
    corr = df["corrompido"].fillna(False).astype(bool).values

    for lang in ("pt", "en"):
        L = (df.idioma == lang).values & valid
        m_real = L & (df.papel == "real").values
        m_pre = m_real & (df.ano <= 2021).values
        m_oph = L & (df.papel == "opus").values & (df.y == 0).values
        if not m_pre.any() or not m_oph.any():
            continue

        Lreal = float(np.quantile(scores[m_pre], 0.95))
        Lopus = float(np.quantile(scores[m_oph], 0.95))
        s_neg_op = scores[m_oph]
        s_neg_re = scores[m_pre]
        fpr_op_Lreal = float((s_neg_op > Lreal).mean())

        # Reais por ano (2018-2026)
        for ano in range(2018, 2027):
            ma = m_real & (df.ano == ano).values
            if not ma.any():
                continue
            rows_a.append(
                dict(
                    detector=nome,
                    idioma=lang,
                    ano=ano,
                    n=int(ma.sum()),
                    sinal_Lreal=float((scores[ma] > Lreal).mean()),
                    sinal_Lreal_std=np.nan,
                )
            )

        # Por gerador
        for ger in GERS_ORDEM:
            if ger == "opus":
                mp = L & (df.papel == "opus").values & (df.y == 1).values
            elif ger == "gpt+corrompidos":
                mp = L & (df.papel == "outros").values & (df.gerador == "gpt").values & corr
            else:
                mp = L & (df.papel == "outros").values & (df.gerador == ger).values & (~corr)
            if not mp.any():
                continue

            s_pos = scores[mp]
            y_op = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg_op))])
            sc_op = np.concatenate([s_pos, s_neg_op])
            y_re = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg_re))])
            sc_re = np.concatenate([s_pos, s_neg_re])

            rows_g.append(
                dict(
                    detector=nome,
                    idioma=lang,
                    gerador=ger,
                    n_pos=int(len(s_pos)),
                    n_neg=int(len(s_neg_op)),
                    auc=float(roc_auc_score(y_op, sc_op)),
                    auc_vs_real=float(roc_auc_score(y_re, sc_re)),
                    tpr_Lreal=float((s_pos > Lreal).mean()),
                    fpr_opus_Lreal=fpr_op_Lreal,
                    tpr_Lopus=float((s_pos > Lopus).mean()),
                    tpr_roc5=tpr_roc5(y_op, sc_op),
                    limiar_real=Lreal,
                    limiar_opus=Lopus,
                )
            )

            # Quebra por modo
            for modo in MODOS_ORDEM:
                mm = mp & (df.modo == modo).values
                if not mm.any():
                    continue
                sp_m = scores[mm]
                y_m = np.concatenate([np.ones(len(sp_m)), np.zeros(len(s_neg_op))])
                sc_m = np.concatenate([sp_m, s_neg_op])
                rows_m.append(
                    dict(
                        detector=nome,
                        idioma=lang,
                        gerador=ger,
                        modo=modo,
                        n_pos=int(len(sp_m)),
                        n_neg=int(len(s_neg_op)),
                        auc=float(roc_auc_score(y_m, sc_m)),
                        tpr_Lreal=float((sp_m > Lreal).mean()),
                        tpr_Lopus=float((sp_m > Lopus).mean()),
                    )
                )

        # Agregado: todos os geradores v3 limpos (sem opus, sem corrompidos)
        mp_v3 = L & (df.papel == "outros").values & (~corr)
        if mp_v3.any():
            s_pos = scores[mp_v3]
            y_op = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg_op))])
            sc_op = np.concatenate([s_pos, s_neg_op])
            y_re = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg_re))])
            sc_re = np.concatenate([s_pos, s_neg_re])
            rows_g.append(
                dict(
                    detector=nome,
                    idioma=lang,
                    gerador="v3_todos_limpos",
                    n_pos=int(len(s_pos)),
                    n_neg=int(len(s_neg_op)),
                    auc=float(roc_auc_score(y_op, sc_op)),
                    auc_vs_real=float(roc_auc_score(y_re, sc_re)),
                    tpr_Lreal=float((s_pos > Lreal).mean()),
                    fpr_opus_Lreal=fpr_op_Lreal,
                    tpr_Lopus=float((s_pos > Lopus).mean()),
                    tpr_roc5=tpr_roc5(y_op, sc_op),
                    limiar_real=Lreal,
                    limiar_opus=Lopus,
                )
            )
            for modo in MODOS_ORDEM:
                mm = mp_v3 & (df.modo == modo).values
                if not mm.any():
                    continue
                sp_m = scores[mm]
                y_m = np.concatenate([np.ones(len(sp_m)), np.zeros(len(s_neg_op))])
                sc_m = np.concatenate([sp_m, s_neg_op])
                rows_m.append(
                    dict(
                        detector=nome,
                        idioma=lang,
                        gerador="v3_todos_limpos",
                        modo=modo,
                        n_pos=int(len(sp_m)),
                        n_neg=int(len(s_neg_op)),
                        auc=float(roc_auc_score(y_m, sc_m)),
                        tpr_Lreal=float((sp_m > Lreal).mean()),
                        tpr_Lopus=float((sp_m > Lopus).mean()),
                    )
                )

    return rows_g, rows_m, rows_a


def carrega_xlmr_fix():
    """Carrega média ± desvio das sementes do XLM-R fix (de xlmr_sementes_metricas.csv e real_ano.csv)."""
    m_path = V3 / "xlmr_sementes_metricas.csv"
    a_path = V3 / "xlmr_sementes_real_ano.csv"
    rows_g, rows_a = [], []
    if m_path.exists():
        M = pd.read_csv(m_path)
        F = M[M.variante == "fix"]
        for lang, g in F.groupby("idioma"):
            rows_g.append(
                dict(
                    detector=f"xlmr_fix (n={len(g)})",
                    idioma=lang,
                    gerador="opus",
                    n_pos=150,
                    n_neg=150,
                    auc=float(g["opus_auc"].mean()),
                    auc_std=float(g["opus_auc"].std()),
                    auc_vs_real=np.nan,
                    tpr_Lreal=float(g["opus_rec_Lreal"].mean()),
                    tpr_Lreal_std=float(g["opus_rec_Lreal"].std()),
                    fpr_opus_Lreal=float(g["opus_fpr_Lreal"].mean()),
                    tpr_Lopus=float(g["opus_rec_Lopus"].mean()),
                    tpr_Lopus_std=float(g["opus_rec_Lopus"].std()),
                    tpr_roc5=np.nan,
                    limiar_real=float(g["limiar_real"].mean()),
                    limiar_opus=float(g["limiar_opus"].mean()),
                )
            )
    if a_path.exists():
        A = pd.read_csv(a_path)
        AF = A[A.variante == "fix"]
        n_seeds = AF["seed"].nunique()
        for (lang, ano), g in AF.groupby(["idioma", "ano"]):
            rows_a.append(
                dict(
                    detector=f"xlmr_fix (n={n_seeds})",
                    idioma=lang,
                    ano=int(ano),
                    n=int(g["n"].iloc[0]),
                    sinal_Lreal=float(g["sinal_Lreal"].mean()),
                    sinal_Lreal_std=float(g["sinal_Lreal"].std()),
                )
            )
    return rows_g, rows_a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default=str(PROC / "detector_textos_v3.csv.gz"))
    ap.add_argument("--dir", default=str(BASE_DIR))
    args = ap.parse_args()

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ent = Path(args.dados)
    if not ent.exists():
        ent = PROC / "detector_textos.csv.gz"
    df = pd.read_csv(ent, low_memory=False)
    if "corrompido" not in df.columns:
        df["corrompido"] = False

    detectors = carrega_tfidf_scores(df)
    detectors.update(carrega_baselines(len(df), out_dir))
    print("Detectores carregados:", list(detectors.keys()))

    rows_g, rows_m, rows_a = [], [], []
    for nome, sc in detectors.items():
        rg, rm, ra = avalia_detector(nome, sc, df)
        rows_g.extend(rg)
        rows_m.extend(rm)
        rows_a.extend(ra)

    xg, xa = carrega_xlmr_fix()
    rows_g.extend(xg)
    rows_a.extend(xa)

    G = pd.DataFrame(rows_g)
    M = pd.DataFrame(rows_m)
    A = pd.DataFrame(rows_a)

    G.to_csv(out_dir / "metricas_gerador.csv", index=False)
    M.to_csv(out_dir / "metricas_modo.csv", index=False)
    A.to_csv(out_dir / "metricas_real_ano.csv", index=False)

    # Tabela comparativa lado a lado (Opus + v3_todos_limpos + geradores individuais + real 2024/2025)
    comp_rows = []
    for (det, lang), gd in G.groupby(["detector", "idioma"], sort=False):
        r = dict(detector=det, idioma=lang)
        for ger in ["opus", "gpt54", "gpt", "gpt4o", "gemini", "qwen", "v3_todos_limpos"]:
            sub = gd[gd.gerador == ger]
            if not sub.empty:
                r[f"{ger}_auc"] = round(float(sub["auc"].iloc[0]), 4)
                r[f"{ger}_tpr5"] = round(float(sub["tpr_Lreal"].iloc[0]), 4)
        sub_op = gd[gd.gerador == "opus"]
        if not sub_op.empty:
            r["opus_tpr_Lopus"] = round(float(sub_op["tpr_Lopus"].iloc[0]), 4)
            r["opus_fpr_Lreal"] = round(float(sub_op["fpr_opus_Lreal"].iloc[0]), 4)
        ad = A[(A.detector == det) & (A.idioma == lang)]
        for ano in range(2018, 2027):
            sa = ad[ad.ano == ano]
            if not sa.empty:
                r[f"real_{ano}"] = round(float(sa["sinal_Lreal"].iloc[0]), 4)
        comp_rows.append(r)

    C = pd.DataFrame(comp_rows)
    C.to_csv(out_dir / "tabela_comparativa.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    print("\n=== TABELA COMPARATIVA (Opus + v3 + reais 2023-2025) ===")
    cols_show = [
        c
        for c in [
            "detector",
            "idioma",
            "opus_auc",
            "opus_tpr5",
            "opus_tpr_Lopus",
            "gpt54_tpr5",
            "gpt_tpr5",
            "gpt4o_tpr5",
            "gemini_tpr5",
            "qwen_tpr5",
            "v3_todos_limpos_auc",
            "v3_todos_limpos_tpr5",
            "real_2023",
            "real_2024",
            "real_2025",
        ]
        if c in C.columns
    ]
    print(C[cols_show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
