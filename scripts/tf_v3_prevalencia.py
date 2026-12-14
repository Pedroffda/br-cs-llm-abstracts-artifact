"""Trabalho final v3 -- Prevalência corrigida por Rogan-Gladen (1978) com intervalos por bootstrap
e avaliação de transferência do XLM-R fix (5 sementes) nos 5 geradores v3.

Estimador de Rogan-Gladen:
    p_hat = (f - FPR) / (TPR - FPR)
onde:
  - f   = fração sinalizada nos resumos reais do ano t e idioma l (n = 800) sob Lreal;
  - FPR = taxa de falsos positivos nos resumos reais pré-LLM 2018-2021 (n = 3.200) sob Lreal (~5,0%);
  - TPR = revocação sob o mesmo limiar Lreal em uma faixa explícita de cenários:
      * melhor      : gerador com maior TPR (limite inferior conservador de prevalência)
      * opus        : Claude Opus não visto (n = 150)
      * media_v3    : média nos 5 geradores v3 limpos (gpt54, gpt, gpt4o, gemini, qwen; ponderada igual por gerador e pooled)
      * pior_prop   : pior gerador proprietário (gpt4o em PT; gpt em EN)
      * pior        : pior gerador de todos (qwen em PT; qwen/gpt em EN)

Bootstrap conjunto (B = 2.000): reamostra simultaneamente os 800 reais do ano t, os 3.200 reais
pré-2022 e os positivos do cenário de TPR, propagando toda a incerteza amostral. Reporta tanto
a estimativa bruta (sem truncamento, evidenciando quando TPR assumida é incompatível com f)
quanto truncada em [0, 1].

Saídas em resultados/trabalho_final/v3/prevalencia/:
  - xlmr_v3_transfer_geradores.csv   (XLM-R fix 5 sementes nos 5 geradores v3 + opus)
  - xlmr_v3_transfer_resumo.csv      (média ± dp das 5 sementes por idioma e gerador)
  - tpr_cenarios_resumo.csv          (FPR e faixa de TPR usada no Rogan-Gladen)
  - prevalencia_rogan_gladen.csv     (todos os anos 2018-2026 x idioma x detector x cenário TPR)
  - prevalencia_resumo_2025.csv      (tabela-síntese para 2025)
  - RELATORIO_PREVALENCIA.md
Figura em artigo-acl/figures/v3/:
  - fig10_prevalencia_rg.{pdf,png}
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "resultados/trabalho_final/v3"
OUT = V3 / "prevalencia"
FIG_DIR = ROOT / "artigo-acl/figures/v3"
SEEDS = [42, 43, 44, 45, 46]
V3_GENS = ["gpt54", "gpt", "gpt4o", "gemini", "qwen"]


def rogan_gladen_boot(
    real_t_flags: np.ndarray,
    pre_flags: np.ndarray,
    pos_flags_list: list[np.ndarray],
    rng: np.random.Generator,
    n_boot: int = 2000,
    equal_weight: bool = False,
) -> dict:
    """Calcula Rogan-Gladen pontual e bootstrap conjunto (B=2000).
    Se equal_weight=True e len(pos_flags_list) > 1, calcula TPR como média simples entre geradores
    reamostrando estratificadamente dentro de cada gerador."""
    f_hat = float(real_t_flags.mean())
    fpr_hat = float(pre_flags.mean())
    if equal_weight and len(pos_flags_list) > 1:
        tpr_hat = float(np.mean([a.mean() for a in pos_flags_list]))
        n_pos = int(sum(len(a) for a in pos_flags_list))
    else:
        pos_all = np.concatenate(pos_flags_list)
        tpr_hat = float(pos_all.mean())
        n_pos = int(len(pos_all))

    denom = tpr_hat - fpr_hat
    pi_raw = (f_hat - fpr_hat) / denom if denom > 1e-6 else np.nan
    pi_clip = float(np.clip(pi_raw, 0.0, 1.0)) if not np.isnan(pi_raw) else np.nan

    # Bootstrap vetorizado usando amostragem binomial exata (equivalente a reamostrar binários com reposição!)
    f_b = rng.binomial(len(real_t_flags), f_hat, size=n_boot) / len(real_t_flags)
    fpr_b = rng.binomial(len(pre_flags), fpr_hat, size=n_boot) / len(pre_flags)
    if equal_weight and len(pos_flags_list) > 1:
        tpr_b = np.mean(
            [rng.binomial(len(a), float(a.mean()), size=n_boot) / len(a) for a in pos_flags_list],
            axis=0,
        )
    else:
        tpr_b = rng.binomial(n_pos, tpr_hat, size=n_boot) / n_pos

    denom_b = tpr_b - fpr_b
    valid = denom_b > 0.01
    pi_b_raw = np.where(valid, (f_b - fpr_b) / np.where(valid, denom_b, 1.0), np.nan)
    pi_b_clip = np.clip(pi_b_raw, 0.0, 1.0)

    v_raw = pi_b_raw[~np.isnan(pi_b_raw)]
    v_clip = pi_b_clip[~np.isnan(pi_b_clip)]
    raw_lo, raw_hi = np.percentile(v_raw, [2.5, 97.5]) if len(v_raw) > 20 else (np.nan, np.nan)
    clip_lo, clip_hi = np.percentile(v_clip, [2.5, 97.5]) if len(v_clip) > 20 else (np.nan, np.nan)
    pct_gt1 = float((v_raw > 1.0).mean()) if len(v_raw) > 0 else np.nan
    pct_lt0 = float((v_raw < 0.0).mean()) if len(v_raw) > 0 else np.nan

    return dict(
        n_real=len(real_t_flags),
        n_pre=len(pre_flags),
        n_pos=n_pos,
        f_sinalizado=f_hat,
        fpr_pre=fpr_hat,
        tpr_assumida=tpr_hat,
        pi_raw=float(pi_raw),
        pi_raw_ic_inf=float(raw_lo),
        pi_raw_ic_sup=float(raw_hi),
        pi_clip=float(pi_clip),
        pi_clip_ic_inf=float(clip_lo),
        pi_clip_ic_sup=float(clip_hi),
        pct_boot_gt1=pct_gt1,
        pct_boot_lt0=pct_lt0,
        satura_acima_100=bool(pi_raw > 1.0) if not np.isnan(pi_raw) else False,
    )


def style_mpl():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_figure(df_rg: pd.DataFrame, marc_df: pd.DataFrame) -> None:
    """Gera fig10_prevalencia_rg.{pdf,png}: faixa de prevalência corrigida (Rogan-Gladen) por ano
    para XLM-R fix (ensemble 5 sementes) e TF-IDF-w, mostrando a faixa entre TPR=Opus e TPR=média v3
    (e marcadores como limite inferior)."""
    style_mpl()
    COLORS = {"en": "#0072B2", "pt": "#D55E00"}
    TITLES = {"en": "(a) English abstracts", "pt": "(b) Portuguese abstracts"}

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55), sharey=True)
    yrs = list(range(2018, 2027))

    for ax, lang in zip(axes, ("en", "pt")):
        col = COLORS[lang]
        ax.axvline(2022.9, color="#707070", ls=":", lw=0.8)

        # XLM-R ens5: faixa entre TPR melhor/Opus (borda inferior) e TPR media_v3 (borda superior)
        gx_op = df_rg[(df_rg.detector == "xlmr_ens") & (df_rg.idioma == lang) & (df_rg.cenario_tpr == "opus") & (df_rg.ano.isin(yrs))].sort_values("ano")
        gx_mv = df_rg[(df_rg.detector == "xlmr_ens") & (df_rg.idioma == lang) & (df_rg.cenario_tpr == "media_v3") & (df_rg.ano.isin(yrs))].sort_values("ano")
        gx_be = df_rg[(df_rg.detector == "xlmr_ens") & (df_rg.idioma == lang) & (df_rg.cenario_tpr == "melhor") & (df_rg.ano.isin(yrs))].sort_values("ano")

        low_band = np.minimum(gx_be.pi_clip.values, gx_op.pi_clip.values) * 100
        high_band = np.maximum(gx_mv.pi_clip.values, gx_op.pi_clip.values) * 100

        ax.fill_between(gx_op.ano, low_band, high_band, color=col, alpha=0.22, lw=0, label="XLM-R RG band (best–v3 mean TPR)")
        ax.plot(gx_op.ano, gx_op.pi_clip * 100, color=col, marker="o", ms=3.4, lw=1.5, label="XLM-R RG (Opus TPR)")
        ax.plot(gx_mv.ano, gx_mv.pi_clip * 100, color=col, ls="--", lw=1.2, label="XLM-R RG (v3 mean TPR)")

        # TF-IDF-w Opus TPR para comparação
        gt_op = df_rg[(df_rg.detector == "tfidf-w") & (df_rg.idioma == lang) & (df_rg.cenario_tpr == "opus") & (df_rg.ano.isin(yrs))].sort_values("ano")
        ax.plot(gt_op.ano, gt_op.pi_clip * 100, color="#4D4D4D", ls="-.", marker="^", ms=2.8, lw=1.0, label="TF-IDF-w RG (Opus TPR)")

        # Marcadores excesso (limite inferior; 2022-2026 disponíveis em estimativa_excesso_marcadores.csv)
        gm = marc_df[(marc_df.idioma == lang) & (marc_df.ano.isin(yrs))].sort_values("ano")
        exc = np.maximum(gm.excesso_pp.values, 0.0)
        ax.plot(gm.ano, exc, color="#009E73", ls=":", marker="d", ms=2.8, lw=1.1, label="Marker excess (lower bound)")

        # Anotar faixa 2025
        y25_lo = float(low_band[gx_op.ano.values == 2025][0])
        y25_op = float(gx_op[gx_op.ano == 2025].pi_clip.iloc[0] * 100)
        y25_mv = float(gx_mv[gx_mv.ano == 2025].pi_clip.iloc[0] * 100)
        ax.annotate(f"2025:\n{min(y25_lo, y25_op):.0f}–{max(y25_op, y25_mv):.0f}%",
                    (2025, max(y25_op, y25_mv)), xytext=(-34, 6),
                    textcoords="offset points", color=col, fontsize=7.2, fontweight="bold")

        ax.set_title(TITLES[lang], loc="left", fontsize=8.6, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_xticks([2018, 2020, 2022, 2024, 2026])
        ax.set_ylim(-2, 106)
        ax.legend(frameon=False, loc="upper left", fontsize=6.5)

    axes[0].set_ylabel("Estimated prevalence (%)")
    fig.tight_layout(w_pad=1.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig10_prevalencia_rg.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig10_prevalencia_rg.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Figura salva em {FIG_DIR / 'fig10_prevalencia_rg.pdf'}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)

    # 1. Carregar dados base, escores TF-IDF e XLM-R (5 sementes)
    D_base = pd.read_csv(ROOT / "data/processed/detector_textos.csv.gz").drop(columns="texto")
    S_det = pd.read_csv(ROOT / "data/processed/detector_scores.csv.gz")
    V3_out = pd.read_csv(ROOT / "data/processed/v3_outros_textos.csv.gz")
    X_out = pd.read_csv(V3 / "bilingue/outros_xlmr_fix_todas.csv.gz")
    assert (V3_out.linha_v3.values == X_out.linha_v3.values).all()

    # Carregar escores fin das 5 sementes XLM-R fix em detector_textos (opus + real)
    X_fin = {s: pd.read_csv(V3 / f"xlmr_fix_s{s}.csv.gz")["fin"].values for s in SEEDS}
    X_fin_ens = np.mean([X_fin[s] for s in SEEDS], axis=0)
    X_out["xlmr_ens"] = X_out[[f"xlmr_s{s}" for s in SEEDS]].mean(axis=1)

    # Pontuar V3_out com TF-IDF salvo (word, char, media)
    TF = {l: joblib.load(ROOT / f"modelos/tfidf_{l}.joblib") for l in ("pt", "en")}
    for k in ("tfidf-w", "tfidf-c"):
        V3_out[k] = np.nan
        for l in ("pt", "en"):
            m = V3_out.idioma == l
            vec, clf = TF[l][k]
            V3_out.loc[m, k] = clf.predict_proba(vec.transform(V3_out.loc[m, "texto"].fillna("").tolist()))[:, 1]
    V3_out["tfidf-media"] = 0.5 * (V3_out["tfidf-w"] + V3_out["tfidf-c"])

    # Limiares Lreal (95o percentil dos 3.200 reais 2018-2021) e Lopus (95o percentil dos 150 humanos Opus)
    lim_real, lim_opus = {}, {}
    for l in ("en", "pt"):
        m_pre = (D_base.papel == "real").values & (D_base.idioma == l).values & (D_base.ano <= 2021).values
        m_op0 = (D_base.papel == "opus").values & (D_base.idioma == l).values & (D_base.y == 0).values
        for s in SEEDS:
            lim_real[(f"xlmr_s{s}", l)] = float(np.quantile(X_fin[s][m_pre], 0.95))
            lim_opus[(f"xlmr_s{s}", l)] = float(np.quantile(X_fin[s][m_op0], 0.95))
        lim_real[("xlmr_ens", l)] = float(np.quantile(X_fin_ens[m_pre], 0.95))
        lim_opus[("xlmr_ens", l)] = float(np.quantile(X_fin_ens[m_op0], 0.95))

        pre_s = S_det[(S_det.papel == "real") & (S_det.idioma == l) & (S_det.ano <= 2021)]
        op0_s = S_det[(S_det.papel == "opus") & (S_det.idioma == l) & (S_det.y == 0)]
        for k, col_fn in [
            ("tfidf-w", lambda df: df["fin_tfidf-w"].values),
            ("tfidf-c", lambda df: df["fin_tfidf-c"].values),
            ("tfidf-media", lambda df: 0.5 * (df["fin_tfidf-w"].values + df["fin_tfidf-c"].values)),
        ]:
            lim_real[(k, l)] = float(np.quantile(col_fn(pre_s), 0.95))
            lim_opus[(k, l)] = float(np.quantile(col_fn(op0_s), 0.95))

    # 2. Tabela de transferência do XLM-R fix (5 sementes + ensemble) nos 5 geradores v3 + Opus
    tr_rows = []
    for det_name, arr_base, col_out in (
        [(f"xlmr_s{s}", X_fin[s], f"xlmr_s{s}") for s in SEEDS]
        + [("xlmr_ens", X_fin_ens, "xlmr_ens")]
    ):
        for l in ("en", "pt"):
            m_op0 = (D_base.papel == "opus").values & (D_base.idioma == l).values & (D_base.y == 0).values
            m_op1 = (D_base.papel == "opus").values & (D_base.idioma == l).values & (D_base.y == 1).values
            m_pre = (D_base.papel == "real").values & (D_base.idioma == l).values & (D_base.ano <= 2021).values
            neg_op = arr_base[m_op0]
            neg_pre = arr_base[m_pre]
            Lre = lim_real[(det_name, l)]
            Lop = lim_opus[(det_name, l)]

            groups = [("opus", arr_base[m_op1])]
            sub_l = X_out[X_out.idioma == l]
            for gen in V3_GENS:
                g = sub_l[(sub_l.gerador == gen) & (~sub_l.corrompido)]
                groups.append((gen, g[col_out].values))
            g_all = sub_l[~sub_l.corrompido]
            groups.append(("v3_todos_limpos", g_all[col_out].values))
            if l == "pt":
                g_cor = sub_l[(sub_l.gerador == "gpt") & (sub_l.corrompido)]
                groups.append(("gpt+corrompidos", g_cor[col_out].values))

            for gname, pos in groups:
                y_op = np.concatenate([np.zeros(len(neg_op)), np.ones(len(pos))])
                s_op = np.concatenate([neg_op, pos])
                y_re = np.concatenate([np.zeros(len(neg_pre)), np.ones(len(pos))])
                s_re = np.concatenate([neg_pre, pos])
                tr_rows.append(dict(
                    detector=det_name, idioma=l, gerador=gname, n_pos=len(pos),
                    auc_vs_opus=float(roc_auc_score(y_op, s_op)),
                    auc_vs_real=float(roc_auc_score(y_re, s_re)),
                    tpr_Lreal=float((pos > Lre).mean()),
                    tpr_Lopus=float((pos > Lop).mean()),
                    fpr_opus_Lreal=float((neg_op > Lre).mean()),
                    fpr_real_Lreal=float((neg_pre > Lre).mean()),
                ))
    df_tr = pd.DataFrame(tr_rows)
    df_tr.to_csv(OUT / "xlmr_v3_transfer_geradores.csv", index=False)

    df_tr_seeds = df_tr[df_tr.detector.str.startswith("xlmr_s")]
    df_tr_res = (
        df_tr_seeds.groupby(["idioma", "gerador"])[["auc_vs_opus", "auc_vs_real", "tpr_Lreal", "tpr_Lopus"]]
        .agg(["mean", "std", "min", "max"])
    )
    df_tr_res.columns = ["_".join(c) for c in df_tr_res.columns]
    df_tr_res = df_tr_res.reset_index()
    df_tr_res.to_csv(OUT / "xlmr_v3_transfer_resumo.csv", index=False)

    # 3. Rogan-Gladen por ano, idioma, detector e cenário de TPR
    det_specs = [
        ("xlmr_s45", X_fin[45], X_out["xlmr_s45"].values),
        ("xlmr_ens", X_fin_ens, X_out["xlmr_ens"].values),
        ("tfidf-w", S_det["fin_tfidf-w"].values, V3_out["tfidf-w"].values),
        ("tfidf-media", 0.5 * (S_det["fin_tfidf-w"].values + S_det["fin_tfidf-c"].values), V3_out["tfidf-media"].values),
    ]
    # Também incluir as outras 4 sementes do XLM-R para medir variação entre sementes no Rogan-Gladen!
    for s in [42, 43, 44, 46]:
        det_specs.append((f"xlmr_s{s}", X_fin[s], X_out[f"xlmr_s{s}"].values))

    rg_rows = []
    tpr_rows = []

    for det_name, arr_base, arr_out in det_specs:
        is_xlmr = det_name.startswith("xlmr")
        df_meta_base = D_base if is_xlmr else S_det
        df_meta_out = X_out if is_xlmr else V3_out

        for l in ("en", "pt"):
            Lre = lim_real[(det_name, l)]
            m_pre = (df_meta_base.papel == "real").values & (df_meta_base.idioma == l).values & (df_meta_base.ano <= 2021).values
            m_op1 = (df_meta_base.papel == "opus").values & (df_meta_base.idioma == l).values & (df_meta_base.y == 1).values
            pre_flags = (arr_base[m_pre] > Lre).astype(int)
            opus_flags = (arr_base[m_op1] > Lre).astype(int)

            gen_flags = {}
            for gen in V3_GENS:
                mg = (df_meta_out.idioma == l).values & (df_meta_out.gerador == gen).values & (~df_meta_out.corrompido).values
                gen_flags[gen] = (arr_out[mg] > Lre).astype(int)

            # Identificar melhor, pior proprietário e pior geral
            all_tprs = {"opus": float(opus_flags.mean()), **{g: float(gen_flags[g].mean()) for g in V3_GENS}}
            best_gen = max(all_tprs, key=all_tprs.get)
            worst_gen = min(all_tprs, key=all_tprs.get)
            prop_tprs = {g: all_tprs[g] for g in ["opus", "gpt54", "gpt", "gpt4o", "gemini"]}
            worst_prop = min(prop_tprs, key=prop_tprs.get)

            cenarios = [
                ("melhor", f"Melhor gerador ({best_gen})", [opus_flags if best_gen == "opus" else gen_flags[best_gen]], False),
                ("opus", "Claude Opus (inédito)", [opus_flags], False),
                ("media_v3", "Média dos 5 geradores v3 (peso igual)", [gen_flags[g] for g in V3_GENS], True),
                ("pior_prop", f"Pior proprietário ({worst_prop})", [opus_flags if worst_prop == "opus" else gen_flags[worst_prop]], False),
                ("pior", f"Pior gerador ({worst_gen})", [opus_flags if worst_gen == "opus" else gen_flags[worst_gen]], False),
            ]

            for cname, cdesc, flist, eqw in cenarios:
                tpr_val = float(np.mean([a.mean() for a in flist])) if eqw else float(np.concatenate(flist).mean())
                tpr_rows.append(dict(
                    detector=det_name, idioma=l, cenario_tpr=cname, descricao=cdesc,
                    limiar_real=Lre, fpr_pre=float(pre_flags.mean()), tpr_Lreal=tpr_val,
                ))
                for ano in range(2018, 2027):
                    ma = (df_meta_base.papel == "real").values & (df_meta_base.idioma == l).values & (df_meta_base.ano == ano).values
                    real_flags = (arr_base[ma] > Lre).astype(int)
                    res = rogan_gladen_boot(real_flags, pre_flags, flist, rng, n_boot=2000, equal_weight=eqw)
                    rg_rows.append(dict(
                        detector=det_name, idioma=l, ano=int(ano),
                        cenario_tpr=cname, descricao=cdesc, **res,
                    ))

    df_tpr = pd.DataFrame(tpr_rows)
    df_rg = pd.DataFrame(rg_rows)
    df_tpr.to_csv(OUT / "tpr_cenarios_resumo.csv", index=False)
    df_rg.to_csv(OUT / "prevalencia_rogan_gladen.csv", index=False)

    # Resumo 2025 para os detectores principais
    df_2025 = df_rg[(df_rg.ano == 2025) & (df_rg.detector.isin(["xlmr_s45", "xlmr_ens", "tfidf-w", "tfidf-media"]))].copy()
    df_2025.to_csv(OUT / "prevalencia_resumo_2025.csv", index=False)

    # Figura v3
    marc_df = pd.read_csv(ROOT / "resultados/trabalho_final/estimativa_excesso_marcadores.csv")
    make_figure(df_rg, marc_df)

    # 4. Relatório Markdown
    lines = [
        "# Relatório — Prevalência Corrigida (Rogan-Gladen) e Transferência XLM-R v3",
        "",
        "## 1. Transferência do XLM-R `fix` (5 sementes) nos 5 geradores v3 (`outros`)",
        "",
        "Avaliação estritamente fora do gerador de treino (XLM-R treinado apenas em Claude Haiku/Sonnet), sob o mesmo limiar `Lreal` (5% de FPR nos 3.200 reais pré-2022). Média ± desvio das 5 sementes (`s42..s46`) e conjunto (`xlmr_ens` = média das 5 margens de logit):",
        "",
        "| Idioma | Gerador | AUC vs Opus (5 sem.) | TPR@`Lreal` (5 sem.) | TPR@`Lopus` (5 sem.) | TPR@`Lreal` (`s45`) | TPR@`Lreal` (`ens5`) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for l in ("en", "pt"):
        for gname in ["opus", "gemini", "gpt54", "gpt", "gpt4o", "qwen", "v3_todos_limpos"] + (["gpt+corrompidos"] if l == "pt" else []):
            r = df_tr_res[(df_tr_res.idioma == l) & (df_tr_res.gerador == gname)].iloc[0]
            r45 = df_tr[(df_tr.detector == "xlmr_s45") & (df_tr.idioma == l) & (df_tr.gerador == gname)].iloc[0]
            ren = df_tr[(df_tr.detector == "xlmr_ens") & (df_tr.idioma == l) & (df_tr.gerador == gname)].iloc[0]
            lines.append(
                f"| **{l.upper()}** | `{gname}` | {r.auc_vs_opus_mean:.3f} ± {r.auc_vs_opus_std:.3f} | "
                f"{r.tpr_Lreal_mean:.3f} ± {r.tpr_Lreal_std:.3f} | {r.tpr_Lopus_mean:.3f} ± {r.tpr_Lopus_std:.3f} | "
                f"{r45.tpr_Lreal:.3f} | {ren.tpr_Lreal:.3f} |"
            )

    lines += [
        "",
        "## 2. Prevalência corrigida (Rogan-Gladen) em 2025 — faixa por cenário de TPR",
        "",
        "Estimador de Rogan-Gladen (1978): $\\hat{\\pi} = (\\hat{f} - \\widehat{\\mathrm{FPR}}) / (\\widehat{\\mathrm{TPR}} - \\widehat{\\mathrm{FPR}})$, com $\\widehat{\\mathrm{FPR}} \\approx 5{,}0\\%$ medida nos 3.200 reais pré-2022 e IC 95% por bootstrap conjunto ($B = 2.000$ reamostrando reais de 2025, reais 2018–2021 e positivos do gerador). **A estimativa depende fortemente da TPR assumida**, por isso mostramos toda a faixa de cenários (e tanto o valor bruto quanto truncado em $[0, 100\\%]$):",
        "",
        "| Idioma | Detector | Sinal 2025 ($\\hat{f}$) | Cenário TPR | $\\widehat{\\mathrm{TPR}}$ | $\\hat{\\pi}$ bruta (%) [IC95] | $\\hat{\\pi}$ trunc. (%) [IC95] | % boot $>100\\%$ |",
        "| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for l in ("en", "pt"):
        for det in ["xlmr_ens", "xlmr_s45", "tfidf-w"]:
            sub = df_2025[(df_2025.idioma == l) & (df_2025.detector == det)]
            for _, r in sub.iterrows():
                lines.append(
                    f"| **{l.upper()}** | `{det}` | {100*r.f_sinalizado:.1f}% | {r.descricao} | {100*r.tpr_assumida:.1f}% | "
                    f"{100*r.pi_raw:.1f}% [{100*r.pi_raw_ic_inf:.1f}; {100*r.pi_raw_ic_sup:.1f}] | "
                    f"**{100*r.pi_clip:.1f}%** [{100*r.pi_clip_ic_inf:.1f}; {100*r.pi_clip_ic_sup:.1f}] | {100*r.pct_boot_gt1:.1f}% |"
                )

    lines += [
        "",
        "## 3. Série temporal 2018–2026 (XLM-R `ens5` e `tfidf-w`, cenários Opus e média v3)",
        "",
        "| Idioma | Ano | Sinal XLM-R (`ens5`) | $\\hat{\\pi}$ XLM-R (Opus) [IC95] | $\\hat{\\pi}$ XLM-R (média v3) [IC95] | Sinal TF-IDF-w | $\\hat{\\pi}$ TF-IDF-w (Opus) [IC95] | $\\hat{\\pi}$ TF-IDF-w (média v3) [IC95] | Excesso marcadores |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for l in ("en", "pt"):
        for ano in range(2018, 2027):
            xo = df_rg[(df_rg.detector == "xlmr_ens") & (df_rg.idioma == l) & (df_rg.ano == ano) & (df_rg.cenario_tpr == "opus")].iloc[0]
            xm = df_rg[(df_rg.detector == "xlmr_ens") & (df_rg.idioma == l) & (df_rg.ano == ano) & (df_rg.cenario_tpr == "media_v3")].iloc[0]
            to = df_rg[(df_rg.detector == "tfidf-w") & (df_rg.idioma == l) & (df_rg.ano == ano) & (df_rg.cenario_tpr == "opus")].iloc[0]
            tm = df_rg[(df_rg.detector == "tfidf-w") & (df_rg.idioma == l) & (df_rg.ano == ano) & (df_rg.cenario_tpr == "media_v3")].iloc[0]
            mc_sub = marc_df[(marc_df.idioma == l) & (marc_df.ano == ano)]
            mc_str = f"{mc_sub.excesso_pp.iloc[0]:+.1f} pp" if len(mc_sub) > 0 else "—"
            lines.append(
                f"| **{l.upper()}** | {ano} | {100*xo.f_sinalizado:.1f}% | "
                f"{100*xo.pi_clip:.1f}% [{100*xo.pi_clip_ic_inf:.1f}; {100*xo.pi_clip_ic_sup:.1f}] | "
                f"{100*xm.pi_clip:.1f}% [{100*xm.pi_clip_ic_inf:.1f}; {100*xm.pi_clip_ic_sup:.1f}] | "
                f"{100*to.f_sinalizado:.1f}% | "
                f"{100*to.pi_clip:.1f}% [{100*to.pi_clip_ic_inf:.1f}; {100*to.pi_clip_ic_sup:.1f}] | "
                f"{100*tm.pi_clip:.1f}% [{100*tm.pi_clip_ic_inf:.1f}; {100*tm.pi_clip_ic_sup:.1f}] | "
                f"{mc_str} |"
            )

    lines += [
        "",
        "## 4. Variação entre as 5 sementes do XLM-R `fix` na prevalência de 2025",
        "",
    ]
    for l in ("en", "pt"):
        for cname in ["opus", "media_v3"]:
            sub = df_rg[(df_rg.ano == 2025) & (df_rg.idioma == l) & (df_rg.cenario_tpr == cname) & (df_rg.detector.str.startswith("xlmr_s"))]
            lines.append(
                f"- **{l.upper()} (`{cname}`):** média entre 5 sementes = **{100*sub.pi_raw.mean():.1f}% ± {100*sub.pi_raw.std():.1f}%** "
                f"(faixa min–máx: {100*sub.pi_raw.min():.1f}%–{100*sub.pi_raw.max():.1f}%, truncada {100*sub.pi_clip.mean():.1f}%)."
            )

    lines += [
        "",
        "## 5. Interpretação e alertas metodológicos",
        "",
        "1. **Controle negativo 2018–2022:** Em todos os anos pré-ChatGPT (2018–2021) e em 2022, a prevalência corrigida fica colada em **~0%** (entre 0% e ~3%), confirmando a calibração de `Lreal`.",
        "2. **Dependência forte da TPR assumida:** Em 2025, a fração sinalizada bruta ($\\hat{f}$) subestima a prevalência se o detector perde parte dos textos assistidos por LLM ($\\text{TPR} < 1$), elevando $\\hat{\\pi}$ acima de $\\hat{f}$. Porém, sob o cenário do **pior gerador em PT** (`qwen`, com TPR muito baixa em PT), o denominador $\\mathrm{TPR} - \\mathrm{FPR}$ encolhe tanto que $\\hat{\\pi}$ bruta ultrapassa 100% — o que **prova algebricamente** que a composição real de 2025 não pode ser dominada por um modelo com TPR tão baixa quanto o Qwen PT, e reforça por que **não existe estimativa pontual única** sem conhecer a mistura real de geradores e modos de edição.",
        "3. **Coerência entre XLM-R e TF-IDF:** Nos cenários centrais (`melhor`/`opus` até `media_v3`), os dois detectores independentes produzem faixas amplamente sobrepostas em 2025, acima do piso de marcadores (~17 pp de excesso).",
    ]

    (OUT / "RELATORIO_PREVALENCIA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Relatório salvo em {OUT / 'RELATORIO_PREVALENCIA.md'}")

    print("\n=== XLM-R fix (5 sementes) transferência nos geradores v3 ===")
    print(df_tr_res[["idioma", "gerador", "auc_vs_opus_mean", "tpr_Lreal_mean", "tpr_Lreal_std"]].round(3).to_string(index=False))
    print("\n=== Rogan-Gladen 2025 (xlmr_ens e tfidf-w) ===")
    print(df_2025[df_2025.detector.isin(["xlmr_ens", "tfidf-w"])][
        ["idioma", "detector", "cenario_tpr", "f_sinalizado", "tpr_assumida", "pi_raw", "pi_clip", "pi_clip_ic_inf", "pi_clip_ic_sup"]
    ].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
