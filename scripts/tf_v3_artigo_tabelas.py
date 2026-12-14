"""Trabalho final v3 -- Gera TODAS as tabelas LaTeX do artigo ACL automaticamente a partir dos CSVs.

Nenhum número é digitado à mão: toda célula vem diretamente de:
  - resultados/trabalho_final/detector_metricas.csv
  - resultados/trabalho_final/estimativa_excesso_marcadores.csv
  - resultados/trabalho_final/v3/xlmr_sementes_metricas.csv
  - resultados/trabalho_final/v3/xlmr_sementes_resumo.csv
  - resultados/trabalho_final/v3/mt_tabela.csv
  - resultados/trabalho_final/v3/logo.csv
  - resultados/trabalho_final/v3/baselines/tabela_comparativa.csv
  - resultados/trabalho_final/v3/bilingue/bilingues_por_ano_v3.csv
  - resultados/trabalho_final/v3/bilingue/bilingues_xlmr_resumo_ano.csv
  - resultados/trabalho_final/v3/prevalencia/xlmr_v3_transfer_resumo.csv
  - resultados/trabalho_final/v3/prevalencia/prevalencia_rogan_gladen.csv
  - resultados/trabalho_final/v3/prevalencia/prevalencia_resumo_2025.csv

Saídas em artigo-acl/tables/:
  - tab_detectors.tex          (Tabela 1: detectores + XLM-R 5 sem. + baselines públicos)
  - tab_generators.tex         (Tabela 2: transferência entre os 6 geradores, XLM-R 5 sem. + TF-IDF + LOGO)
  - tab_prevalence.tex         (Tabela 3: Rogan-Gladen 2025 por faixa de TPR, EN e PT)
  - tab_bilingual.tex          (Tabela 4: análise bilíngue pareada 2023-2026 + pré-LLM, McNemar)
  - tab_mt.tex                 (Tabela 5: controle de tradução automática NLLB-200 e Opus-MT)
  - tab_xlmr_seeds.tex         (Apêndice: XLM-R base vs fix por semente 42..46)
  - tab_full_metrics.tex       (Apêndice: métricas completas CV + Opus de todos os detectores)
  - tab_prevalence_years.tex   (Apêndice: série anual Rogan-Gladen 2018-2026)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TF = ROOT / "resultados/trabalho_final"
V3 = TF / "v3"
TDIR = ROOT / "artigo-acl/tables"


def f3(x: float) -> str:
    return f"{x:.3f}".lstrip("0") if 0 <= x < 1 else f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}".lstrip("0") if 0 <= x < 1 else f"{x:.2f}"


def pct1(x: float) -> str:
    return f"{100*x:.1f}"


def fmt_p_tex(p: float) -> str:
    if p < 1e-10:
        return r"$<10^{-10}$"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        return rf"$<10^{{{exp+1}}}$"
    if p < 0.001:
        return r"$<0.001$"
    return f"{p:.3f}"


def write_tab(name: str, lines: list[str]) -> None:
    TDIR.mkdir(parents=True, exist_ok=True)
    p = TDIR / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {p}")


def build_tab_detectors() -> None:
    """Tabela 1 (corpo): nossos detectores + XLM-R base/fix (5 sementes) + melhores baselines públicos."""
    comp = pd.read_csv(V3 / "baselines/tabela_comparativa.csv")
    xres = pd.read_csv(V3 / "xlmr_sementes_resumo.csv").set_index(["variante", "idioma"])
    xtr = pd.read_csv(V3 / "prevalencia/xlmr_v3_transfer_resumo.csv").set_index(["idioma", "gerador"])
    dm = pd.read_csv(TF / "detector_metricas.csv")

    def get_dm(idioma, teste, modelo, col):
        return float(dm[(dm.idioma == idioma) & (dm.teste == teste) & (dm.modelo == modelo)][col].iloc[0])

    def get_c(det, idioma, col):
        return float(comp[(comp.detector == det) & (comp.idioma == idioma)][col].iloc[0])

    rows = []

    # Marker rule
    m_en_auc, m_pt_auc = get_dm("en", "opus", "regra", "auc"), get_dm("pt", "opus", "regra", "auc")
    m_en_rec, m_pt_rec = get_dm("en", "opus", "regra", "revocacao"), get_dm("pt", "opus", "regra", "revocacao")
    marc_y = pd.read_csv(TF / "estimativa_excesso_marcadores.csv")
    m25_en = float(marc_y[(marc_y.idioma == "en") & (marc_y.ano == 2025)].observado.iloc[0])
    m25_pt = float(marc_y[(marc_y.idioma == "pt") & (marc_y.ano == 2025)].observado.iloc[0])
    rows.append(
        f"Marker rule & {f2(m_en_auc)}/{f2(m_pt_auc)} & {f2(m_en_rec)}/{f2(m_pt_rec)} & --- & --- & {m25_en:.1f}/{m25_pt:.1f} \\\\"
    )

    # TF-IDF word & char
    for det, label in [("tfidf-w", "TF-IDF word"), ("tfidf-c", "TF-IDF char")]:
        rows.append(
            f"{label} & {f3(get_c(det,'en','opus_auc'))}/{f3(get_c(det,'pt','opus_auc'))} & "
            f"{f3(get_c(det,'en','opus_tpr5'))}/{f3(get_c(det,'pt','opus_tpr5'))} & "
            f"{f3(get_c(det,'en','v3_todos_limpos_auc'))}/{f3(get_c(det,'pt','v3_todos_limpos_auc'))} & "
            f"{f3(get_c(det,'en','v3_todos_limpos_tpr5'))}/{f3(get_c(det,'pt','v3_todos_limpos_tpr5'))} & "
            f"{pct1(get_c(det,'en','real_2025'))}/{pct1(get_c(det,'pt','real_2025'))} \\\\"
        )

    # XLM-R base (5 seeds)
    xb_en, xb_pt = xres.loc[("base", "en")], xres.loc[("base", "pt")]
    rows.append(
        f"XLM-R \\texttt{{base}} (5s) & {f2(xb_en.opus_auc_mean)}$\\pm${f2(xb_en.opus_auc_std)}/{f2(xb_pt.opus_auc_mean)}$\\pm${f2(xb_pt.opus_auc_std)} & "
        f"{f2(xb_en.opus_rec_Lreal_mean)}$\\pm${f2(xb_en.opus_rec_Lreal_std)}/{f2(xb_pt.opus_rec_Lreal_mean)}$\\pm${f2(xb_pt.opus_rec_Lreal_std)} & "
        f"--- & --- & {pct1(xb_en.real2025_Lreal_mean)}/{pct1(xb_pt.real2025_Lreal_mean)} \\\\"
    )

    # XLM-R fix (5 seeds)
    xf_en, xf_pt = xres.loc[("fix", "en")], xres.loc[("fix", "pt")]
    xt_en, xt_pt = xtr.loc[("en", "v3_todos_limpos")], xtr.loc[("pt", "v3_todos_limpos")]
    rows.append(
        f"\\textbf{{XLM-R \\texttt{{fix}} (5s)}} & "
        f"\\textbf{{{f3(xf_en.opus_auc_mean)}}}/\\textbf{{{f3(xf_pt.opus_auc_mean)}}} & "
        f"\\textbf{{{f3(xf_en.opus_rec_Lreal_mean)}}}/\\textbf{{{f3(xf_pt.opus_rec_Lreal_mean)}}} & "
        f"\\textbf{{{f3(xt_en.auc_vs_opus_mean)}}}/\\textbf{{{f3(xt_pt.auc_vs_opus_mean)}}} & "
        f"\\textbf{{{f3(xt_en.tpr_Lreal_mean)}}}/\\textbf{{{f3(xt_pt.tpr_Lreal_mean)}}} & "
        f"\\textbf{{{pct1(xf_en.real2025_Lreal_mean)}}}/\\textbf{{{pct1(xf_pt.real2025_Lreal_mean)}}} \\\\"
    )

    rows.append(r"\midrule")

    # Public baselines
    for det, label in [
        ("bino_falcon3_3b", "Binoculars (Falcon3-3B)"),
        ("bino_qwen15b", "Binoculars (Qwen2.5-1.5B)"),
        ("fdgpt_qwen7b_inst", "Fast-DetectGPT (Qwen-7B)"),
        ("fdgpt_pair_qwen3b", "Fast-DetectGPT (Qwen-3B)"),
        ("hf_radar", "RADAR-Vicuna-7B"),
        ("hf_chatgpt_roberta", "ChatGPT-RoBERTa (HC3)"),
    ]:
        rows.append(
            f"{label} & {f3(get_c(det,'en','opus_auc'))}/{f3(get_c(det,'pt','opus_auc'))} & "
            f"{f3(get_c(det,'en','opus_tpr5'))}/{f3(get_c(det,'pt','opus_tpr5'))} & "
            f"{f3(get_c(det,'en','v3_todos_limpos_auc'))}/{f3(get_c(det,'pt','v3_todos_limpos_auc'))} & "
            f"{f3(get_c(det,'en','v3_todos_limpos_tpr5'))}/{f3(get_c(det,'pt','v3_todos_limpos_tpr5'))} & "
            f"{pct1(get_c(det,'en','real_2025'))}/{pct1(get_c(det,'pt','real_2025'))} \\\\"
        )

    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{0.92}",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{@{}l c c c c c@{}}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{Claude Opus (unseen)} & \multicolumn{2}{c}{5 non-Claude v3 (clean)} & Real 2025 \\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}",
        r"    Detector (\EN/\PT) & AUC & TPR@$L_{\mathrm{real}}$ & AUC & TPR@$L_{\mathrm{real}}$ & Flagged (\%) \\",
        r"    \midrule",
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Supervised detectors vs.\ public zero-shot and Hugging Face baselines at the $L_{\mathrm{real}}$ threshold (5\% FPR on 3{,}200 pre-2022 real abstracts per language; values shown as \EN/\PT). XLM-R \texttt{fix} reports the 5-seed mean (sd $\le 0.007$ in Opus AUC, $\le 0.034$ in Opus TPR; per-seed breakdown in Appendix~\ref{app:metrics}). Our domain-calibrated classifiers outperform all public baselines by $+$0.26--0.32 AUC and $+$59--68 pp TPR on Opus.}",
        r"  \label{tab:detectors}",
        r"\end{table*}",
    ]
    write_tab("tab_detectors.tex", lines)


def build_tab_generators() -> None:
    """Tabela 2 (corpo): transferência entre os 6 geradores (XLM-R fix 5 sem., TF-IDF-w salvo e LOGO)."""
    xtr = pd.read_csv(V3 / "prevalencia/xlmr_v3_transfer_resumo.csv").set_index(["idioma", "gerador"])
    comp = pd.read_csv(V3 / "baselines/tabela_comparativa.csv")
    logo = pd.read_csv(V3 / "logo.csv")

    def get_c(det, lang, col):
        return float(comp[(comp.detector == det) & (comp.idioma == lang)][col].iloc[0])

    def get_logo(lang, gen, tr):
        return float(logo[(logo.idioma == lang) & (logo.gerador == gen) & (logo.treino == tr) & (logo.detector == "media")].tpr_fpr5.iloc[0])

    gens = [
        ("opus", "Claude Opus", "opus"),
        ("gemini", "Gemini-4-Neon", "gemini"),
        ("gpt54", "GPT-5.4", "gpt54"),
        ("gpt", "GPT-5.4-mini*", "gpt"),
        ("gpt4o", "GPT-4o-mini", "gpt4o"),
        ("qwen", "Qwen2.5-7B", "qwen"),
    ]
    rows = []
    for key, label, ckey in gens:
        xe, xp = xtr.loc[("en", key)], xtr.loc[("pt", key)]
        te_auc, tp_auc = get_c("tfidf-w", "en", f"{ckey}_auc"), get_c("tfidf-w", "pt", f"{ckey}_auc")
        te_tpr, tp_tpr = get_c("tfidf-w", "en", f"{ckey}_tpr5"), get_c("tfidf-w", "pt", f"{ckey}_tpr5")
        le_c, le_o, le_a = get_logo("en", key, "claude"), get_logo("en", key, "claude+outros"), get_logo("en", key, "todos")
        lp_c, lp_o, lp_a = get_logo("pt", key, "claude"), get_logo("pt", key, "claude+outros"), get_logo("pt", key, "todos")
        rows.append(
            f"{label} & {f2(xe.auc_vs_opus_mean)}/{f2(xp.auc_vs_opus_mean)} & "
            f"{pct1(xe.tpr_Lreal_mean)}/{pct1(xp.tpr_Lreal_mean)} & "
            f"{pct1(te_tpr)}/{pct1(tp_tpr)} & "
            f"{pct1(le_c)}$\\to${pct1(le_o)}$\\to${pct1(le_a)} & "
            f"{pct1(lp_c)}$\\to${pct1(lp_o)}$\\to${pct1(lp_a)} \\\\"
        )

    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{0.92}",
        r"  \setlength{\tabcolsep}{3.8pt}",
        r"  \begin{tabular}{@{}l c c c c c@{}}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{XLM-R \texttt{fix} (5s, Claude-only)} & TF-IDF-w & \multicolumn{2}{c}{TF-IDF LOGO TPR@5\% (\%) (Cl.$\to$+Oth.$\to$All)} \\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-6}",
        r"    Generator (\EN/\PT) & AUC & TPR@$L_{\mathrm{real}}$ (\%) & TPR@$L_{\mathrm{real}}$ (\%) & \EN & \PT \\",
        r"    \midrule",
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Cross-generator transfer across six generators (\EN/\PT; *GPT-5.4-mini \PT{} excludes 53 script-corrupted texts). Left: Claude-only XLM-R \texttt{fix} (5-seed mean) and saved TF-IDF-w at $L_{\mathrm{real}}$. Right: document-disjoint 5-fold LOGO retraining of the TF-IDF ensemble (Claude-only $\to$ Claude+other families $\to$ all generators). Smaller/open models in Portuguese (GPT-4o-mini, Qwen2.5-7B) remain the critical weak case across both lexical and neural detectors.}",
        r"  \label{tab:generators}",
        r"\end{table*}",
    ]
    write_tab("tab_generators.tex", lines)


def build_tab_prevalence() -> None:
    """Tabela 3 (corpo): prevalência corrigida por Rogan-Gladen em 2025 por faixa de TPR."""
    df25 = pd.read_csv(V3 / "prevalencia/prevalencia_resumo_2025.csv")
    marc = pd.read_csv(TF / "estimativa_excesso_marcadores.csv")

    scen_labels = {
        "melhor": "Best generator",
        "opus": "Claude Opus",
        "media_v3": "Mean 5 v3 gens.",
        "pior_prop": "Worst proprietary",
        "pior": "Worst (incl.\\ Qwen)",
    }

    rows = []
    for lang in ("en", "pt"):
        mc = marc[(marc.idioma == lang) & (marc.ano == 2025)].iloc[0]
        for det, dlabel in [("xlmr_ens", "XLM-R \\texttt{fix} (5s ens.)"), ("tfidf-w", "TF-IDF word")]:
            sub = df25[(df25.idioma == lang) & (df25.detector == det)].set_index("cenario_tpr")
            first = True
            for sc in ["opus", "media_v3", "pior"]:
                r = sub.loc[sc]
                raw_str = f"{100*r.pi_raw:.1f}"
                if r.pi_raw > 1.0:
                    raw_str = f"\\emph{{{100*r.pi_raw:.0f}}}$^\\dagger$"
                clip_ci = f"\\textbf{{{100*r.pi_clip:.1f}}} [{100*r.pi_clip_ic_inf:.1f}, {100*r.pi_clip_ic_sup:.1f}]"
                det_cell = f"\\multirow{{3}}{{*}}{{{dlabel}}}" if first else ""
                lang_cell = f"\\multirow{{6}}{{*}}{{\\textbf{{{lang.upper()}}}}}" if (first and det == "xlmr_ens") else ""
                f_cell = f"\\multirow{{3}}{{*}}{{{100*r.f_sinalizado:.1f}\\%}}" if first else ""
                rows.append(
                    f"{lang_cell} & {det_cell} & {f_cell} & {scen_labels[sc]} & {100*r.tpr_assumida:.1f}\\% & {raw_str}\\% & {clip_ci} \\\\"
                )
                first = False
            if det == "xlmr_ens":
                rows.append(r"\cmidrule(lr){2-7}")
        if lang == "en":
            rows.append(r"\midrule")

    m_en = float(marc[(marc.idioma == "en") & (marc.ano == 2025)].excesso_pp.iloc[0])
    m_pt = float(marc[(marc.idioma == "pt") & (marc.ano == 2025)].excesso_pp.iloc[0])

    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{0.92}",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{@{}c l c l c c c@{}}",
        r"    \toprule",
        r"    Lang. & Detector & Flagged $\hat{f}$ & Assumed TPR scenario & $\widehat{\mathrm{TPR}}$ & Raw $\hat{\pi}$ & Clipped $\hat{\pi}$ [95\% boot.\ CI] (\%) \\",
        r"    \midrule",
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}",
        rf"  \caption{{Rogan--Gladen corrected prevalence in 2025 ($\widehat{{\mathrm{{FPR}}}}\approx 5.0\%$ on 3{{,}}200 pre-2022 real abstracts; joint bootstrap $B=2{{,}}000$). Marker excess lower bound: $+{m_en:.1f}$ pp (\EN), $+{m_pt:.1f}$ pp (\PT). $^\dagger$Unclipped $\hat{{\pi}}>100\%$ occurs when the assumed worst-case TPR is too low to explain the observed flagged fraction, showing that real 2025 usage cannot be dominated by that generator and demonstrating why prevalence must be reported as a TPR-dependent band rather than a single number.}}",
        r"  \label{tab:prevalence}",
        r"\end{table*}",
    ]
    write_tab("tab_prevalence.tex", lines)


def build_tab_bilingual() -> None:
    """Tabela 4 (corpo): análise bilíngue pareada em 2023-2026 (e pré-LLM 2018-2021)."""
    df_all = pd.read_csv(V3 / "bilingue/bilingues_por_ano_v3.csv")
    df_x = pd.read_csv(V3 / "bilingue/bilingues_xlmr_resumo_ano.csv")

    rows = []
    # 2025 comparison across all instruments & thresholds
    specs = [
        ("Markers (rule)", "marcadores", "regra", False),
        ("TF-IDF-w ($L_{\\mathrm{real}}$)", "tfidf-w", "Lreal", False),
        ("TF-IDF-w ($L_{\\mathrm{bil}}$)", "tfidf-w", "Lbil", False),
        ("XLM-R \\texttt{fix} 5s ($L_{\\mathrm{real}}$)", "xlmr_res", "Lreal", True),
        ("XLM-R \\texttt{fix} 5s ($L_{\\mathrm{bil}}$)", "xlmr_res", "Lbil", True),
    ]
    for label, det, lim_n, is_res in specs:
        if is_res:
            r = df_x[(df_x.limiar == lim_n) & (df_x.ano == 2025)].iloc[0]
            rows.append(
                f"{label} & {r.pct_en_mean:.1f}$\\pm${r.pct_en_std:.1f} & {r.pct_pt_mean:.1f}$\\pm${r.pct_pt_std:.1f} & "
                f"{r.pct_so_en_mean:.1f} & {r.pct_so_pt_mean:.1f} & {r.pct_ambos_mean:.1f} & "
                f"\\textbf{{{r.diff_en_pt_mean:+.1f}}} ($\\pm${r.diff_en_pt_std:.1f}) & {r.phi_mean:.2f} & {fmt_p_tex(r.mcnemar_p_max)} \\\\"
            )
        else:
            r = df_all[(df_all.detector == det) & (df_all.limiar == lim_n) & (df_all.ano == 2025)].iloc[0]
            rows.append(
                f"{label} & {r.pct_en:.1f} & {r.pct_pt:.1f} & "
                f"{r.pct_so_en:.1f} & {r.pct_so_pt:.1f} & {r.pct_ambos:.1f} & "
                f"\\textbf{{{r.diff_en_pt:+.1f}}} [{r.diff_ic_inf:+.1f},{r.diff_ic_sup:+.1f}] & {r.phi:.2f} & {fmt_p_tex(r.mcnemar_p)} \\\\"
            )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{@{}l}{\emph{Yearly trajectory --- XLM-R \texttt{fix} 5-seed mean ($L_{\mathrm{real}}$)}} \\")
    for ano in [2022, 2023, 2024, 2025, 2026]:
        r = df_x[(df_x.limiar == "Lreal") & (df_x.ano == ano)].iloc[0]
        rows.append(
            f"{ano} ($n={int(r.n):,}$)".replace(",", "{,}") +
            f" & {r.pct_en_mean:.1f} & {r.pct_pt_mean:.1f} & "
            f"{r.pct_so_en_mean:.1f} & {r.pct_so_pt_mean:.1f} & {r.pct_ambos_mean:.1f} & "
            f"{r.diff_en_pt_mean:+.1f} ($\\pm${r.diff_en_pt_std:.1f}) & {r.phi_mean:.2f} & {fmt_p_tex(r.mcnemar_p_max)} \\\\"
        )

    n25 = int(df_x[(df_x.limiar == "Lreal") & (df_x.ano == 2025)].n.iloc[0])
    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{0.92}",
        r"  \setlength{\tabcolsep}{3.8pt}",
        r"  \begin{tabular}{@{}l c c c c c c c c@{}}",
        r"    \toprule",
        r"    Instrument / Year & \EN{} (\%) & \PT{} (\%) & \EN{} only & \PT{} only & Both & $\Delta$(\EN$-$\PT) [CI/sd] & $\phi$ & McNemar $p$ \\",
        r"    \midrule",
        rf"    \multicolumn{{9}}{{@{{}}l}}{{\emph{{Reference year 2025 ($n={n25:,}$ paired SOL papers)}}}} \\".replace(",", "{,}"),
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Paired bilingual analysis across 17{,}685 SOL papers having both \PT{} and \EN{} abstracts. Top: comparison across instruments and threshold calibrations ($L_{\mathrm{real}}$ vs.\ $L_{\mathrm{bil}}$, recalibrated to exact 5.0\% FPR on 5{,}402 pre-LLM bilingual pairs) in 2025. Bottom: yearly trajectory of XLM-R \texttt{fix} (5-seed mean; $p$ is the worst-case exact McNemar $p$ across all 5 seeds). Both supervised detectors confirm $\EN > \PT$ ($p<10^{-10}$), reversing the marker-only ordering and aligning with the Korean pattern \citep{lee2026korean}.}",
        r"  \label{tab:bilingual}",
        r"\end{table*}",
    ]
    write_tab("tab_bilingual.tex", lines)


def build_tab_mt() -> None:
    """Tabela 5 (corpo): controle de tradução automática (NLLB-200 e Opus-MT)."""
    mt = pd.read_csv(V3 / "mt_tabela.csv")
    dm = pd.read_csv(TF / "detector_metricas.csv")
    D_base = pd.read_csv(ROOT / "data/processed/detector_textos.csv.gz", usecols=["idioma", "y"])
    X45 = pd.read_csv(V3 / "xlmr_fix_s45.csv.gz")
    comp = pd.read_csv(V3 / "baselines/tabela_comparativa.csv")

    def get_mt(sis, dir_, det, lim_n):
        return mt[(mt.sistema_mt == sis) & (mt.direcao == dir_) & (mt.detector == det) & (mt.limiar == lim_n)].iloc[0]

    # Exact TPR@5%FPR on held-out LLM translate (sm_traduzir) for xlmr_fix_s45 (consistent with fig4_controle_mt!)
    xlmr_llm_tr = {}
    for l in ("en", "pt"):
        m_st = (D_base.idioma == l).values & (~X45.sm_traduzir.isna().values)
        s_neg = X45.sm_traduzir.values[m_st & (D_base.y == 0).values]
        s_pos = X45.sm_traduzir.values[m_st & (D_base.y == 1).values]
        L5 = np.quantile(s_neg, 0.95)
        xlmr_llm_tr[l] = float((s_pos > L5).mean())

    tf_llm_tr = {
        l: float(dm[(dm.idioma == l) & (dm.teste == "sem-modo:traduzir") & (dm.modelo == "tfidf-w")].revocacao.iloc[0])
        for l in ("en", "pt")
    }
    mk_llm_tr = {
        l: float(dm[(dm.idioma == l) & (dm.teste == "sem-modo:traduzir") & (dm.modelo == "regra")].revocacao.iloc[0])
        for l in ("en", "pt")
    }
    # Real 2025 for fix_s45 and tfidf-w and markers
    xmet = pd.read_csv(V3 / "xlmr_sementes_metricas.csv")
    r25_x = {l: float(xmet[(xmet.variante == "fix") & (xmet.seed == 45) & (xmet.idioma == l)].real2025_Lreal.iloc[0]) for l in ("en", "pt")}
    r25_t = {l: float(comp[(comp.detector == "tfidf-w") & (comp.idioma == l)].real_2025.iloc[0]) for l in ("en", "pt")}
    marc = pd.read_csv(TF / "estimativa_excesso_marcadores.csv")
    r25_m = {l: float(marc[(marc.idioma == l) & (marc.ano == 2025)].observado.iloc[0]) / 100.0 for l in ("en", "pt")}

    def cell_ci(r):
        return f"{100*r.sinal_traduzido:.1f} [{100*r.trad_ic95_inf:.1f},{100*r.trad_ic95_sup:.1f}]"

    # Human original averages from NLLB rows (same 500 human originals per language)
    h_en_m = get_mt("nllb", "en->pt", "marcadores", "regra").sinal_original
    h_pt_m = get_mt("nllb", "pt->en", "marcadores", "regra").sinal_original
    h_en_t = get_mt("nllb", "en->pt", "tfidf-w", "Lreal").sinal_original
    h_pt_t = get_mt("nllb", "pt->en", "tfidf-w", "Lreal").sinal_original
    h_en_x = get_mt("nllb", "en->pt", "xlmr", "Lreal").sinal_original
    h_pt_x = get_mt("nllb", "pt->en", "xlmr", "Lreal").sinal_original

    rows = [
        f"Human pre-2022 orig. & \\EN/\\PT & {100*h_en_m:.1f}/{100*h_pt_m:.1f} & {100*h_en_t:.1f}/{100*h_pt_t:.1f} & {100*h_en_x:.1f}/{100*h_pt_x:.1f} \\\\",
        r"\midrule",
        f"NLLB-200 (MT) & \\EN$\\to$\\PT & {cell_ci(get_mt('nllb','en->pt','marcadores','regra'))} & {cell_ci(get_mt('nllb','en->pt','tfidf-w','Lreal'))} & {cell_ci(get_mt('nllb','en->pt','xlmr','Lreal'))} \\\\",
        f"Opus-MT (MT)  & \\EN$\\to$\\PT & {cell_ci(get_mt('opus','en->pt','marcadores','regra'))} & {cell_ci(get_mt('opus','en->pt','tfidf-w','Lreal'))} & {cell_ci(get_mt('opus','en->pt','xlmr','Lreal'))} \\\\",
        f"NLLB-200 (MT) & \\PT$\\to$\\EN & {cell_ci(get_mt('nllb','pt->en','marcadores','regra'))} & {cell_ci(get_mt('nllb','pt->en','tfidf-w','Lreal'))} & {cell_ci(get_mt('nllb','pt->en','xlmr','Lreal'))} \\\\",
        f"Opus-MT (MT)  & \\PT$\\to$\\EN & {cell_ci(get_mt('opus','pt->en','marcadores','regra'))} & {cell_ci(get_mt('opus','pt->en','tfidf-w','Lreal'))} & {cell_ci(get_mt('opus','pt->en','xlmr','Lreal'))} \\\\",
        r"\midrule",
        f"LLM translate (LOMO) & \\EN$\\to$\\PT & {100*mk_llm_tr['pt']:.1f} & {100*tf_llm_tr['pt']:.1f} & {100*xlmr_llm_tr['pt']:.1f} \\\\",
        f"LLM translate (LOMO) & \\PT$\\to$\\EN & {100*mk_llm_tr['en']:.1f} & {100*tf_llm_tr['en']:.1f} & {100*xlmr_llm_tr['en']:.1f} \\\\",
        f"Real 2025 abstracts & \\EN/\\PT & {100*r25_m['en']:.1f}/{100*r25_m['pt']:.1f} & {100*r25_t['en']:.1f}/{100*r25_t['pt']:.1f} & {100*r25_x['en']:.1f}/{100*r25_x['pt']:.1f} \\\\",
    ]

    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{2.8pt}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \begin{tabular}{@{}l c c c c@{}}",
        r"    \toprule",
        r"    Condition & Dir. & Markers (\%) & TF-IDF-w (\%) & XLM-R \texttt{s45} (\%) \\",
        r"    \midrule",
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"  \caption{Machine-translation control ($n=500$ pre-2022 human abstracts per direction, 95\% bootstrap CIs; target-language detectors at $L_{\mathrm{real}}$). Classical MT triggers markers in $\le 3.0\%$ and classifiers in 5.8--15.0\%, well below LLM translations (26.5--49.7\% at exact 5\% FPR) and real 2025 abstracts (37.6--59.1\%).}",
        r"  \label{tab:mt}",
        r"\end{table}",
    ]
    write_tab("tab_mt.tex", lines)


def build_tab_appendix_seeds() -> None:
    """Apêndice: resultados por semente do XLM-R base vs fix (sementes 42..46)."""
    df = pd.read_csv(V3 / "xlmr_sementes_metricas.csv")
    df = df[df.variante.isin(["base", "fix"])].sort_values(["variante", "seed", "idioma"])

    rows = []
    for var in ["base", "fix"]:
        for s in [42, 43, 44, 45, 46]:
            en = df[(df.variante == var) & (df.seed == s) & (df.idioma == "en")].iloc[0]
            pt = df[(df.variante == var) & (df.seed == s) & (df.idioma == "pt")].iloc[0]
            ep = "---" if pd.isna(en.final_melhor_epoca) else str(int(en.final_melhor_epoca))
            tag = f"\\texttt{{{var}}} s{s}" + ("*" if (var == "fix" and s == 45) else "")
            rows.append(
                f"{tag} & {int(en.folds_nao_convergiram)}/5 & {int(en.reinicios)} & {en.final_perda:.3f} ({ep}) & "
                f"{f3(en.cv_auc)}/{f3(pt.cv_auc)} & {f3(en.opus_auc)}/{f3(pt.opus_auc)} & "
                f"{f3(en.opus_rec_Lreal)}/{f3(pt.opus_rec_Lreal)} & {pct1(en.real2025_Lreal)}/{pct1(pt.real2025_Lreal)} \\\\"
            )
        if var == "base":
            rows.append(r"\midrule")

    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \renewcommand{\arraystretch}{0.92}",
        r"  \setlength{\tabcolsep}{3.8pt}",
        r"  \begin{tabular}{@{}l c c c c c c c@{}}",
        r"    \toprule",
        r"    Run (\EN/\PT) & Fail folds & Restarts & Final loss (ep.) & CV AUC & Opus AUC & Opus TPR@$L_{\mathrm{real}}$ & Real 2025 (\%) \\",
        r"    \midrule",
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Per-seed XLM-R fine-tuning stability (seeds 42--46, \texttt{fp32} logit margins). \texttt{base} suffers 5/25 failed CV folds and 2/5 collapsed final models (seeds 43, 44); \texttt{fix} eliminates all failures (0/25 folds, 0/5 final models; 1 automatic restart). *Seed 45 selected by highest mean CV AUC without peeking at Opus.}",
        r"  \label{tab:xlmr-seeds}",
        r"\end{table*}",
    ]
    write_tab("tab_xlmr_seeds.tex", lines)


def build_tab_appendix_full_metrics() -> None:
    """Apêndice: métricas completas CV + Opus de todos os detectores."""
    dm = pd.read_csv(TF / "detector_metricas.csv")
    xres = pd.read_csv(V3 / "xlmr_sementes_resumo.csv").set_index(["variante", "idioma"])

    models = [
        ("regra", "Marker rule"),
        ("bow-rf", "BoW + RF"),
        ("tfidf-w", "TF-IDF words + LR"),
        ("tfidf-c", "TF-IDF chars + LR"),
        ("estilo", "Stylometry + GB"),
        ("emb", "Embeddings + LR"),
    ]
    rows = []
    for m, label in models:
        e_cv = dm[(dm.idioma == "en") & (dm.teste == "cv") & (dm.modelo == m)].iloc[0]
        p_cv = dm[(dm.idioma == "pt") & (dm.teste == "cv") & (dm.modelo == m)].iloc[0]
        e_op = dm[(dm.idioma == "en") & (dm.teste == "opus") & (dm.modelo == m)].iloc[0]
        p_op = dm[(dm.idioma == "pt") & (dm.teste == "opus") & (dm.modelo == m)].iloc[0]
        rows.append(
            f"{label} & {f2(e_cv.precisao)} & {f2(p_cv.precisao)} & {f2(e_cv.revocacao)} & {f2(p_cv.revocacao)} & "
            f"{f2(e_cv.f1)} & {f2(p_cv.f1)} & {f3(e_cv.auc)} & {f3(p_cv.auc)} & {f3(e_op.auc)} & {f3(p_op.auc)} \\\\"
        )
    xf_e, xf_p = xres.loc[("fix", "en")], xres.loc[("fix", "pt")]
    rows.append(
        f"XLM-R \\texttt{{fix}} (5s mean) & --- & --- & {f2(xf_e.cv_rec5_mean)} & {f2(xf_p.cv_rec5_mean)} & "
        f"--- & --- & {f3(xf_e.cv_auc_mean)} & {f3(xf_p.cv_auc_mean)} & {f3(xf_e.opus_auc_mean)} & {f3(xf_p.opus_auc_mean)} \\\\"
    )

    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular}{@{}l cc cc cc cc cc@{}}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{Precision} & \multicolumn{2}{c}{Recall} & \multicolumn{2}{c}{F1} & \multicolumn{2}{c}{AUC (CV)} & \multicolumn{2}{c}{AUC (Opus)}\\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"    Detector & \EN & \PT & \EN & \PT & \EN & \PT & \EN & \PT & \EN & \PT\\",
        r"    \midrule",
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{All supervised detectors: document-grouped 5-fold CV at 5\% FPR and AUC on held-out Claude Opus.}",
        r"  \label{tab:full-metrics}",
        r"\end{table*}",
    ]
    write_tab("tab_full_metrics.tex", lines)


def build_tab_appendix_prevalence_years() -> None:
    """Apêndice: série anual Rogan-Gladen 2018-2026."""
    rg = pd.read_csv(V3 / "prevalencia/prevalencia_rogan_gladen.csv")
    marc = pd.read_csv(TF / "estimativa_excesso_marcadores.csv")

    rows = []
    for lang in ("en", "pt"):
        for ano in range(2018, 2027):
            xo = rg[(rg.detector == "xlmr_ens") & (rg.idioma == lang) & (rg.ano == ano) & (rg.cenario_tpr == "opus")].iloc[0]
            xm = rg[(rg.detector == "xlmr_ens") & (rg.idioma == lang) & (rg.ano == ano) & (rg.cenario_tpr == "media_v3")].iloc[0]
            to = rg[(rg.detector == "tfidf-w") & (rg.idioma == lang) & (rg.ano == ano) & (rg.cenario_tpr == "opus")].iloc[0]
            tm = rg[(rg.detector == "tfidf-w") & (rg.idioma == lang) & (rg.ano == ano) & (rg.cenario_tpr == "media_v3")].iloc[0]
            mc_sub = marc[(marc.idioma == lang) & (marc.ano == ano)]
            mc_str = f"{float(mc_sub.excesso_pp.iloc[0]):+.1f}" if len(mc_sub) > 0 else "---"
            lcell = f"\\multirow{{9}}{{*}}{{\\textbf{{{lang.upper()}}}}}" if ano == 2018 else ""
            rows.append(
                f"{lcell} & {ano} & {100*xo.f_sinalizado:.1f} & "
                f"{100*xo.pi_clip:.1f} [{100*xo.pi_clip_ic_inf:.1f},{100*xo.pi_clip_ic_sup:.1f}] & "
                f"{100*xm.pi_clip:.1f} [{100*xm.pi_clip_ic_inf:.1f},{100*xm.pi_clip_ic_sup:.1f}] & "
                f"{100*to.f_sinalizado:.1f} & "
                f"{100*to.pi_clip:.1f} [{100*to.pi_clip_ic_inf:.1f},{100*to.pi_clip_ic_sup:.1f}] & "
                f"{100*tm.pi_clip:.1f} [{100*tm.pi_clip_ic_inf:.1f},{100*tm.pi_clip_ic_sup:.1f}] & "
                f"{mc_str} \\\\"
            )
        if lang == "en":
            rows.append(r"\midrule")

    lines = [
        r"% Auto-generated by scripts/tf_v3_artigo_tabelas.py — DO NOT EDIT BY HAND",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{@{}c c c c c c c c c@{}}",
        r"    \toprule",
        r"    Lang. & Year & XLM-R $\hat{f}$ & XLM-R RG (Opus) & XLM-R RG (v3 mean) & TF-IDF $\hat{f}$ & TF-IDF RG (Opus) & TF-IDF RG (v3 mean) & Markers (pp) \\",
        r"    \midrule",
    ] + [f"    {r}" for r in rows] + [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Yearly Rogan--Gladen corrected prevalence (\%; clipped to $[0,100\%]$ with 95\% joint bootstrap CIs) for XLM-R \texttt{fix} (5-seed ensemble) and TF-IDF-w, alongside marker excess (pp). Pre-2023 values stay near 0\% across all detectors and scenarios.}",
        r"  \label{tab:prevalence-years}",
        r"\end{table*}",
    ]
    write_tab("tab_prevalence_years.tex", lines)


def main() -> None:
    build_tab_detectors()
    build_tab_generators()
    build_tab_prevalence()
    build_tab_bilingual()
    build_tab_mt()
    build_tab_appendix_seeds()
    build_tab_appendix_full_metrics()
    build_tab_appendix_prevalence_years()
    print("[OK] Todas as 8 tabelas LaTeX geradas em artigo-acl/tables/")


if __name__ == "__main__":
    main()
