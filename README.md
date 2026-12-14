# Measuring LLM-Assisted Writing in Brazilian Computer Science Abstracts (Anonymous Artifact)

This anonymous artifact accompanies the ACL Rolling Review (ARR) submission:
**"Measuring LLM-Assisted Writing in Brazilian Computer Science Abstracts: Portuguese, English, and the Bilingual Gap"**.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── metadata/
│   └── corpus_ids_metadata.csv.gz   # 107,335 abstract records (IDs, DOIs, source, year, language, bilingual flag, venue; NO raw text or author names)
├── results/                         # 32 aggregate & derived CSV tables backing every table and figure in the paper
│   ├── marcadores.csv
│   ├── estimativa_excesso_marcadores.csv
│   ├── detector_metricas.csv
│   ├── clusters_resumo.csv
│   ├── clusters_alternativas.csv
│   ├── queda2026_decomposicao.csv
│   └── v3/
│       ├── xlmr_sementes_*.csv      # 5-seed stabilized XLM-R (base vs. fix, seeds 42-46)
│       ├── mt_tabela.csv            # Classical MT control (NLLB-200 & Opus-MT)
│       ├── transfer_joblib*.csv     # Saved TF-IDF transfer across 6 generators
│       ├── logo*.csv                # Document-disjoint 5-fold LOGO retraining
│       ├── baselines/               # 9 public baselines (Binoculars, Fast-DetectGPT, RADAR, ChatGPT-RoBERTa)
│       ├── bilingue/                # Paired bilingual analysis on 17,685 SOL papers (McNemar + bootstrap CIs)
│       └── prevalencia/             # XLM-R 5-seed cross-generator transfer & Rogan-Gladen prevalence bands
└── scripts/                         # 34 Python scripts for harvesting, training, evaluation, tables, and figures
```

## Data Licensing and Redistribution Policy

- **OpenAlex metadata (`fonte == "openalex"`):** Released by OpenAlex under **CC0 1.0 Universal** (`https://docs.openalex.org/how-to-use-the-api/api-overview`). Abstracts can be deterministically re-harvested via the public OpenAlex API (`abstract_inverted_index`).
- **SOL / SBC OpenLib (`fonte == "sol"`):** Proceedings and journals hosted at `https://sol.sbc.org.br` are open access under heterogeneous per-venue Creative Commons licences (typically CC BY 4.0 under SBC's Publication Authorization Term; some journals such as JBCS use CC BY-NC), and OAI-PMH records across 2015--2026 omit a uniform `dc:rights` field.
- **No raw abstract texts are redistributed here.** To respect heterogeneous upstream licences conservatively, this package releases only public scholarly identifiers/DOIs (`metadata/corpus_ids_metadata.csv.gz`), non-textual derived results (`results/`), and full harvesting/analysis scripts (`scripts/`).

## Reproducing Tables, Figures, and Full Pipeline

### 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Re-harvesting the corpus (optional; required only to rerun from raw texts)

```bash
python scripts/tf_coleta_sol_oai.py
python scripts/tf_parse_sol_oai.py
python scripts/tf_coleta_openalex.py
python scripts/tf_base_unificada.py
```

### 3. Main experiments (v3)

- **Excess-vocabulary markers, topic clusters, and 2026 turnover:** `tf_excesso_vocabulario.py`, `tf_clusterizacao.py`, `tf_clusterizacao_alternativas.py`, `tf_queda2026.py`.
- **Supervised detectors & 5-seed stabilized XLM-R (`fp32` logit margins):** `tf_detector.py`, `tf_v3_xlmr_sementes.py`, `tf_v3_xlmr_aval_sementes.py`.
- **Multi-generator benchmark (GPT-5.4, GPT-5.4-mini, GPT-4o-mini, Gemini, Qwen2.5-7B-Instruct):** `tf_v3_gera.py`, `tf_v3_gera_local.py`, `tf_v3_dados.py`, `tf_v3_avalia.py`.
- **Public baselines (Binoculars, Fast-DetectGPT, RADAR, ChatGPT-RoBERTa):** `tf_v3_baseline_prepara.py`, `tf_v3_baseline_lm.py`, `tf_v3_baseline_hfclf.py`, `tf_v3_baseline_avalia.py`.
- **Classical MT control (NLLB-200-distilled-600M & Opus-MT):** `tf_v3_traduzir_mt.py`, `tf_v3_mt_xlmr_pontua.py`, `tf_v3_mt_aval.py`.
- **Paired bilingual analysis (17,685 SOL pairs, McNemar tests):** `tf_v3_bilingue_prepara.py`, `tf_v3_bilingue_xlmr_pontua.py`, `tf_v3_bilingue_avalia.py`.
- **Rogan--Gladen prevalence correction (joint bootstrap, $B=2,000$):** `tf_v3_prevalencia.py`.
- **Paper figures and LaTeX tables:** `tf_v3_figuras.py`, `tf_v3_figuras_apendice.py`, `tf_v3_artigo_tabelas.py`.

## Hardware and Software Used

All GPU experiments ran on a single NVIDIA GeForce RTX 5060 (8 GB VRAM, PyTorch 2.11 + CUDA 12.8, `transformers 5.24.1`, `bitsandbytes 0.51.0`).

## Ethics Note

All analyses report strictly aggregate population-level statistics. Detectors must not be used to evaluate or accuse individual papers or authors.
