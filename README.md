# Phishing URL Risk Analytics 🛡️

[![CI](https://github.com/thelimmp/phishing-url-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/thelimmp/phishing-url-analytics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)

End-to-end **Phishing URL Detection & Probabilistic Risk Analytics** platform built on a stratified 10,000-URL sample of the **PhiUSIIL Phishing URL Dataset** (UCI ML Repository ID `967`). It combines exploratory statistics, OLS regression with VIF diagnostics, K-Means clustering, leak-free supervised Machine Learning, Bayesian Likelihood Ratios (`LR+ / LR−`), an interactive **Streamlit** dashboard (with **batch CSV/URL scoring**), and a **CLI**.

**Author:** Andersson C. ([@thelimmp](https://github.com/thelimmp)) · Systems Engineering, UNA Puno, Peru

---

## Key Features

- **Anti-Leakage Audit:** Explicitly excludes `URLSimilarityIndex`, redundant `URLLength` paired with `DomainLength`, and biased `IsHTTPS` from ML training (`tests/` enforces this automatically).
- **Statistical & Unsupervised Foundation:** Spearman correlation, OLS multiple regression ($R^2 = 0.6262$, max $\text{VIF} = 2.526 < 5$), and Z-score K-Means ($K=4$) isolating high-risk URL clusters without labels.
- **Supervised Pipeline & Bayesian Risk Lab:** Random Forest, Logistic Regression, and Decision Tree compared against a dummy baseline with interactive threshold tuning, confusion matrix, `LR+` / `LR−`, and pre-test → post-test risk updates.
- **Real-Time & Batch Scoring:** Single-URL risk gauge plus **Batch URL / CSV evaluation** inside the Streamlit dashboard and via `python -m src.cli`.
- **Reproducible & Tested:** Colab notebook, serialized `Pipeline` bundles, `pytest` suite, Dockerfile/Compose, and GitHub Actions CI.

---

## Model Benchmark (Test Set, `n = 2,500`)

| Model | CV ROC-AUC (5-Fold) | Test ROC-AUC | Accuracy | Sensitivity | Specificity | Precision (VPP) | `LR+` | `LR−` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Dummy) | 0.5000 | 0.5000 | 57.20% | 0.00% | 100.00% | 0.00% | — | 1.0000 |
| Decision Tree | 0.9633 | 0.9616 | 87.00% | 96.07% | 80.21% | 78.41% | 4.85 | 0.0489 |
| Logistic Regression | 0.9824 | 0.9802 | 92.04% | 90.47% | 93.22% | 90.89% | 13.34 | 0.1023 |
| **Random Forest (Winner)** | **0.9901** | **0.9887** | **93.36%** | **89.25%** | **96.43%** | **94.93%** | **25.03** | **0.1115** |

### Recommended 3-Zone SOC Policy (Random Forest)

| Zone | Probability Range | Operational Action | Evidence |
| :--- | :---: | :--- | :--- |
| 🔴 **Red** | `p ≥ 0.70` | Auto-block at firewall/proxy & log SOC incident | VPP **98.94%**, `LR+ = 124.88` (9 FP / 2,500 URLs) |
| 🟡 **Amber** | `0.45 ≤ p < 0.70` | Quarantine / interstitial warning & analyst triage | Sens. **97.10%**, `LR+ = 14.03`, `LR− = 0.0311` |
| 🟢 **Green** | `p < 0.45` | Allow traffic under routine monitoring | VPN **97.72%**, residual risk **2.28%** |

---

## Visual Highlights

| ROC & Confusion Matrix | Threshold & Likelihood Ratios (`LR+/LR−`) | K-Means Cluster Risk Profiles |
| :---: | :---: | :---: |
| ![ROC and CM](05_figuras/08_evaluacion_modelos_roc_cm.png) | ![Thresholds and LR](05_figuras/09_umbrales_lr_riesgo.png) | ![Cluster Profiles](05_figuras/07_perfiles_cluster_riesgo.png) |

---

## Quick Start

### 1. Local Setup (Python / Streamlit)

```bash
git clone https://github.com/thelimmp/phishing-url-analytics.git
cd phishing-url-analytics
pip install -r requirements.txt
streamlit run 04_dashboard/app.py
```

Open `http://localhost:8501` in your browser.

### 2. CLI Usage (Single, Multiple, or Batch CSV)

```bash
# Score URLs directly
python -m src.cli https://www.unap.edu.pe "http://secure-bcp-pe.verify-account9481.xyz/login?id=221"

# JSON output
python -m src.cli https://www.unap.edu.pe --json

# Batch-score a CSV file and export report
python -m src.cli --csv urls.csv --column URL --threshold 0.45 --out results.csv
```

### 3. Docker Compose

```bash
docker compose up --build
```

### 4. Tests

```bash
pytest -v
```

### 5. Deploy on Streamlit Community Cloud

Select this repository on [share.streamlit.io](https://share.streamlit.io), branch `main`, main file `04_dashboard/app.py`.

---

## Repository Structure

```text
phishing-url-analytics/
├── .github/workflows/ci.yml        # GitHub Actions CI (pytest + CLI + Compose check)
├── .streamlit/config.toml          # Unified Streamlit theme configuration
├── 01_datos/
│   ├── diccionario_datos.md        # Variable dictionary & data-leakage audit
│   ├── generar_muestra_uci.py      # Reproducible stratified sampler (UCI ID 967)
│   ├── raw/phiusiil_sample_10k.csv # 10,000-URL reproducible sample
│   └── processed/                  # Analytical dataset & test predictions (n=2,500)
├── 02_notebooks/                   # Full executed Google Colab notebook
├── 03_modelos/                     # Serialized pipelines (.joblib), metrics & CSV tables
├── 04_dashboard/app.py             # 5-section interactive Streamlit dashboard + batch tab
├── 05_figuras/                     # High-resolution analytical figures
├── src/
│   ├── analytics.py                # Feature extraction, Bayesian metrics, SOC & batch engine
│   └── cli.py                      # Command-line URL / CSV scorer
├── tests/                          # pytest suite (features, LR+/LR-, anti-leakage, CLI)
├── Dockerfile
├── docker-compose.yml
├── LICENSE
└── requirements.txt
```

---

## Resumen en Español

Plataforma integral de **detección y evaluación probabilística de riesgo de URLs phishing** desarrollada sobre una muestra estratificada de 10,000 URLs del dataset oficial **PhiUSIIL (UCI ID 967)**. Incluye auditoría anti-*data leakage*, regresión lineal múltiple (OLS + VIF), clustering K-Medias ($K=4$), comparación de modelos supervisados (Random Forest ganador con **ROC-AUC = 0.9887**), laboratorio bayesiano `LR+ / LR−`, política operativa SOC de 3 zonas, evaluador en vivo y **evaluación por lote (CSV / múltiples URLs)** tanto en Streamlit como por CLI, con pruebas `pytest`, Docker y CI.

---

## License

Released under the [MIT License](LICENSE). Dataset credit: Prasad, A., & Chandra, S. (2024), *PhiUSIIL Phishing URL Dataset* (UCI ML Repository ID `967`, *Computers & Security*, 136, 103545).
