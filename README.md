# Phishing URL Risk Analytics 🛡️

[![CI](https://github.com/thelimmp/phishing-url-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/thelimmp/phishing-url-analytics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-10B981?style=flat-square)

Plataforma integral de **detección y evaluación probabilística de riesgo de URLs phishing** construida sobre una muestra estratificada de **10,000 URLs** del dataset oficial **PhiUSIIL (UCI ML Repository ID `967`)**. Combina estadística aplicada, regresión OLS con diagnóstico VIF, clustering K-Medias (`K=4`), modelos supervisados sin fuga de información (*data leakage*), razones de verosimilitud bayesianas (`LR+ / LR−`), escáner en vivo explicable, **evaluación por lote (CSV)** y CLI.

## Características principales

- **Escáner en vivo como pantalla principal:** medidor tipo velocímetro, 4 escenarios demo en 1 clic, guía visual de 3 pasos y bloque **"¿Por qué obtuvo este puntaje?"** con señales de riesgo vs. señales legítimas.
- **Evaluación por lote (Batch / CSV):** pega múltiples URLs o sube un `.csv` para clasificar hasta 1,000 enlaces bajo la política SOC de 3 zonas y descargar el reporte.
- **Auditoría anti-*data leakage*:** excluye explícitamente `URLSimilarityIndex`, `URLLength` redundante junto a `DomainLength` e `IsHTTPS` (verificado automáticamente en `pytest`).
- **Base estadística y no supervisada:** correlación de Spearman, regresión múltiple OLS (`R² = 0.6262`, `VIF máx = 2.526 < 5`) y K-Medias (`K=4`) que aísla perfiles de riesgo sin etiquetas.
- **Modo oscuro / claro y CLI:** interfaz moderna en Streamlit con interruptor de tema y script `python -m src.cli` con salida tabular o JSON.

## Resultados y métricas (`n = 2,500` prueba)

| Modelo | CV ROC-AUC (5-Fold) | ROC-AUC (Test) | Accuracy | Sensibilidad | Especificidad | Precisión (VPP) | `LR+` | `LR−` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Dummy) | 0.5000 | 0.5000 | 57.20 % | 0.00 % | 100.00 % | 0.00 % | — | 1.0000 |
| Árbol de Decisión | 0.9633 | 0.9616 | 87.00 % | 96.07 % | 80.21 % | 78.41 % | 4.85 | 0.0489 |
| Regresión Logística | 0.9824 | 0.9802 | 92.04 % | 90.47 % | 93.22 % | 90.89 % | 13.34 | 0.1023 |
| **Random Forest (Ganador)** | **0.9901** | **0.9887** | **93.36 %** | **89.25 %** | **96.43 %** | **94.93 %** | **25.03** | **0.1115** |

### Política operativa SOC en 3 zonas (Random Forest)

| Zona | Rango de probabilidad | Acción recomendada | Evidencia estadística |
| :--- | :---: | :--- | :--- |
| 🔴 **Roja** | `p ≥ 0.70` | Bloqueo automático y registro de incidente | VPP **98.94 %**, `LR+ = 124.88` (9 FP / 2,500 URLs) |
| 🟡 **Ámbar** | `0.45 ≤ p < 0.70` | Cuarentena / advertencia intersticial | Sens. **97.10 %**, `LR+ = 14.03`, `LR− = 0.0311` |
| 🟢 **Verde** | `p < 0.45` | Tráfico permitido bajo monitoreo rutinario | VPN **97.72 %**, riesgo residual **2.28 %** |

### Gráficas destacadas

| Curvas ROC y Matriz de Confusión | Umbrales y `LR+ / LR−` | Perfiles de Clúster K-Medias |
| :---: | :---: | :---: |
| ![ROC y Matriz](05_figuras/08_evaluacion_modelos_roc_cm.png) | ![Umbrales y LR](05_figuras/09_umbrales_lr_riesgo.png) | ![Perfiles Clúster](05_figuras/07_perfiles_cluster_riesgo.png) |

## Inicio rápido

### Opción 1 — Dashboard local (Streamlit)

```bash
git clone https://github.com/thelimmp/phishing-url-analytics.git
cd phishing-url-analytics
pip install -r requirements.txt
streamlit run 04_dashboard/app.py
```

Abre `http://localhost:8501`. *(Compatible con despliegue directo en **Streamlit Community Cloud** usando `04_dashboard/app.py`.)*

### Opción 2 — Uso por CLI (individual, múltiple o CSV)

```bash
python -m src.cli https://www.unap.edu.pe "http://secure-bcp-pe.verify-account9481.xyz/login?id=221"
python -m src.cli https://www.unap.edu.pe --json
python -m src.cli --csv urls.csv --column URL --threshold 0.45 --out reporte.csv
```

### Opción 3 — Docker Compose

```bash
docker compose up --build
```

## Pruebas y CI

```bash
pytest -v
```

Ejecuta **16 pruebas `pytest`** (extracción léxica, métricas `LR+/LR−`, zonas SOC, integridad de datos, guardia anti-*data leakage*, explicador de señales, batch scoring, CLI y compilación del dashboard). GitHub Actions (`.github/workflows/ci.yml`) corre la suite, un smoke test CLI JSON y valida `docker compose config --quiet`.

## Estructura del proyecto

```text
phishing-url-analytics/
├── .github/workflows/ci.yml        # CI (pytest + CLI JSON + Compose)
├── .streamlit/config.toml          # Configuración de tema Streamlit
├── 01_datos/                       # Diccionario, script UCI ID 967 y muestra 10k
├── 02_notebooks/                   # Notebook completo reproducible (Colab)
├── 03_modelos/                     # Pipelines .joblib, métricas y tablas CSV
├── 04_dashboard/app.py             # Dashboard Streamlit (5 vistas, oscuro/claro)
├── 05_figuras/                     # Gráficas analíticas en alta resolución
├── src/                            # analytics.py (motor + explicador) y cli.py
├── tests/                          # 16 pruebas pytest
├── Dockerfile
├── docker-compose.yml
├── LICENSE
└── README.md
```

## Autor y Licencia

Desarrollado por **Andersson C.** ([@thelimmp](https://github.com/thelimmp)).  
Distribuido bajo la licencia [MIT](LICENSE). Fuente del dataset: Prasad, A., & Chandra, S. (2024), *PhiUSIIL Phishing URL Dataset* (UCI ID `967`).
