# Diccionario de Datos y Auditoría de Calidad

## 1. Ficha Técnica del Dataset
- **Nombre oficial:** PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository, ID: `967`).
- **Fuente verificable:** [https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
- **Referencia académica:** Prasad, A., & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning*. Computers & Security, 136, 103545.
- **Población original:** 235,795 URLs reales (134,850 legítimas y 100,945 phishing).
- **Unidad de análisis:** Una dirección URL y su perfil estructural/de seguridad asociado.
- **Muestra de trabajo reproducible:** 10,000 URLs obtenidas mediante muestreo aleatorio estratificado (`random_state=42`, script `01_datos/generar_muestra_uci.py`), preservando exactamente la proporción de clases original (**42.81 % phishing / 57.19 % legítimas**). Este tamaño supera ampliamente el mínimo recomendado de 500 registros y facilita la reproducibilidad en Google Colab, GitHub y Streamlit Cloud.

---

## 2. Auditoría de Fuga de Información (*Data Leakage*) y Criterios de Exclusión

Durante la fase de auditoría técnica del conjunto original (56 columnas), se identificaron y **excluyeron deliberadamente** variables que provocarían *data leakage* o sesgos artificiales de captura:

| Variable excluida | Motivo técnico de exclusión |
| :--- | :--- |
| `FILENAME`, `URL`, `Domain`, `Title` | Variables identificadoras de texto único; no se emplean como predictores directos. |
| `URLSimilarityIndex` | **Fuga de etiqueta (*target leakage*):** fue calculada respecto a la lista de dominios legítimos del propio dataset (vale exactamente `100.0` en el 100 % de las URLs legítimas). |
| `URLLength` (en conjunto con `DomainLength`) | **Sesgo de recolección:** todas las URLs legítimas del dataset original son páginas raíz (`URLLength - DomainLength = 7` constante). Incluir ambas permite explotar un artefacto de recolección en vez de patrones genuinos de phishing. Se conservó únicamente `DomainLength`. |
| `IsHTTPS` (excluida como predictor ML) | En el conjunto original el 100 % de las URLs legítimas poseen `IsHTTPS = 1`, mientras en producción el phishing moderno también adopta certificados HTTPS gratuitos. Se conserva únicamente para análisis exploratorio y documentación de sesgos. |
| `label` | Reemplazada por `is_phishing = 1 - label` para alinear la convención clínica/riesgo exigida en `LR+` y `LR-`: **Positivo (`1`) = Phishing (riesgo)**, **Negativo (`0`) = Legítima**. |

---

## 3. Diccionario de Variables (`phiusiil_sample_10k.csv`)

| Variable | Tipo | Rol analítico | Unidad / Categorías | Descripción | Tratamiento aplicado |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `URL` | Texto (`object`) | Identificador | Cadena URL | Dirección web completa de la observación. | Conservada solo para trazabilidad y vista exploratoria; excluida del modelamiento. |
| `Domain` | Texto (`object`) | Identificador | Cadena dominio | Nombre de dominio extraído de la URL. | Excluida del modelamiento; utilizada para verificación de duplicados. |
| `TLD` | Categórica nominal | Origen de variable | `.com`, `.org`, `.net`, `.ru`, etc. | Dominio de nivel superior (*Top-Level Domain*). | Agrupada en `TLD_Category` (Top 10 TLDs más frecuentes + categoría `other`, ajustado en *train* para ML). |
| `TLD_Category` | Categórica nominal | Predictor ML / Filtro | Top 10 TLDs + `other` | Categoría estandarizada del TLD. | Codificación *One-Hot Encoding* dentro del `Pipeline` (`handle_unknown='ignore'`). |
| `DomainLength` | Numérica discreta | Predictor / Clúster | Caracteres | Longitud total del nombre de dominio. | Revisión de outliers (IQR); estandarización Z-score en clustering y ML. |
| `TLDLength` | Numérica discreta | Predictor ML | Caracteres | Longitud del sufijo TLD (ej. `com`=3, `info`=4). | Estandarización Z-score en `Pipeline`. |
| `NoOfSubDomain` | Numérica discreta | Predictor / Regresión / Clúster | Conteo | Número de subdominios contenidos en la URL. | Estandarización Z-score. |
| `LetterRatioInURL` | Numérica continua | Predictor / Regresión / Clúster | Proporción `[0, 1]` | Proporción de caracteres alfabéticos en la URL. | Estandarización Z-score. |
| `DegitRatioInURL` | Numérica continua | Predictor / Regresión / Clúster | Proporción `[0, 1]` | Proporción de dígitos numéricos en la URL. | Estandarización Z-score; fuerte indicador de anomalía en phishing. |
| `SpacialCharRatioInURL` | Numérica continua | Respuesta Regresión / Predictor / Clúster | Proporción `[0, 1]` | Proporción de caracteres especiales (`-`, `_`, `/`, `?`, `=`, etc.) en la URL. | Variable respuesta en regresión lineal múltiple y predictor en ML/clustering. |
| `CharContinuationRate` | Numérica continua | Predictor / Regresión / Clúster | Proporción `[0, 1]` | Continuidad máxima de secuencias homogéneas de caracteres (letras/dígitos/símbolos). | Estandarización Z-score. |
| `TLDLegitimateProb` | Numérica continua | Predictor / Clúster | Probabilidad `[0, 1]` | Frecuencia empírica histórica del TLD en dominios legítimos según UCI PhiUSIIL. | Estandarización Z-score. |
| `URLCharProb` | Numérica continua | Predictor / Clúster | Probabilidad `[0, 1]` | Probabilidad promedio de aparición de los caracteres de la URL en distribución natural. | Estandarización Z-score. |
| `IsDomainIP` | Binaria (`0`/`1`) | Predictor ML | `0`=No, `1`=Sí | Indica si el dominio es una dirección IP numérica directa. | Verificación de integridad binaria; estandarización en `Pipeline`. |
| `HasObfuscation` | Binaria (`0`/`1`) | Predictor / Regresión | `0`=No, `1`=Sí | Indica presencia de caracteres ofuscados (`%` encoding, secuencias anómalas). | Variable cualitativa (dummy) en regresión y ML. |
| `NoOfPopup` | Numérica discreta | Predictor ML | Conteo | Cantidad de ventanas emergentes (*pop-ups*) detectadas en la página. | Estandarización Z-score. |
| `NoOfiFrame` | Numérica discreta | Predictor ML | Conteo | Cantidad de elementos `<iframe>` incrustados en el HTML. | Estandarización Z-score. |
| `HasExternalFormSubmit` | Binaria (`0`/`1`) | Predictor ML | `0`=No, `1`=Sí | Indica si un formulario envía datos a un dominio externo. | Indicador directo de robo de credenciales. |
| `HasHiddenFields` | Binaria (`0`/`1`) | Predictor / Regresión | `0`=No, `1`=Sí | Presencia de campos ocultos (`type="hidden"`) en formularios HTML. | Variable cualitativa (dummy) en regresión y ML. |
| `HasPasswordField` | Binaria (`0`/`1`) | Predictor ML | `0`=No, `1`=Sí | Presencia de campos de contraseña (`type="password"`). | Predictor de riesgo en ML. |
| `Bank` | Binaria (`0`/`1`) | Predictor ML | `0`=No, `1`=Sí | Presencia de términos asociados a banca en la URL/página. | Predictor temático de suplantación financiera. |
| `Pay` | Binaria (`0`/`1`) | Predictor ML | `0`=No, `1`=Sí | Presencia de términos asociados a pagos en línea. | Predictor temático de suplantación financiera. |
| `Crypto` | Binaria (`0`/`1`) | Predictor ML | `0`=No, `1`=Sí | Presencia de términos asociados a criptomonedas. | Predictor temático de suplantación. |
| `IsHTTPS` | Binaria (`0`/`1`) | Solo EDA | `0`=HTTP, `1`=HTTPS | Uso de protocolo seguro HTTPS. | Solo análisis descriptivo (excluida del ML por sesgo de captura del dataset). |
| `is_phishing` | Binaria (`0`/`1`) | **Variable objetivo (`y`)** | `1`=Phishing (Positivo), `0`=Legítima (Negativo) | Clasificación real verificada de la URL. | Recodificada desde `label` (`is_phishing = 1 - label`). |

---

## 4. Registro de Calidad de Datos
- **Valores faltantes:** 0 valores nulos en todas las variables (verificado por script; igualmente el `Pipeline` incluye `SimpleImputer` ajustado únicamente en entrenamiento como buena práctica defensiva).
- **Duplicados:** 0 registros duplicados exactos en la muestra estratificada de 10,000 URLs.
- **Valores atípicos (outliers):** Se identificaron valores extremos reales en `DomainLength`, `SpacialCharRatioInURL`, `DegitRatioInURL` y `NoOfiFrame` (mediante regla $1.5 \times \text{IQR}$). **No se eliminan**, ya que en ciberseguridad los valores extremos corresponden precisamente a ataques de phishing ofuscados; se mitiga su escala mediante estandarización Z-score y el uso de correlación de Spearman junto con modelos robustos basados en árboles.
