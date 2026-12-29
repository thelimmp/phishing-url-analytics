"""Reusable analytics engine for Phishing URL Risk Analytics.

Author: Andersson C. (@thelimmp)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_THRESHOLD_AMBER = 0.45
DEFAULT_THRESHOLD_RED = 0.70
LEAKAGE_EXCLUDED_COLS = frozenset(
    {"URLSimilarityIndex", "URLLength", "IsHTTPS", "URL", "Domain", "label"}
)

DEFAULT_HTML_SIGNALS: dict[str, int] = {
    "NoOfPopup": 0,
    "NoOfiFrame": 0,
    "HasExternalFormSubmit": 0,
    "HasHiddenFields": 0,
    "HasPasswordField": 0,
}

BATCH_COLUMNS = [
    "URL",
    "Probabilidad (%)",
    "Zona SOC",
    "Clúster",
    "TLD",
    "Dominio (car.)",
    "Subdominios",
    "Acción",
]


def load_datasets(base_dir: Path | None = None) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
    dict[str, Any],
]:
    """Load processed datasets, metrics JSONs, and evaluation tables."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    proc_dir = root / "01_datos" / "processed"
    model_dir = root / "03_modelos"

    df_analitico = pd.read_csv(proc_dir / "dataset_analitico.csv")
    df_test = pd.read_csv(proc_dir / "predicciones_test.csv")
    df_umbrales = pd.read_csv(model_dir / "tabla_umbrales_riesgo.csv")
    df_centroides = pd.read_csv(model_dir / "centroides_clusters.csv")
    df_importancia = pd.read_csv(model_dir / "importancia_variables.csv")

    with open(model_dir / "metricas_modelos.json", "r", encoding="utf-8") as f:
        metricas_json = json.load(f)
    with open(model_dir / "resumen_regresion.json", "r", encoding="utf-8") as f:
        regresion_json = json.load(f)

    return (
        df_analitico,
        df_test,
        df_umbrales,
        df_centroides,
        df_importancia,
        metricas_json,
        regresion_json,
    )


def load_models(base_dir: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load serialized Random Forest classifier and K-Means clustering bundles."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    model_dir = root / "03_modelos"
    clf_bundle = joblib.load(model_dir / "modelo_clasificacion_phishing.joblib")
    cl_bundle = joblib.load(model_dir / "modelo_clustering.joblib")
    return clf_bundle, cl_bundle


def build_tld_reference(df_ref: pd.DataFrame) -> tuple[dict[str, float], float, float]:
    """Precompute lookup statistics for TLD reputation and natural URL character probability."""
    tld_lookup = df_ref.groupby("TLD")["TLDLegitimateProb"].median().to_dict()
    default_tld_prob = float(df_ref["TLDLegitimateProb"].quantile(0.20))
    med_char_prob = float(df_ref["URLCharProb"].median())
    return tld_lookup, default_tld_prob, med_char_prob


def extraer_features_url(
    url_raw: str,
    df_ref: pd.DataFrame | None = None,
    *,
    tld_lookup: dict[str, float] | None = None,
    default_tld_prob: float | None = None,
    med_char_prob: float | None = None,
) -> dict[str, Any]:
    """Extract lexical and structural features aligned with PhiUSIIL (UCI ID 967)."""
    if tld_lookup is None or default_tld_prob is None or med_char_prob is None:
        if df_ref is None:
            raise ValueError(
                "Debe proporcionar `df_ref` o la tupla precomputada (`tld_lookup`, `default_tld_prob`, `med_char_prob`)."
            )
        ref_lookup, ref_default, ref_med = build_tld_reference(df_ref)
        tld_lookup = ref_lookup if tld_lookup is None else tld_lookup
        default_tld_prob = ref_default if default_tld_prob is None else default_tld_prob
        med_char_prob = ref_med if med_char_prob is None else med_char_prob

    url_clean = url_raw.strip()
    if not url_clean.startswith(("http://", "https://")):
        url_parse = "http://" + url_clean
    else:
        url_parse = url_clean

    parsed = urlparse(url_parse)
    domain = (parsed.hostname or "").lower()
    parts = [p for p in domain.split(".") if p]
    tld = parts[-1] if len(parts) >= 2 else "com"
    no_subdomains = max(len(parts) - 2, 0)
    is_ip = 1 if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", domain) else 0

    url_body = re.sub(r"^https?://", "", url_parse, flags=re.IGNORECASE)
    url_body_no_www = re.sub(r"^www\.", "", url_body, flags=re.IGNORECASE)
    denom_len = max(len(url_parse) - 1, 1)

    n_letters = sum(c.isalpha() for c in url_body_no_www)
    n_digits = sum(c.isdigit() for c in url_body_no_www)
    n_special = len(url_body_no_www) - n_letters - n_digits

    core_dom = re.sub(r"^www\.", "", domain, flags=re.IGNORECASE)
    if len(parts) >= 2 and core_dom.endswith("." + tld):
        core_dom = core_dom[: -(len(tld) + 1)]
    core_len = max(len(core_dom), 1)
    runs_alpha = [len(m.group(0)) for m in re.finditer(r"[A-Za-z]+", core_dom)] or [0]
    runs_digit = [len(m.group(0)) for m in re.finditer(r"[0-9]+", core_dom)] or [0]
    runs_spec = [len(m.group(0)) for m in re.finditer(r"[^A-Za-z0-9]+", core_dom)] or [0]
    char_cont = min((max(runs_alpha) + max(runs_digit) + max(runs_spec)) / core_len, 1.0)

    has_obf = 1 if ("%" in url_parse or "@" in url_parse) else 0
    low_url = url_parse.lower()
    bank_flag = (
        1
        if any(k in low_url for k in ["bank", "bcp", "bbva", "interbank", "scotiabank", "banca"])
        else 0
    )
    pay_flag = (
        1
        if any(k in low_url for k in ["pay", "pago", "paypal", "wallet", "billing", "invoice"])
        else 0
    )
    crypto_flag = (
        1 if any(k in low_url for k in ["crypto", "btc", "eth", "binance", "coin"]) else 0
    )

    tld_prob = float(tld_lookup.get(tld, default_tld_prob))
    url_char_prob = float(
        np.clip(
            med_char_prob * (1.0 - 1.5 * (n_digits / denom_len) - 0.6 * (n_special / denom_len)),
            0.01,
            0.08,
        )
    )

    return {
        "TLD": tld,
        "DomainLength": len(domain) if domain else len(url_clean),
        "TLDLength": len(tld),
        "NoOfSubDomain": no_subdomains,
        "IsDomainIP": is_ip,
        "HasObfuscation": has_obf,
        "LetterRatioInURL": round(n_letters / denom_len, 4),
        "DegitRatioInURL": round(n_digits / denom_len, 4),
        "SpacialCharRatioInURL": round(n_special / denom_len, 4),
        "CharContinuationRate": round(char_cont, 4),
        "TLDLegitimateProb": round(tld_prob, 4),
        "URLCharProb": round(url_char_prob, 5),
        "Bank": bank_flag,
        "Pay": pay_flag,
        "Crypto": crypto_flag,
    }


def calcular_metricas_en_vivo(
    y_true: np.ndarray, y_prob: np.ndarray, umbral: float
) -> dict[str, Any]:
    """Compute confusion matrix, diagnostic rates, likelihood ratios, and Bayesian post-test odds."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= umbral).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    total = tp + tn + fp + fn

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    acc = (tp + tn) / total if total > 0 else 0.0
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

    lr_pos = float(sens / (1.0 - spec)) if spec < 1.0 else float(np.inf)
    lr_neg = float((1.0 - sens) / spec) if spec > 0.0 else float(np.inf)

    if len(np.unique(y_true_arr)) >= 2:
        auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    else:
        auc = 0.5

    prev = float(np.mean(y_true_arr)) if total > 0 else 0.0
    if prev <= 0.0:
        post_pos = 0.0
        post_neg = 0.0
    elif prev >= 1.0:
        post_pos = 1.0
        post_neg = 1.0
    else:
        odds_pre = prev / (1.0 - prev)
        post_pos = (
            float((odds_pre * lr_pos) / (1.0 + odds_pre * lr_pos))
            if np.isfinite(lr_pos)
            else 1.0
        )
        post_neg = (
            float((odds_pre * lr_neg) / (1.0 + odds_pre * lr_neg))
            if np.isfinite(lr_neg)
            else 0.0
        )

    return {
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Accuracy": float(acc),
        "Precision_VPP": float(prec),
        "Sensibilidad": float(sens),
        "Especificidad": float(spec),
        "VPN": float(npv),
        "F1": f1,
        "AUC": auc,
        "LR_Pos": lr_pos,
        "LR_Neg": lr_neg,
        "Prevalencia": prev,
        "PostTest_Pos": post_pos,
        "PostTest_Neg": post_neg,
    }


def clasificar_zona_soc(
    prob_phish: float,
    umbral_ambar: float = DEFAULT_THRESHOLD_AMBER,
    umbral_rojo: float = DEFAULT_THRESHOLD_RED,
) -> dict[str, str]:
    """Map predicted phishing probability to a 3-zone SOC decision policy."""
    eff_red = max(float(umbral_rojo), float(umbral_ambar))
    eff_amber = float(umbral_ambar)

    if prob_phish >= eff_red:
        return {
            "zone": "RED",
            "css_class": "zone-red",
            "label": "Zona Roja — Bloqueo Automático",
            "action": "Bloquear inmediatamente en firewall/proxy perimetral y registrar incidente en el SOC.",
        }
    if prob_phish >= eff_amber:
        return {
            "zone": "AMBER",
            "css_class": "zone-amber",
            "label": "Zona Ámbar — Cuarentena / Advertencia SOC",
            "action": "Mostrar advertencia intersticial al usuario y enviar a inspección analítica antes de permitir credenciales.",
        }
    return {
        "zone": "GREEN",
        "css_class": "zone-green",
        "label": "Zona Verde — Tráfico Permitido",
        "action": "URL consistente con perfil legítimo. Permitir acceso bajo monitoreo rutinario.",
    }


def evaluar_url_en_vivo(
    url_raw: str,
    df_ref: pd.DataFrame,
    clf_bundle: dict[str, Any],
    cl_bundle: dict[str, Any],
    *,
    umbral_ambar: float = DEFAULT_THRESHOLD_AMBER,
    umbral_rojo: float = DEFAULT_THRESHOLD_RED,
    html_signals: dict[str, int] | None = None,
    tld_ref: tuple[dict[str, float], float, float] | None = None,
) -> dict[str, Any]:
    """Run live Random Forest + K-Means inference and SOC zone assignment for a single URL."""
    url_clean = url_raw.strip()
    if tld_ref is not None:
        tld_lookup, default_tld_prob, med_char_prob = tld_ref
        feats_auto = extraer_features_url(
            url_clean,
            tld_lookup=tld_lookup,
            default_tld_prob=default_tld_prob,
            med_char_prob=med_char_prob,
        )
    else:
        feats_auto = extraer_features_url(url_clean, df_ref)

    signals = {**DEFAULT_HTML_SIGNALS}
    if html_signals:
        for key in DEFAULT_HTML_SIGNALS:
            if key in html_signals:
                signals[key] = int(html_signals[key])

    row_in = {**feats_auto, **signals}
    clf_cols = list(clf_bundle["num_features"]) + list(clf_bundle["cat_features"])
    X_new = pd.DataFrame([row_in])[clf_cols]
    prob_phish = float(clf_bundle["pipeline"].predict_proba(X_new)[0, 1])

    X_cl_new = pd.DataFrame([row_in])[list(cl_bundle["features"])]
    Z_new = cl_bundle["scaler"].transform(X_cl_new)
    raw_cl = int(cl_bundle["kmeans"].predict(Z_new)[0])
    ord_cl = int(cl_bundle["order_map"][raw_cl])
    cl_name = str(cl_bundle["labels_map"][ord_cl])

    decision = clasificar_zona_soc(prob_phish, umbral_ambar=umbral_ambar, umbral_rojo=umbral_rojo)

    return {
        "url": url_clean,
        "prob_phishing": prob_phish,
        "cluster_id": ord_cl,
        "cluster_name": cl_name,
        "zone": decision["zone"],
        "css_class": decision["css_class"],
        "zone_label": decision["label"],
        "action": decision["action"],
        "features": row_in,
    }


def evaluar_lote_urls(
    urls: list[str],
    df_ref: pd.DataFrame,
    clf_bundle: dict[str, Any],
    cl_bundle: dict[str, Any],
    *,
    umbral_ambar: float = DEFAULT_THRESHOLD_AMBER,
    umbral_rojo: float = DEFAULT_THRESHOLD_RED,
) -> pd.DataFrame:
    """Batch-score a list of URLs reusing precomputed TLD statistics."""
    clean_urls = [str(u).strip() for u in urls if str(u).strip()]
    if not clean_urls:
        return pd.DataFrame(columns=BATCH_COLUMNS)

    tld_ref = build_tld_reference(df_ref)
    rows: list[dict[str, Any]] = []
    for url in clean_urls:
        res = evaluar_url_en_vivo(
            url,
            df_ref,
            clf_bundle,
            cl_bundle,
            umbral_ambar=umbral_ambar,
            umbral_rojo=umbral_rojo,
            tld_ref=tld_ref,
        )
        feats = res["features"]
        rows.append(
            {
                "URL": res["url"],
                "Probabilidad (%)": round(res["prob_phishing"] * 100.0, 2),
                "Zona SOC": res["zone"],
                "Clúster": res["cluster_name"],
                "TLD": f".{feats['TLD']}",
                "Dominio (car.)": int(feats["DomainLength"]),
                "Subdominios": int(feats["NoOfSubDomain"]),
                "Acción": res["action"],
            }
        )

    return pd.DataFrame(rows, columns=BATCH_COLUMNS)


def explicar_senales_url(features: dict[str, Any]) -> dict[str, list[str]]:
    """Generate plain-language Spanish risk and safe signals explaining a URL score."""
    riesgo: list[str] = []
    seguras: list[str] = []

    if int(features.get("IsDomainIP", 0)) == 1:
        riesgo.append("Usa una dirección IP numérica directa en lugar de un nombre de dominio legítimo.")
    else:
        seguras.append("Utiliza un nombre de dominio estándar (no una dirección IP numérica).")

    if int(features.get("HasObfuscation", 0)) == 1:
        riesgo.append("Contiene caracteres de ofuscación (`%` o `@`), técnica común para ocultar el destino real.")
    else:
        seguras.append("No presenta caracteres de ofuscación (`%` ni `@`).")

    dig_ratio = float(features.get("DegitRatioInURL", 0.0))
    if dig_ratio >= 0.08:
        riesgo.append(f"Alta proporción de dígitos en la URL ({dig_ratio * 100:.1f} %), habitual en enlaces generados automáticamente.")
    elif dig_ratio < 0.03:
        seguras.append(f"Baja densidad de dígitos ({dig_ratio * 100:.1f} %), coherente con dominios legibles.")

    spec_ratio = float(features.get("SpacialCharRatioInURL", 0.0))
    if spec_ratio >= 0.14:
        riesgo.append(f"Elevada cantidad de símbolos especiales ({spec_ratio * 100:.1f} %), típica de URLs largas o parametrizadas.")

    dom_len = int(features.get("DomainLength", 0))
    if dom_len >= 28:
        riesgo.append(f"Dominio inusualmente largo ({dom_len} caracteres), usado para simular marcas conocidas.")
    elif 0 < dom_len <= 22:
        seguras.append(f"Longitud de dominio compacta ({dom_len} caracteres).")

    subdomains = int(features.get("NoOfSubDomain", 0))
    if subdomains >= 2:
        riesgo.append(f"Múltiples subdominios ({subdomains}), frecuente en esquemas de suplantación.")

    tld_prob = float(features.get("TLDLegitimateProb", 0.0))
    tld = str(features.get("TLD", ""))
    if tld_prob < 0.05:
        riesgo.append(f"Extensión `.{tld}` con baja reputación/frecuencia histórica en sitios legítimos.")
    elif tld_prob >= 0.20:
        seguras.append(f"Extensión `.{tld}` de alta reputación histórica en dominios legítimos.")

    char_cont = float(features.get("CharContinuationRate", 0.0))
    if char_cont < 0.60:
        riesgo.append(f"Baja continuidad léxica ({char_cont:.2f}): mezcla irregular de letras, números o guiones.")
    elif char_cont >= 0.75:
        seguras.append(f"Buena continuidad léxica ({char_cont:.2f}): nombre de dominio limpio y natural.")

    kw_found = [
        label
        for key, label in (("Bank", "banca"), ("Pay", "pagos"), ("Crypto", "criptomonedas"))
        if int(features.get(key, 0)) == 1
    ]
    if kw_found:
        riesgo.append(f"Incluye palabras clave sensibles ({', '.join(kw_found)}), atractivas para phishing financiero.")

    if int(features.get("HasExternalFormSubmit", 0)) == 1:
        riesgo.append("Señal HTML: formulario que envía datos hacia un dominio externo.")
    if int(features.get("HasPasswordField", 0)) == 1:
        riesgo.append("Señal HTML: solicita contraseña (objetivo frecuente de robo de credenciales).")
    if int(features.get("NoOfPopup", 0)) > 0:
        riesgo.append(f"Señal HTML: detectados {int(features['NoOfPopup'])} pop-ups emergentes.")

    return {"riesgo": riesgo, "seguras": seguras}

