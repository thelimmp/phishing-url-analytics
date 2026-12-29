"""Unit, integration, anti-leakage, and CLI tests for phishing-url-analytics."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.analytics import (
    BATCH_COLUMNS,
    LEAKAGE_EXCLUDED_COLS,
    calcular_metricas_en_vivo,
    clasificar_zona_soc,
    evaluar_lote_urls,
    evaluar_url_en_vivo,
    explicar_senales_url,
    extraer_features_url,
)
from src.cli import main as cli_main

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_extraer_features_legit_https(df_analitico):
    feats = extraer_features_url("https://www.unap.edu.pe", df_analitico)
    assert feats["TLD"] == "pe"
    assert feats["IsDomainIP"] == 0
    assert feats["HasObfuscation"] == 0
    assert feats["NoOfSubDomain"] == 2
    assert feats["Bank"] == 0


def test_extraer_features_obfuscated_ip_phishing(df_analitico):
    feats = extraer_features_url(
        "http://192.168.45.12/pay%20confirm/wallet-update-99", df_analitico
    )
    assert feats["IsDomainIP"] == 1
    assert feats["HasObfuscation"] == 1
    assert feats["Pay"] == 1
    assert feats["DegitRatioInURL"] > 0


def test_extraer_features_bare_domain_without_scheme(df_analitico):
    feats = extraer_features_url("example.org", df_analitico)
    assert feats["TLD"] == "org"
    assert feats["DomainLength"] == len("example.org")
    assert feats["NoOfSubDomain"] == 0


def test_extraer_features_keyword_flags(df_analitico):
    feats = extraer_features_url(
        "http://bcp-crypto-billing.xyz/login@verify", df_analitico
    )
    assert feats["Bank"] == 1
    assert feats["Pay"] == 1
    assert feats["Crypto"] == 1
    assert feats["HasObfuscation"] == 1


def test_extraer_features_requires_reference():
    with pytest.raises(ValueError):
        extraer_features_url("https://www.unap.edu.pe")


def test_calcular_metricas_en_vivo_standard(df_test):
    met = calcular_metricas_en_vivo(
        df_test["y_true"].values, df_test["prob_rf"].values, 0.45
    )
    assert met["TP"] + met["FP"] + met["TN"] + met["FN"] == len(df_test)
    assert 0.90 <= met["Sensibilidad"] <= 1.0
    assert 0.90 <= met["Especificidad"] <= 1.0
    assert met["LR_Pos"] > 10.0
    assert met["LR_Neg"] < 0.1
    assert met["PostTest_Pos"] > met["Prevalencia"] > met["PostTest_Neg"]


def test_calcular_metricas_en_vivo_extreme_thresholds():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])

    m_zero = calcular_metricas_en_vivo(y_true, y_prob, 0.0)
    assert m_zero["TN"] == 0 and m_zero["FP"] == 2
    assert m_zero["TP"] == 2 and m_zero["FN"] == 0

    m_one = calcular_metricas_en_vivo(y_true, y_prob, 1.0)
    assert m_one["TN"] == 2 and m_one["FP"] == 0
    assert m_one["TP"] == 0 and m_one["FN"] == 2
    assert np.isinf(m_one["LR_Pos"])


def test_clasificar_zona_soc_and_clamping():
    assert clasificar_zona_soc(0.15, 0.45, 0.70)["zone"] == "GREEN"
    assert clasificar_zona_soc(0.45, 0.45, 0.70)["zone"] == "AMBER"
    assert clasificar_zona_soc(0.70, 0.45, 0.70)["zone"] == "RED"
    # When umbral_rojo < umbral_ambar, effective red clamps up to umbral_ambar
    assert clasificar_zona_soc(0.60, 0.65, 0.40)["zone"] == "GREEN"
    assert clasificar_zona_soc(0.65, 0.65, 0.40)["zone"] == "RED"


def test_dataset_integrity(df_analitico, df_test):
    assert len(df_analitico) == 10_000
    assert int(df_analitico.isna().sum().sum()) == 0
    assert len(df_test) == 2_500
    assert {"y_true", "prob_rf", "prob_lr", "prob_dt"}.issubset(df_test.columns)


def test_anti_leakage_guard(clf_bundle):
    used_features = set(clf_bundle["num_features"]) | set(clf_bundle["cat_features"])
    assert used_features.isdisjoint(LEAKAGE_EXCLUDED_COLS)
    assert "URLSimilarityIndex" not in used_features
    assert "URLLength" not in used_features
    assert "IsHTTPS" not in used_features


def test_evaluar_url_en_vivo_ranking(df_analitico, clf_bundle, cl_bundle):
    legit = evaluar_url_en_vivo(
        "https://www.unap.edu.pe", df_analitico, clf_bundle, cl_bundle
    )
    phish = evaluar_url_en_vivo(
        "http://secure-bcp-pe.verify-account9481.xyz/login?id=221&verify=true",
        df_analitico,
        clf_bundle,
        cl_bundle,
    )
    for res in (legit, phish):
        assert 0.0 <= res["prob_phishing"] <= 1.0
        assert res["cluster_id"] in {0, 1, 2, 3}
        assert res["zone"] in {"GREEN", "AMBER", "RED"}
    assert phish["prob_phishing"] > legit["prob_phishing"]


def test_evaluar_lote_urls(df_analitico, clf_bundle, cl_bundle):
    urls = [
        "https://www.unap.edu.pe",
        "   ",
        "",
        "http://192.168.45.12/pay%20confirm/wallet-update-99",
    ]
    df_batch = evaluar_lote_urls(urls, df_analitico, clf_bundle, cl_bundle)
    assert list(df_batch.columns) == BATCH_COLUMNS
    assert len(df_batch) == 2
    assert df_batch["Probabilidad (%)"].between(0, 100).all()


def test_cli_json_output(capsys):
    rc = cli_main(
        [
            "https://www.unap.edu.pe",
            "http://secure-bcp-pe.verify-account9481.xyz/login?id=221",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert len(payload) == 2
    assert payload[0]["Zona SOC"] in {"GREEN", "AMBER", "RED"}


def test_cli_subprocess_csv_export(tmp_path):
    csv_in = tmp_path / "urls.csv"
    csv_out = tmp_path / "report.csv"
    csv_in.write_text("URL\nhttps://www.unap.edu.pe\nhttps://www.wikipedia.org\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "src.cli", "--csv", str(csv_in), "--out", str(csv_out)],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert csv_out.exists()
    assert "Probabilidad (%)" in csv_out.read_text(encoding="utf-8")


def test_explicar_senales_url_risk_and_safe(df_analitico):
    phish_feats = extraer_features_url(
        "http://192.168.45.12/pay%20confirm/wallet-update-99", df_analitico
    )
    phish_feats["HasPasswordField"] = 1
    phish_feats["HasExternalFormSubmit"] = 1
    phish_exp = explicar_senales_url(phish_feats)
    assert len(phish_exp["riesgo"]) >= 3
    assert any("IP" in msg for msg in phish_exp["riesgo"])
    assert any("ofuscación" in msg for msg in phish_exp["riesgo"])

    legit_feats = extraer_features_url("https://www.wikipedia.org", df_analitico)
    legit_exp = explicar_senales_url(legit_feats)
    assert len(legit_exp["seguras"]) >= 3


def test_dashboard_compiles_and_clean_branding():
    app_path = ROOT_DIR / "04_dashboard" / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    text = app_path.read_text(encoding="utf-8")
    for forbidden in ("Mamani", "Ticona", "Raziel", "Carlos", "escudo_una_puno"):
        assert forbidden not in text, f"Unexpected token '{forbidden}' found in app.py"
    assert not (ROOT_DIR / "05_figuras" / "escudo_una_puno.png").exists()
