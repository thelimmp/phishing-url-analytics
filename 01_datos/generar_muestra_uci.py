"""
Script reproducible de extracción de muestra estratificada desde el dataset oficial:
PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository, ID: 967)
URL oficial: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
Cita: Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered
      phishing URL detection framework based on similarity index and incremental learning.
      Computers & Security, 136, 103545.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path(__file__).resolve().parent / "raw"
FULL_CSV = RAW_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
SAMPLE_CSV = RAW_DIR / "phiusiil_sample_10k.csv"

SELECTED_COLUMNS = [
    # Identificadores de trazabilidad (NO usados como predictores)
    "URL",
    "Domain",
    "TLD",
    # Variables numéricas estructurales y léxicas de dominio/URL (sin leakage)
    "DomainLength",
    "TLDLength",
    "NoOfSubDomain",
    "LetterRatioInURL",
    "DegitRatioInURL",
    "SpacialCharRatioInURL",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
    # Variables de seguridad / estructura de página y contenido sospechoso
    "IsDomainIP",
    "HasObfuscation",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    # Variable auxiliar de auditoría (documentada en EDA, excluida del ML por sesgo de captura)
    "IsHTTPS",
    # Etiqueta original UCI (1 = Legítima, 0 = Phishing)
    "label",
]


def main() -> None:
    if not FULL_CSV.exists():
        raise FileNotFoundError(
            f"No se encontró {FULL_CSV}. Descargue el ZIP oficial de UCI ID 967: "
            "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
        )

    df = pd.read_csv(FULL_CSV, usecols=SELECTED_COLUMNS)
    # Recodificación semántica: Positivo (1) = Phishing (evento de riesgo), Negativo (0) = Legítima
    df["is_phishing"] = (df["label"] == 0).astype(int)

    # Muestreo estratificado reproducible de 10,000 URLs (conserva proporción original 42.8% phishing)
    sample_df, _ = train_test_split(
        df,
        train_size=10_000,
        stratify=df["is_phishing"],
        random_state=42,
    )
    sample_df = sample_df.reset_index(drop=True)
    sample_df.to_csv(SAMPLE_CSV, index=False, encoding="utf-8")
    print(f"Muestra guardada en: {SAMPLE_CSV} | Filas: {len(sample_df)} | Columnas: {sample_df.shape[1]}")
    print("Distribución de is_phishing (1=Phishing, 0=Legítima):")
    print(sample_df["is_phishing"].value_counts(normalize=True).round(4))


if __name__ == "__main__":
    main()
