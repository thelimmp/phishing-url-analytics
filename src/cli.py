"""Command-line interface for scoring URLs against the Phishing URL Analytics pipeline.

Usage:
    python -m src.cli https://www.unap.edu.pe "http://secure-login-verify99.xyz/pay"
    python -m src.cli --csv urls.csv --column URL --out report.csv
    python -m src.cli https://www.unap.edu.pe --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .analytics import (
    DEFAULT_THRESHOLD_AMBER,
    DEFAULT_THRESHOLD_RED,
    evaluar_lote_urls,
    load_datasets,
    load_models,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Evaluate one or more URLs using the trained Random Forest + K-Means SOC pipeline.",
    )
    parser.add_argument(
        "urls",
        nargs="*",
        help="One or more URLs to evaluate.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to a CSV file containing URLs to score in batch.",
    )
    parser.add_argument(
        "--column",
        default="URL",
        help="Column name containing URLs when using --csv (default: URL).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save batch scoring results as CSV.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD_AMBER,
        help=f"Amber/alert SOC threshold (default: {DEFAULT_THRESHOLD_AMBER}).",
    )
    parser.add_argument(
        "--red-threshold",
        type=float,
        default=DEFAULT_THRESHOLD_RED,
        help=f"Red/auto-block SOC threshold (default: {DEFAULT_THRESHOLD_RED}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print results as JSON array instead of a table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    urls: list[str] = [u.strip() for u in args.urls if u.strip()]

    if args.csv is not None:
        if not args.csv.exists():
            print(f"Error: CSV file not found: {args.csv}", file=sys.stderr)
            return 1
        df_in = pd.read_csv(args.csv)
        if args.column not in df_in.columns:
            print(
                f"Error: Column '{args.column}' not found in {args.csv}. "
                f"Available columns: {', '.join(df_in.columns)}",
                file=sys.stderr,
            )
            return 1
        urls.extend(df_in[args.column].dropna().astype(str).tolist())

    if not urls:
        print("Error: Provide at least one URL or a valid --csv file.", file=sys.stderr)
        parser.print_usage(sys.stderr)
        return 2

    df_analitico, *_ = load_datasets()
    clf_bundle, cl_bundle = load_models()
    df_res = evaluar_lote_urls(
        urls,
        df_analitico,
        clf_bundle,
        cl_bundle,
        umbral_ambar=args.threshold,
        umbral_rojo=args.red_threshold,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df_res.to_csv(args.out, index=False, encoding="utf-8")

    if args.as_json:
        print(json.dumps(df_res.to_dict(orient="records"), ensure_ascii=False, indent=2))
    else:
        display_cols = ["URL", "Probabilidad (%)", "Zona SOC", "TLD", "Dominio (car.)", "Subdominios"]
        print(df_res[display_cols].to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
