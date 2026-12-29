"""Shared pytest fixtures for phishing-url-analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics import load_datasets, load_models  # noqa: E402


@pytest.fixture(scope="session")
def datasets():
    return load_datasets(ROOT_DIR)


@pytest.fixture(scope="session")
def df_analitico(datasets):
    return datasets[0]


@pytest.fixture(scope="session")
def df_test(datasets):
    return datasets[1]


@pytest.fixture(scope="session")
def model_bundles():
    return load_models(ROOT_DIR)


@pytest.fixture(scope="session")
def clf_bundle(model_bundles):
    return model_bundles[0]


@pytest.fixture(scope="session")
def cl_bundle(model_bundles):
    return model_bundles[1]
