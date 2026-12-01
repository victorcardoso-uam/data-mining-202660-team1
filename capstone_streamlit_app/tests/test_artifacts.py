"""
Serialization checks: the app loads best_model.joblib and scaler.joblib from /models.

    cd capstone_streamlit_app
    python3 -m pytest tests -q
"""

import json

import joblib
import numpy as np
import pytest

from harness import APP_DIR, Harness

MODELS = APP_DIR / "models"


@pytest.fixture(scope="module")
def h():
    return Harness()


def best_by_f1():
    rows = json.load(open(MODELS / "benchmark_metrics.json"))["classifiers"]
    return max(rows, key=lambda r: r["F1 (macro)"])["Model"]


@pytest.mark.parametrize("name", ["best_model.joblib", "scaler.joblib"])
def test_required_artifacts_exist(name):
    assert (MODELS / name).exists()


def test_best_model_is_the_best_f1_model(h):
    best = joblib.load(MODELS / "best_model.joblib")
    reference = h.classifiers[best_by_f1()]
    X_test = h.X_scaled.loc[h.meta["test_index"]]
    assert type(best) is type(reference)
    assert np.allclose(best.predict_proba(X_test), reference.predict_proba(X_test))


def test_scaler_matches_training_scaler(h):
    s = joblib.load(MODELS / "scaler.joblib")
    assert np.allclose(s.mean_, h.scaler.mean_) and np.allclose(s.scale_, h.scaler.scale_)


def test_best_model_is_logistic_regression():
    assert best_by_f1() == "Logistic Regression"


def test_app_starts_with_the_best_model():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox(key="active_model").value == best_by_f1()
