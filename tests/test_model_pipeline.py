"""Tests unitaires de model_pipeline.py"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from model_pipeline import DRUG_COLS, build_features, icd_group, load_model, save_model


def make_raw_row():
    """Une ligne brute minimale au format diabetic_data.csv."""
    row = {c: "No" for c in DRUG_COLS}
    row["insulin"] = "Up"
    row.update(
        {
            "diag_1": "250.83",
            "diag_2": "428",
            "diag_3": None,
            "age": "[70-80)",
            "number_outpatient": 1,
            "number_emergency": 1,
            "number_inpatient": 1,
            "num_medications": 10,
            "time_in_hospital": 5,
            "admission_type_id": 1,
            "admission_source_id": 7,
        }
    )
    return pd.DataFrame([row])


def test_icd_group():
    assert icd_group("250.83") == "Diabetes"
    assert icd_group("428") == "Circulatory"
    assert icd_group("V57") == "External_V"
    assert icd_group(None) == "Missing"


def test_build_features():
    feats = build_features(make_raw_row())
    assert feats.loc[0, "age_mid"] == 75
    assert feats.loc[0, "n_drugs_active"] == 1
    assert feats.loc[0, "n_drugs_changed"] == 1
    assert feats.loc[0, "total_prior_visits"] == 3
    assert feats.loc[0, "meds_per_day"] == 2
    assert "readmitted" not in feats.columns


def test_save_and_load_model(tmp_path):
    X = np.array([[0], [1], [2], [3]])
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression().fit(X, y)
    path = str(tmp_path / "m.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert np.allclose(model.predict_proba(X), loaded.predict_proba(X))


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(str(tmp_path / "absent.joblib"))
