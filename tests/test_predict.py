"""Tests for the inference flow in predict.py.

These tests build minimal artifacts/ on the fly (tiny model + real preprocessors)
so the tests don't depend on having already trained the full pipeline.
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import predict


FEATURE_COLUMNS = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
    'Glucose_BMI', 'Age_Pregnancies', 'Insulin_Glucose_Ratio',
]


@pytest.fixture
def trained_artifacts(tmp_path, monkeypatch):
    """Train a tiny model and stash all artifacts so predict.py can find them."""
    rng = np.random.default_rng(seed=0)
    n = 100
    X = pd.DataFrame({
        'Pregnancies': rng.integers(0, 10, size=n),
        'Glucose': rng.integers(70, 200, size=n).astype(float),
        'BloodPressure': rng.integers(40, 110, size=n).astype(float),
        'SkinThickness': rng.integers(10, 50, size=n).astype(float),
        'Insulin': rng.integers(15, 300, size=n).astype(float),
        'BMI': rng.uniform(18, 50, size=n).round(1),
        'DiabetesPedigreeFunction': rng.uniform(0.1, 2.5, size=n).round(3),
        'Age': rng.integers(21, 65, size=n),
    })
    y = (X['Glucose'] > 140).astype(int)

    imputer = SimpleImputer(strategy='median')
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    X[zero_cols] = imputer.fit_transform(X[zero_cols])
    X['Glucose_BMI'] = X['Glucose'] * X['BMI']
    X['Age_Pregnancies'] = X['Age'] * X['Pregnancies']
    X['Insulin_Glucose_Ratio'] = X['Insulin'] / (X['Glucose'] + 1)
    X = X[FEATURE_COLUMNS]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = XGBClassifier(n_estimators=10, max_depth=3, random_state=0, verbosity=0)
    model.fit(X_scaled, y)

    art_dir = tmp_path / 'artifacts'
    art_dir.mkdir()
    joblib.dump(imputer, art_dir / 'imputer.joblib')
    joblib.dump(scaler, art_dir / 'scaler.joblib')
    joblib.dump(model, art_dir / 'model.joblib')
    (art_dir / 'feature_columns.json').write_text(json.dumps(FEATURE_COLUMNS))
    (art_dir / 'clinical_thresholds.json').write_text(json.dumps({
        'youden': {'threshold': 0.34, 'sensitivity': 0.9, 'specificity': 0.85},
        'screening': {'threshold': 0.34, 'sensitivity': 0.9, 'specificity': 0.85},
        'confirmation': {'threshold': 0.54, 'sensitivity': 0.85, 'specificity': 0.9},
    }))

    monkeypatch.setattr(predict, 'ARTIFACTS_DIR', str(art_dir))
    return art_dir


def test_predict_one_returns_valid_probability(trained_artifacts):
    result = predict.predict_one(
        pregnancies=2, glucose=130, blood_pressure=70, skin_thickness=25,
        insulin=100, bmi=32.5, diabetes_pedigree=0.55, age=35,
    )
    assert 0.0 <= result['probability'] <= 1.0


def test_predict_one_high_glucose_increases_risk(trained_artifacts):
    """Synthetic ground truth is y = (Glucose > 140), so higher glucose → higher proba."""
    low = predict.predict_one(
        pregnancies=1, glucose=85, blood_pressure=70, skin_thickness=25,
        insulin=100, bmi=28.0, diabetes_pedigree=0.3, age=30,
    )
    high = predict.predict_one(
        pregnancies=1, glucose=190, blood_pressure=70, skin_thickness=25,
        insulin=100, bmi=28.0, diabetes_pedigree=0.3, age=30,
    )
    assert high['probability'] > low['probability']


def test_predict_handles_zero_input_via_imputation(trained_artifacts):
    """A patient row with Glucose=0 (missing) should be imputed, not crash."""
    df = pd.DataFrame([{
        'Pregnancies': 2, 'Glucose': 0, 'BloodPressure': 0, 'SkinThickness': 0,
        'Insulin': 0, 'BMI': 0, 'DiabetesPedigreeFunction': 0.4, 'Age': 35,
    }])
    out = predict.predict(df)
    assert not out.isna().any().any()
    assert 0.0 <= float(out['probability'].iloc[0]) <= 1.0


def test_predict_batch_preserves_index(trained_artifacts):
    df = pd.DataFrame([
        {'Pregnancies': 1, 'Glucose': 100, 'BloodPressure': 70, 'SkinThickness': 20,
         'Insulin': 80, 'BMI': 26.0, 'DiabetesPedigreeFunction': 0.3, 'Age': 30},
        {'Pregnancies': 5, 'Glucose': 180, 'BloodPressure': 80, 'SkinThickness': 35,
         'Insulin': 150, 'BMI': 38.0, 'DiabetesPedigreeFunction': 0.9, 'Age': 50},
    ], index=['patient_a', 'patient_b'])
    out = predict.predict(df)
    assert list(out.index) == ['patient_a', 'patient_b']
    assert 'probability' in out.columns


def test_missing_artifacts_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, 'ARTIFACTS_DIR', str(tmp_path / 'does_not_exist'))
    with pytest.raises(FileNotFoundError, match='Missing artifacts'):
        predict.predict_one(
            pregnancies=2, glucose=130, blood_pressure=70, skin_thickness=25,
            insulin=100, bmi=32.5, diabetes_pedigree=0.55, age=35,
        )
