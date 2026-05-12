"""
Diabetes Risk Prediction — Inference Script
===========================================
Loads the trained model and preprocessing artifacts, takes patient health
indicators, and returns a diabetes risk prediction with clinical scenario
threshold-based labels.

Usage (CLI):
    python predict.py \\
        --pregnancies 2 --glucose 130 --blood-pressure 70 \\
        --skin-thickness 25 --insulin 100 --bmi 32.5 \\
        --diabetes-pedigree 0.55 --age 35

Usage (programmatic):
    from predict import predict_one
    result = predict_one(
        pregnancies=2, glucose=130, blood_pressure=70, skin_thickness=25,
        insulin=100, bmi=32.5, diabetes_pedigree=0.55, age=35,
    )

Run `python diabetes_prediction.py` first to generate the artifacts/ directory.
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')

RAW_FEATURES = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
]
ZERO_COLS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']


def _load_artifacts():
    required = ['imputer.joblib', 'scaler.joblib', 'model.joblib',
                'feature_columns.json', 'clinical_thresholds.json']
    missing = [f for f in required if not os.path.exists(os.path.join(ARTIFACTS_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Missing artifacts in {ARTIFACTS_DIR}: {missing}. "
            f"Run `python diabetes_prediction.py` first to train and dump artifacts."
        )
    imputer = joblib.load(os.path.join(ARTIFACTS_DIR, 'imputer.joblib'))
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, 'scaler.joblib'))
    model = joblib.load(os.path.join(ARTIFACTS_DIR, 'model.joblib'))
    with open(os.path.join(ARTIFACTS_DIR, 'feature_columns.json')) as f:
        feature_columns = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, 'clinical_thresholds.json')) as f:
        thresholds = json.load(f)
    return imputer, scaler, model, feature_columns, thresholds


def preprocess_input(df_raw, imputer, scaler, feature_columns):
    """Apply the same preprocessing pipeline used during training."""
    df = df_raw.copy()

    df[ZERO_COLS] = df[ZERO_COLS].replace(0, np.nan)
    df[ZERO_COLS] = imputer.transform(df[ZERO_COLS])

    df['Glucose_BMI'] = df['Glucose'] * df['BMI']
    df['Age_Pregnancies'] = df['Age'] * df['Pregnancies']
    df['Insulin_Glucose_Ratio'] = df['Insulin'] / (df['Glucose'] + 1)

    df = df[feature_columns]
    return pd.DataFrame(scaler.transform(df), columns=feature_columns, index=df.index)


def predict(df_raw):
    """Predict diabetes risk for one or more patients.

    df_raw: pandas DataFrame with the 8 RAW_FEATURES columns.
    Returns: DataFrame with probability + label under each clinical threshold.
    """
    imputer, scaler, model, feature_columns, thresholds = _load_artifacts()
    X = preprocess_input(df_raw, imputer, scaler, feature_columns)
    proba = model.predict_proba(X)[:, 1]

    out = pd.DataFrame({'probability': proba}, index=df_raw.index)
    out['default_0.50'] = (proba >= 0.50).astype(int)
    for scenario, params in thresholds.items():
        out[f'{scenario}_{params["threshold"]:.2f}'] = (proba >= params['threshold']).astype(int)
    return out


def predict_one(pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, diabetes_pedigree, age):
    """Convenience wrapper for single-patient inference."""
    df = pd.DataFrame([{
        'Pregnancies': pregnancies, 'Glucose': glucose,
        'BloodPressure': blood_pressure, 'SkinThickness': skin_thickness,
        'Insulin': insulin, 'BMI': bmi,
        'DiabetesPedigreeFunction': diabetes_pedigree, 'Age': age,
    }])
    return predict(df).iloc[0].to_dict()


def _build_argparser():
    p = argparse.ArgumentParser(description='Diabetes risk prediction for a single patient')
    p.add_argument('--pregnancies', type=int, required=True)
    p.add_argument('--glucose', type=float, required=True, help='Plasma glucose (mg/dL)')
    p.add_argument('--blood-pressure', type=float, required=True, help='Diastolic BP (mm Hg)')
    p.add_argument('--skin-thickness', type=float, required=True, help='Triceps skinfold (mm)')
    p.add_argument('--insulin', type=float, required=True, help='2-hr serum insulin (mu U/ml)')
    p.add_argument('--bmi', type=float, required=True, help='Body mass index')
    p.add_argument('--diabetes-pedigree', type=float, required=True, help='Diabetes pedigree function score')
    p.add_argument('--age', type=int, required=True, help='Age in years')
    return p


def main(argv=None):
    args = _build_argparser().parse_args(argv)
    result = predict_one(
        pregnancies=args.pregnancies, glucose=args.glucose,
        blood_pressure=args.blood_pressure, skin_thickness=args.skin_thickness,
        insulin=args.insulin, bmi=args.bmi,
        diabetes_pedigree=args.diabetes_pedigree, age=args.age,
    )
    print("\n🔬 Diabetes Risk Prediction")
    print("=" * 50)
    print(f"   Predicted probability: {result['probability']:.4f} ({result['probability']*100:.1f}%)")
    print(f"\n   Decision under each clinical threshold:")
    for key, val in result.items():
        if key == 'probability':
            continue
        label = "DIABETIC" if val == 1 else "Non-diabetic"
        print(f"     {key:<25} → {label}")
    print("\n   Reminder: Screening aid only — NOT a diagnostic tool.")
    print("=" * 50)


if __name__ == '__main__':
    sys.exit(main())
