"""Tests for the preprocessing pipeline — focus: no data leakage, correct shapes."""

import numpy as np
import pandas as pd
import pytest

from diabetes_prediction import preprocess


@pytest.fixture
def synthetic_df():
    """Small synthetic Pima-like dataset with deliberate zeros to test imputation."""
    rng = np.random.default_rng(seed=42)
    n = 200
    df = pd.DataFrame({
        'Pregnancies': rng.integers(0, 10, size=n),
        'Glucose': rng.integers(70, 200, size=n),
        'BloodPressure': rng.integers(40, 110, size=n),
        'SkinThickness': rng.integers(10, 50, size=n),
        'Insulin': rng.integers(15, 300, size=n),
        'BMI': rng.uniform(18, 50, size=n).round(1),
        'DiabetesPedigreeFunction': rng.uniform(0.1, 2.5, size=n).round(3),
        'Age': rng.integers(21, 65, size=n),
        'Outcome': rng.integers(0, 2, size=n),
    })
    # Inject biologically impossible zeros into the columns that the pipeline imputes
    for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
        idx = rng.choice(n, size=10, replace=False)
        df.loc[idx, col] = 0
    return df


def test_preprocess_returns_expected_shapes(synthetic_df):
    X_train, X_test, y_train, y_test, imputer, scaler = preprocess(synthetic_df)
    assert len(X_train) + len(X_test) == len(synthetic_df)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    # 8 raw features + 3 engineered features
    assert X_train.shape[1] == 11
    assert list(X_train.columns) == list(X_test.columns)


def test_engineered_features_present(synthetic_df):
    X_train, _, _, _, _, _ = preprocess(synthetic_df)
    for col in ['Glucose_BMI', 'Age_Pregnancies', 'Insulin_Glucose_Ratio']:
        assert col in X_train.columns


def test_no_nan_after_preprocessing(synthetic_df):
    X_train, X_test, _, _, _, _ = preprocess(synthetic_df)
    assert not X_train.isna().any().any(), "Train set contains NaN after imputation"
    assert not X_test.isna().any().any(), "Test set contains NaN after imputation"


def test_scaler_train_mean_near_zero(synthetic_df):
    """After StandardScaler.fit_transform on training, each column mean should be ~0."""
    X_train, _, _, _, _, _ = preprocess(synthetic_df)
    np.testing.assert_allclose(X_train.mean().values, 0, atol=1e-10)


def test_imputer_was_fit_on_train_only(synthetic_df):
    """
    Data leakage check: imputer.statistics_ must equal the median of the TRAINING
    subset (post zero-to-NaN), not the median of the full dataset. If a future
    refactor accidentally fits on the full dataset, this test will catch it.
    """
    from sklearn.model_selection import train_test_split

    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df_for_split = synthetic_df.copy()
    df_for_split[zero_cols] = df_for_split[zero_cols].replace(0, np.nan)

    X_train_raw, _, _, _ = train_test_split(
        df_for_split.drop('Outcome', axis=1), df_for_split['Outcome'],
        test_size=0.2, random_state=42, stratify=df_for_split['Outcome'],
    )
    expected_medians = X_train_raw[zero_cols].median().values

    _, _, _, _, imputer, _ = preprocess(synthetic_df)
    np.testing.assert_allclose(imputer.statistics_, expected_medians)


def test_stratified_split_preserves_class_ratio(synthetic_df):
    _, _, y_train, y_test, _, _ = preprocess(synthetic_df)
    train_ratio = y_train.mean()
    test_ratio = y_test.mean()
    full_ratio = synthetic_df['Outcome'].mean()
    assert abs(train_ratio - full_ratio) < 0.05
    assert abs(test_ratio - full_ratio) < 0.05
