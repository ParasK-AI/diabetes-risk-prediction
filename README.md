# Diabetes Risk Prediction — Production ML Pipeline

End-to-end machine learning pipeline for predicting Type 2 Diabetes risk from patient health indicators. Built with production ML practices: **Optuna hyperparameter optimization**, **MLflow experiment tracking**, **SHAP explainability**, **clinical threshold optimization**, and **probability calibration analysis**.

## Clinical Significance

Early detection of Type 2 Diabetes can prevent complications like diabetic retinopathy, nephropathy, and cardiovascular disease. This project demonstrates that routine health measurements (glucose, BMI, blood pressure, insulin) can power reliable screening tools — enabling early intervention in resource-limited settings.

The pipeline goes beyond accuracy — it provides **patient-level explanations** (SHAP), **clinical threshold recommendations** for different healthcare scenarios, and **calibration analysis** to ensure predicted probabilities are reliable for clinical decision-making.

## Dataset

**Pima Indians Diabetes Database** — National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)

- **768 patients** (female, Pima Indian heritage, aged 21+)
- **8 clinical features**: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- **Binary target**: Diabetic (1) vs Non-Diabetic (0)
- **Class distribution**: 65.1% Non-Diabetic, 34.9% Diabetic (imbalanced)

## Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC | CV AUC (5-fold) |
|-------|----------|-----------|--------|----------|---------|-----------------|
| Logistic Regression | 0.7468 | 0.6154 | 0.7407 | 0.6723 | 0.8211 | 0.8472 ± 0.016 |
| Random Forest | 0.7208 | 0.5965 | 0.6296 | 0.6126 | 0.8276 | 0.8334 ± 0.023 |
| XGBoost (Default) | 0.7727 | 0.6667 | 0.7037 | 0.6847 | **0.8324** | 0.7987 ± 0.034 |
| XGBoost (Optuna) | 0.7468 | 0.6154 | 0.7407 | 0.6723 | 0.8280 | **0.8397 ± 0.017** |

XGBoost Default achieved the highest test AUC-ROC (0.832). Optuna-tuned XGBoost has comparable test performance (0.828) with markedly better cross-validation stability (std 0.017 vs 0.034) — indicating more robust generalization. Logistic Regression also performs competitively (0.847 CV-AUC), reinforcing that with only 8 routine clinical features there is a natural ceiling on tabular performance.

> These are **honest, post-data-leakage-fix numbers**. An earlier version of the pipeline reported AUC-ROC ≈ 0.95 due to a subtle bug in zero-imputation. See [Data Leakage: Discovery & Fix](#data-leakage-discovery--fix) below for the full story.

### ROC Curves

![ROC Curves](results/06_roc_curves.png)

### Precision-Recall Curves

![PR Curves](results/07_precision_recall.png)

### Model Comparison

![Comparison](results/10_model_comparison.png)

### Confusion Matrices

![Confusion](results/08_confusion_matrices.png)

## Data Leakage: Discovery & Fix

### The Bug

The initial preprocessing pipeline used **class-specific median imputation** for biologically impossible zero values:

```python
df[col] = df.groupby('Outcome')[col].transform(lambda x: x.fillna(x.median()))
```

This ran **before** the train/test split. Because the `Insulin` column had ~49% zero values and `SkinThickness` had ~30%, the imputed numbers were essentially a function of the target — i.e., each imputed row carried a clean signal of its own label. Tree-based models exploited this leakage aggressively and produced inflated test scores.

### The Fix

Switched to `SimpleImputer(strategy='median')`, **fit on the training fold only and applied to test** — the standard sklearn `fit_transform(X_train)` → `transform(X_test)` pattern. No target information ever touches the test set, and the same medians are reproducible at inference time (where the target is unknown by definition).

### Impact

| Model | AUC-ROC (Leaky) | AUC-ROC (Honest) | Δ |
|---|---|---|---|
| Logistic Regression | 0.829 | 0.821 | −0.01 |
| Random Forest | 0.946 | 0.828 | **−0.12** |
| XGBoost (Default) | 0.958 | 0.832 | **−0.13** |
| XGBoost (Optuna) | 0.952 | 0.828 | **−0.12** |

### Why Trees Dropped 12× More Than Linear

The linear model could only absorb the leakage through a single coefficient per feature — limited capacity. Tree-based models could build deep splits around the imputed `Insulin` value (a near-perfect proxy for the target), so they extracted far more "free signal" from the leak. When the leak was removed, their capacity advantage collapsed back to what the genuine features support.

### Takeaway

Test AUC of 0.83 on 768 samples with 8 routine features is **consistent with published clinical risk scores** (e.g., FINDRISC ≈ 0.80, ADA risk test ≈ 0.75–0.78). The 0.95+ numbers were not the model's true performance — they were the leakage's.

A regression test ([`tests/test_preprocessing.py::test_imputer_was_fit_on_train_only`](tests/test_preprocessing.py)) now guards against this class of bug — it asserts that `imputer.statistics_` matches the training-fold median, so any future refactor that re-introduces full-dataset fitting will fail CI.

## Optuna Hyperparameter Optimization

Bayesian optimization over 50 trials to find optimal XGBoost hyperparameters, maximizing 5-fold cross-validated AUC-ROC.

![Optuna](results/05_optuna_optimization.png)

**Best parameters found** (50 trials):
- `n_estimators`: 459, `max_depth`: 8, `learning_rate`: 0.0415
- `subsample`: 0.68, `colsample_bytree`: 0.68, `min_child_weight`: 8
- `gamma`: 4.27, `reg_alpha`: 2.83, `reg_lambda`: ~0
- Best CV AUC-ROC: 0.8398

Notice the aggressive regularization Optuna converged on — high `gamma` (4.27), high `reg_alpha` (2.83), high `min_child_weight` (8), and a low subsample (0.68). With the data leakage removed, the model has less "easy signal" to overfit to, so heavier regularization wins.

## Clinical Threshold Optimization

In healthcare, the default 0.5 threshold is rarely optimal. Different clinical scenarios need different sensitivity-specificity tradeoffs:

| Scenario | Threshold | Sensitivity | Specificity | Use Case |
|----------|-----------|-------------|-------------|----------|
| Default | 0.50 | 74.1% | 75.0% | General purpose |
| Youden Optimal | 0.27 | 92.6% | 62.0% | Best balanced performance |
| Screening | 0.28 | 90.7% | 63.0% | Community health camps — minimize missed cases |
| Confirmation | 0.79 | 42.6% | 90.0% | Specialist referral — minimize false positives |

![Threshold](results/11_threshold_optimization.png)

**Key insight**: Lowering the threshold to 0.27 catches 92.6% of diabetic patients (vs 74.1% at default) — a +18 percentage-point jump in catch rate at the cost of specificity dropping from 75% to 62%. For a screening tool this is the right tradeoff: a downstream confirmatory test (HbA1c, OGTT) filters out false positives cheaply, but a missed diabetic patient goes undiagnosed and develops complications.

## Probability Calibration

When a model says "80% risk of diabetes", is it actually 80%? Calibration curves answer this — critical for clinical trust.

![Calibration](results/12_calibration.png)

## Explainability (SHAP Analysis)

### Global Feature Impact

Each dot represents one patient. Red = high feature value, blue = low. Position on x-axis = impact on prediction.

![SHAP Summary](results/13_shap_summary.png)

**Key insights:**
- **Insulin** and **Glucose** are the strongest predictors — consistent with clinical diagnostic criteria
- **Glucose × BMI interaction** captures the compound effect of obesity on glucose intolerance
- **DiabetesPedigreeFunction** (family history) contributes significantly — genetic predisposition
- **Age** pushes predictions toward diabetic — risk increases with age

### Feature Importance (Mean |SHAP|)

![SHAP Importance](results/14_shap_importance.png)

### Individual Patient Explanations

Waterfall plots show exactly how each feature pushed the prediction for a specific patient.

![SHAP Waterfall](results/16_shap_waterfall.png)

### Feature Dependence

![SHAP Dependence](results/15_shap_dependence.png)

## MLflow Experiment Tracking

All experiments tracked with MLflow — parameters, metrics, models, and 16 plots as artifacts.

```bash
cd diabetes-risk-prediction
mlflow ui
# Open http://localhost:5000
```

**What's tracked per run**: hyperparameters, all metrics (accuracy, precision, recall, F1, AUC-ROC, CV scores), trained model artifacts, all visualizations.

## Responsible AI

See [`MODEL_CARD.md`](MODEL_CARD.md) for detailed documentation on:
- Model limitations and known biases
- Population-specific training data constraints
- Ethical considerations for healthcare deployment
- Recommendations for responsible use

## Methodology

### Preprocessing
- **Zero imputation**: Biologically impossible zeros replaced with median values learned from training data only (via `SimpleImputer`, fit on train and applied to test — prevents data leakage)
- **Feature engineering**: Glucose×BMI (obesity-glucose interaction), Age×Pregnancies, Insulin/Glucose ratio (insulin resistance proxy)
- **Scaling**: StandardScaler | **Split**: 80/20 stratified

### Class Imbalance
- LR & RF: `class_weight='balanced'` | XGBoost: `scale_pos_weight`
- Evaluation: Stratified 5-fold CV

### Models
1. **Logistic Regression** — interpretable linear baseline
2. **Random Forest** — ensemble of 200 trees
3. **XGBoost (Default)** — manually tuned gradient boosting
4. **XGBoost (Optuna)** — Bayesian-optimized over 50 trials

## Project Structure

```
diabetes-risk-prediction/
├── diabetes_prediction.py       # Complete ML pipeline (single script)
├── predict.py                   # Inference script (CLI + library API)
├── requirements.txt             # Dependencies
├── MODEL_CARD.md                # Responsible AI documentation
├── .gitignore
├── .github/workflows/ci.yml     # GitHub Actions CI (lint + tests)
├── tests/                       # pytest test suite
│   ├── test_preprocessing.py    # Data leakage + shape + scaler checks
│   └── test_predict.py          # Inference correctness
├── results/
│   ├── 01-04: EDA plots (target, distributions, correlation, boxplots)
│   ├── 05: Optuna optimization history + param importance
│   ├── 06-10: Model results (ROC, PR, confusion, importance, comparison)
│   ├── 11: Clinical threshold optimization
│   ├── 12: Probability calibration
│   ├── 13-16: SHAP (summary, importance, dependence, waterfall)
│   ├── metrics.json              # All metrics + clinical thresholds
│   └── metrics_summary.csv
├── artifacts/                    # Deployable model + preprocessors (gitignored)
│   ├── imputer.joblib
│   ├── scaler.joblib
│   ├── model.joblib
│   ├── feature_columns.json
│   └── clinical_thresholds.json
└── mlruns/                       # MLflow tracking (local, gitignored)
```

## How to Run

```bash
# Clone
git clone https://github.com/ParasK-AI/diabetes-risk-prediction.git
cd diabetes-risk-prediction

# Install dependencies
pip install -r requirements.txt

# Run full pipeline (~2 min) — trains models and dumps artifacts/
python diabetes_prediction.py

# View MLflow dashboard
mlflow ui

# Score a new patient via the inference CLI
python predict.py \
    --pregnancies 2 --glucose 145 --blood-pressure 75 \
    --skin-thickness 28 --insulin 130 --bmi 33.5 \
    --diabetes-pedigree 0.6 --age 42

# Run tests
pytest tests/ -v
```

## Inference (predict.py)

After training, `predict.py` loads the saved imputer, scaler, model, and clinical thresholds from `artifacts/` to score new patients without re-running the pipeline. It also exposes a programmatic API:

```python
from predict import predict_one

result = predict_one(
    pregnancies=2, glucose=145, blood_pressure=75, skin_thickness=28,
    insulin=130, bmi=33.5, diabetes_pedigree=0.6, age=42,
)
# {'probability': 0.80, 'default_0.50': 1, 'youden_0.27': 1, 'screening_0.28': 1, 'confirmation_0.79': 1}
```

Every prediction returns the raw probability plus the decision under each clinical threshold (default 0.50, Youden-optimal 0.27, screening 0.28, confirmation 0.79) — so the caller chooses the operating point that fits the use case.

## Testing

The test suite covers two layers:

- `tests/test_preprocessing.py` — verifies no NaNs after imputation, correct shapes, stratified split, and **explicitly asserts the imputer was fit on the training subset only** (regression guard against the data-leakage bug that was fixed in this project).
- `tests/test_predict.py` — builds minimal artifacts on the fly and validates that the inference pipeline preserves index, handles missing values (zeros), reacts directionally to glucose changes, and fails cleanly when artifacts are missing.

CI runs the suite on Python 3.10 and 3.11 (see `.github/workflows/ci.yml`).

## Tech Stack

Python · XGBoost · Scikit-learn · SHAP · MLflow · Optuna · Pandas · NumPy · Matplotlib · Seaborn

## Author

**Paras Kamboj** — Healthcare AI/ML Engineer

MSc Microbiology · Ex-Siemens Healthineers (5 yrs IVD Diagnostics) · IIT Madras Data Science

[GitHub](https://github.com/ParasK-AI) · [LinkedIn](https://www.linkedin.com/in/paras-kamboj-b95b671a6/)
