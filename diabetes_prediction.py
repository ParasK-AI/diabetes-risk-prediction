"""
Diabetes Risk Prediction — Production ML Pipeline
===================================================
End-to-end ML pipeline for predicting Type 2 Diabetes risk from patient 
health indicators.

Features:
  • MLflow experiment tracking (parameters, metrics, models, artifacts)
  • SHAP explainability (global + patient-level explanations)
  • Optuna hyperparameter optimization (Bayesian search, MLflow-logged)
  • Clinical threshold optimization (sensitivity-specificity tradeoff)
  • Probability calibration analysis (reliable risk scores)
  • Class imbalance handling + feature engineering

Dataset: Pima Indians Diabetes Database (NIDDK)
Author: Paras Kamboj
GitHub: https://github.com/ParasK-AI
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, precision_recall_curve,
    average_precision_score
)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
import shap
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import optuna
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

plt.style.use('seaborn-v0_8-whitegrid')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════
def load_data():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
               'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(url, names=columns)

    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)
    print(f"   Shape: {df.shape[0]} patients × {df.shape[1]} features")
    print(f"   Diabetic: {(df['Outcome']==1).sum()} ({(df['Outcome']==1).mean()*100:.1f}%)")
    print(f"   Non-Diabetic: {(df['Outcome']==0).sum()} ({(df['Outcome']==0).mean()*100:.1f}%)")
    return df


# ═══════════════════════════════════════════════════════════════════
# 2. EDA
# ═══════════════════════════════════════════════════════════════════
def run_eda(df):
    print("\n" + "=" * 60)
    print("2. EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    colors = ['#2ecc71', '#e74c3c']

    # Target distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df['Outcome'].value_counts().plot.pie(
        ax=axes[0], labels=['Non-Diabetic', 'Diabetic'],
        colors=colors, autopct='%1.1f%%', startangle=90, explode=(0, 0.05)
    )
    axes[0].set_ylabel('')
    axes[0].set_title('Target Class Distribution', fontweight='bold')

    sns.countplot(data=df, x='Outcome', palette=colors, ax=axes[1])
    axes[1].set_xticklabels(['Non-Diabetic (0)', 'Diabetic (1)'])
    axes[1].set_title('Class Counts', fontweight='bold')
    for i, v in enumerate(df['Outcome'].value_counts().sort_index()):
        axes[1].text(i, v + 10, str(v), ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/01_target_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 01_target_distribution.png")

    # Feature distributions
    features = ['Glucose', 'BMI', 'Age', 'Insulin', 'BloodPressure', 'DiabetesPedigreeFunction']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for idx, feature in enumerate(features):
        ax = axes[idx // 3][idx % 3]
        for outcome, color, label in [(0, '#2ecc71', 'Non-Diabetic'), (1, '#e74c3c', 'Diabetic')]:
            subset = df[df['Outcome'] == outcome][feature]
            ax.hist(subset, bins=25, alpha=0.6, color=color, label=label, density=True)
        ax.set_title(feature, fontweight='bold')
        ax.legend(fontsize=8)
    plt.suptitle('Feature Distributions by Diabetes Outcome', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/02_feature_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 02_feature_distributions.png")

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(df.corr(), dtype=bool))
    sns.heatmap(df.corr(), mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/03_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 03_correlation_heatmap.png")

    # Box plots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for idx, col in enumerate(df.columns[:-1]):
        ax = axes[idx // 4][idx % 4]
        sns.boxplot(data=df, x='Outcome', y=col, palette=colors, ax=ax)
        ax.set_xticklabels(['Non-Diabetic', 'Diabetic'])
        ax.set_title(col, fontweight='bold', fontsize=10)
    plt.suptitle('Feature Distributions — Outlier Detection', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/04_boxplots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 04_boxplots.png")


# ═══════════════════════════════════════════════════════════════════
# 3. PREPROCESSING
# ═══════════════════════════════════════════════════════════════════
def preprocess(df):
    print("\n" + "=" * 60)
    print("3. PREPROCESSING")
    print("=" * 60)

    df = df.copy()
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

    for col in zero_cols:
        n_zeros = (df[col] == 0).sum()
        if n_zeros > 0:
            print(f"   {col}: {n_zeros} zeros → median imputation (fit on train only)")
    df[zero_cols] = df[zero_cols].replace(0, np.nan)

    # Split FIRST — imputer/scaler must learn from train only to avoid test-set leakage
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop('Outcome', axis=1), df['Outcome'],
        test_size=0.2, random_state=42, stratify=df['Outcome']
    )

    # Impute: fit medians on train, apply same medians to test
    imputer = SimpleImputer(strategy='median')
    X_train[zero_cols] = imputer.fit_transform(X_train[zero_cols])
    X_test[zero_cols] = imputer.transform(X_test[zero_cols])

    # Feature engineering — per-row math, safe to compute on each split independently
    for X_split in (X_train, X_test):
        X_split['Glucose_BMI'] = X_split['Glucose'] * X_split['BMI']
        X_split['Age_Pregnancies'] = X_split['Age'] * X_split['Pregnancies']
        X_split['Insulin_Glucose_Ratio'] = X_split['Insulin'] / (X_split['Glucose'] + 1)
    print(f"   + 3 engineered features")
    print(f"   Final features: {X_train.shape[1]}")

    # Scale: fit on train, transform both
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train),
                                   columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test),
                                  columns=X_test.columns, index=X_test.index)

    print(f"   Train: {len(X_train_scaled)} | Test: {len(X_test_scaled)}")
    return X_train_scaled, X_test_scaled, y_train, y_test, imputer, scaler


# ═══════════════════════════════════════════════════════════════════
# 4. OPTUNA HYPERPARAMETER OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════
def optimize_hyperparameters(X_train, y_train):
    print("\n" + "=" * 60)
    print("4. OPTUNA HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0.0, 5.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'scale_pos_weight': pos_weight,
            'random_state': 42,
            'eval_metric': 'logloss',
            'verbosity': 0
        }

        model = XGBClassifier(**params)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
        return scores.mean()

    study = optuna.create_study(direction='maximize', study_name='xgboost-diabetes')
    study.optimize(objective, n_trials=50, show_progress_bar=False)

    print(f"   Trials completed: {len(study.trials)}")
    print(f"   Best CV AUC-ROC: {study.best_value:.4f}")
    print(f"   Best params:")
    for k, v in study.best_params.items():
        if isinstance(v, float):
            print(f"     {k}: {v:.4f}")
        else:
            print(f"     {k}: {v}")

    # Optimization history plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Trial history
    trial_values = [t.value for t in study.trials]
    axes[0].plot(trial_values, 'o-', markersize=4, alpha=0.6, color='#3498db')
    best_so_far = [max(trial_values[:i+1]) for i in range(len(trial_values))]
    axes[0].plot(best_so_far, '-', color='#e74c3c', lw=2, label='Best so far')
    axes[0].set_xlabel('Trial')
    axes[0].set_ylabel('CV AUC-ROC')
    axes[0].set_title('Optuna Optimization History', fontweight='bold')
    axes[0].legend()

    # Parameter importance
    importances = optuna.importance.get_param_importances(study)
    params_sorted = dict(sorted(importances.items(), key=lambda x: x[1]))
    axes[1].barh(list(params_sorted.keys()), list(params_sorted.values()), color='#2ecc71')
    axes[1].set_xlabel('Importance')
    axes[1].set_title('Hyperparameter Importance', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/05_optuna_optimization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 05_optuna_optimization.png")

    return study.best_params, study


# ═══════════════════════════════════════════════════════════════════
# 5. MODEL TRAINING WITH MLFLOW
# ═══════════════════════════════════════════════════════════════════
def train_and_evaluate(X_train, X_test, y_train, y_test, best_xgb_params):
    print("\n" + "=" * 60)
    print("5. MODEL TRAINING (MLflow Tracked)")
    print("=" * 60)

    mlflow.set_tracking_uri(f"file://{os.path.dirname(os.path.abspath(__file__))}/mlruns")
    mlflow.set_experiment("diabetes-risk-prediction")

    pos_weight = round((y_train == 0).sum() / (y_train == 1).sum(), 2)

    models = {
        'Logistic_Regression': {
            'model': LogisticRegression(
                max_iter=1000, C=1.0, solver='lbfgs',
                class_weight='balanced', random_state=42
            ),
            'params': {'max_iter': 1000, 'C': 1.0, 'solver': 'lbfgs', 'class_weight': 'balanced'}
        },
        'Random_Forest': {
            'model': RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_split=5,
                min_samples_leaf=2, class_weight='balanced',
                random_state=42, n_jobs=-1
            ),
            'params': {'n_estimators': 200, 'max_depth': 8, 'min_samples_split': 5,
                       'min_samples_leaf': 2, 'class_weight': 'balanced'}
        },
        'XGBoost_Default': {
            'model': XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                random_state=42, eval_metric='logloss', verbosity=0
            ),
            'params': {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.1,
                       'scale_pos_weight': pos_weight, 'tuning': 'manual'}
        },
        'XGBoost_Optuna': {
            'model': XGBClassifier(
                **best_xgb_params,
                scale_pos_weight=pos_weight,
                random_state=42, eval_metric='logloss', verbosity=0
            ),
            'params': {**{k: round(v, 4) if isinstance(v, float) else v
                         for k, v in best_xgb_params.items()},
                       'scale_pos_weight': pos_weight, 'tuning': 'optuna_50_trials'}
        }
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, config in models.items():
        display_name = name.replace('_', ' ')
        print(f"\n   --- {display_name} ---")

        with mlflow.start_run(run_name=name):
            model = config['model']
            mlflow.log_params(config['params'])

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')

            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred),
                'auc_roc': roc_auc_score(y_test, y_prob),
                'avg_precision': average_precision_score(y_test, y_prob),
                'cv_auc_mean': cv_scores.mean(),
                'cv_auc_std': cv_scores.std()
            }

            mlflow.log_metrics(metrics)
            if 'XGBoost' in name:
                mlflow.xgboost.log_model(model, artifact_path="model")
            else:
                mlflow.sklearn.log_model(model, artifact_path="model")

            results[name] = {
                'model': model, 'metrics': metrics,
                'y_pred': y_pred, 'y_prob': y_prob,
                'run_id': mlflow.active_run().info.run_id
            }

            print(f"   Accuracy:  {metrics['accuracy']:.4f}")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall:    {metrics['recall']:.4f}")
            print(f"   F1-Score:  {metrics['f1_score']:.4f}")
            print(f"   AUC-ROC:   {metrics['auc_roc']:.4f}")
            print(f"   CV AUC:    {metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}")

    return results


# ═══════════════════════════════════════════════════════════════════
# 6. RESULT PLOTS
# ═══════════════════════════════════════════════════════════════════
def plot_results(results, y_test):
    print("\n" + "=" * 60)
    print("6. RESULT VISUALIZATIONS")
    print("=" * 60)

    color_map = {
        'Logistic_Regression': '#3498db', 'Random_Forest': '#2ecc71',
        'XGBoost_Default': '#e67e22', 'XGBoost_Optuna': '#e74c3c'
    }

    # ROC Curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        auc = res['metrics']['auc_roc']
        display = name.replace('_', ' ')
        ax.plot(fpr, tpr, color=color_map[name], lw=2, label=f"{display} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — All Models', fontweight='bold', fontsize=14)
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/06_roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 06_roc_curves.png")

    # Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
        ap = res['metrics']['avg_precision']
        display = name.replace('_', ' ')
        ax.plot(rec, prec, color=color_map[name], lw=2, label=f"{display} (AP = {ap:.3f})")
    baseline = (y_test == 1).mean()
    ax.axhline(y=baseline, color='k', linestyle='--', lw=1, alpha=0.5, label=f'Baseline ({baseline:.2f})')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves', fontweight='bold', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/07_precision_recall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 07_precision_recall.png")

    # Confusion Matrices
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for idx, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=['Non-Diab', 'Diabetic'],
                    yticklabels=['Non-Diab', 'Diabetic'])
        axes[idx].set_title(name.replace('_', ' '), fontweight='bold', fontsize=10)
        axes[idx].set_ylabel('Actual')
        axes[idx].set_xlabel('Predicted')
    plt.suptitle('Confusion Matrices', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/08_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 08_confusion_matrices.png")

    # Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    rf_model = results['Random_Forest']['model']
    rf_imp = pd.Series(rf_model.feature_importances_, index=rf_model.feature_names_in_).sort_values()
    rf_imp.tail(10).plot.barh(ax=axes[0], color='#2ecc71')
    axes[0].set_title('Random Forest — Top Features', fontweight='bold')

    xgb_model = results['XGBoost_Optuna']['model']
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=xgb_model.feature_names_in_).sort_values()
    xgb_imp.tail(10).plot.barh(ax=axes[1], color='#e74c3c')
    axes[1].set_title('XGBoost (Optuna) — Top Features', fontweight='bold')
    plt.suptitle('Feature Importance', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/09_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 09_feature_importance.png")

    # Model comparison bar
    metrics_df = pd.DataFrame({
        name.replace('_', ' '): {k: v for k, v in res['metrics'].items()
                                  if k not in ['cv_auc_std']}
        for name, res in results.items()
    }).T

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_cols = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
    metrics_df[plot_cols].plot(kind='bar', ax=ax, width=0.75, edgecolor='white')
    ax.set_title('Model Performance Comparison', fontweight='bold', fontsize=14)
    ax.set_ylabel('Score')
    ax.set_ylim([0, 1.05])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    ax.legend(loc='lower right', fontsize=8)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=6, padding=2)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/10_model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 10_model_comparison.png")

    return metrics_df


# ═══════════════════════════════════════════════════════════════════
# 7. CLINICAL THRESHOLD OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════
def optimize_threshold(results, y_test):
    print("\n" + "=" * 60)
    print("7. CLINICAL THRESHOLD OPTIMIZATION")
    print("=" * 60)

    best_model_name = 'XGBoost_Optuna'
    y_prob = results[best_model_name]['y_prob']

    thresholds = np.arange(0.05, 0.96, 0.01)
    metrics_by_threshold = []

    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        metrics_by_threshold.append({
            'threshold': t,
            'sensitivity': recall_score(y_test, y_pred_t, zero_division=0),
            'specificity': recall_score(y_test, y_pred_t, pos_label=0, zero_division=0),
            'precision': precision_score(y_test, y_pred_t, zero_division=0),
            'f1': f1_score(y_test, y_pred_t, zero_division=0),
            'accuracy': accuracy_score(y_test, y_pred_t)
        })

    thresh_df = pd.DataFrame(metrics_by_threshold)

    # Find optimal thresholds for different clinical scenarios
    # Youden's J (balanced)
    thresh_df['youden_j'] = thresh_df['sensitivity'] + thresh_df['specificity'] - 1
    youden_best = thresh_df.loc[thresh_df['youden_j'].idxmax()]

    # High sensitivity (screening: catch 90%+ diabetic patients)
    high_sens = thresh_df[thresh_df['sensitivity'] >= 0.90]
    screening_best = high_sens.loc[high_sens['specificity'].idxmax()] if len(high_sens) > 0 else youden_best

    # High specificity (confirmation: 90%+ sure non-diabetics are correct)
    high_spec = thresh_df[thresh_df['specificity'] >= 0.90]
    confirm_best = high_spec.loc[high_spec['sensitivity'].idxmax()] if len(high_spec) > 0 else youden_best

    print(f"\n   Clinical Threshold Analysis (XGBoost Optuna):")
    print(f"   {'Scenario':<25} {'Threshold':>10} {'Sensitivity':>12} {'Specificity':>12} {'F1':>8}")
    print(f"   {'-'*67}")
    print(f"   {'Default (0.50)':<25} {'0.50':>10} {recall_score(y_test, results[best_model_name]['y_pred']):>12.4f} {recall_score(y_test, results[best_model_name]['y_pred'], pos_label=0):>12.4f} {f1_score(y_test, results[best_model_name]['y_pred']):>8.4f}")
    print(f"   {'Youden Optimal':<25} {youden_best['threshold']:>10.2f} {youden_best['sensitivity']:>12.4f} {youden_best['specificity']:>12.4f} {youden_best['f1']:>8.4f}")
    print(f"   {'Screening (Sens≥90%)':<25} {screening_best['threshold']:>10.2f} {screening_best['sensitivity']:>12.4f} {screening_best['specificity']:>12.4f} {screening_best['f1']:>8.4f}")
    print(f"   {'Confirmation (Spec≥90%)':<25} {confirm_best['threshold']:>10.2f} {confirm_best['sensitivity']:>12.4f} {confirm_best['specificity']:>12.4f} {confirm_best['f1']:>8.4f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Sensitivity-Specificity tradeoff
    axes[0].plot(thresh_df['threshold'], thresh_df['sensitivity'], 'r-', lw=2, label='Sensitivity (Recall)')
    axes[0].plot(thresh_df['threshold'], thresh_df['specificity'], 'b-', lw=2, label='Specificity')
    axes[0].plot(thresh_df['threshold'], thresh_df['f1'], 'g--', lw=1.5, label='F1-Score')
    axes[0].axvline(x=youden_best['threshold'], color='purple', linestyle=':', lw=1.5,
                     label=f"Youden Optimal ({youden_best['threshold']:.2f})")
    axes[0].axvline(x=screening_best['threshold'], color='orange', linestyle=':', lw=1.5,
                     label=f"Screening ({screening_best['threshold']:.2f})")
    axes[0].set_xlabel('Classification Threshold', fontsize=12)
    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_title('Sensitivity-Specificity Tradeoff', fontweight='bold')
    axes[0].legend(fontsize=8, loc='center right')
    axes[0].set_xlim([0, 1])

    # Clinical scenario comparison
    scenarios = ['Default\n(0.50)', f'Youden\n({youden_best["threshold"]:.2f})',
                 f'Screening\n({screening_best["threshold"]:.2f})',
                 f'Confirmation\n({confirm_best["threshold"]:.2f})']
    sens_vals = [
        recall_score(y_test, results[best_model_name]['y_pred']),
        youden_best['sensitivity'], screening_best['sensitivity'], confirm_best['sensitivity']
    ]
    spec_vals = [
        recall_score(y_test, results[best_model_name]['y_pred'], pos_label=0),
        youden_best['specificity'], screening_best['specificity'], confirm_best['specificity']
    ]

    x_pos = np.arange(len(scenarios))
    width = 0.35
    axes[1].bar(x_pos - width/2, sens_vals, width, label='Sensitivity', color='#e74c3c', alpha=0.8)
    axes[1].bar(x_pos + width/2, spec_vals, width, label='Specificity', color='#3498db', alpha=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(scenarios, fontsize=9)
    axes[1].set_ylabel('Score')
    axes[1].set_title('Clinical Threshold Scenarios', fontweight='bold')
    axes[1].legend()
    axes[1].set_ylim([0, 1.1])

    for i, (s, sp) in enumerate(zip(sens_vals, spec_vals)):
        axes[1].text(i - width/2, s + 0.02, f'{s:.2f}', ha='center', fontsize=8)
        axes[1].text(i + width/2, sp + 0.02, f'{sp:.2f}', ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/11_threshold_optimization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 11_threshold_optimization.png")

    return {
        'youden': {'threshold': round(youden_best['threshold'], 2),
                    'sensitivity': round(youden_best['sensitivity'], 4),
                    'specificity': round(youden_best['specificity'], 4)},
        'screening': {'threshold': round(screening_best['threshold'], 2),
                      'sensitivity': round(screening_best['sensitivity'], 4),
                      'specificity': round(screening_best['specificity'], 4)},
        'confirmation': {'threshold': round(confirm_best['threshold'], 2),
                         'sensitivity': round(confirm_best['sensitivity'], 4),
                         'specificity': round(confirm_best['specificity'], 4)}
    }


# ═══════════════════════════════════════════════════════════════════
# 8. CALIBRATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════
def plot_calibration(results, y_test):
    print("\n" + "=" * 60)
    print("8. PROBABILITY CALIBRATION ANALYSIS")
    print("=" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    color_map = {
        'Logistic_Regression': '#3498db', 'Random_Forest': '#2ecc71',
        'XGBoost_Default': '#e67e22', 'XGBoost_Optuna': '#e74c3c'
    }

    # Calibration curves
    axes[0].plot([0, 1], [0, 1], 'k--', lw=1, label='Perfectly Calibrated')
    for name, res in results.items():
        prob_true, prob_pred = calibration_curve(y_test, res['y_prob'], n_bins=8, strategy='uniform')
        display = name.replace('_', ' ')
        axes[0].plot(prob_pred, prob_true, 's-', color=color_map[name], label=display, markersize=5)

    axes[0].set_xlabel('Mean Predicted Probability', fontsize=12)
    axes[0].set_ylabel('Fraction of Positives', fontsize=12)
    axes[0].set_title('Calibration Curves (Reliability Diagram)', fontweight='bold')
    axes[0].legend(fontsize=9)

    # Prediction distribution
    for name, res in results.items():
        display = name.replace('_', ' ')
        axes[1].hist(res['y_prob'], bins=20, alpha=0.4, color=color_map[name], label=display, density=True)

    axes[1].set_xlabel('Predicted Probability', fontsize=12)
    axes[1].set_ylabel('Density', fontsize=12)
    axes[1].set_title('Prediction Probability Distribution', fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].axvline(x=0.5, color='k', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/12_calibration.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 12_calibration.png")


# ═══════════════════════════════════════════════════════════════════
# 9. SHAP EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════
def run_shap_analysis(results, X_test, y_test):
    print("\n" + "=" * 60)
    print("9. SHAP EXPLAINABILITY ANALYSIS")
    print("=" * 60)

    xgb_model = results['XGBoost_Optuna']['model']
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)

    # Summary beeswarm
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test, plot_type="dot", show=False, max_display=11)
    plt.title('SHAP Feature Impact — XGBoost (Optuna)\n(Each dot = one patient)', fontweight='bold', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/13_shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 13_shap_summary.png")

    # Bar importance
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=11)
    plt.title('SHAP Mean Feature Importance', fontweight='bold', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/14_shap_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 14_shap_importance.png")

    # Dependence plots (top 3)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[-3:][::-1]
    top_features = [X_test.columns[i] for i in top_idx]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, feature in enumerate(top_features):
        shap.dependence_plot(feature, shap_values, X_test, interaction_index=None,
                             ax=axes[idx], show=False)
        axes[idx].set_title(f'SHAP Dependence: {feature}', fontweight='bold', fontsize=11)
    plt.suptitle('How Top Features Affect Prediction', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/15_shap_dependence.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 15_shap_dependence.png")

    # Waterfall (individual patients)
    y_pred = results['XGBoost_Optuna']['y_pred']
    diabetic_idx = X_test.index[(y_pred == 1) & (y_test == 1)]
    non_diabetic_idx = X_test.index[(y_pred == 0) & (y_test == 0)]

    fig = plt.figure(figsize=(16, 6))
    cases = [
        (diabetic_idx[0] if len(diabetic_idx) > 0 else X_test.index[0], "Diabetic Patient"),
        (non_diabetic_idx[0] if len(non_diabetic_idx) > 0 else X_test.index[1], "Non-Diabetic Patient")
    ]
    for idx, (patient_idx, title) in enumerate(cases):
        pos = list(X_test.index).index(patient_idx)
        explanation = shap.Explanation(
            values=shap_values[pos], base_values=explainer.expected_value,
            data=X_test.iloc[pos].values, feature_names=X_test.columns.tolist()
        )
        plt.subplot(1, 2, idx + 1)
        shap.plots.waterfall(explanation, show=False, max_display=10)
        plt.title(f'Prediction Breakdown: {title}', fontweight='bold', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/16_shap_waterfall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ 16_shap_waterfall.png")

    return shap_values


# ═══════════════════════════════════════════════════════════════════
# 10. SAVE RESULTS
# ═══════════════════════════════════════════════════════════════════
def save_results(results, metrics_df, threshold_results, imputer, scaler, feature_columns):
    print("\n" + "=" * 60)
    print("10. SAVING RESULTS")
    print("=" * 60)

    output = {
        'model_metrics': {},
        'clinical_thresholds': threshold_results
    }
    for name, res in results.items():
        output['model_metrics'][name] = {k: round(v, 4) for k, v in res['metrics'].items()}
        output['model_metrics'][name]['mlflow_run_id'] = res['run_id']

    with open(f'{RESULTS_DIR}/metrics.json', 'w') as f:
        json.dump(output, f, indent=2)

    metrics_df.to_csv(f'{RESULTS_DIR}/metrics_summary.csv')

    # Dump deployable artifacts for predict.py (independent of MLflow)
    joblib.dump(imputer, f'{ARTIFACTS_DIR}/imputer.joblib')
    joblib.dump(scaler, f'{ARTIFACTS_DIR}/scaler.joblib')
    joblib.dump(results['XGBoost_Optuna']['model'], f'{ARTIFACTS_DIR}/model.joblib')
    with open(f'{ARTIFACTS_DIR}/feature_columns.json', 'w') as f:
        json.dump(list(feature_columns), f, indent=2)
    with open(f'{ARTIFACTS_DIR}/clinical_thresholds.json', 'w') as f:
        json.dump(threshold_results, f, indent=2)

    # Log all artifacts to MLflow
    for name, res in results.items():
        with mlflow.start_run(run_id=res['run_id']):
            for f in os.listdir(RESULTS_DIR):
                if f.endswith('.png'):
                    mlflow.log_artifact(f'{RESULTS_DIR}/{f}', artifact_path="plots")

    print("   ✓ metrics.json (with clinical thresholds)")
    print("   ✓ metrics_summary.csv")
    print("   ✓ artifacts/ (imputer, scaler, model, feature_columns, clinical_thresholds)")
    print("   ✓ All plots logged to MLflow")


# ═══════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n🔬 DIABETES RISK PREDICTION — PRODUCTION ML PIPELINE")
    print("   MLflow | SHAP | Optuna | Clinical Thresholds | Calibration\n")

    # 1-2. Load & EDA
    df = load_data()
    run_eda(df)

    # 3. Preprocess
    X_train, X_test, y_train, y_test, imputer, scaler = preprocess(df)

    # 4. Optuna hyperparameter optimization
    best_xgb_params, study = optimize_hyperparameters(X_train, y_train)

    # 5. Train all models (MLflow tracked)
    results = train_and_evaluate(X_train, X_test, y_train, y_test, best_xgb_params)

    # 6. Result visualizations
    metrics_df = plot_results(results, y_test)

    # 7. Clinical threshold optimization
    threshold_results = optimize_threshold(results, y_test)

    # 8. Calibration analysis
    plot_calibration(results, y_test)

    # 9. SHAP explainability
    shap_values = run_shap_analysis(results, X_test, y_test)

    # 10. Save everything
    save_results(results, metrics_df, threshold_results, imputer, scaler, X_train.columns)

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    summary = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
    print(metrics_df[summary].round(4).to_string())

    best = max(results.items(), key=lambda x: x[1]['metrics']['auc_roc'])
    print(f"\n   🏆 Best Model: {best[0].replace('_', ' ')} (AUC-ROC: {best[1]['metrics']['auc_roc']:.4f})")
    print(f"\n   📊 MLflow: run 'mlflow ui' → http://localhost:5000")
    print(f"   📁 Results: {RESULTS_DIR}/")
    print(f"   📈 Plots: 16 visualizations generated")
    print("=" * 60)
