# Model Card: Diabetes Risk Prediction

## Model Details

- **Model Name**: Diabetes Risk Prediction (XGBoost with Optuna tuning)
- **Version**: 1.0
- **Type**: Binary classification (Diabetic vs Non-Diabetic)
- **Framework**: XGBoost + Scikit-learn
- **Author**: Paras Kamboj
- **Date**: 2026

## Intended Use

- **Primary use**: Screening tool to flag individuals at high risk for Type 2 Diabetes based on routine health measurements
- **Intended users**: Healthcare researchers, data scientists working on clinical decision support tools, educational purposes
- **Out-of-scope uses**: This model is NOT intended for direct clinical diagnosis. It should not replace clinical judgment, laboratory testing (HbA1c, fasting glucose, OGTT), or physician consultation

## Training Data

- **Dataset**: Pima Indians Diabetes Database (NIDDK)
- **Source**: National Institute of Diabetes and Digestive and Kidney Diseases
- **Size**: 768 samples (614 train, 154 test)
- **Population**: Female patients of Pima Indian heritage, aged 21 and above
- **Features**: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- **Class distribution**: 65.1% Non-Diabetic, 34.9% Diabetic

## Limitations and Biases

### Population Bias
- The model was trained exclusively on **female patients of Pima Indian heritage**. The Pima population has one of the highest rates of Type 2 Diabetes globally, so prevalence and risk factors in this dataset may not generalize to other populations
- **Not validated** on male patients, other ethnic groups, or patients outside the 21+ age range
- Transferring this model to a different population without retraining and validation would be medically inappropriate

### Data Quality
- Several features contained biologically impossible zero values (e.g., Glucose = 0, BMI = 0), indicating missing data that was imputed using class-specific medians. This imputation approach may introduce subtle biases
- The dataset is relatively small (768 samples) — larger, more diverse datasets would improve generalizability

### Feature Limitations
- The model uses only 8 basic health measurements. Clinically relevant features like HbA1c, fasting duration, medication history, family history details, and lifestyle factors are not included
- No longitudinal data — this is a snapshot-based prediction, not a progression model

## Ethical Considerations

- **Health equity**: Deploying this model on populations it was not trained on could lead to under-diagnosis in some ethnic groups and over-diagnosis in others
- **Informed consent**: Patients should be informed if AI-based screening is part of their assessment
- **Not a replacement for testing**: A positive prediction should trigger further clinical testing (HbA1c, OGTT), not a direct diagnosis
- **Privacy**: Patient health data must be handled in compliance with applicable regulations (HIPAA, GDPR, local equivalents)

## Performance Metrics

See `results/metrics.json` and `results/metrics_summary.csv` for detailed numbers. Key metrics for the best model (XGBoost Optuna):

- **AUC-ROC**: Reported in results
- **Recall (Sensitivity)**: Reported in results — proportion of actual diabetic patients correctly identified
- **Precision**: Reported in results — proportion of predicted diabetics who are actually diabetic

### Clinical Threshold Recommendations

| Scenario | Use Case | Tradeoff |
|----------|----------|----------|
| Screening | Community health camps, primary care triage | High sensitivity — minimize missed diabetic patients, accept more false positives |
| Confirmation | Secondary testing prioritization | High specificity — minimize false positives, accept some missed cases |
| Balanced (Youden) | General purpose | Optimal balance of sensitivity and specificity |

## Recommendations for Deployment

1. **Validate on target population** before any clinical use
2. **Use as screening aid**, not diagnostic tool
3. **Pair with SHAP explanations** to maintain clinical trust and transparency
4. **Monitor performance** over time for distribution drift
5. **Recalibrate** if applied to a different population or healthcare setting
