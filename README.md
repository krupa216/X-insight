# Loan Eligibility Prediction System 💰

A high-accuracy machine learning system for predicting loan eligibility with explainable AI capabilities.

## Features

- **Multiple ML Models**: Logistic Regression, Random Forest, XGBoost, LightGBM, and Ensemble
- **Advanced Feature Engineering**: 20+ derived features for improved accuracy
- **Explainable AI**: SHAP-based explanations for predictions
- **Interactive Dashboard**: Streamlit web interface for predictions
- **High Accuracy**: Optimized models with hyperparameter tuning

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Dataset
```bash
python data_generator.py
```

### 2. Train Models
```bash
python model_training.py
```

### 3. Create Explainer
```bash
python explainability.py
```

### 4. Launch Dashboard
```bash
streamlit run app.py
```

## Project Structure

```
min2/
├── config.py                 # Configuration settings
├── data_generator.py         # Synthetic data generation
├── feature_engineering.py    # Feature engineering pipeline
├── model_training.py         # Model training and evaluation
├── explainability.py         # SHAP-based explainability
├── app.py                    # Streamlit dashboard
├── requirements.txt          # Python dependencies
├── data/                     # Generated datasets
├── models/                   # Trained models and results
└── results/                  # Output files
```

## Models

The system trains and compares 5 different models:

1. **Logistic Regression** - Baseline linear model
2. **Random Forest** - Ensemble of decision trees
3. **XGBoost** - Gradient boosting with regularization
4. **LightGBM** - Fast gradient boosting framework
5. **Ensemble** - Voting classifier combining top models

## Features Used

### Numerical Features
- Credit Score
- Annual Income
- Employment Length
- Loan Amount
- Debt-to-Income Ratio
- Number of Credit Lines
- Late Payments
- Credit Utilization
- Savings & Checking Balance

### Derived Features
- Income-to-Loan Ratio
- Payment-to-Income Ratio
- Assets-to-Loan Ratio
- Credit Health Score
- Financial Cushion
- And more...

### Categorical Features
- Employment Status
- Home Ownership
- Loan Purpose
- Education Level

## Dashboard Features

- **Single Prediction**: Interactive form for individual loan applications
- **Batch Prediction**: Upload CSV for bulk predictions
- **Model Performance**: Compare all trained models
- **Feature Importance**: Visualize feature contributions

## Performance

Expected model performance:
- Accuracy: >85%
- ROC AUC: >0.90
- Balanced precision and recall

## License

MIT License
