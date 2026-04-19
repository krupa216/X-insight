"""
Configuration file for Loan Eligibility Prediction System
"""

import os

# Paths
DATA_DIR = "data"
MODEL_DIR = "models"
RESULTS_DIR = "results"

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Data Generation Settings
DATASET_SIZE = 10000
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Feature Definitions
NUMERICAL_FEATURES = [
    'credit_score',
    'annual_income',
    'employment_length_years',
    'loan_amount',
    'debt_to_income_ratio',
    'num_credit_lines',
    'num_late_payments',
    'credit_utilization',
    'savings_balance',
    'checking_balance'
]

CATEGORICAL_FEATURES = [
    'employment_status',
    'home_ownership',
    'loan_purpose',
    'education_level'
]

# Model Hyperparameters
MODEL_PARAMS = {
    'logistic_regression': {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs'],
        'max_iter': [1000]
    },
    'random_forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    },
    'xgboost': {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'min_child_weight': [1, 3, 5]
    },
    'lightgbm': {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'num_leaves': [31, 50, 70],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
}

# Cross-validation settings
CV_FOLDS = 5

# Scoring metrics
SCORING_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
