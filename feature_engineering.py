"""
Advanced feature engineering pipeline for loan eligibility prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TEST_SIZE, VALIDATION_SIZE, RANDOM_STATE
import joblib
import os

class LoanFeatureEngineer:
    """Feature engineering pipeline for loan data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def create_derived_features(self, df):
        """Create derived features from existing ones"""
        df = df.copy()
        
        # Income to Loan Ratio
        df['income_to_loan_ratio'] = df['annual_income'] / (df['loan_amount'] + 1)
        
        # Monthly Payment Estimate (assuming 5% interest, 5 year term)
        monthly_rate = 0.05 / 12
        n_payments = 60
        df['estimated_monthly_payment'] = (
            df['loan_amount'] * monthly_rate * (1 + monthly_rate)**n_payments /
            ((1 + monthly_rate)**n_payments - 1)
        )
        
        # Payment to Income Ratio
        df['payment_to_income_ratio'] = (df['estimated_monthly_payment'] * 12) / df['annual_income']
        
        # Total Liquid Assets
        df['total_liquid_assets'] = df['savings_balance'] + df['checking_balance']
        
        # Assets to Loan Ratio
        df['assets_to_loan_ratio'] = df['total_liquid_assets'] / (df['loan_amount'] + 1)
        
        # Credit Score Category
        df['credit_score_category'] = pd.cut(
            df['credit_score'],
            bins=[0, 580, 670, 740, 800, 850],
            labels=['Poor', 'Fair', 'Good', 'Very Good', 'Excellent']
        )
        
        # Employment Stability Score
        df['employment_stability'] = np.minimum(df['employment_length_years'] / 10, 1.0)
        
        # Credit Health Score (composite)
        df['credit_health_score'] = (
            (df['credit_score'] / 850) * 0.4 +
            (1 - df['credit_utilization']) * 0.3 +
            (1 - np.minimum(df['num_late_payments'] / 10, 1)) * 0.3
        )
        
        # Debt Burden
        df['total_debt_burden'] = df['debt_to_income_ratio'] + df['payment_to_income_ratio']
        
        # Financial Cushion
        df['financial_cushion'] = df['total_liquid_assets'] / (df['annual_income'] / 12 + 1)
        
        return df
    
    def fit_transform(self, df, target_col='loan_approved'):
        """Fit and transform the dataset"""
        df = self.create_derived_features(df)
        
        # Separate features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Encode categorical features
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
        
        # Encode credit score category
        if 'credit_score_category' in X.columns:
            self.label_encoders['credit_score_category'] = LabelEncoder()
            X['credit_score_category'] = self.label_encoders['credit_score_category'].fit_transform(
                X['credit_score_category'].astype(str)
            )
        
        # Get all numerical columns
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Scale numerical features
        X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def transform(self, df):
        """Transform new data using fitted encoders and scaler"""
        df = self.create_derived_features(df)
        
        # Remove target if present
        if 'loan_approved' in df.columns:
            X = df.drop(columns=['loan_approved'])
        else:
            X = df.copy()
        
        # Encode categorical features
        for col in CATEGORICAL_FEATURES:
            if col in X.columns and col in self.label_encoders:
                X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Encode credit score category
        if 'credit_score_category' in X.columns and 'credit_score_category' in self.label_encoders:
            X['credit_score_category'] = self.label_encoders['credit_score_category'].transform(
                X['credit_score_category'].astype(str)
            )
        
        # Get all numerical columns
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # Scale numerical features
        X[numerical_cols] = self.scaler.transform(X[numerical_cols])
        
        return X
    
    def save(self, filepath='models/feature_engineer.pkl'):
        """Save the feature engineer"""
        joblib.dump(self, filepath)
        print(f"Feature engineer saved to {filepath}")
    
    @staticmethod
    def load(filepath='models/feature_engineer.pkl'):
        """Load a saved feature engineer"""
        return joblib.load(filepath)

def prepare_data(data_path='data/loan_data.csv'):
    """Load and prepare data for modeling"""
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    print("Engineering features...")
    fe = LoanFeatureEngineer()
    X, y = fe.fit_transform(df)
    
    print(f"Total features created: {len(X.columns)}")
    print(f"Feature names: {X.columns.tolist()}")
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE, stratify=y_temp
    )
    
    print(f"\nData split:")
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Save feature engineer
    fe.save()
    
    return X_train, X_val, X_test, y_train, y_val, y_test, fe

if __name__ == "__main__":
    prepare_data()
