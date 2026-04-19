"""
Generate realistic synthetic loan application dataset
"""

import numpy as np
import pandas as pd
from config import DATASET_SIZE, RANDOM_STATE, DATA_DIR
import os

np.random.seed(RANDOM_STATE)

def generate_loan_dataset(n_samples=DATASET_SIZE):
    """
    Generate a realistic synthetic loan dataset with correlated features
    """
    
    # Credit Score (300-850)
    credit_score = np.random.normal(680, 80, n_samples).clip(300, 850)
    
    # Annual Income (correlated with credit score)
    base_income = 30000 + (credit_score - 300) * 150
    annual_income = base_income + np.random.normal(0, 15000, n_samples)
    annual_income = annual_income.clip(20000, 300000)
    
    # Employment Length (0-40 years)
    employment_length_years = np.random.exponential(5, n_samples).clip(0, 40)
    
    # Loan Amount (correlated with income)
    loan_amount = annual_income * np.random.uniform(0.1, 3, n_samples)
    loan_amount = loan_amount.clip(1000, 500000)
    
    # Debt to Income Ratio
    existing_debt = annual_income * np.random.uniform(0, 0.6, n_samples)
    debt_to_income_ratio = (existing_debt + loan_amount * 0.1) / annual_income
    debt_to_income_ratio = debt_to_income_ratio.clip(0, 1)
    
    # Number of Credit Lines
    num_credit_lines = np.random.poisson(5, n_samples).clip(0, 20)
    
    # Number of Late Payments (inversely correlated with credit score)
    late_payment_prob = 1 - (credit_score - 300) / 550
    num_late_payments = np.random.poisson(late_payment_prob * 3, n_samples).clip(0, 20)
    
    # Credit Utilization (inversely correlated with credit score)
    credit_utilization = np.random.beta(2, 5, n_samples) * (1 - (credit_score - 300) / 700)
    credit_utilization = credit_utilization.clip(0, 1)
    
    # Savings Balance
    savings_balance = annual_income * np.random.uniform(0, 2, n_samples)
    savings_balance = savings_balance.clip(0, 500000)
    
    # Checking Balance
    checking_balance = annual_income * np.random.uniform(0, 0.5, n_samples)
    checking_balance = checking_balance.clip(0, 100000)
    
    # Categorical Features
    employment_status = np.random.choice(
        ['Employed', 'Self-Employed', 'Unemployed', 'Retired'],
        n_samples,
        p=[0.7, 0.15, 0.05, 0.1]
    )
    
    home_ownership = np.random.choice(
        ['Own', 'Mortgage', 'Rent'],
        n_samples,
        p=[0.3, 0.4, 0.3]
    )
    
    loan_purpose = np.random.choice(
        ['Home', 'Auto', 'Education', 'Business', 'Debt Consolidation', 'Other'],
        n_samples,
        p=[0.25, 0.2, 0.15, 0.15, 0.15, 0.1]
    )
    
    education_level = np.random.choice(
        ['High School', 'Bachelor', 'Master', 'PhD'],
        n_samples,
        p=[0.3, 0.4, 0.2, 0.1]
    )
    
    # Create DataFrame
    df = pd.DataFrame({
        'credit_score': credit_score,
        'annual_income': annual_income,
        'employment_length_years': employment_length_years,
        'loan_amount': loan_amount,
        'debt_to_income_ratio': debt_to_income_ratio,
        'num_credit_lines': num_credit_lines,
        'num_late_payments': num_late_payments,
        'credit_utilization': credit_utilization,
        'savings_balance': savings_balance,
        'checking_balance': checking_balance,
        'employment_status': employment_status,
        'home_ownership': home_ownership,
        'loan_purpose': loan_purpose,
        'education_level': education_level
    })
    
    # Generate target variable (loan_approved) based on realistic criteria
    approval_score = (
        (df['credit_score'] - 300) / 550 * 0.35 +  # Credit score weight
        (1 - df['debt_to_income_ratio']) * 0.25 +   # DTI weight
        (df['annual_income'] / 300000) * 0.15 +     # Income weight
        (1 - df['num_late_payments'] / 20) * 0.15 + # Late payments weight
        (1 - df['credit_utilization']) * 0.10       # Credit utilization weight
    )
    
    # Add some randomness
    approval_score += np.random.normal(0, 0.1, n_samples)
    
    # Convert to binary (threshold at 0.5)
    df['loan_approved'] = (approval_score > 0.5).astype(int)
    
    # Adjust for employment status
    df.loc[df['employment_status'] == 'Unemployed', 'loan_approved'] = \
        (df.loc[df['employment_status'] == 'Unemployed', 'loan_approved'].values * 
         np.random.binomial(1, 0.3, sum(df['employment_status'] == 'Unemployed')))
    
    return df

def save_dataset(df, filename='loan_data.csv'):
    """Save dataset to CSV file"""
    filepath = os.path.join(DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {filepath}")
    print(f"Dataset shape: {df.shape}")
    print(f"\nApproval rate: {df['loan_approved'].mean():.2%}")
    print(f"\nFirst few rows:")
    print(df.head())
    return filepath

if __name__ == "__main__":
    print("Generating loan dataset...")
    df = generate_loan_dataset()
    save_dataset(df)
    
    # Display statistics
    print("\n" + "="*50)
    print("Dataset Statistics:")
    print("="*50)
    print(df.describe())
    print("\n" + "="*50)
    print("Categorical Features Distribution:")
    print("="*50)
    for col in ['employment_status', 'home_ownership', 'loan_purpose', 'education_level']:
        print(f"\n{col}:")
        print(df[col].value_counts())
