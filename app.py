"""
Interactive Streamlit Dashboard for Loan Eligibility Prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from feature_engineering import LoanFeatureEngineer
from explainability import LoanExplainer
import os

# Page configuration
st.set_page_config(
    page_title="Loan Eligibility Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .approved {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
    }
    .rejected {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load trained models and feature engineer"""
    try:
        models = {}
        model_names = ['logistic_regression', 'random_forest', 'xgboost', 'lightgbm', 'ensemble']
        
        for name in model_names:
            path = f'models/{name}_model.pkl'
            if os.path.exists(path):
                models[name] = joblib.load(path)
        
        fe = LoanFeatureEngineer.load('models/feature_engineer.pkl')
        
        # Try to load explainer
        explainer = None
        if os.path.exists('models/explainer.pkl'):
            explainer = LoanExplainer.load('models/explainer.pkl')
        
        return models, fe, explainer
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

def generate_text_explanation(prediction, probability, input_data, credit_score, 
                              debt_to_income_ratio, annual_income, loan_amount, 
                              num_late_payments, employment_status):
    """Generate human-readable explanation for the loan decision"""
    
    approval_prob = probability[1]
    
    if prediction == 1:
        # Approved loan explanation
        reasons = []
        
        if credit_score >= 700:
            reasons.append(f"✅ **Excellent credit score** ({credit_score}) demonstrates strong creditworthiness")
        elif credit_score >= 650:
            reasons.append(f"✅ **Good credit score** ({credit_score}) shows reliable payment history")
        else:
            reasons.append(f"⚠️ Credit score ({credit_score}) is acceptable but could be improved")
        
        if debt_to_income_ratio <= 0.35:
            reasons.append(f"✅ **Low debt-to-income ratio** ({debt_to_income_ratio:.1%}) indicates manageable debt levels")
        elif debt_to_income_ratio <= 0.43:
            reasons.append(f"✅ **Moderate debt-to-income ratio** ({debt_to_income_ratio:.1%}) is within acceptable limits")
        
        if annual_income >= 75000:
            reasons.append(f"✅ **Strong annual income** (${annual_income:,.0f}) provides good repayment capacity")
        elif annual_income >= 50000:
            reasons.append(f"✅ **Solid annual income** (${annual_income:,.0f}) supports loan repayment")
        
        if num_late_payments == 0:
            reasons.append(f"✅ **Perfect payment history** with no late payments")
        elif num_late_payments <= 2:
            reasons.append(f"✅ **Minimal late payments** ({num_late_payments}) shows generally responsible behavior")
        
        if employment_status == 'Employed':
            reasons.append(f"✅ **Stable employment** provides consistent income source")
        
        income_to_loan = annual_income / loan_amount if loan_amount > 0 else 0
        if income_to_loan >= 2:
            reasons.append(f"✅ **Loan amount** (${loan_amount:,.0f}) is well within income capacity")
        
        explanation = f"""
**🎉 Loan Application APPROVED with {approval_prob:.1%} confidence**

Based on our AI model analysis, this application meets our lending criteria. Here are the key factors supporting this decision:

{chr(10).join(reasons)}

**Overall Assessment:** The applicant demonstrates strong financial health and creditworthiness, making them a low-risk borrower. The combination of good credit history, manageable debt levels, and sufficient income provides confidence in their ability to repay the loan.
"""
    else:
        # Rejected loan explanation
        concerns = []
        
        if credit_score < 650:
            concerns.append(f"❌ **Low credit score** ({credit_score}) indicates higher credit risk")
        elif credit_score < 700:
            concerns.append(f"⚠️ **Below-average credit score** ({credit_score}) raises some concerns")
        
        if debt_to_income_ratio > 0.43:
            concerns.append(f"❌ **High debt-to-income ratio** ({debt_to_income_ratio:.1%}) suggests heavy debt burden")
        elif debt_to_income_ratio > 0.35:
            concerns.append(f"⚠️ **Elevated debt-to-income ratio** ({debt_to_income_ratio:.1%}) indicates significant existing debt")
        
        if num_late_payments > 3:
            concerns.append(f"❌ **Multiple late payments** ({num_late_payments}) shows inconsistent payment behavior")
        elif num_late_payments > 0:
            concerns.append(f"⚠️ **Some late payments** ({num_late_payments}) in credit history")
        
        if employment_status == 'Unemployed':
            concerns.append(f"❌ **Unemployment** creates uncertainty about repayment ability")
        
        income_to_loan = annual_income / loan_amount if loan_amount > 0 else 0
        if income_to_loan < 1:
            concerns.append(f"❌ **Loan amount** (${loan_amount:,.0f}) exceeds annual income, creating high repayment risk")
        elif income_to_loan < 1.5:
            concerns.append(f"⚠️ **Loan amount** (${loan_amount:,.0f}) is high relative to income")
        
        if annual_income < 40000:
            concerns.append(f"⚠️ **Limited income** (${annual_income:,.0f}) may strain repayment capacity")
        
        explanation = f"""
**⛔ Loan Application DENIED with {approval_prob:.1%} approval probability**

Based on our AI model analysis, this application does not currently meet our lending criteria. Here are the primary concerns:

{chr(10).join(concerns)}

**Recommendations for Improvement:**
- 🎯 Work on improving credit score through timely payments and reducing credit utilization
- 💰 Reduce existing debt to lower debt-to-income ratio
- 📈 Consider a smaller loan amount or wait until income increases
- ⏰ Build a stronger payment history with no late payments
- 💼 Ensure stable employment before reapplying

**Note:** You may reapply once these factors have improved. Consider speaking with a financial advisor for personalized guidance.
"""
    
    return explanation

def generate_shap_text_explanation(feature_contributions, prediction):
    """Generate text explanation from SHAP values"""
    
    top_5 = feature_contributions.head(5)
    
    if prediction == 1:
        explanation = "**The model approved this loan primarily because:**\n\n"
    else:
        explanation = "**The model rejected this loan primarily because:**\n\n"
    
    for idx, row in top_5.iterrows():
        feature = row['feature']
        shap_value = row['shap_value']
        
        # Interpret feature names
        feature_readable = feature.replace('_', ' ').title()
        
        if shap_value > 0:
            impact = "**positively influenced**" if prediction == 1 else "**increased approval likelihood**"
            explanation += f"- {feature_readable} {impact} the decision (SHAP: +{abs(shap_value):.3f})\n"
        else:
            impact = "**negatively influenced**" if prediction == 1 else "**decreased approval likelihood**"
            explanation += f"- {feature_readable} {impact} the decision (SHAP: -{abs(shap_value):.3f})\n"
    
    explanation += "\n*SHAP values measure how much each feature pushed the prediction toward approval (positive) or rejection (negative).*"
    
    return explanation

def main():
    st.markdown('<h1 class="main-header">💰 Loan Eligibility Prediction System</h1>', unsafe_allow_html=True)
    
    # Load models
    models, fe, explainer = load_models()
    
    if models is None:
        st.error("⚠️ Models not found. Please train the models first by running: `python model_training.py`")
        return
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    app_mode = st.sidebar.selectbox(
        "Select Mode",
        ["Single Prediction", "Batch Prediction", "Model Performance", "Feature Importance"]
    )
    
    model_choice = st.sidebar.selectbox(
        "Select Model",
        list(models.keys()),
        index=list(models.keys()).index('ensemble') if 'ensemble' in models else 0
    )
    
    if app_mode == "Single Prediction":
        single_prediction_mode(models[model_choice], fe, explainer)
    
    elif app_mode == "Batch Prediction":
        batch_prediction_mode(models[model_choice], fe)
    
    elif app_mode == "Model Performance":
        model_performance_mode()
    
    elif app_mode == "Feature Importance":
        feature_importance_mode(explainer)

def single_prediction_mode(model, fe, explainer):
    """Single loan application prediction"""
    st.header("📋 Loan Application Form")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Personal Information")
        credit_score = st.slider("Credit Score", 300, 850, 680)
        annual_income = st.number_input("Annual Income ($)", 20000, 300000, 60000, step=5000)
        employment_length_years = st.slider("Employment Length (years)", 0, 40, 5)
        employment_status = st.selectbox("Employment Status", 
                                        ['Employed', 'Self-Employed', 'Unemployed', 'Retired'])
        education_level = st.selectbox("Education Level",
                                      ['High School', 'Bachelor', 'Master', 'PhD'])
    
    with col2:
        st.subheader("Loan Details")
        loan_amount = st.number_input("Loan Amount ($)", 1000, 500000, 50000, step=5000)
        loan_purpose = st.selectbox("Loan Purpose",
                                   ['Home', 'Auto', 'Education', 'Business', 'Debt Consolidation', 'Other'])
        home_ownership = st.selectbox("Home Ownership", ['Own', 'Mortgage', 'Rent'])
    
    with col3:
        st.subheader("Financial Information")
        debt_to_income_ratio = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.3, 0.01)
        num_credit_lines = st.slider("Number of Credit Lines", 0, 20, 5)
        num_late_payments = st.slider("Number of Late Payments", 0, 20, 0)
        credit_utilization = st.slider("Credit Utilization", 0.0, 1.0, 0.3, 0.01)
        savings_balance = st.number_input("Savings Balance ($)", 0, 500000, 10000, step=1000)
        checking_balance = st.number_input("Checking Balance ($)", 0, 100000, 5000, step=500)
    
    if st.button("🔍 Predict Loan Eligibility", use_container_width=True):
        # Create input dataframe
        input_data = pd.DataFrame({
            'credit_score': [credit_score],
            'annual_income': [annual_income],
            'employment_length_years': [employment_length_years],
            'loan_amount': [loan_amount],
            'debt_to_income_ratio': [debt_to_income_ratio],
            'num_credit_lines': [num_credit_lines],
            'num_late_payments': [num_late_payments],
            'credit_utilization': [credit_utilization],
            'savings_balance': [savings_balance],
            'checking_balance': [checking_balance],
            'employment_status': [employment_status],
            'home_ownership': [home_ownership],
            'loan_purpose': [loan_purpose],
            'education_level': [education_level]
        })
        
        # Transform features
        X = fe.transform(input_data)
        
        # Make prediction
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0]
        
        # Display result
        st.markdown("---")
        st.header("📊 Prediction Result")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.markdown('<div class="approved">✅ LOAN APPROVED</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="rejected">❌ LOAN REJECTED</div>', unsafe_allow_html=True)
        
        with col2:
            st.metric("Approval Probability", f"{probability[1]:.1%}")
            st.metric("Rejection Probability", f"{probability[0]:.1%}")
        
        # Text-based reasoning explanation
        st.markdown("---")
        st.header("📝 Decision Reasoning")
        
        # Generate human-readable explanation
        reasoning_text = generate_text_explanation(
            prediction, probability, input_data, 
            credit_score, debt_to_income_ratio, annual_income, 
            loan_amount, num_late_payments, employment_status
        )
        
        st.info(reasoning_text)
        
        # Explanation
        if explainer is not None:
            st.markdown("---")
            st.header("🔍 Detailed SHAP Explanation")
            
            try:
                feature_contributions = explainer.explain_prediction(X.values, 0)
                
                # Generate detailed text explanation from SHAP values
                st.subheader("📊 Why This Decision?")
                shap_text = generate_shap_text_explanation(feature_contributions, prediction)
                st.markdown(shap_text)
                
                st.subheader("Top Contributing Factors")
                
                top_features = feature_contributions.head(10)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                colors = ['green' if x > 0 else 'red' for x in top_features['shap_value']]
                ax.barh(top_features['feature'], top_features['shap_value'], color=colors)
                ax.set_xlabel('SHAP Value (Impact on Prediction)')
                ax.set_title('Feature Contributions to Prediction')
                ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
                plt.tight_layout()
                st.pyplot(fig)
                
                st.dataframe(feature_contributions.head(10), use_container_width=True)
                
            except Exception as e:
                st.warning(f"Could not generate SHAP explanation: {e}")

def batch_prediction_mode(model, fe):
    """Batch prediction from CSV file"""
    st.header("📁 Batch Loan Prediction")
    
    st.info("Upload a CSV file with loan applications. Required columns: " + 
            "credit_score, annual_income, employment_length_years, loan_amount, " +
            "debt_to_income_ratio, num_credit_lines, num_late_payments, " +
            "credit_utilization, savings_balance, checking_balance, " +
            "employment_status, home_ownership, loan_purpose, education_level")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("Uploaded Data")
        st.dataframe(df.head(), use_container_width=True)
        
        if st.button("Run Batch Prediction"):
            # Transform features
            X = fe.transform(df)
            
            # Make predictions
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)[:, 1]
            
            # Add results to dataframe
            df['prediction'] = predictions
            df['approval_probability'] = probabilities
            df['decision'] = df['prediction'].map({1: 'Approved', 0: 'Rejected'})
            
            st.success(f"✅ Processed {len(df)} applications")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Applications", len(df))
            with col2:
                st.metric("Approved", sum(predictions == 1))
            with col3:
                st.metric("Rejected", sum(predictions == 0))
            
            st.subheader("Results")
            st.dataframe(df, use_container_width=True)
            
            # Download results
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results",
                data=csv,
                file_name="loan_predictions.csv",
                mime="text/csv"
            )

def model_performance_mode():
    """Display model performance metrics"""
    st.header("📈 Model Performance Comparison")
    
    if os.path.exists('models/model_comparison.csv'):
        comparison_df = pd.read_csv('models/model_comparison.csv', index_col=0)
        
        st.subheader("Performance Metrics")
        st.dataframe(comparison_df.style.highlight_max(axis=0, color='lightgreen'), 
                    use_container_width=True)
        
        # Plot comparison
        if os.path.exists('models/model_comparison.png'):
            st.image('models/model_comparison.png', use_column_width=True)
        
        # Best model
        best_model = comparison_df['ROC AUC'].idxmax()
        best_score = comparison_df.loc[best_model, 'ROC AUC']
        
        st.success(f"🏆 Best Model: **{best_model}** with ROC AUC of **{best_score:.4f}**")
    else:
        st.warning("Model comparison results not found. Please train the models first.")

def feature_importance_mode(explainer):
    """Display feature importance"""
    st.header("🎯 Feature Importance Analysis")
    
    if explainer is None:
        st.warning("Explainer not available. Please run: `python explainability.py`")
        return
    
    if os.path.exists('models/global_importance.png'):
        st.image('models/global_importance.png', use_column_width=True)
    else:
        st.info("Generating feature importance plot...")
        
        try:
            from feature_engineering import prepare_data
            X_train, _, _, _, _, _, _ = prepare_data()
            
            feature_importance = explainer.global_feature_importance(
                X_train.sample(min(1000, len(X_train))),
                save_path='models/global_importance.png'
            )
            
            st.dataframe(feature_importance, use_container_width=True)
            st.image('models/global_importance.png', use_column_width=True)
        except Exception as e:
            st.error(f"Error generating feature importance: {e}")

if __name__ == "__main__":
    main()
