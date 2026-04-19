"""
SHAP-based explainability for loan eligibility predictions
"""

import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib
from config import MODEL_DIR

class LoanExplainer:
    """Explainability wrapper for loan eligibility models using SHAP"""
    
    def __init__(self, model, X_train, feature_names):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.explainer = None
        
    def create_explainer(self):
        """Create SHAP explainer"""
        print("Creating SHAP explainer...")
        
        model_type = type(self.model).__name__
        
        if 'Voting' in model_type:
            # For ensemble, use the first tree-based estimator
            base_model = self.model.estimators_[0]
            self.explainer = shap.TreeExplainer(base_model)
        elif any(x in model_type for x in ['XGB', 'LGBM', 'RandomForest', 'GradientBoosting']):
            self.explainer = shap.TreeExplainer(self.model)
        else:
            # For logistic regression, use Explainer (auto-selects best method)
            self.explainer = shap.Explainer(self.model, self.X_train)
        
        print("SHAP explainer created successfully!")
        
    def compute_shap_values(self, X):
        """Compute SHAP values for given data"""
        if self.explainer is None:
            self.create_explainer()
        
        # Convert to numpy array if DataFrame
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        shap_values = self.explainer.shap_values(X)
        
        # Handle different SHAP value formats
        if isinstance(shap_values, list):
            # Binary classification returns list [class_0, class_1]
            shap_values = shap_values[1]
        
        return shap_values
    
    def global_feature_importance(self, X, save_path=None):
        """Generate global feature importance plot"""
        print("\nGenerating global feature importance...")
        
        shap_values = self.compute_shap_values(X)
        
        # Convert X to numpy if needed
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_array, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Global importance plot saved to {save_path}")
        
        plt.close()
        
        # Return feature importance as DataFrame
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Ensure it's 1D
        if len(mean_abs_shap.shape) > 1:
            mean_abs_shap = mean_abs_shap.flatten()
        
        # Ensure lengths match
        if len(mean_abs_shap) != len(self.feature_names):
            print(f"Warning: SHAP values length ({len(mean_abs_shap)}) != feature names length ({len(self.feature_names)})")
            # Truncate or pad as needed
            min_len = min(len(mean_abs_shap), len(self.feature_names))
            mean_abs_shap = mean_abs_shap[:min_len]
            feature_names_subset = self.feature_names[:min_len]
        else:
            feature_names_subset = self.feature_names
        
        feature_importance = pd.DataFrame({
            'feature': feature_names_subset,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def explain_prediction(self, X_instance, instance_index=0, save_path=None):
        """Explain individual prediction"""
        print(f"\nExplaining prediction for instance {instance_index}...")
        
        # Convert to numpy if DataFrame
        if isinstance(X_instance, pd.DataFrame):
            X_instance = X_instance.values
        
        shap_values = self.compute_shap_values(X_instance)
        
        # Ensure 2D array
        if len(X_instance.shape) == 1:
            X_instance = X_instance.reshape(1, -1)
        
        if len(shap_values.shape) == 1:
            shap_values = shap_values.reshape(1, -1)
        
        # Get values for this instance
        shap_vals_instance = shap_values[instance_index]
        
        # Ensure 1D
        if len(shap_vals_instance.shape) > 1:
            shap_vals_instance = shap_vals_instance.flatten()
        
        # Match lengths
        if len(shap_vals_instance) != len(self.feature_names):
            min_len = min(len(shap_vals_instance), len(self.feature_names))
            shap_vals_instance = shap_vals_instance[:min_len]
            feature_names_subset = self.feature_names[:min_len]
        else:
            feature_names_subset = self.feature_names
        
        # Create waterfall plot
        try:
            plt.figure(figsize=(10, 6))
            
            expected_value = self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0
            if isinstance(expected_value, np.ndarray):
                expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
            
            explanation = shap.Explanation(
                values=shap_vals_instance,
                base_values=expected_value,
                data=X_instance[instance_index][:len(shap_vals_instance)],
                feature_names=feature_names_subset
            )
            
            shap.plots.waterfall(explanation, show=False)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Explanation plot saved to {save_path}")
            
            plt.close()
        except Exception as e:
            print(f"Could not create waterfall plot: {e}")
        
        # Return feature contributions
        feature_contributions = pd.DataFrame({
            'feature': feature_names_subset,
            'shap_value': shap_vals_instance
        }).sort_values('shap_value', key=abs, ascending=False)
        
        return feature_contributions
    
    def save(self, filepath=f'{MODEL_DIR}/explainer.pkl'):
        """Save the explainer"""
        joblib.dump(self, filepath)
        print(f"Explainer saved to {filepath}")
    
    @staticmethod
    def load(filepath=f'{MODEL_DIR}/explainer.pkl'):
        """Load a saved explainer"""
        return joblib.load(filepath)

def create_explainer(model_name='lightgbm'):
    """Create and save SHAP explainer for a trained model"""
    print(f"Creating SHAP explainer for {model_name} model...")
    
    # Load model
    model = joblib.load(f'{MODEL_DIR}/{model_name}_model.pkl')
    
    # Load feature engineer to get feature names
    from feature_engineering import LoanFeatureEngineer
    fe = LoanFeatureEngineer.load()
    
    # Load training data (use smaller sample for SHAP)
    from feature_engineering import prepare_data
    X_train, _, _, _, _, _, _ = prepare_data()
    
    # Use a sample for background data
    X_sample = X_train.sample(min(100, len(X_train)), random_state=42)
    
    # Create explainer
    explainer = LoanExplainer(model, X_sample, fe.feature_names)
    explainer.create_explainer()
    
    # Generate global importance on a sample
    test_sample = X_train.sample(min(500, len(X_train)), random_state=42)
    feature_importance = explainer.global_feature_importance(
        test_sample,
        save_path=f'{MODEL_DIR}/global_importance.png'
    )
    
    print("\nTop 10 Most Important Features (SHAP):")
    print(feature_importance.head(10))
    
    # Save explainer
    explainer.save()
    
    print("\nSHAP explainer created successfully!")
    
    return explainer

if __name__ == "__main__":
    # Use LightGBM as it's the best performing model
    create_explainer('lightgbm')
