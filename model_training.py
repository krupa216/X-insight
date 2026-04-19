"""
Model training with multiple algorithms and hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, confusion_matrix
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from config import MODEL_PARAMS, CV_FOLDS, RANDOM_STATE, MODEL_DIR
from feature_engineering import prepare_data
import warnings
warnings.filterwarnings('ignore')

class LoanEligibilityModel:
    """Train and evaluate loan eligibility models"""
    
    def __init__(self):
        self.models = {}
        self.best_models = {}
        self.results = {}
        
    def train_logistic_regression(self, X_train, y_train, X_val, y_val):
        """Train Logistic Regression with hyperparameter tuning"""
        print("\n" + "="*60)
        print("Training Logistic Regression...")
        print("="*60)
        
        lr = LogisticRegression(random_state=RANDOM_STATE)
        
        # Randomized search for faster tuning
        search = RandomizedSearchCV(
            lr, MODEL_PARAMS['logistic_regression'],
            n_iter=10, cv=CV_FOLDS, scoring='roc_auc',
            random_state=RANDOM_STATE, n_jobs=-1, verbose=1
        )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        
        # Evaluate
        y_pred = best_model.predict(X_val)
        y_pred_proba = best_model.predict_proba(X_val)[:, 1]
        
        results = self._calculate_metrics(y_val, y_pred, y_pred_proba)
        results['best_params'] = search.best_params_
        
        self.models['logistic_regression'] = best_model
        self.results['logistic_regression'] = results
        
        print(f"Best params: {search.best_params_}")
        self._print_metrics(results)
        
        return best_model, results
    
    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest with hyperparameter tuning"""
        print("\n" + "="*60)
        print("Training Random Forest...")
        print("="*60)
        
        rf = RandomForestClassifier(random_state=RANDOM_STATE)
        
        search = RandomizedSearchCV(
            rf, MODEL_PARAMS['random_forest'],
            n_iter=20, cv=CV_FOLDS, scoring='roc_auc',
            random_state=RANDOM_STATE, n_jobs=-1, verbose=1
        )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        
        y_pred = best_model.predict(X_val)
        y_pred_proba = best_model.predict_proba(X_val)[:, 1]
        
        results = self._calculate_metrics(y_val, y_pred, y_pred_proba)
        results['best_params'] = search.best_params_
        
        self.models['random_forest'] = best_model
        self.results['random_forest'] = results
        
        print(f"Best params: {search.best_params_}")
        self._print_metrics(results)
        
        return best_model, results
    
    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost with hyperparameter tuning"""
        print("\n" + "="*60)
        print("Training XGBoost...")
        print("="*60)
        
        xgb = XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss')
        
        search = RandomizedSearchCV(
            xgb, MODEL_PARAMS['xgboost'],
            n_iter=20, cv=CV_FOLDS, scoring='roc_auc',
            random_state=RANDOM_STATE, n_jobs=-1, verbose=1
        )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        
        y_pred = best_model.predict(X_val)
        y_pred_proba = best_model.predict_proba(X_val)[:, 1]
        
        results = self._calculate_metrics(y_val, y_pred, y_pred_proba)
        results['best_params'] = search.best_params_
        
        self.models['xgboost'] = best_model
        self.results['xgboost'] = results
        
        print(f"Best params: {search.best_params_}")
        self._print_metrics(results)
        
        return best_model, results
    
    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM with hyperparameter tuning"""
        print("\n" + "="*60)
        print("Training LightGBM...")
        print("="*60)
        
        lgbm = LGBMClassifier(random_state=RANDOM_STATE, verbose=-1)
        
        search = RandomizedSearchCV(
            lgbm, MODEL_PARAMS['lightgbm'],
            n_iter=20, cv=CV_FOLDS, scoring='roc_auc',
            random_state=RANDOM_STATE, n_jobs=-1, verbose=1
        )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        
        y_pred = best_model.predict(X_val)
        y_pred_proba = best_model.predict_proba(X_val)[:, 1]
        
        results = self._calculate_metrics(y_val, y_pred, y_pred_proba)
        results['best_params'] = search.best_params_
        
        self.models['lightgbm'] = best_model
        self.results['lightgbm'] = results
        
        print(f"Best params: {search.best_params_}")
        self._print_metrics(results)
        
        return best_model, results
    
    def train_ensemble(self, X_train, y_train, X_val, y_val):
        """Create ensemble model from best individual models"""
        print("\n" + "="*60)
        print("Training Ensemble Model...")
        print("="*60)
        
        # Use the best models trained so far
        estimators = [
            ('rf', self.models['random_forest']),
            ('xgb', self.models['xgboost']),
            ('lgbm', self.models['lightgbm'])
        ]
        
        ensemble = VotingClassifier(estimators=estimators, voting='soft')
        ensemble.fit(X_train, y_train)
        
        y_pred = ensemble.predict(X_val)
        y_pred_proba = ensemble.predict_proba(X_val)[:, 1]
        
        results = self._calculate_metrics(y_val, y_pred, y_pred_proba)
        
        self.models['ensemble'] = ensemble
        self.results['ensemble'] = results
        
        self._print_metrics(results)
        
        return ensemble, results
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate all evaluation metrics"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }
    
    def _print_metrics(self, results):
        """Print evaluation metrics"""
        print(f"\nAccuracy:  {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall:    {results['recall']:.4f}")
        print(f"F1 Score:  {results['f1']:.4f}")
        print(f"ROC AUC:   {results['roc_auc']:.4f}")
        print(f"\nConfusion Matrix:")
        print(results['confusion_matrix'])
    
    def compare_models(self):
        """Compare all trained models"""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        comparison_df = pd.DataFrame({
            model_name: {
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1 Score': results['f1'],
                'ROC AUC': results['roc_auc']
            }
            for model_name, results in self.results.items()
        }).T
        
        comparison_df = comparison_df.sort_values('ROC AUC', ascending=False)
        print(comparison_df)
        
        # Save comparison
        comparison_df.to_csv(f'{MODEL_DIR}/model_comparison.csv')
        
        # Plot comparison
        self._plot_comparison(comparison_df)
        
        return comparison_df
    
    def _plot_comparison(self, comparison_df):
        """Plot model comparison"""
        fig, ax = plt.subplots(figsize=(12, 6))
        comparison_df.plot(kind='bar', ax=ax)
        plt.title('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.xlabel('Model', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.legend(loc='lower right')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{MODEL_DIR}/model_comparison.png', dpi=300)
        print(f"\nComparison plot saved to {MODEL_DIR}/model_comparison.png")
    
    def save_models(self):
        """Save all trained models"""
        for model_name, model in self.models.items():
            filepath = f'{MODEL_DIR}/{model_name}_model.pkl'
            joblib.dump(model, filepath)
            print(f"Saved {model_name} to {filepath}")
    
    def get_best_model(self):
        """Get the best performing model based on ROC AUC"""
        best_model_name = max(self.results.items(), key=lambda x: x[1]['roc_auc'])[0]
        return best_model_name, self.models[best_model_name]

def train_all_models():
    """Train all models and return the best one"""
    print("="*60)
    print("LOAN ELIGIBILITY MODEL TRAINING")
    print("="*60)
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, fe = prepare_data()
    
    # Initialize model trainer
    trainer = LoanEligibilityModel()
    
    # Train all models
    trainer.train_logistic_regression(X_train, y_train, X_val, y_val)
    trainer.train_random_forest(X_train, y_train, X_val, y_val)
    trainer.train_xgboost(X_train, y_train, X_val, y_val)
    trainer.train_lightgbm(X_train, y_train, X_val, y_val)
    trainer.train_ensemble(X_train, y_train, X_val, y_val)
    
    # Compare models
    comparison_df = trainer.compare_models()
    
    # Get best model
    best_model_name, best_model = trainer.get_best_model()
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_model_name.upper()}")
    print(f"{'='*60}")
    
    # Final evaluation on test set
    print("\nFinal Evaluation on Test Set:")
    y_test_pred = best_model.predict(X_test)
    y_test_proba = best_model.predict_proba(X_test)[:, 1]
    
    test_results = trainer._calculate_metrics(y_test, y_test_pred, y_test_proba)
    trainer._print_metrics(test_results)
    
    # Save models
    trainer.save_models()
    
    # Save test results
    joblib.dump({
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_test_pred,
        'y_pred_proba': y_test_proba,
        'test_results': test_results
    }, f'{MODEL_DIR}/test_results.pkl')
    
    return trainer, best_model_name, best_model

if __name__ == "__main__":
    train_all_models()
