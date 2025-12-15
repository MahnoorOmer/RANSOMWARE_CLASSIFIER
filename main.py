# main.py------------------------version 5 (Finalized)


# 1. Suppress all Future/Deprecation Warnings
import warnings
warnings.filterwarnings('ignore')

# 2. Suppress XGBoost's 'eval_metric' messages
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True' # Fixes a common MKL warning
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # Suppresses TensorFlow/Keras warnings if imported later



# Imports
from sklearn.model_selection import train_test_split, cross_val_score # 💡 NEW: Import cross_val_score
from utils.feature_engineering import load_and_clean_data
from training.feature_selection import select_features
from training.train_model import train_stacking_classifier, save_model 
from training.evaluate_model import evaluate_and_report
from utils.shap_explainer import generate_shap_summary 
from utils.logger import cprint
import numpy as np
import pandas as pd


# proper cross-validation scoring
def run_stratified_cv(model, X, y, sample_fraction=0.2):
    """
    Performs stratified cross-validation on a sampled subset of the training data 
    to estimate generalization, avoiding excessively long runtime with SMOTEENN.
    """
    cprint(f"[INFO] Running stratified CV on {sample_fraction * 100:.0f}% of training data...")
    
    # Stratified sampling of the training data
    _, X_sample, _, y_sample = train_test_split(
        X, y, 
        test_size=sample_fraction, 
        random_state=42, 
        stratify=y
    )
    
    # Scoring the full ImbPipeline (SMOTEENN + Stack) 
    cv_scores = cross_val_score(
        model, 
        X_sample, 
        y_sample, 
        cv=5, 
        scoring='accuracy', 
        n_jobs=-1
    )
    return cv_scores


def main_pipeline():
    
    # --- 1️⃣ Load data & Feature Engineering ---
    
    cprint("\n--- 1️⃣ Loading Data & Feature Engineering (Multi-Class Target Simulation) ---")
    df_cleaned = load_and_clean_data('data/data_file.csv')

    # --- 2️⃣ Feature Selection ---
    
    cprint("\n--- 2️⃣ Feature Selection (Splitting X and multi-class target y) ---")
    X_full, y_full = select_features(df_cleaned)

    # --- 3️⃣ Split into X_train, X_test, y_train, y_test ---
    
    cprint("\n--- 3️⃣ Splitting Data into Training and Testing Sets ---")
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X_full, y_full, test_size=0.2, random_state=42, stratify=y_full
    )
    cprint(f"Total data points: {len(X_full)}")
    cprint(f"Training set size: {len(X_train_all)}")
    cprint(f"Testing set size: {len(X_test)}")

    # --- 4️⃣ Train Model ---
    
    cprint("\n--- 4️⃣ Training Model (Multi-Class Stacking Classifier) ---")
    model = train_stacking_classifier(X_train_all, y_train_all)
    cprint("[INFO] Stacking Model trained successfully.")

    # --- 5️⃣ Validation and Evaluation (Multi-Class Metrics) ---
    cprint("\n--- 5️⃣ Validation and Evaluation (Multi-Class Metrics) ---")
    output_prefix = 'stacking_model' 

    # Run CV with the robust function
    cv_scores = run_stratified_cv(model, X_train_all, y_train_all)
    cprint(f"CV scores on training data: {cv_scores}")
    cprint(f"Mean CV accuracy: {cv_scores.mean():.4f}")

    # Evaluate on the unseen test set
    evaluate_and_report(model, X_test, y_test, output_prefix=output_prefix)
    
    # --- 6️⃣ Generate SHAP plot for interpretability ---
    cprint("\n--- 6️⃣ Model Interpretation (SHAP Analysis) ---")
    X_test_df = pd.DataFrame(X_test, columns=X_full.columns) 
    generate_shap_summary(
        model, 
        X_test_df, 
        output_path=f'outputs/{output_prefix}_shap_summary.png',
        sample_n=1000 
    )


    # --- 7️⃣ Saving Model --- 
    
    cprint("\n--- 7️⃣ Saving Model ---")
    save_model(model, 'models/stacking_model.pkl')
    cprint("[INFO] Model saved to models/stacking_model.pkl")


if __name__ == "__main__":
    main_pipeline()