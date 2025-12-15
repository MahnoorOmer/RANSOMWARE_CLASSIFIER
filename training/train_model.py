# training/train_model.py------------------------version 4 (Final Stacking Classifier with ImbPipeline and SMOTEENN)

# --- Imports---
import os
import joblib
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.combine import SMOTEENN 
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb


# --- Default Hyperparameters ---
RF_PARAMS = {
    'n_estimators': 300,
    'max_depth': 12,
    'min_samples_split': 5,
    'min_samples_leaf': 3,
    'class_weight': 'balanced',  
    'random_state': 42,
    'n_jobs': -1
}

# --- Base Estimator Definitions (Level 0 Models) ---
# 1. Random Forest (RF) - Tree-based ensemble
rf_estimator = RandomForestClassifier(**RF_PARAMS)

# 2. XGBoost (XGB) - Gradient-based ensemble
xgb_estimator = XGBClassifier(
    n_estimators=100, 
   eval_metric='mlogloss', # log loss metric
    random_state=42, 
    n_jobs=-1
)

# 3. Support Vector Machine (SVM) - Distance/Margin-based

linear_svc_base = make_pipeline(
    StandardScaler(), 
    LinearSVC(dual='auto', random_state=42, class_weight='balanced', max_iter=5000) # Increased max_iter
)
# wrap LinearSVC to get probabilities for the stacking meta-model
svm_estimator = CalibratedClassifierCV(linear_svc_base, method='sigmoid', cv=5)


# 4. LightGBM (LGBM) for better performance and diversity
lgbm_estimator = lgb.LGBMClassifier(
    objective='multiclass', 
    num_class=4, #  4 classes (Benign, Petya, WannaCry, Locky)
    n_estimators=100,
    class_weight='balanced', 
    random_state=42, 
    n_jobs=-1,
    verbose=-1
)

def train_stacking_classifier(X_train, y_train):
    """
    Trains a Stacking Classifier ensemble for multi-class classification,
    using an imblearn Pipeline to apply SMOTE without data leakage.
    """
    
 
    # The SMOTE block is now integrated into the ImbPipeline below.

    print("[INFO] Setting up Stacking Classifier with SMOTE inside the pipeline...")
    
    # --- 1. Define Base Models (Level 0) ---
    estimators = [
        ('rf', rf_estimator),
        ('xgb', xgb_estimator),
        ('svm', svm_estimator),
        ('lgbm', lgbm_estimator)
    ]
    
  # --- 2. Define Meta-Model (Level 1) ---
    
    meta_model = make_pipeline(
        StandardScaler(), # Scales the OOF predictions (Level-1 features)
        LogisticRegression(
            solver='saga', # Optimized solver, better for regularization
            multi_class='multinomial',
            C=0.1,         # Added slight L2 regularization (C is inverse strength)
            max_iter=5000, # Increased max_iter to fix ConvergenceWarning
            class_weight='balanced', 
            random_state=42
        ) 
    )
    
    # --- 3. Build Stacking Classifier (Level 0 + Level 1) ---
    stacked_model = StackingClassifier(
        estimators=estimators,
        final_estimator=meta_model,
        cv=5, 
        passthrough=True, 
        n_jobs=-1 
    )
    

  # Use SMOTEENN for cleaning and balancing
    full_pipeline = ImbPipeline(steps=[
        ('smoteenn', SMOTEENN(random_state=42)),
        ('stack', stacked_model)
    ])
    
    print("[INFO] Training Multi-Class Stacking Classifier (SMOTEENN applied per fold)...")
    # Fit the full pipeline on the ORIGINAL training data
    full_pipeline.fit(X_train, y_train)
    
    # Return the full pipeline
    return full_pipeline

#save :p

def save_model(record, path):
    """
    Saves the trained model object using joblib, ensuring the directory exists.
    (No change needed here)
    """
    model_dir = os.path.dirname(path)
    
    if model_dir and not os.path.exists(model_dir):
        print(f"[INFO] Creating directory: {model_dir}")
        os.makedirs(model_dir, exist_ok=True) 
        
    print(f"[INFO] Saving model to: {path}")
    joblib.dump(record, path)