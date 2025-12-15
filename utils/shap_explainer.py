# utils/feature_engineering.py ----------------------version 2 (new version)
# focusing on explaining the LightGBM model


import pandas as pd
import numpy as np
try:
    import shap
except Exception:
    shap = None

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def generate_shap_summary(pipeline, X_test, output_path='outputs/shap_summary.png', sample_n=500):
    """
    Generates and saves a SHAP summary plot for the most influential tree model 
    (LightGBM) within the ImbPipeline.
    
    Args:
        pipeline (ImbPipeline): The full fitted model pipeline.
        X_test (DataFrame): The test feature set.
        output_path (str): File path to save the plot.
        sample_n (int): Number of samples to use for SHAP calculation.
    """
    if shap is None or plt is None:
        raise RuntimeError('The shap and matplotlib libraries are required for SHAP analysis.')
    
    # --- 1. Extract the Core Model and Prepare Data ---
    # The pipeline structure is: ImbPipeline -> StackingClassifier -> Estimators
    
    try:
        # Access the stacking model inside the imblearn pipeline
        stack_model = pipeline['stack'] 
        
        # Access the fitted LightGBM estimator
        
        lgbm_index = [name for name, est in stack_model.estimators if name == 'lgbm'][0]
        core_model = stack_model.named_estimators_[lgbm_index]
        
    except (KeyError, IndexError):
        print("[ERROR] Could not find the 'lgbm' estimator inside the StackingClassifier. Check your estimator names in train_model.py.")
        return

    # Prepare data for sampling
    X_sample = X_test.sample(n=min(sample_n, len(X_test)), random_state=42)
    
    
    
    
    # --- 2. Calculate SHAP Values ---
    
    # TreeExplainer is efficient for LightGBM
    explainer = shap.TreeExplainer(core_model)
    
    # Calculate SHAP values (returns a list of arrays for multi-class)
    shap_values = explainer.shap_values(X_sample)
    
   
   
   
    # --- 3. Plot and Save ---
    
    # The list of arrays needs to be averaged or plotted class-by-class.
    # We plot the SHAP values for the first *non-Benign* class (e.g., WannaCry)
    # or the averaged magnitude across all classes.
    
    # We use the overall magnitude (sum of absolute values) for general importance
    # Note: shap_values is a list of 4 arrays, one for each class. We average them.
    avg_shap_values = np.average(np.array(shap_values), axis=0)
    
    plt.figure(figsize=(10, 6))
    
    # We use summary_plot with plot_type='bar' for cleaner overall feature importance
    shap.summary_plot(
        shap_values, # Use the list of values for multi-class summary
        X_sample, 
        plot_type='bar', # Easier to interpret than dot plot for overall importance
        class_names=core_model.classes_, # Pass class names if available
        show=False
    )
    
    # Save the plot
    plt.title("SHAP Feature Importance (Overall Macro) - LightGBM Estimator")
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"\n[INFO] SHAP summary plot saved to {output_path}")

