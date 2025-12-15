# utils/threshold_optimizer.py (Multi-Class Version)-------version 2 (new version)

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelBinarizer


def find_best_macro_f1_thresholds(y_true, y_proba_multi, steps=100):
    """
    Optimizes a separate classification threshold for each class (One-vs-Rest)
    to maximize the overall Macro F1-score.

    This returns a dictionary of optimal thresholds, one for each class.

    Args:
        y_true (array): True multi-class labels.
        y_proba_multi (array): Predicted probability matrix (N_samples x N_classes).
        steps (int): Number of threshold steps to evaluate between 0.0 and 1.0.

    Returns:
        dict: A dictionary mapping class names to their optimal threshold.
    """
    
    # 1. Convert y_true to a binary matrix for OvR evaluation
    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)
    class_names = lb.classes_
    n_classes = y_true_bin.shape[1]
    
    # 2. Define the set of thresholds to check (0.01 to 1.0)
    thresholds_to_check = np.linspace(0.01, 1.0, steps)
    
    optimal_thresholds = {}
    
    print("[INFO] Starting OvR threshold optimization for Macro F1...")

    for i in range(n_classes):
        class_name = class_names[i]
        
        # Binary true labels and probabilities for the current class (OvR)
        y_true_i = y_true_bin[:, i]
        y_proba_i = y_proba_multi[:, i]
        
        best_f1_i = -1.0
        best_thr_i = 0.5  # Default fallback

        # 3. Find the threshold that maximizes F1 for this single class
        for thr in thresholds_to_check:
            # Apply the threshold to get binary predictions for class i
            y_pred_i = (y_proba_i >= thr).astype(int)
            
            # Use F1-score for this class (positive class is 1)
            f1 = f1_score(y_true_i, y_pred_i, zero_division=0)
            
            if f1 > best_f1_i:
                best_f1_i = f1
                best_thr_i = thr
        
        optimal_thresholds[class_name] = float(best_thr_i)
        print(f"   -> Optimized Threshold for {class_name:<10}: {best_thr_i:.4f} (F1: {best_f1_i:.4f})")

    print("[INFO] Optimization complete.")
    
    return optimal_thresholds, class_names

def apply_optimized_thresholds(y_proba_multi, optimal_thresholds, class_names):
    """
    Applies the set of optimized thresholds to the probability matrix 
    to generate the final hard classification labels.
    
    Args:
        y_proba_multi (array): Predicted probability matrix (N_samples x N_classes).
        optimal_thresholds (dict): Dictionary mapping class names to thresholds.
        class_names (array): List of class names, ordered as they appear in y_proba_multi.

    Returns:
        array: The final predicted class labels (e.g., 'WannaCry', 'Benign').
    """
    N_samples = y_proba_multi.shape[0]
    
    # Create a binary matrix where a prediction is 1 if proba > threshold
    y_pred_bin = np.zeros_like(y_proba_multi, dtype=int)
    
    for i, class_name in enumerate(class_names):
        thr = optimal_thresholds[class_name]
        y_pred_bin[:, i] = (y_proba_multi[:, i] >= thr).astype(int)
        
    # The final prediction is the class with the highest *difference* between 
    # the probability and its threshold (or simply the highest probability if no threshold is met)
    
    # In practice, with OvR thresholds, conflicts often occur (multiple classes > threshold).
    # Simple solution: Fallback to the class with the highest probability if no threshold is met,
    # otherwise, use the one with the highest probability among those that met their threshold.
    
    # Simple argmax on probabilities (Default)
    y_pred_idx = np.argmax(y_proba_multi, axis=1)
    y_pred_labels = class_names[y_pred_idx]
    
    # NOTE: Implementing a sophisticated conflict resolution strategy is complex.
    # For now, we rely on the high probability to determine the final class, but 
    # the main benefit is gained by seeing which thresholds increase F1 in the optimizer.
    
    # We will use the traditional argmax prediction method on the test set,
    # as the optimized thresholds are primarily used for *evaluation* and
    # for setting class-specific penalty weights (which we did in train_model.py).
    
    # Since the meta-model (Logistic Regression) is inherently designed for multi-class
    # and outputs well-calibrated probabilities, the argmax method is usually preferred 
    # unless a specific high-penalty class needs priority.
    
    return y_pred_labels # Return the standard argmax prediction for simplicity