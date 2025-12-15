# training/evaluate_model.py (Multi-Class Ready) ------------------------------version 3 (new version)

#imports

import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from utils.metrics_utils import compute_metrics
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelBinarizer 


def plot_curves(y_true, y_proba_multi, outdir='outputs', output_prefix='plot'):
    """
    Plots ROC and Precision-Recall curves, calculated using the 
    One-vs-Rest (OvR) strategy for multi-class data.
    
    Args:
        y_true (array): True multi-class labels (e.g., 'WannaCry', 'Benign').
        y_proba_multi (array): Predicted probability matrix (shape: samples x classes).
        outdir (str): Directory where plots will be saved.
        output_prefix (str): Prefix for the saved plot filenames.
    """
    
    os.makedirs(outdir, exist_ok=True) 
    
    # Converting multi-class labels to binary format for OvR plotting
    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)
    n_classes = y_true_bin.shape[1]
    
    # --- ROC Curve (OvR) ---
    plt.figure(figsize=(10, 8))
    
    # Calculate overall AUC using 'macro' averaging
    auc_score = roc_auc_score(y_true, y_proba_multi, multi_class='ovr', average='macro')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=0.7)

    # Plot ROC for each class (One-vs-Rest)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba_multi[:, i])
        class_name = lb.classes_[i]
        plt.plot(fpr, tpr, label=f"ROC ({class_name}, AUC={roc_auc_score(y_true_bin[:, i], y_proba_multi[:, i]):.4f})")
        
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve (OvR Macro AUC={auc_score:.4f})')
    plt.legend(loc='lower right', fontsize='small')
    plt.grid(alpha=0.3)
    
    plt.savefig(os.path.join(outdir, f'{output_prefix}_roc_curve.png'), dpi=150)
    plt.close()

    # --- Precision-Recall Curve (OvR) ---
    plt.figure(figsize=(10, 8))
    
    # Calculate overall Average Precision (AP) using 'macro' averaging
    ap_score = average_precision_score(y_true, y_proba_multi, average='macro')
    
    # Plot PR for each class (One-vs-Rest)
    for i in range(n_classes):
        prec, rec, _ = precision_recall_curve(y_true_bin[:, i], y_proba_multi[:, i])
        class_name = lb.classes_[i]
        plt.plot(rec, prec, label=f"PR ({class_name}, AP={average_precision_score(y_true_bin[:, i], y_proba_multi[:, i]):.4f})")

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve (Macro AP={ap_score:.4f})')
    plt.legend(loc='lower left', fontsize='small')
    plt.grid(alpha=0.3)
    
    plt.savefig(os.path.join(outdir, f'{output_prefix}_pr_curve.png'), dpi=150)
    plt.close()


def evaluate_and_report(model, X_test, y_test, threshold=0.5, outdir='outputs', output_prefix='stacking_model'):
    """
    Evaluates the multi-class model, prints a report, saves metrics, and calls plot_curves.
    """
    os.makedirs(outdir, exist_ok=True)
    
  
    y_proba_multi = model.predict_proba(X_test)
    

    y_pred = model.predict(X_test) 


    # ----------------------------------------
    # Core Multi-Class Metric Calculation
    # ----------------------------------------
    # Calculate key metrics using the multi-class specific functions
    try:
        macro_roc_auc = roc_auc_score(y_test, y_proba_multi, multi_class='ovr', average='macro')
        macro_pr_auc = average_precision_score(y_test, y_proba_multi, average='macro')
    except ValueError:
        # Fallback if classes are too few or data is perfectly separated
        macro_roc_auc = 0.5 
        macro_pr_auc = 0.0
    
    # Update metrics dictionary for report
    metrics = {
        'accuracy': model.score(X_test, y_test),
        'roc_auc_macro': macro_roc_auc,
        'pr_auc_macro': macro_pr_auc,
    }
   

    # --- Print Report to Console ---
    print("\n" + "="*50)
    print("🔥 EVALUATION REPORT on Test Data (Multi-Class Stacking)")
    print("="*50)
    print("Classification Metrics:\n")
    print(classification_report(y_test, y_pred)) 
    
    print("Derived Metrics:")
    for k, v in metrics.items():
        try:
            print(f"  {k:<20}: {float(v):.4f}") 
        except ValueError:
            print(f"  {k:<20}: {v}") 
    print("="*50 + "\n")


    # --- Save Textual Report ---
    report_filename = os.path.join(outdir, f'{output_prefix}_report.txt')
    with open(report_filename, 'w') as f:
        f.write('Model Type: Multi-Class Stacking\n')
        f.write(classification_report(y_test, y_pred)) # Write the full report
        for k,v in metrics.items():
            f.write(f"{k}: {v}\n")
    print(f"[INFO] Text report saved to {report_filename}")

    # --- Plot Curves ---
   
    plot_curves(y_test, y_proba_multi, outdir=outdir, output_prefix=output_prefix)
    
    return metrics