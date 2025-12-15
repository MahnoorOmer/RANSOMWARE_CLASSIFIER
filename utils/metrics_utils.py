# utils/metrics_utils.py
import numpy as np
from sklearn.metrics import (
accuracy_score, classification_report, confusion_matrix,
roc_auc_score, precision_recall_curve, average_precision_score
)




def compute_metrics(y_true, y_pred, y_proba):
	tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
	acc = accuracy_score(y_true, y_pred)
	roc_auc = roc_auc_score(y_true, y_proba)
	pr_auc = average_precision_score(y_true, y_proba)
	fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
	fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
	fpt = fp / len(y_true) * 1000.0


	return {
		'accuracy': acc,
		'roc_auc': roc_auc,
		'pr_auc': pr_auc,
		'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
		'fnr': fnr, 'fpr': fpr, 'fpt_per_1000': fpt,
		'report': classification_report(y_true, y_pred, zero_division=0)
	}