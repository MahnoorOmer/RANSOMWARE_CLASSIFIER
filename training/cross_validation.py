# # training/cross_validation.py



#dead code used for the binary baseline we created before the stacking model





# import numpy as np
# from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
# from sklearn.calibration import CalibratedClassifierCV
# from sklearn.metrics import roc_auc_score, f1_score
# from sklearn.ensemble import RandomForestClassifier


# # ---------------------------------------------------------------------
# # 1. Hyperparameter Search (RandomizedSearchCV)
# # ---------------------------------------------------------------------
# def run_random_search(X, y, n_iter=25, cv_splits=5):
#     """Runs RandomizedSearchCV on a RandomForest model."""
    
#     param_dist = {
#         "n_estimators": [200, 400, 600, 800],
#         "max_depth": [10, 20, 30, None],
#         "min_samples_split": [2, 5, 10],
#         "min_samples_leaf": [1, 2, 4],
#         "max_features": ["sqrt", "log2"]
#     }

#     base_model = RandomForestClassifier(
#         class_weight="balanced",
#         random_state=42,
#         n_jobs=-1
#     )

#     skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

#     search = RandomizedSearchCV(
#         estimator=base_model,
#         param_distributions=param_dist,
#         n_iter=n_iter,
#         scoring="roc_auc",
#         cv=skf,
#         verbose=1,
#         n_jobs=-1,
#         random_state=42
#     )

#     search.fit(X, y)

#     print("\nBest Hyperparameters:", search.best_params_)

#     return search.best_estimator_


# # ---------------------------------------------------------------------
# # 2. Calibration Wrapper
# # ---------------------------------------------------------------------
# def calibrate_model(model, X, y):
#     """Calibrate probability estimates using sigmoid calibration."""
#     calibrated = CalibratedClassifierCV(model, cv=3, method="sigmoid")
#     calibrated.fit(X, y)
#     return calibrated


# # ---------------------------------------------------------------------
# # 3. Threshold Optimization to Reduce False Negatives
# # ---------------------------------------------------------------------
# def optimize_threshold(model, X, y):
#     """Finds best threshold by maximizing F1 score (or minimizing FN)."""
#     probs = model.predict_proba(X)[:, 1]

#     thresholds = np.linspace(0.1, 0.9, 50)
#     best_thr = 0.5
#     best_f1 = 0

#     for thr in thresholds:
#         preds = (probs >= thr).astype(int)
#         f1 = f1_score(y, preds)

#         if f1 > best_f1:
#             best_f1 = f1
#             best_thr = thr

#     print(f"\nOptimal Threshold: {best_thr:.3f} (F1={best_f1:.4f})")
#     return best_thr


# # ---------------------------------------------------------------------
# # 4. Full Cross-Validation + Training Pipeline
# # ---------------------------------------------------------------------
# def run_full_cv_pipeline(X, y):
#     """
#     Runs:
#     - RandomizedSearchCV
#     - Calibration
#     - Threshold optimization
#     - Stratified K-Fold CV evaluation
#     """

#     print("\n🔍 Running Hyperparameter Search…")
#     best_model = run_random_search(X, y)

#     print("\n🎯 Calibrating Model…")
#     calibrated = calibrate_model(best_model, X, y)

#     print("\n📉 Optimizing Threshold…")
#     threshold = optimize_threshold(calibrated, X, y)

#     print("\n📊 Running Final Stratified CV Scoring…")
#     skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#     scores = []

#     for train_idx, test_idx in skf.split(X, y):
#         X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#         y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

#         calibrated.fit(X_train, y_train)
#         probs = calibrated.predict_proba(X_test)[:, 1]
#         auc = roc_auc_score(y_test, probs)

#         scores.append(auc)

#     print("\nFinal 5-Fold ROC-AUC Scores:", scores)
#     print("Mean AUC:", np.mean(scores))

#     return calibrated, threshold, scores



# # training/cross_validation.py
# from sklearn.model_selection import StratifiedKFold, cross_val_score

# def run_stratified_cv(model, X, y, n_splits=5, scoring='roc_auc'):
#     skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
#     scores = cross_val_score(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)
#     return scores
