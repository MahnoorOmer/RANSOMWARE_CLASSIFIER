
# 🛡️ Ransomware Family Stacking Classifier

pls run in the root dir of project !!!

TO run the main pipeline:
python main.py


TO RUN THE GUI:
streamlit run gui/app.py





## Project Overview
This project implements a robust, multi-class classification pipeline to identify four distinct categories of Portable Executable (PE) files: Benign, Petya, WannaCry, and Locky.

The core solution utilizes an **Ensemble Stacking Classifier** combined with advanced techniques like **Hybrid Resampling (SMOTEENN)** and feature-specific engineering to ensure high accuracy and stability, especially for minority ransomware classes.





## 🚀 Key Machine Learning Techniques Implemented

* **Ensemble Stacking:** A two-level (Level-0 and Level-1) stacking architecture is used to combine the predictive power of diverse algorithms.
    * **Level-0 Base Estimators:** Random Forest, XGBoost, LightGBM, and a calibrated Linear Support Vector Machine (LinearSVC).
    * **Level-1 Meta-Estimator:** A refined Logistic Regression classifier (tuned for L2 regularization and `saga` solver).

* **Imbalance Handling (SMOTEENN):** The entire stacking model is wrapped in an `imblearn.Pipeline` to apply the **SMOTEENN** hybrid sampling technique (oversampling via SMOTE and cleaning via Edited Nearest Neighbors) **within** the cross-validation folds. This is critical to prevent data leakage and ensure balanced performance.

* **Feature Engineering & Validation:** Critical data leakage issues (reliance on `DebugSize` and `ExportSize` heuristics) were resolved by removing the leaking features and verifying the model's new reliance on non-leaky structural features (`DebugRVA` and `ExportRVA`) via **SHAP (SHapley Additive exPlanations)** analysis.



