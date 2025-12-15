# training/calibrate_model.py
from sklearn.calibration import CalibratedClassifierCV


def calibrate_model(base_estimator, X, y, cv=3, method='sigmoid'):
	cal = CalibratedClassifierCV(base_estimator=base_estimator, cv=cv, method=method)
	cal.fit(X, y)
	return cal