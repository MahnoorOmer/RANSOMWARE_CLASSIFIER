# training/hyperparameter_search.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV




def run_random_search(X, y, n_iter=60, cv=3, random_state=42, n_jobs=-1):
	param_distributions = {
		'n_estimators': [100, 300, 600, 1000],
		'max_depth': [None, 10, 20, 50, 100],
		'min_samples_split': [2, 5, 10, 20],
		'min_samples_leaf': [1, 2, 4, 8, 16],
		'max_features': ['sqrt', 'log2', None],
		'bootstrap': [True, False],
		'criterion': ['gini', 'entropy', 'log_loss'],
		'class_weight': ['balanced', 'balanced_subsample', None],
		'max_samples': [0.5, 0.7, 0.8, 0.9, None]
	}


	rf = RandomForestClassifier(random_state=random_state, n_jobs=n_jobs)
	search = RandomizedSearchCV(
		estimator=rf,
		param_distributions=param_distributions,
		n_iter=n_iter,
		cv=cv,
		random_state=random_state,
		n_jobs=n_jobs,
		verbose=2,
		scoring='roc_auc'
	)


	search.fit(X, y)
	return search