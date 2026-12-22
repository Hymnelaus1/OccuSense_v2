"""Model definitions, default settings and hyperparameter grids."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42


class XGBoost(ClassifierMixin, BaseEstimator):
    """XGBClassifier that also works when a training set lacks a class.

    XGBoost needs labels 0..n-1; the 10 January data has no 1-person readings.
    """

    def __init__(self, n_estimators=300, max_depth=4, learning_rate=0.1,
                 subsample=0.8, colsample_bytree=0.8):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree

    def fit(self, X, y):
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.model_ = XGBClassifier(random_state=SEED, n_jobs=4, **self.get_params())
        self.model_.fit(X, encoded)
        return self

    def predict(self, X):
        return self.classes_[np.asarray(self.model_.predict(X)).astype(int)]


def scaled(model):
    return make_pipeline(StandardScaler(), model)


def default_models():
    """The eight models of the progress report with their default settings."""
    return {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": scaled(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Gaussian NB": scaled(GaussianNB()),
        "KNN": scaled(KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED),
        "SVM (RBF)": scaled(SVC(C=1.0, gamma="scale", class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=SEED),
        "XGBoost": XGBoost(),
    }


# keys use the scikit-learn pipeline step names
PARAM_GRIDS = {
    "Logistic Regression": {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    "Gaussian NB": {"gaussiannb__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1, 1]},
    "KNN": {"kneighborsclassifier__n_neighbors": [3, 5, 11, 21, 41],
            "kneighborsclassifier__weights": ["uniform", "distance"],
            "kneighborsclassifier__p": [1, 2]},
    "Decision Tree": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 5, 20]},
    "SVM (RBF)": {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]},
    "Random Forest": {"max_depth": [None, 8, 14], "min_samples_leaf": [1, 2, 10],
                      "max_features": ["sqrt", 0.3, 0.6]},
    "XGBoost": {"n_estimators": [100, 300], "max_depth": [2, 4, 6],
                "learning_rate": [0.03, 0.1], "colsample_bytree": [0.5, 0.8]},
}
