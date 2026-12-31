import numpy as np
from sklearn import dummy, neighbors, svm, tree
from sklearn import ensemble as en
from sklearn import linear_model as lm
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASS = [
    "Dummy",
    "Logistic",
    "Tree",
    "Forest",
    "Extra",
    "SVM",
    "KNN",
    "XGBoost",
    "LightGBM",
    "CatBoost",
]
REG = ["Mean", "Linear", "Ridge", "ForestReg", "ExtraReg", "SVR", "KNNReg", "XGBReg"]
DEEP = ["MLP", "CNN", "LSTM", "GRU", "CNN-LSTM", "TCN", "Transformer", "Dual"]


class Ordinal(BaseEstimator):
    def fit(self, X, y):
        self.models_ = [
            lm.LogisticRegression(C=0.1, max_iter=600).fit(X, y > k) for k in range(7)
        ]
        return self

    def predict(self, X):
        p = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        return (np.minimum.accumulate(p, axis=1) >= 0.5).sum(1)


class Late(BaseEstimator):
    def __init__(self, boundary, seed):
        self.boundary = boundary
        self.seed = seed

    def fit(self, X, y):
        self.models_ = [
            en.ExtraTreesClassifier(
                n_estimators=48, min_samples_leaf=3, random_state=self.seed
            ).fit(x, y)
            for x in np.split(X, [self.boundary], axis=1)
        ]
        return self

    def predict_proba(self, X):
        return np.mean(
            [
                m.predict_proba(x)
                for m, x in zip(self.models_, np.split(X, [self.boundary], axis=1))
            ],
            axis=0,
        )

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def estimator(c, n, boundary):
    alg = c["algorithm"]
    seed = c["seed"]
    params = dict(
        n_estimators=c["trees"],
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=seed,
    )
    if alg.startswith("XG"):
        from xgboost import XGBClassifier, XGBRegressor

        model = (XGBRegressor if alg == "XGBReg" else XGBClassifier)(
            n_estimators=c["trees"], max_depth=4, n_jobs=3, random_state=seed
        )
    elif alg == "LightGBM":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=c["trees"],
            num_leaves=12,
            verbosity=-1,
            random_state=seed,
            n_jobs=3,
        )
    elif alg == "CatBoost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            iterations=c["trees"],
            depth=4,
            random_seed=seed,
            thread_count=3,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        model = {
            "Dummy": dummy.DummyClassifier(),
            "Logistic": lm.LogisticRegression(max_iter=800, C=0.1),
            "Tree": tree.DecisionTreeClassifier(min_samples_leaf=5, random_state=seed),
            "Forest": en.RandomForestClassifier(**params),
            "Extra": en.ExtraTreesClassifier(**params),
            "SVM": svm.SVC(),
            "KNN": neighbors.KNeighborsClassifier(11),
            "Mean": dummy.DummyRegressor(),
            "Linear": lm.LinearRegression(),
            "Ridge": lm.Ridge(alpha=100),
            "ForestReg": en.RandomForestRegressor(**params),
            "ExtraReg": en.ExtraTreesRegressor(**params),
            "SVR": svm.SVR(),
            "KNNReg": neighbors.KNeighborsRegressor(11),
            "Ordinal": Ordinal(),
            "Late": Late(boundary, seed),
        }[alg]
    steps = [("scale", StandardScaler())]
    if c["reduction"] == "PCA":
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
    if c["reduction"] == "select":
        steps.append(("select", SelectKBest(f_classif, k=min(40, n))))
    return Pipeline(steps + [("model", model)])


def fit_classic(c, X, y, groups, boundary):
    p = estimator(c, X.shape[1], boundary)
    alg = c["algorithm"]
    if c["tune"] and len(np.unique(groups)) == 2 and alg in ("Ridge", "Extra", "SVR"):
        common = dict(
            cv=LeaveOneGroupOut(),
            scoring="neg_mean_absolute_error",
            error_score="raise",
        )
        if alg == "Ridge":
            search = GridSearchCV(p, {"model__alpha": [10, 100, 1000]}, **common)
        else:
            space = (
                {
                    "model__min_samples_leaf": [1, 3, 6, 12],
                    "model__max_features": ["sqrt", 0.25],
                }
                if alg == "Extra"
                else {"model__C": [0.1, 1, 5, 10], "model__epsilon": [0.1, 0.3]}
            )
            search = RandomizedSearchCV(
                p, space, n_iter=3, random_state=c["seed"], **common
            )
        search.fit(X, y, groups=groups)
        return search.best_estimator_, dict(
            best=search.best_params_,
            validation_mae=-search.best_score_,
            trials=search.cv_results_["mean_test_score"] * -1,
        )
    return p.fit(X, y), {}
