from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

N_SELECTED = 150

LEARNERS = ["ExtraTrees", "HistGradientBoosting", "LogisticRegression", "LightGBM"]

PARAMS = {
    "ExtraTrees": dict(n_estimators=300, min_samples_split=2, min_samples_leaf=1, max_features=0.5, max_depth=20),
    "HistGradientBoosting": dict(min_samples_leaf=10, max_leaf_nodes=63, max_iter=150, learning_rate=0.1,
                                 l2_regularization=0.01),
    "LogisticRegression": dict(solver="lbfgs", penalty="l2", C=0.0379269019073225),
    "LightGBM": dict(subsample=1.0, reg_lambda=1.0, num_leaves=63, n_estimators=500, learning_rate=0.1,
                     colsample_bytree=0.8),
}


def _pipeline(model, scale: bool = False) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def learner(name: str, seed: int = 42) -> Pipeline:
    p = PARAMS[name]
    if name == "ExtraTrees":
        return _pipeline(ExtraTreesClassifier(class_weight="balanced", random_state=seed, n_jobs=1, **p))
    if name == "HistGradientBoosting":
        return _pipeline(HistGradientBoostingClassifier(random_state=seed, **p))
    if name == "LogisticRegression":
        return _pipeline(LogisticRegression(max_iter=7000, class_weight="balanced", random_state=seed, **p),
                         scale=True)
    if name == "LightGBM":
        return _pipeline(LGBMClassifier(objective="binary", class_weight="balanced", random_state=seed, n_jobs=1,
                                        verbose=-1, **p))
    raise ValueError(name)


def mosve(seed: int = 42, learners: list[str] | None = None) -> VotingClassifier:
    names = learners or LEARNERS
    return VotingClassifier([(n, learner(n, seed)) for n in names], voting="soft", n_jobs=1)


def select_features(X: pd.DataFrame, y: pd.Series, k: int = N_SELECTED, seed: int = 42) -> list[str]:
    imputed = SimpleImputer(strategy="median").fit_transform(X)
    scaled = MinMaxScaler().fit_transform(imputed)
    scores = mutual_info_classif(scaled, y, random_state=seed)
    ranking = pd.DataFrame({"Feature": X.columns, "MI": scores}).sort_values("MI", ascending=False)
    return ranking.head(min(k, X.shape[1]))["Feature"].tolist()


class MOSVE:
    def __init__(self, seed: int = 42, k: int = N_SELECTED, learners: list[str] | None = None):
        self.seed, self.k, self.learners = seed, k, learners

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MOSVE":
        self.features_ = select_features(X, y, self.k, self.seed)
        self.model_ = mosve(self.seed, self.learners).fit(X[self.features_], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X[self.features_])[:, 1]

    def learner_proba(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        Z = X[self.features_]
        return {n: est.predict_proba(Z)[:, 1] for n, est in self.model_.named_estimators_.items()}
