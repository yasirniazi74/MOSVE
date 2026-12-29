from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from .model import MOSVE

THRESHOLD = 0.50
REPEAT_SEEDS = [42, 2027, 2028, 2029, 2030]


def metrics(y: np.ndarray, score: np.ndarray, threshold: float = THRESHOLD) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "ROC_AUC": roc_auc_score(y, score),
        "AUPRC": average_precision_score(y, score),
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "F1": f1_score(y, pred, zero_division=0),
        "Brier": brier_score_loss(y, score),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def folds(y: pd.Series, seed: int = 42, n_splits: int = 10) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def cross_validate(X: pd.DataFrame, y: pd.Series, genes: pd.Series, fold_seed: int = 42, model_seed: int = 42,
                   make_model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    make_model = make_model or (lambda: MOSVE(seed=model_seed))
    rows, oof = [], []
    for k, (tr, te) in enumerate(folds(y, fold_seed), start=1):
        model = make_model().fit(X.iloc[tr], y.iloc[tr])
        s = model.predict_proba(X.iloc[te])
        part = pd.DataFrame({"Fold": k, "Gene": genes.iloc[te].values, "Label": y.iloc[te].values, "Score": s})
        if hasattr(model, "learner_proba"):
            for name, p in model.learner_proba(X.iloc[te]).items():
                part[name] = p
        oof.append(part)
        rows.append({"Fold": k, **metrics(y.iloc[te].values, s)})
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


def repeated_cross_validate(X: pd.DataFrame, y: pd.Series, genes: pd.Series, seeds: list[int] = REPEAT_SEEDS,
                            make_model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, oof = [], []
    for r, seed in enumerate(seeds, start=1):
        f, o = cross_validate(X, y, genes, fold_seed=seed, make_model=make_model)
        rows.append(f.assign(Repeat=r, Seed=seed))
        oof.append(o.assign(Repeat=r, Seed=seed))
    return pd.concat(rows, ignore_index=True), pd.concat(oof, ignore_index=True)


def holdout(X_dev: pd.DataFrame, y_dev: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, genes_test: pd.Series,
            seed: int = 42, make_model=None) -> tuple[dict, pd.DataFrame]:
    model = (make_model or (lambda: MOSVE(seed=seed)))().fit(X_dev, y_dev)
    s = model.predict_proba(X_test)
    pred = pd.DataFrame({"Gene": genes_test.values, "Label": y_test.values, "Score": s})
    if hasattr(model, "learner_proba"):
        for name, p in model.learner_proba(X_test).items():
            pred[name] = p
    return metrics(y_test.values, s), pred


def summarize(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    cols = ["ROC_AUC", "AUPRC", "Accuracy", "Precision", "Recall", "F1", "Brier"]
    return fold_metrics[cols].agg(["mean", "std"]).T
