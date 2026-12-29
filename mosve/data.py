from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FEATURES = (ROOT / "config" / "features.txt").read_text(encoding="utf-8").split()
SPLIT_FILE = ROOT / "02_data" / "manifests" / "split_membership.csv"
MATRIX = ROOT / "02_data" / "final_model_inputs" / "mosve_feature_matrix.csv"
SPLIT_SEED = 42
HOLDOUT_FRACTION = 0.2


def cohort(matrix: Path = MATRIX, features: list[str] | None = None) -> pd.DataFrame:
    labels = pd.read_csv(SPLIT_FILE, encoding="utf-8-sig")
    table = pd.read_csv(matrix, low_memory=False)
    table = table.drop(columns=[c for c in ("Split", "Label") if c in table.columns])
    table = labels.merge(table, on="Gene", how="left", validate="one_to_one")
    cols = features or FEATURES
    table[cols] = table[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return table


def split(table: pd.DataFrame, features: list[str] | None = None):
    cols = features or FEATURES
    X, y, genes = table[cols], table["Label"].astype(int), table["Gene"].astype(str)
    parts = train_test_split(X, y, genes, test_size=HOLDOUT_FRACTION, stratify=y, random_state=SPLIT_SEED)
    for p in parts:
        p.reset_index(drop=True, inplace=True)
    X_dev, X_test, y_dev, y_test, g_dev, g_test = parts
    expected = set(table.loc[table["Split"].eq("development"), "Gene"])
    if set(g_dev) != expected:
        raise ValueError("development split differs from split_membership.csv")
    return (X_dev, y_dev, g_dev), (X_test, y_test, g_test)


def load(matrix: Path = MATRIX, features: list[str] | None = None):
    return split(cohort(matrix, features), features)
