from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from mosve import data
from mosve.data import FEATURES, MATRIX, ROOT
from mosve.evaluation import REPEAT_SEEDS, folds

RAW = ROOT / "data" / "raw_sources" / "benchmark"
CONTAINERS = {"cpdb": RAW / "EMOGI_CPDB" / "CPDB_multiomics.h5",
              "string": RAW / "EMOGI_STRINGdb" / "STRINGdb_multiomics.h5"}
GRAFT = RAW / "GRAFT" / "Data"
TRANS_DRIVER = RAW / "Trans-Driver" / "program" / "Trans-Driver.py"

EVALUATIONS = {
    "panel": "Own panel, 3,536 genes",
    "cpdb": "CPDB gene set, 2,983 genes",
    "string": "STRING gene set, 3,198 genes",
    "holdout": "Reserved holdout, 884 genes",
    "cpdb_split": "CPDB official split, 746 genes",
    "string_split": "STRING official split, 800 genes",
    "graft_folds": "GRAFT folds, 970 genes",
}
RESAMPLED = ("panel", "cpdb", "string")


def gene_matrix(network: str) -> Path:
    return MATRIX.parent / f"benchmark_{network}_feature_matrix.csv"


def node_matrix(network: str) -> Path:
    return MATRIX.parent / f"network_{network}_feature_matrix.csv"


def container(network: str, with_network: bool = False) -> dict:
    with h5py.File(CONTAINERS[network], "r") as f:
        genes = np.char.upper(f["gene_names"][:].astype(str)[:, 1])
        masks = {k: f[f"mask_{k}"][:].astype(bool) for k in ("train", "val", "test")}
        y = (f["y_train"][:].ravel() | f["y_val"][:].ravel() | f["y_test"][:].ravel()).astype(int)
        adj = None
        if with_network:
            adj = sparse.vstack([sparse.csr_matrix(f["network"][i:i + 1024])
                                 for i in range(0, len(genes), 1024)]).tocsr()
    return {"genes": genes, "y": y, "masks": masks, "network": adj}


def labelled_genes(network: str) -> pd.DataFrame:
    if network == "cpdb":
        read = lambda name: pd.read_csv(GRAFT / name, header=None)[0].astype(str).str.strip().str.upper()
        pos, neg = read("796true.txt"), read("2187false.txt")
        return pd.DataFrame({"Gene": list(pos) + list(neg), "Label": [1] * len(pos) + [0] * len(neg)})
    c = container(network)
    keep = c["masks"]["train"] | c["masks"]["val"] | c["masks"]["test"]
    return pd.DataFrame({"Gene": c["genes"][keep], "Label": c["y"][keep]})


def features(path: Path, genes) -> pd.DataFrame:
    t = pd.read_csv(path, low_memory=False)
    t["Gene"] = t["Gene"].astype(str).str.upper()
    t = pd.DataFrame({"Gene": list(genes)}).merge(t, on="Gene", how="left", validate="one_to_one")
    return t[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def gene_set(network: str) -> dict:
    g = labelled_genes(network)
    return {"X": features(gene_matrix(network), g["Gene"]), "y": g["Label"].to_numpy(int),
            "genes": g["Gene"].to_numpy()}


def panel(matrix: Path = MATRIX) -> dict:
    (X_dev, y_dev, g_dev), (X_test, y_test, g_test) = data.load(matrix)
    order = pd.read_csv(matrix, usecols=["Gene"])["Gene"].astype(str)
    genes = pd.concat([g_dev, g_test], ignore_index=True)
    table = pd.concat([X_dev, X_test], ignore_index=True)
    labels = np.r_[y_dev.to_numpy(), y_test.to_numpy()]
    pos = pd.Series(range(len(genes)), index=genes)[order.values].to_numpy()
    where = pd.Series(range(len(order)), index=order.values)
    return {"X": table.iloc[pos].reset_index(drop=True), "y": labels[pos], "genes": order.to_numpy(),
            "dev": where[g_dev.values].to_numpy(), "test": where[g_test.values].to_numpy()}


def official_split(network: str, task: dict) -> tuple[np.ndarray, np.ndarray]:
    c = container(network)
    pos = pd.Series(range(len(task["genes"])), index=task["genes"])
    m = c["masks"]
    train = pos[c["genes"][m["train"] | m["val"]]].to_numpy()
    test = pos[c["genes"][m["test"]]].to_numpy()
    if not (task["y"][test] == c["y"][m["test"]]).all():
        raise ValueError(f"{network}: labels differ from the EMOGI container")
    return train, test


def graft_folds(task: dict, net: str = "STRING") -> list[tuple[int, np.ndarray, np.ndarray]]:
    names = pd.read_csv(GRAFT / net / f"multiomics_features_{net}.tsv", sep="\t", index_col=0,
                        usecols=[0]).index.astype(str).str.upper()
    pos = pd.Series(range(len(task["genes"])), index=task["genes"])
    out = []
    for k in range(1, 11):
        d = GRAFT / net / "10fold" / f"fold_{k}"
        a, b = np.loadtxt(d / "train.txt", dtype=int), np.loadtxt(d / "test.txt", dtype=int)
        lab = np.loadtxt(d / "labels.txt").astype(int)
        train, test = pos[names[a]].to_numpy(), pos[names[b]].to_numpy()
        if not ((task["y"][train] == lab[a]).all() and (task["y"][test] == lab[b]).all()):
            raise ValueError(f"GRAFT fold {k}: labels differ")
        out.append((k, train, test))
    return out


def task(evaluation: str, repeats: int = 5) -> tuple[dict, list[dict]]:
    if evaluation in ("panel", "holdout"):
        t = panel()
        if evaluation == "holdout":
            return t, [{"Repeat": 1, "Fold": 1, "train": t["dev"], "test": t["test"]}]
        base = t["dev"]
    else:
        t = gene_set("string" if evaluation.startswith("string") else "cpdb")
        if evaluation.endswith("_split"):
            train, test = official_split(evaluation.split("_")[0], t)
            return t, [{"Repeat": 1, "Fold": 1, "train": train, "test": test}]
        if evaluation == "graft_folds":
            return t, [{"Repeat": 1, "Fold": k, "train": a, "test": b} for k, a, b in graft_folds(t)]
        base = np.arange(len(t["y"]))
    splits = []
    for r, seed in enumerate(REPEAT_SEEDS[:repeats], start=1):
        for k, (a, b) in enumerate(folds(t["y"][base], seed), start=1):
            splits.append({"Repeat": r, "Fold": k, "train": base[a], "test": base[b]})
    return t, splits
