from __future__ import annotations

import ast
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from mosve.model import mosve

SEED = 42
METHODS = ["MOSVE", "20/20+", "DORGE", "Trans-Driver", "EMOGI-MLP"]
GPU_METHODS = {"Trans-Driver", "EMOGI-MLP", "EMOGI-GCN"}
NO_PROBABILITY = {"Trans-Driver", "EMOGI-MLP", "EMOGI-GCN"}


def _impute(Xtr: np.ndarray, Xte: np.ndarray, scale: bool = False) -> tuple[np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="median").fit(Xtr)
    a, b = imp.transform(Xtr), imp.transform(Xte)
    if scale:
        sc = StandardScaler().fit(a)
        a, b = sc.transform(a), sc.transform(b)
    return a.astype(np.float64), b.astype(np.float64)


def fit_mosve(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame) -> np.ndarray:
    return mosve(SEED).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def fit_2020plus(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = SEED, ntree: int = 200,
                 driver_rate: float = 0.7, other_ratio: float = 1.0) -> np.ndarray:
    a, b = _impute(Xtr, Xte)
    rng = np.random.RandomState(seed)
    pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
    n_d = int(driver_rate * len(pos))
    n_o = int(other_ratio * n_d)
    votes = np.zeros(len(b))
    for _ in range(ntree):
        idx = np.r_[rng.choice(pos, n_d, replace=True), rng.choice(neg, n_o, replace=True)]
        tree = DecisionTreeClassifier(criterion="gini", max_features="sqrt", min_samples_leaf=1,
                                      random_state=rng.randint(2 ** 31 - 1)).fit(a[idx], ytr[idx])
        votes += tree.predict(b)
    return votes / ntree


def fit_dorge(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    a, b = _impute(Xtr, Xte, scale=True)
    model = LogisticRegressionCV(
        penalty="elasticnet", l1_ratios=[0.5], Cs=np.logspace(-4, 2, 30), solver="saga", max_iter=10000,
        cv=StratifiedKFold(10, shuffle=True, random_state=1001), scoring="neg_log_loss", n_jobs=1, random_state=1001,
    ).fit(a, ytr)
    return model.predict_proba(b)[:, 1]


def trans_driver_classes(path: Path) -> dict:
    import torch
    from torch import nn
    from torch.nn import functional as F
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    keep = [n for n in tree.body if isinstance(n, ast.ClassDef)
            and n.name in {"focal_loss", "MultiHeadSelfAttention", "DyT", "Transformer"}]
    if len(keep) != 4:
        raise ValueError(f"{path}: Trans-Driver classes not found")
    ns = {"nn": nn, "F": F, "torch": torch, "math": math, "sqrt": math.sqrt}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns


def fit_transdriver(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, ns: dict) -> np.ndarray:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr, batch, epochs, alpha, gamma = 0.00089, 16, 30, 0.3, 1.9
    seed = 1
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    a = sc.fit_transform(imp.fit_transform(Xtr)).astype(np.float32)
    b = sc.transform(imp.transform(Xte)).astype(np.float32)
    model = ns["Transformer"](n_input=a.shape[1]).to(device)
    criteria = ns["focal_loss"](alpha=alpha, gamma=gamma)
    loader = torch.utils.data.DataLoader(list(zip(a, ytr.reshape(-1, 1).astype(float))), batch_size=batch,
                                         shuffle=True, drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(torch.float32).to(device)
            optimizer.zero_grad()
            preds = model(xb)
            yb = yb.clone().detach().to(device).to(torch.int64)
            loss = criteria(preds, yb) / preds.size(0)
            loss.backward()
            optimizer.step()
    model.eval()
    logits = {}
    hook = model.fc5.register_forward_hook(lambda module, inp, out: logits.__setitem__("fc5", out))
    with torch.no_grad():
        model(torch.tensor(b, device=device))
    hook.remove()
    return (logits["fc5"][:, -1] - logits["fc5"][:, 0]).cpu().numpy()
