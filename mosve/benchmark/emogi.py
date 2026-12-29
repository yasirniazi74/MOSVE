from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.sparse.linalg import eigsh
from torch.nn import functional as F

PARAMS = {"hidden": [300, 100], "loss_mul": 45.0, "decay": 0.005, "dropout": 0.5, "lr": 0.001, "epochs": 5000}
SEED = 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Emogi(torch.nn.Module):
    def __init__(self, dims: list[int], dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.weights = torch.nn.ParameterList()
        for i in range(len(dims) - 1):
            for _ in range(2):
                w = torch.empty(dims[i], dims[i + 1])
                r = np.sqrt(6.0 / (dims[i] + dims[i + 1]))
                torch.nn.init.uniform_(w, -r, r)
                self.weights.append(torch.nn.Parameter(w))
        self.n_layers = len(dims) - 1

    def forward(self, x, supports):
        for layer in range(self.n_layers):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = sum(torch.sparse.mm(supports[s], x @ self.weights[2 * layer + s]) for s in range(2))
            if layer < self.n_layers - 1:
                x = torch.relu(x)
        return x.squeeze(1)


def train(x, supports, y: np.ndarray, train_mask: np.ndarray, seed: int = SEED, p: dict = PARAMS) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    y_t = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    m_t = torch.tensor(train_mask, device=DEVICE).float()
    model = Emogi([x.shape[1], *p["hidden"], 1], p["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    pos_weight = torch.tensor(p["loss_mul"], device=DEVICE)
    for _ in range(p["epochs"]):
        model.train()
        opt.zero_grad()
        scores = model(x, supports)
        logits = torch.sigmoid(scores)
        loss = F.binary_cross_entropy_with_logits(logits, y_t, pos_weight=pos_weight, reduction="none")
        loss = (loss * (m_t / m_t.mean())).mean()
        loss = loss + p["decay"] * sum((w ** 2).sum() / 2 for w in list(model.weights)[:2])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(x, supports).cpu().numpy()


def standardise(X: pd.DataFrame) -> np.ndarray:
    v = X.to_numpy(float)
    med = np.nanmedian(v, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    v = np.where(np.isnan(v), med, v)
    sd = v.std(axis=0)
    return ((v - v.mean(axis=0)) / np.where(sd > 0, sd, 1.0)).astype(np.float32)


def _sparse(m) -> torch.Tensor:
    m = m.tocoo()
    return torch.sparse_coo_tensor(np.vstack([m.row, m.col]), m.data.astype(np.float32), m.shape).coalesce().to(DEVICE)


def identity_supports(n: int) -> list[torch.Tensor]:
    empty = torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long), torch.zeros(0), (n, n)).coalesce()
    eye = torch.sparse_coo_tensor(torch.arange(n).repeat(2, 1), torch.ones(n), (n, n)).coalesce()
    return [eye.to(DEVICE), empty.to(DEVICE)]


def network_supports(adj: sparse.spmatrix) -> list[torch.Tensor]:
    n = adj.shape[0]
    adj = sparse.csr_matrix(adj)
    adj = ((adj + adj.T) > 0).astype(float)
    rowsum = np.asarray(adj.sum(1)).ravel()
    with np.errstate(divide="ignore"):
        d = np.power(rowsum, -0.5)
    d[np.isinf(d)] = 0.0
    norm = sparse.diags(d) @ adj @ sparse.diags(d)
    lap = sparse.eye(n) - norm
    lmax = eigsh(lap, 1, which="LM")[0][0]
    t1 = ((2.0 / lmax) * lap - sparse.eye(n)).tocsr()
    t1.setdiag(0)
    t1.eliminate_zeros()
    return [_sparse(sparse.eye(n)), _sparse(t1)]


def fit(X: pd.DataFrame, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, supports) -> np.ndarray:
    x = torch.tensor(standardise(X)).to(DEVICE)
    labels = np.zeros(len(X), dtype=np.float32)
    labels[train_idx] = y[train_idx]
    mask = np.zeros(len(X), dtype=bool)
    mask[train_idx] = True
    return np.asarray(train(x, supports, labels, mask))[test_idx]
