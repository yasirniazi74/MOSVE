from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

SEED = 42


def corrected_t(d: np.ndarray, ratio: float = 1 / 9) -> float:
    d = np.asarray(d, float)
    se = d.std(ddof=1) * np.sqrt(1 / len(d) + ratio)
    return float(2 * stats.t.sf(abs(d.mean() / se), df=len(d) - 1)) if se > 0 else 1.0


def wilcoxon(d: np.ndarray) -> float:
    return float(stats.wilcoxon(np.asarray(d, float)).pvalue)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    v, n = p[ok], int(ok.sum())
    if n == 0:
        return out
    adj, run = np.empty(n), 0.0
    for i, idx in enumerate(np.argsort(v)):
        run = max(run, (n - i) * v[idx])
        adj[idx] = min(run, 1.0)
    out[ok] = adj
    return out


def delong(y, a, b) -> float:
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()

    def components(s):
        s = np.asarray(s, float)
        tx, ty, tz = rankdata(s[pos]), rankdata(s[neg]), rankdata(np.r_[s[pos], s[neg]])
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        return auc, (tz[:m] - tx) / n, 1 - (tz[m:] - ty) / m

    a1, v10a, v01a = components(a)
    a2, v10b, v01b = components(b)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 0:
        return 1.0
    return float(2 * stats.norm.sf(abs(a1 - a2) / np.sqrt(var)))


def bootstrap_auprc(y, a, b, n: int = 2000, seed: int = SEED) -> float:
    rng = np.random.RandomState(seed)
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    observed = average_precision_score(y, a) - average_precision_score(y, b)
    d = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    d = np.asarray(d)
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if observed != 0 else 1.0
