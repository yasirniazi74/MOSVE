from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .names import HGNC, resolve

CNV_COLUMNS = ["CNV_STD", "CNV_Gain_Ratio", "CNV_Loss_Ratio", "CNV_Deletion_Ratio", "CNV_Mean",
               "FE_cnv_gain_loss_delta", "FE_cnv_amp_del_delta", "CNV_Amplification_Ratio", "FE_cnv_instability"]
EXPRESSION_COLUMNS = ["Expr_STD", "Expr_Median", "Expr_Mean", "Expr_CV"]


def _matrix(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=0).apply(pd.to_numeric, errors="coerce")


def rows_for(keys: list[str], index: pd.Index, hgnc: HGNC) -> list:
    upper = pd.Series(index, index=index.astype(str).str.upper())
    upper = upper[~upper.index.duplicated()]
    names = resolve(keys, set(upper.index), hgnc)
    return [upper[names[k]] if k in names else None for k in keys]


def cnv(path: Path, keys: list[str], hgnc: HGNC) -> pd.DataFrame:
    m = _matrix(path)
    m = m[~m.index.duplicated()]
    feats = pd.DataFrame({
        "CNV_Mean": m.mean(axis=1), "CNV_STD": m.std(axis=1),
        "CNV_Gain_Ratio": (m > 0).mean(axis=1), "CNV_Loss_Ratio": (m < 0).mean(axis=1),
        "CNV_Amplification_Ratio": (m >= 1).mean(axis=1), "CNV_Deletion_Ratio": (m <= -1).mean(axis=1)})
    return feats.reindex(rows_for(keys, m.index, hgnc)).set_axis(keys)


def expression(path: Path, keys: list[str], hgnc: HGNC) -> pd.DataFrame:
    m = _matrix(path)
    m = m[~m.index.duplicated()]
    mean, std = m.mean(axis=1), m.std(axis=1)
    feats = pd.DataFrame({"Expr_Mean": mean, "Expr_STD": std, "Expr_Median": m.median(axis=1),
                          "Expr_CV": std / (mean.abs() + 1e-6)})
    return feats.reindex(rows_for(keys, m.index, hgnc)).set_axis(keys)


def build(genes: list[str], cnv_path: Path, expression_path: Path, hgnc_path: Path) -> pd.DataFrame:
    keys = [str(g).upper().strip() for g in genes]
    hgnc = HGNC(hgnc_path)
    t = pd.concat([cnv(cnv_path, keys, hgnc), expression(expression_path, keys, hgnc)], axis=1)
    t = t.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    t["FE_cnv_gain_loss_delta"] = t["CNV_Gain_Ratio"] - t["CNV_Loss_Ratio"]
    t["FE_cnv_amp_del_delta"] = t["CNV_Amplification_Ratio"] - t["CNV_Deletion_Ratio"]
    t["FE_cnv_instability"] = t[["CNV_Gain_Ratio", "CNV_Loss_Ratio", "CNV_Amplification_Ratio",
                                 "CNV_Deletion_Ratio"]].sum(axis=1)
    t["FE_cnv_expression_load"] = t["CNV_Mean"].abs() * t["Expr_CV"].abs()
    t.index = genes
    return t[CNV_COLUMNS + EXPRESSION_COLUMNS + ["FE_cnv_expression_load"]].rename_axis("Gene").reset_index()


COLUMNS = CNV_COLUMNS + EXPRESSION_COLUMNS + ["FE_cnv_expression_load"]
